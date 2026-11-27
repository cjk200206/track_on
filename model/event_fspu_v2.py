"""Coarse-to-fine event prediction in the frozen RGB feature space."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.event_fspu import FSPUEventFusion, MotionGRU, MultiScaleETAPEncoder, conv_block, separable_conv
from model.event_motion import resize_warp, warp_features


def norm_flow(flow, scale_c):
    return flow / (flow.square().sum(dim=1, keepdim=True) + scale_c ** 2).sqrt()


def warp_with_oob(feature, warp):
    height, width = feature.shape[-2:]
    x = torch.arange(width, device=warp.device) + warp[:, :1]
    y = torch.arange(height, device=warp.device)[:, None] + warp[:, 1:]
    oob = (x < 0) | (x > width - 1) | (y < 0) | (y > height - 1)
    return warp_features(feature, warp), oob.float()


def local_corr(cur, prev, radius):
    cur = F.normalize(cur, dim=1, eps=1e-6)
    prev = F.normalize(prev, dim=1, eps=1e-6)
    patches = F.unfold(prev, 2 * radius + 1, padding=radius).reshape(
        *prev.shape[:2], (2 * radius + 1) ** 2, *prev.shape[-2:])
    return (cur.unsqueeze(2) * patches).sum(dim=1).clamp(-1, 1)


@dataclass
class FSPUV2State:
    anchor: tuple | None = None
    prev_vis: tuple | None = None
    flow4: torch.Tensor | None = None
    motion8: torch.Tensor | None = None
    has_event: torch.Tensor | None = None
    prev_e16: torch.Tensor | None = None
    prev_step_has_event: torch.Tensor | None = None
    prev_scales: tuple | None = None


class PyramidETAPEncoder(MultiScaleETAPEncoder):
    def _encode(self, events):
        with torch.autocast(device_type=events.device.type, enabled=False):
            raw = self.fnet.forward_multiscale(events.float())
            e4, e8, e16 = (layer(value) for layer, value in zip(self.lateral, raw))
            e8 = self.merge8(e8 + F.interpolate(e16, size=e8.shape[-2:], mode="bilinear", align_corners=False))
            e4 = self.merge4(e4 + F.interpolate(e8, size=e4.shape[-2:], mode="bilinear", align_corners=False))
        return e4, e8, e16


def flow_net(in_dim, dim):
    return nn.Sequential(
        separable_conv(in_dim, dim), nn.GroupNorm(16, dim), nn.GELU(),
        separable_conv(dim, dim), nn.GroupNorm(16, dim), nn.GELU(),
    )


class FSPUV2EventFusion(nn.Module):
    _update = FSPUEventFusion._update

    def __init__(self, event_channels, dim, pretrained_path=None, motion_dim=64,
                 warp_mode="cumulative", gate_bias=3.5, with_cp=False, flow_tv=True, corr_radius=4):
        super().__init__()
        if warp_mode not in {"cumulative", "recursive"}:
            raise ValueError(f"Unknown fspu_warp_mode: {warp_mode}")
        self.event_channels = event_channels
        self.warp_mode = warp_mode
        self.with_cp = with_cp
        self.collect_flow_tv = flow_tv
        self.corr_radius = corr_radius
        c = motion_dim
        self.encoder = PyramidETAPEncoder(event_channels, c, pretrained_path, with_cp)
        self.state_proj16 = conv_block(dim, c)
        self.state_proj8 = conv_block(dim, c)
        self.state_proj4 = conv_block(dim, c)
        self.flow16_net = flow_net(3 * c + ((2 * corr_radius + 1) ** 2 if corr_radius else 0), c)
        self.flow8_net = flow_net(3 * c + 2, c)
        self.flow4_net = flow_net(3 * c + 2, c)
        self.flow16_head = nn.Conv2d(c, 2, 3, padding=1)
        self.flow8_head = nn.Conv2d(c, 2, 3, padding=1)
        self.flow4_head = nn.Conv2d(c, 2, 3, padding=1)
        self.motion_gru = MotionGRU(c)
        self.refine8 = nn.Sequential(conv_block(dim + 2 * c + 3, 128),
                                     conv_block(128, 128, 3, groups=128),
                                     conv_block(128, 128, 3, groups=128), nn.Conv2d(128, dim, 1))
        self.refine4 = nn.Sequential(conv_block(dim + 2 * c + 3, 96),
                                     conv_block(96, 96, 3, groups=96), nn.Conv2d(96, dim, 1))
        self.obs_gate = nn.Sequential(conv_block(2 * dim + c, 64), conv_block(64, 64, 3), nn.Conv2d(64, 1, 1))
        for layer in (self.flow16_head, self.flow8_head, self.flow4_head,
                      self.refine8[-1], self.refine4[-1], self.obs_gate[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.obs_gate[-1].bias, gate_bias)

    def encode_events(self, events):
        if not self.training and len(events) > 1:
            scales = tuple(torch.cat(scale) for scale in zip(*(self.encoder(e[None]) for e in events)))
        else:
            scales = self.encoder(events)
        return (*scales, events.ne(0).flatten(1).any(dim=1))

    def _advance(self, rgb, event, source, prev_vis, flow4, motion8, prev_e16, corr_valid, active, arrival):
        with torch.autocast(device_type=flow4.device.type, enabled=False):
            e4, e8, e16 = event
            mask = active[:, None, None, None]
            inputs = (e16, self.state_proj16(prev_vis[2].detach()), F.avg_pool2d(motion8, 2))
            if self.corr_radius:
                corr = local_corr(e16, prev_e16, self.corr_radius)
                inputs += (corr * corr_valid[:, None, None, None],)
            v16 = self.flow16_head(self.flow16_net(torch.cat(inputs, dim=1))) * mask

            v8_init = resize_warp(v16, e8.shape[-2:])
            ctx8 = self.state_proj8(warp_features(prev_vis[1].detach(), v8_init.detach()))
            m8_w = warp_features(motion8, v8_init.detach())
            inputs = torch.cat((e8, ctx8, m8_w, norm_flow(v8_init, 2.0)), dim=1)
            v8 = v8_init + self.flow8_head(self.flow8_net(inputs)) * mask
            h8 = self.motion_gru(warp_features(motion8, v8), torch.cat((e8, norm_flow(v8, 2.0)), dim=1))
            h8 = torch.where(mask, h8, motion8)

            v4_init = resize_warp(v8, e4.shape[-2:])
            ctx4 = self.state_proj4(warp_features(prev_vis[0].detach(), v4_init.detach()))
            m4 = F.interpolate(h8, size=e4.shape[-2:], mode="bilinear", align_corners=False)
            inputs = torch.cat((e4, ctx4, m4, norm_flow(v4_init, 4.0)), dim=1)
            v4 = v4_init + self.flow4_head(self.flow4_net(inputs)) * mask
            flow = v4 + warp_features(flow4, v4)
            disp4 = flow if self.warp_mode == "cumulative" else v4
            disp8 = resize_warp(disp4, e8.shape[-2:])
            w4, oob4 = warp_with_oob(source[0], disp4)
            w8, oob8 = warp_with_oob(source[1], disp8)
            delta4 = self.refine4(torch.cat((w4, m4, e4, norm_flow(disp4, 4.0), oob4), dim=1)) * mask
            delta8 = self.refine8(torch.cat((w8, h8, e8, norm_flow(disp8, 2.0), oob8), dim=1)) * mask
            predicted = (w4 + delta4, w8 + delta8, *(
                warp_features(value, resize_warp(disp4, value.shape[-2:])) for value in source[2:]))
            return self._update(predicted, rgb, e4, arrival), predicted, h8, (v16, v8, v4, flow)

    def step(self, rgb_features, event_features, img_ifnew, state, return_aux=False):
        rgb = tuple(value.float() for value in rgb_features)
        e4, e8, e16, step_has_event = event_features
        if state.anchor is None:
            outputs = predicted = rgb
            h8 = torch.zeros_like(e8)
            active = torch.zeros_like(step_has_event)
            v4 = torch.zeros_like(e4[:, :2])
            flows = (torch.zeros_like(e16[:, :2]), torch.zeros_like(e8[:, :2]), v4, v4)
            state.anchor = rgb
            e16, step_has_event = torch.zeros_like(e16), active
        else:
            active = state.has_event | step_has_event
            source = state.anchor if self.warp_mode == "cumulative" else state.prev_scales
            inputs = (rgb, (e4, e8, e16), source, state.prev_vis, state.flow4, state.motion8,
                      state.prev_e16, state.prev_step_has_event & step_has_event, active, img_ifnew)
            if self.with_cp and self.training and torch.is_grad_enabled():
                outputs, predicted, h8, flows = checkpoint(self._advance, *inputs, use_reentrant=False)
            else:
                outputs, predicted, h8, flows = self._advance(*inputs)
            arrival = img_ifnew[:, None, None, None]
            state.anchor = tuple(torch.where(arrival, value, old) for value, old in zip(outputs, state.anchor))
        state.prev_vis, state.motion8, state.has_event = outputs[:3], h8, active
        state.flow4 = torch.where(img_ifnew[:, None, None, None], 0.0, flows[-1])
        state.prev_e16, state.prev_step_has_event = e16, step_has_event
        if self.warp_mode == "recursive":
            state.prev_scales = outputs
        return (outputs, predicted, (*flows, active)) if return_aux else outputs


def track_flow_loss(flows, tracks, visibility, label_valid, img_ifnew, prefix, image_size, beta=1.0):
    v16, v8, v4, cumulative, active = flows
    time = torch.arange(tracks.shape[1], device=tracks.device)
    # Shift the cumulative maximum so an RGB arrival uses the previous anchor.
    latest = torch.where(img_ifnew, time, 0).cummax(dim=1).values
    anchor = F.pad(latest[:, :-1], (1, 0))[:, prefix:]
    batch = torch.arange(tracks.shape[0], device=tracks.device)[:, None]
    with torch.autocast(device_type=tracks.device.type, enabled=False):
        finite = tracks.isfinite().all(dim=-1)
        valid = visibility.bool() & finite
        if label_valid is not None:
            valid = valid & label_valid.bool()
        tracks = torch.where(finite[..., None], tracks.float(), 0.0)
        cur = tracks[:, prefix:]
        wh = cur.new_tensor(image_size[::-1])
        in_frame = ((cur >= 0) & (cur < wh)).all(dim=-1)
        keep = valid[:, prefix:] & in_frame & (time[prefix:] > 0)[None, :, None]
        prev = (time[prefix:] - 1).clamp_min(0)
        step_mask = keep & valid[:, prev] & active[..., None]
        cum_mask = keep & valid[batch, anchor] & active[..., None]
        grid = ((cur + 0.5) * (2.0 / wh) - 1.0).flatten(0, 1).unsqueeze(2)

        def loss(field, scale, target, mask):
            sample = F.grid_sample(field.flatten(0, 1), grid, padding_mode="border", align_corners=False)
            sample = sample.squeeze(-1).transpose(1, 2).reshape_as(cur)
            error = F.smooth_l1_loss(scale * sample, target, beta=beta, reduction="none").mean(dim=-1)
            return (error * mask).sum() / mask.sum().clamp_min(1)

        target = (tracks[:, prev] - cur) / 4
        step = (0.25 * loss(v16, 4, target, step_mask) + 0.25 * loss(v8, 2, target, step_mask)
                + 0.5 * loss(v4, 1, target, step_mask))
        cum = loss(cumulative, 1, (tracks[batch, anchor] - cur) / 4, cum_mask)
        return 0.5 * (step + cum)
