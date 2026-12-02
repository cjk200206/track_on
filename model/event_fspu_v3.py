"""Coarse-flow guided event alignment and additive visual prediction."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.event_fspu import MotionGRU, conv_block
from model.event_fspu_v2 import PyramidETAPEncoder, flow_net, local_corr, norm_flow
from model.event_motion import resize_warp, warp_features


@dataclass
class FSPUV3State:
    anchor: tuple | None = None
    prev_vis: tuple | None = None
    flow8: torch.Tensor | None = None
    motion8: torch.Tensor | None = None
    has_event: torch.Tensor | None = None
    prev_e16: torch.Tensor | None = None
    prev_step_has_event: torch.Tensor | None = None


class FSPUV3EventFusion(nn.Module):
    def __init__(self, event_channels, dim, pretrained_path=None, motion_dim=64,
                 gate_bias=3.5, with_cp=False, corr_radius=4, align_anchor_offsets=3,
                 align_max_offset=6.0, align_center_bias=3.5, detach_prev_sample=False):
        super().__init__()
        self.event_channels = event_channels
        self.with_cp = with_cp
        self.collect_flow_tv = False
        self.corr_radius = corr_radius
        self.align_max_offset = align_max_offset
        self.detach_prev_sample = detach_prev_sample
        c = motion_dim
        self.encoder = PyramidETAPEncoder(event_channels, c, pretrained_path, with_cp)
        self.state_proj16 = conv_block(dim, c)
        self.state_proj8 = conv_block(dim, c)
        self.flow16_net = flow_net(3 * c + ((2 * corr_radius + 1) ** 2 if corr_radius else 0), c)
        self.flow16_head = nn.Conv2d(c, 2, 3, padding=1)
        self.flow8_net = flow_net(3 * c + 2, c)
        self.flow8_head = nn.Conv2d(c, 2, 3, padding=1)
        self.motion_gru = MotionGRU(c)
        self.obs_gate = nn.Sequential(conv_block(2 * dim + c, 64), conv_block(64, 64, 3), nn.Conv2d(64, 1, 1))

        self.align_net = nn.Sequential(conv_block(3 * c + 4, 96), conv_block(96, 96, 3))
        self.align_offset_head = nn.Conv2d(96, 2 * align_anchor_offsets, 3, padding=1)
        self.align_weight_head = nn.Conv2d(96, align_anchor_offsets + 2, 3, padding=1)
        self.fuse8_in = conv_block(dim + 2 * c, 128)
        self.fuse8_res = nn.Sequential(conv_block(128, 128, 3), conv_block(128, 128, 3))
        self.fuse8_out = nn.Conv2d(128, dim, 1)
        self.fuse4_in = conv_block(dim + 128 + c, 64)
        self.fuse4_res = conv_block(64, 64, 3)
        self.fuse4_out = nn.Conv2d(64, dim, 1)
        for layer in (self.flow16_head, self.flow8_head, self.obs_gate[-1], self.align_offset_head,
                      self.align_weight_head, self.fuse8_out, self.fuse4_out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.obs_gate[-1].bias, gate_bias)
        nn.init.constant_(self.align_weight_head.bias[:1], align_center_bias)

    def encode_events(self, events):
        if not self.training and len(events) > 1:
            scales = tuple(torch.cat(scale) for scale in zip(*(self.encoder(e[None]) for e in events)))
        else:
            scales = self.encoder(events)
        return (*scales, events.ne(0).flatten(1).any(dim=1))

    def _update_with_logits(self, predicted, rgb, event, arrival, collect_logits):
        indices = arrival.nonzero().flatten()
        gate = event.new_zeros(event.shape[0], 1, *event.shape[-2:])
        logits = gate if collect_logits else None
        if indices.numel():
            inputs = torch.cat((rgb[0][indices], predicted[0][indices], event[indices]), dim=1)
            raw_logits = self.obs_gate(inputs)
            gate = gate.index_copy(0, indices, raw_logits.sigmoid())
            if collect_logits:
                logits = logits.index_copy(0, indices, raw_logits)
        outputs = []
        for prior, observation in zip(predicted, rgb):
            weight = F.adaptive_avg_pool2d(gate, prior.shape[-2:])
            outputs.append((1 - weight) * prior + weight * observation)
        return tuple(outputs), logits

    def _align(self, anchor, prev, phi, velocity, offsets, alpha, mask):
        if self.detach_prev_sample:
            prev = prev.detach()
        aligned = alpha[:, :1] * warp_features(anchor, phi)
        for index, offset in enumerate(offsets, start=1):
            aligned = aligned + alpha[:, index:index + 1] * warp_features(anchor, phi + offset)
        aligned = aligned + alpha[:, -1:] * warp_features(prev, velocity)
        return torch.where(mask, aligned, anchor)

    def _advance(self, rgb, event, source, prev_vis, flow8, motion8, prev_e16, corr_valid, active, arrival,
                 collect_logits):
        with torch.autocast(device_type=flow8.device.type, enabled=False):
            e4, e8, e16 = event
            mask = active[:, None, None, None]
            inputs = (e16, self.state_proj16(prev_vis[2].detach()), F.avg_pool2d(motion8, 2))
            if self.corr_radius:
                corr = local_corr(e16, prev_e16, self.corr_radius)
                inputs += (corr * corr_valid[:, None, None, None],)
            v16 = self.flow16_head(self.flow16_net(torch.cat(inputs, dim=1))) * mask
            v8_init = resize_warp(v16, e8.shape[-2:])
            ctx8 = self.state_proj8(warp_features(prev_vis[1].detach(), v8_init))
            motion_warped = warp_features(motion8, v8_init)
            inputs = torch.cat((e8, ctx8, motion_warped, norm_flow(v8_init, 2.0)), dim=1)
            v8 = v8_init + self.flow8_head(self.flow8_net(inputs)) * mask
            norm_v8 = norm_flow(v8, 2.0)
            h8 = self.motion_gru(warp_features(motion8, v8), torch.cat((e8, norm_v8), dim=1))
            h8 = torch.where(mask, h8, motion8)
            phi8 = v8 + warp_features(flow8, v8)

            align = self.align_net(torch.cat((e8, h8, ctx8, norm_flow(phi8, 2.0), norm_v8), dim=1))
            offsets8 = (self.align_max_offset * self.align_offset_head(align).tanh() * mask).split(2, dim=1)
            alpha8 = self.align_weight_head(align).softmax(dim=1)
            m8 = self._align(source[1], prev_vis[1], phi8, v8, offsets8, alpha8, mask)
            size4 = e4.shape[-2:]
            alpha4 = F.interpolate(alpha8, size=size4, mode="bilinear", align_corners=False)
            offsets4 = tuple(resize_warp(offset, size4) for offset in offsets8)
            m4 = self._align(source[0], prev_vis[0], resize_warp(phi8, size4), resize_warp(v8, size4),
                             offsets4, alpha4, mask)

            z8 = self.fuse8_in(torch.cat((m8, e8, h8), dim=1))
            z8 = z8 + self.fuse8_res(z8)
            pred8 = m8 + self.fuse8_out(z8) * mask
            z8_up = F.interpolate(z8, size=size4, mode="bilinear", align_corners=False)
            z4 = self.fuse4_in(torch.cat((m4, z8_up, e4), dim=1))
            z4 = z4 + self.fuse4_res(z4)
            pred4 = m4 + self.fuse4_out(z4) * mask
            predicted = (pred4, pred8, *(torch.where(mask, warp_features(value, resize_warp(phi8, value.shape[-2:])),
                                                    value) for value in source[2:]))
            outputs, logits = self._update_with_logits(predicted, rgb, e4, arrival, collect_logits)
        return outputs, predicted, h8, (v16, v8, phi8), logits

    def step(self, rgb_features, event_features, img_ifnew, state, return_aux=False):
        rgb = tuple(value.float() for value in rgb_features)
        e4, e8, e16, step_has_event = event_features
        collect_logits = return_aux and self.training
        arrival = img_ifnew[:, None, None, None]
        if state.anchor is None:
            outputs = predicted = rgb
            h8 = torch.zeros_like(e8)
            active = torch.zeros_like(step_has_event)
            v8 = torch.zeros_like(e8[:, :2])
            flows = (torch.zeros_like(e16[:, :2]), v8, v8)
            logits = e4.new_zeros(e4.shape[0], 1, *e4.shape[-2:]) if collect_logits else None
            state.anchor = rgb
            e16, step_has_event = torch.zeros_like(e16), active
        else:
            active = state.has_event | step_has_event
            inputs = (rgb, (e4, e8, e16), state.anchor, state.prev_vis, state.flow8, state.motion8,
                      state.prev_e16, state.prev_step_has_event & step_has_event, active, img_ifnew, collect_logits)
            if self.with_cp and self.training and torch.is_grad_enabled():
                outputs, predicted, h8, flows, logits = checkpoint(self._advance, *inputs, use_reentrant=False)
            else:
                outputs, predicted, h8, flows, logits = self._advance(*inputs)
            state.anchor = tuple(torch.where(arrival, value, old) for value, old in zip(outputs, state.anchor))
        state.prev_vis, state.motion8, state.has_event = outputs[:3], h8, active
        state.flow8 = torch.where(arrival, 0.0, flows[-1])
        state.prev_e16, state.prev_step_has_event = e16, step_has_event
        return (outputs, predicted, (*flows, active), logits) if return_aux else outputs


def coarse_flow_loss(flows, tracks, visibility, label_valid, img_ifnew, prefix, image_size, beta=1.0,
                     scale_weights=(0.5, 0.5)):
    scale_weights = tuple(float(weight) for weight in scale_weights)
    weight_sum = sum(scale_weights)
    if len(scale_weights) != 2 or not isfinite(weight_sum) or weight_sum <= 0 or min(scale_weights) < 0:
        raise ValueError("Flow scale weights must be two nonnegative values with a finite positive sum")
    w16, w8 = (weight / weight_sum for weight in scale_weights)
    v16, v8, phi8, active = flows
    time = torch.arange(tracks.shape[1], device=tracks.device)
    latest = torch.where(img_ifnew, time, 0).cummax(dim=1).values
    # At an arrival, the prediction still uses the preceding anchor.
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
        keep = valid[:, prefix:] & in_frame & (time[prefix:] > 0)[None, :, None] & active[..., None]
        prev = (time[prefix:] - 1).clamp_min(0)
        step_mask = keep & valid[:, prev]
        cum_mask = keep & valid[batch, anchor]
        grid = ((cur + 0.5) * (2.0 / wh) - 1.0).flatten(0, 1).unsqueeze(2)

        def loss(field, scale, target, mask):
            sample = F.grid_sample(field.flatten(0, 1), grid, padding_mode="border", align_corners=False)
            sample = sample.squeeze(-1).transpose(1, 2).reshape_as(cur)
            error = F.smooth_l1_loss(scale * sample, target, beta=beta, reduction="none").mean(dim=-1)
            return torch.where(mask, error, 0.0).sum() / mask.sum().clamp_min(1)

        target_step = (tracks[:, prev] - cur) / 4
        step = w16 * loss(v16, 4, target_step, step_mask) + w8 * loss(v8, 2, target_step, step_mask)
        cum = loss(phi8, 2, (tracks[batch, anchor] - cur) / 4, cum_mask)
        return 0.5 * (step + cum)
