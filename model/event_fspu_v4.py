"""Coarse-to-fine event prediction with grouped previous-frame sampling."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.event_fspu import conv_block
from model.event_fspu_v2 import PyramidETAPEncoder, flow_net, local_corr, norm_flow
from model.event_motion import resize_warp, warp_features


@dataclass
class FSPUV4State:
    anchor: tuple | None = None
    prev_vis: tuple | None = None
    flow8: torch.Tensor | None = None
    hidden8: torch.Tensor | None = None
    has_event: torch.Tensor | None = None
    prev_e16: torch.Tensor | None = None
    prev_step_has_event: torch.Tensor | None = None
    last_v8: torch.Tensor | None = None
    last_gate4: torch.Tensor | None = None
    steps_since_rgb: torch.Tensor | None = None


class SpatialConvGRU(nn.Module):
    def __init__(self, hidden_dim, input_dim):
        super().__init__()
        self.gates = nn.Conv2d(hidden_dim + input_dim, 2 * hidden_dim, 3, padding=1)
        self.candidate = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)

    def forward(self, hidden, inputs):
        reset, update = self.gates(torch.cat((hidden, inputs), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((reset * hidden, inputs), dim=1)).tanh()
        return (1 - update) * hidden + update * candidate


class InnovationObsGate(nn.Module):
    def __init__(self, gate_bias=3.5, use_norm_ratio=True, use_prior_uncertainty=False):
        super().__init__()
        self.use_norm_ratio = use_norm_ratio
        self.use_prior_uncertainty = use_prior_uncertainty
        in_channels = 19 + int(use_norm_ratio) + (2 if use_prior_uncertainty else 0)
        self.contrast_stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 32, 1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, gate_bias)

    def forward(self, rgb_image, rgb4, pred4, e4, steps_since_rgb=None, phi8=None):
        with torch.autocast(device_type=e4.device.type, enabled=False):
            image = rgb_image.detach().float().clamp(0.0, 1.0)
            local_mean = F.avg_pool2d(image, 5, stride=1, padding=2, count_include_pad=False)
            contrast = self.contrast_stem(image - local_mean)
            if contrast.shape[-2:] != e4.shape[-2:]:
                contrast = F.adaptive_avg_pool2d(contrast, e4.shape[-2:])
            rgb, pred = rgb4.detach().float(), pred4.detach().float()
            rgb_norm = rgb.norm(dim=1, keepdim=True).clamp_min(1e-4)
            pred_norm = pred.norm(dim=1, keepdim=True).clamp_min(1e-4)
            cosine = ((rgb * pred).sum(dim=1, keepdim=True) / (rgb_norm * pred_norm)).clamp(-1, 1)
            inputs = [contrast, cosine]
            if self.use_norm_ratio:
                inputs.append((rgb_norm / pred_norm).log().clamp(-4, 4))
            event = e4.detach().float().norm(dim=1, keepdim=True).log1p()
            event_mean = F.avg_pool2d(event, 3, stride=1, padding=1)
            inputs.extend((event, event_mean))
            if self.use_prior_uncertainty:
                age = motion = torch.zeros_like(event)
                if steps_since_rgb is not None:
                    age = steps_since_rgb.detach().float().clamp_min(0).log1p()[:, None, None, None].expand_as(event)
                if phi8 is not None:
                    motion = F.interpolate(phi8.detach().float().norm(dim=1, keepdim=True).log1p(),
                                           size=e4.shape[-2:], mode="bilinear", align_corners=False)
                inputs.extend((age, motion))
            return self.head(torch.cat(inputs, dim=1))


class FSPUV4EventFusion(nn.Module):
    def __init__(self, event_channels, dim, pretrained_path=None, motion_dim=64, hidden_dim=128,
                 gate_bias=3.5, with_cp=False, corr_radius=4, align_groups=8, align_prev_offsets=3,
                 align_max_offset=6.0, align_center_bias=3.5, static_mix_init_bias=-2.0,
                 detach_prev_sample=False, obs_gate_type="semantic",
                 obs_gate_use_norm_ratio=True, obs_gate_prior_uncertainty=False):
        super().__init__()
        if align_groups < 1 or dim % align_groups or align_prev_offsets < 1:
            raise ValueError("Expected positive groups dividing the feature dimension and at least one offset")
        if obs_gate_type not in {"semantic", "innovation"}:
            raise ValueError("obs_gate_type must be semantic or innovation")
        self.obs_gate_type = obs_gate_type
        self.event_channels = event_channels
        self.with_cp = with_cp
        self.collect_flow_tv = False
        self.hidden_dim = hidden_dim
        self.corr_radius = corr_radius
        self.align_groups = align_groups
        self.align_prev_offsets = align_prev_offsets
        self.align_max_offset = align_max_offset
        self.detach_prev_sample = detach_prev_sample

        c_e, c_h = motion_dim, hidden_dim
        self.encoder = PyramidETAPEncoder(event_channels, c_e, pretrained_path, with_cp)
        self.state_proj16 = conv_block(dim, c_e)
        self.state_proj8 = conv_block(dim, c_e)
        corr_dim = (2 * corr_radius + 1) ** 2 if corr_radius else 0
        self.flow16_net = flow_net(2 * c_e + c_h + corr_dim, c_e)
        self.flow16_head = nn.Conv2d(c_e, 2, 3, padding=1)
        self.flow8_net = flow_net(2 * c_e + c_h + 2, c_e)
        self.flow8_head = nn.Conv2d(c_e, 2, 3, padding=1)
        self.hidden_gru = SpatialConvGRU(c_h, 2 * c_e + 2)
        self.align_net = nn.Sequential(conv_block(2 * c_e + c_h + 4, 128), conv_block(128, 128, 3))
        self.prev_offset_head = nn.Conv2d(128, 2 * align_groups * align_prev_offsets, 3, padding=1)
        self.prev_weight_head = nn.Conv2d(128, align_groups * (align_prev_offsets + 1), 3, padding=1)
        self.static_mix_head = nn.Conv2d(128, 1, 3, padding=1)
        self.fuse8_in = conv_block(dim + c_e + c_h, 128)
        self.fuse8_res = nn.Sequential(conv_block(128, 128, 3), conv_block(128, 128, 3))
        self.fuse8_out = nn.Conv2d(128, dim, 1)
        self.fuse4_in = conv_block(dim + 128 + c_e, 64)
        self.fuse4_res = conv_block(64, 64, 3)
        self.fuse4_out = nn.Conv2d(64, dim, 1)
        if obs_gate_type == "innovation":
            self.obs_gate = InnovationObsGate(gate_bias, obs_gate_use_norm_ratio, obs_gate_prior_uncertainty)
        else:
            self.obs_gate = nn.Sequential(
                conv_block(2 * dim + c_e, 64), conv_block(64, 64, 3), nn.Conv2d(64, 1, 1))
            nn.init.zeros_(self.obs_gate[-1].weight)
            nn.init.constant_(self.obs_gate[-1].bias, gate_bias)
        for layer in (self.flow16_head, self.flow8_head, self.prev_offset_head, self.prev_weight_head,
                      self.static_mix_head, self.fuse8_out, self.fuse4_out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.prev_weight_head.bias[::align_prev_offsets + 1], align_center_bias)
        nn.init.constant_(self.static_mix_head.bias, static_mix_init_bias)

    def encode_events(self, events):
        if not self.training and len(events) > 1:
            scales = tuple(torch.cat(scale) for scale in zip(*(self.encoder(frame[None]) for frame in events)))
        else:
            scales = self.encoder(events)
        return (*scales, events.ne(0).flatten(1).any(dim=1))

    def _update_with_logits(self, predicted, rgb, event, arrival, collect_logits, rgb_image,
                            steps_since_rgb, phi8):
        indices = arrival.nonzero().flatten()
        gate = event.new_zeros(event.shape[0], 1, *event.shape[-2:])
        logits = gate if collect_logits else None
        if indices.numel():
            observation, prior, event_step = rgb[0][indices], predicted[0][indices], event[indices]
            if self.obs_gate_type == "innovation":
                raw_logits = self.obs_gate(rgb_image[indices], observation, prior, event_step,
                                           steps_since_rgb=steps_since_rgb[indices], phi8=phi8[indices])
            else:
                raw_logits = self.obs_gate(torch.cat((observation, prior, event_step), dim=1))
            gate = gate.index_copy(0, indices, raw_logits.sigmoid())
            if collect_logits:
                logits = logits.index_copy(0, indices, raw_logits)
        outputs = []
        for prior, observation in zip(predicted, rgb):
            weight = F.adaptive_avg_pool2d(gate, prior.shape[-2:])
            outputs.append((1 - weight) * prior + weight * observation)
        return tuple(outputs), logits, gate.detach()

    def _align_dual(self, anchor, prev, phi, velocity, offsets, alpha, beta, mask):
        batch, dim, height, width = prev.shape
        groups = self.align_groups
        prev = prev.detach() if self.detach_prev_sample else prev
        grouped = prev.reshape(batch * groups, dim // groups, height, width)
        center = warp_features(prev, velocity).reshape(batch, groups, dim // groups, height, width)
        aligned_prev = alpha[:, :, :1] * center
        for index in range(self.align_prev_offsets):
            shift = (velocity[:, None] + offsets[:, :, index]).reshape(batch * groups, 2, height, width)
            shifted = warp_features(grouped, shift).reshape_as(center)
            aligned_prev = aligned_prev + alpha[:, :, index + 1:index + 2] * shifted
        aligned_anchor = warp_features(anchor, phi)
        blended = (1 - beta) * aligned_anchor + beta * aligned_prev.reshape_as(anchor)
        return torch.where(mask, blended, anchor)

    def _alignment_parameters(self, features, mask):
        batch, _, height, width = features.shape
        groups, offsets = self.align_groups, self.align_prev_offsets
        offset = self.align_max_offset * self.prev_offset_head(features).tanh() * mask
        weights = self.prev_weight_head(features).reshape(batch, groups, offsets + 1, height, width)
        beta = self.static_mix_head(features).sigmoid() * mask
        return offset.reshape(batch, groups, offsets, 2, height, width), weights.softmax(dim=2), beta

    def _advance(self, rgb, event, anchor, prev_vis, flow8, hidden8, prev_e16, corr_valid, active, arrival,
                 collect_logits, rgb_image, elapsed_steps):
        with torch.autocast(device_type=flow8.device.type, enabled=False):
            e4, e8, e16 = event
            mask = active[:, None, None, None]
            inputs = (e16, self.state_proj16(prev_vis[2].detach()), F.avg_pool2d(hidden8, 2))
            if self.corr_radius:
                corr = local_corr(e16, prev_e16, self.corr_radius)
                inputs += (corr * corr_valid[:, None, None, None],)
            v16 = self.flow16_head(self.flow16_net(torch.cat(inputs, dim=1))) * mask
            v8_init = resize_warp(v16, e8.shape[-2:])
            ctx8 = self.state_proj8(warp_features(prev_vis[1].detach(), v8_init))
            inputs = (e8, ctx8, warp_features(hidden8, v8_init), norm_flow(v8_init, 2.0))
            v8 = v8_init + self.flow8_head(self.flow8_net(torch.cat(inputs, dim=1))) * mask
            norm_v8 = norm_flow(v8, 2.0)
            h8 = self.hidden_gru(warp_features(hidden8, v8), torch.cat((e8, ctx8, norm_v8), dim=1))
            h8 = torch.where(mask, h8, hidden8)
            phi8 = v8 + warp_features(flow8, v8)

            align = self.align_net(torch.cat((e8, h8, ctx8, norm_flow(phi8, 2.0), norm_v8), dim=1))
            offsets8, alpha8, beta8 = self._alignment_parameters(align, mask)
            m8 = self._align_dual(anchor[1], prev_vis[1], phi8, v8, offsets8, alpha8, beta8, mask)
            size4 = e4.shape[-2:]
            offsets4 = resize_warp(offsets8.flatten(0, 2), size4).reshape(*offsets8.shape[:-2], *size4)
            alpha4 = F.interpolate(alpha8.flatten(1, 2), size=size4, mode="bilinear", align_corners=False)
            alpha4 = alpha4.reshape(*alpha8.shape[:-2], *size4)
            beta4 = F.interpolate(beta8, size=size4, mode="bilinear", align_corners=False)
            m4 = self._align_dual(anchor[0], prev_vis[0], resize_warp(phi8, size4), resize_warp(v8, size4),
                                  offsets4, alpha4, beta4, mask)

            z8 = self.fuse8_in(torch.cat((m8, e8, h8), dim=1))
            z8 = z8 + self.fuse8_res(z8)
            pred8 = m8 + self.fuse8_out(z8) * mask
            z8_up = F.interpolate(z8, size=size4, mode="bilinear", align_corners=False)
            z4 = self.fuse4_in(torch.cat((m4, z8_up, e4), dim=1))
            z4 = z4 + self.fuse4_res(z4)
            pred4 = m4 + self.fuse4_out(z4) * mask
            low_res = (torch.where(mask, warp_features(value, resize_warp(phi8, value.shape[-2:])), value)
                       for value in anchor[2:])
            predicted = (pred4, pred8, *low_res)
            outputs, logits, gate = self._update_with_logits(
                predicted, rgb, e4, arrival, collect_logits, rgb_image, steps_since_rgb=elapsed_steps, phi8=phi8)
        return outputs, predicted, h8, (v16, v8, phi8), logits, gate

    def step(self, rgb_features, event_features, img_ifnew, state, return_aux=False,
             rgb_image=None, collect_logits=None):
        if self.obs_gate_type == "innovation" and rgb_image is None:
            raise ValueError("InnovationObsGate requires the RGB image")
        rgb = tuple(value.float() for value in rgb_features)
        e4, e8, e16, step_has_event = event_features
        collect_logits = return_aux and self.training and collect_logits is not False
        arrival = img_ifnew[:, None, None, None]
        if state.anchor is None:
            outputs = predicted = rgb
            h8 = e8.new_zeros(e8.shape[0], self.hidden_dim, *e8.shape[-2:])
            active = torch.zeros_like(step_has_event)
            v8 = torch.zeros_like(e8[:, :2])
            flows = (torch.zeros_like(e16[:, :2]), v8, v8)
            gate = e4.new_ones(e4.shape[0], 1, *e4.shape[-2:])
            logits = e4.new_zeros(e4.shape[0], 1, *e4.shape[-2:]) if collect_logits else None
            state.anchor = rgb
            state.steps_since_rgb = e4.new_zeros(e4.shape[0], dtype=torch.float32)
            e16, step_has_event = torch.zeros_like(e16), active
        else:
            active = state.has_event | step_has_event
            elapsed_steps = state.steps_since_rgb + 1.0
            inputs = (rgb, (e4, e8, e16), state.anchor, state.prev_vis, state.flow8, state.hidden8,
                      state.prev_e16, state.prev_step_has_event & step_has_event, active, img_ifnew,
                      collect_logits, rgb_image, elapsed_steps)
            if self.with_cp and self.training and torch.is_grad_enabled():
                outputs, predicted, h8, flows, logits, gate = checkpoint(self._advance, *inputs, use_reentrant=False)
            else:
                outputs, predicted, h8, flows, logits, gate = self._advance(*inputs)
            state.steps_since_rgb = torch.where(img_ifnew, torch.zeros_like(elapsed_steps), elapsed_steps)
            state.anchor = tuple(torch.where(arrival, value, old) for value, old in zip(outputs, state.anchor))
        state.last_v8 = flows[1].detach().float()
        state.last_gate4 = gate.detach().float()
        state.prev_vis, state.hidden8, state.has_event = outputs[:3], h8, active
        state.flow8 = torch.where(arrival, 0.0, flows[-1])
        state.prev_e16, state.prev_step_has_event = e16, step_has_event
        return (outputs, predicted, (*flows, active), logits) if return_aux else outputs
