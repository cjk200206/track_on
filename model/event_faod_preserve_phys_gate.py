"""FAOD-Preserve with a physical RGB observation gate and direct anchor updates."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.event_faod_preserve import FAODPreserveEventFusion


class FAODPreservePhysGateEventFusion(FAODPreserveEventFusion):
    def __init__(self, event_channels, dim, encoder=None, with_cp=False,
                 rgb_gate_on_event_steps=True, gate_bias=3.5):
        super().__init__(event_channels, dim, encoder=encoder, with_cp=with_cp)
        self.rgb_gate_on_event_steps = bool(rgb_gate_on_event_steps)
        sobel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel = sobel.reshape(1, 1, 3, 3) / 4
        self.register_buffer("_sobel_x", sobel, persistent=False)
        self.register_buffer("_sobel_y", sobel.transpose(-1, -2).contiguous(), persistent=False)
        self.register_buffer("_luma_weights", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32)
                             .reshape(1, 3, 1, 1), persistent=False)
        self.obs_gate = nn.Sequential(
            nn.Conv2d(10, 32, 1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.obs_gate[-1].weight)
        nn.init.constant_(self.obs_gate[-1].bias, gate_bias)

    def encode_events(self, events):
        encode = super().encode_events
        if self.training or len(events) == 1:
            return encode(events)
        return tuple(torch.cat(scale) for scale in zip(*(encode(frame[None]) for frame in events)))

    @torch.no_grad()
    def _build_gate_inputs(self, rgb_image, new_rgb4, pred4, new_event):
        with torch.autocast(device_type=rgb_image.device.type, enabled=False):
            size = new_event[0].shape[-2:]
            img = rgb_image.detach().float().clamp(0, 1)
            gray = (img * self._luma_weights).sum(dim=1, keepdim=True)
            padded = F.pad(gray, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(padded, self._sobel_x)
            gy = F.conv2d(padded, self._sobel_y)
            grad = (gx.square() + gy.square() + 1e-6).sqrt()
            rgb_maps = torch.cat((grad, gray, gray.square(),
                                  img.amax(dim=1, keepdim=True) > 0.96,
                                  img.amin(dim=1, keepdim=True) < 0.04), dim=1)
            if img.shape[-2:] == (4 * size[0], 4 * size[1]):
                means = F.avg_pool2d(rgb_maps, 4, stride=4)
                grad_max = F.max_pool2d(grad, 4, stride=4)
            else:
                means = F.adaptive_avg_pool2d(rgb_maps, size)
                grad_max = F.adaptive_max_pool2d(grad, size)
            grad_mean, gray_mean, gray_square_mean, sat_hi, sat_lo = means.split(1, dim=1)
            local_std = (gray_square_mean - gray_mean.square()).clamp_min(0).add(1e-6).sqrt()

            event4 = new_event[0].detach().float()
            local4, neighbor4 = (value.detach().float() for value in new_event[2:4])
            event_norm = event4.norm(dim=1, keepdim=True).log1p()
            rgb4 = self.rgb4_proj(new_rgb4.detach().float()).detach()
            p4 = pred4.detach().float()
            rgb_norm = rgb4.norm(dim=1, keepdim=True).clamp_min(1e-4)
            pred_norm = p4.norm(dim=1, keepdim=True).clamp_min(1e-4)
            feat_cos = ((rgb4 * p4).sum(dim=1, keepdim=True) / (rgb_norm * pred_norm)).clamp(-1, 1)
            feat_norm_ratio = (rgb_norm / pred_norm).log().clamp(-4, 4)
            return torch.cat((grad_mean, grad_max, local_std, sat_hi, sat_lo,
                              local4, neighbor4, event_norm, feat_cos, feat_norm_ratio), dim=1)

    def _fuse_and_decode(self, anchor4, anchor8, event4, event8,
                         local4, neighbor4, local8, neighbor8, arrival, lstm):
        if self.rgb_gate_on_event_steps:
            return super()._fuse_and_decode(
                anchor4, anchor8, event4, event8, local4, neighbor4, local8, neighbor8, arrival, lstm)

        with torch.autocast(device_type=event8.device.type, enabled=False):
            aligned8 = self._align_rgb(anchor8.float(), event8.float(), arrival)
            fused8 = self.fusion(aligned8, event8.float())
        map8 = arrival[:, None, None, None].to(fused8.dtype).expand(-1, 1, *event8.shape[-2:])
        hidden8, cell8 = self.lstm(fused8, lstm, map8)
        rgb8 = self.rgb8_proj(aligned8)
        gate8 = self.rgb8_gate(torch.cat((hidden8, rgb8, event8, local8, neighbor8, map8), dim=1)).sigmoid() * map8
        out8 = hidden8 + gate8 * (rgb8 - hidden8)
        up = F.interpolate(out8, size=event4.shape[-2:], mode="bilinear", align_corners=False)
        base4 = self.up4(torch.cat((up, event4), dim=1))
        rgb4 = self.rgb4_proj(anchor4)
        map4 = arrival[:, None, None, None].to(base4.dtype).expand(-1, 1, *event4.shape[-2:])
        gate4 = self.rgb4_gate(torch.cat((base4, rgb4, event4, local4, neighbor4, map4), dim=1)).sigmoid() * map4
        out4 = base4 + gate4 * (rgb4 - base4)
        out16 = self.down16(out8)
        return (out4, out8, out16, self.down32(out16)), (hidden8, cell8)

    def _advance_step(self, rgb, event, rgb_image, arrival, anchor, lstm, collect_logits):
        logits = (event[0].new_zeros(event[0].shape[0], 1, *event[0].shape[-2:], dtype=torch.float32)
                  if collect_logits else None)
        if anchor is None:
            outputs, lstm = self._fuse_and_decode(*rgb, *event, torch.ones_like(arrival), lstm)
            return outputs, rgb, lstm, logits

        predicted, pred_lstm = self._fuse_and_decode(*anchor, *event, torch.zeros_like(arrival), lstm)
        indices = arrival.nonzero().flatten()
        if not indices.numel():
            return predicted, anchor, pred_lstm, logits

        new_rgb = tuple(value[indices] for value in rgb)
        new_event = tuple(value[indices] for value in event)
        prev_lstm = tuple(value[indices] for value in lstm)
        observation, obs_lstm = self._fuse_and_decode(*new_rgb, *new_event, arrival[indices], prev_lstm)
        with torch.autocast(device_type=event[0].device.type, enabled=False):
            gate_inputs = self._build_gate_inputs(rgb_image[indices], new_rgb[0], predicted[0][indices], new_event)
            raw_logits = self.obs_gate(gate_inputs)
            g4 = raw_logits.sigmoid()
            g8 = F.adaptive_avg_pool2d(g4, predicted[1].shape[-2:])

        def blend(prior, fresh, weight):
            return ((1 - weight) * prior[indices].float() + weight * fresh.float()).to(prior.dtype)

        out4 = blend(predicted[0], observation[0], g4)
        out8 = blend(predicted[1], observation[1], g8)
        out16 = self.down16(out8)
        outputs = tuple(prior.index_copy(0, indices, value) for prior, value in
                        zip(predicted, (out4, out8, out16, self.down32(out16))))
        next_anchor = tuple(old.index_copy(0, indices, fresh) for old, fresh in zip(anchor, new_rgb))
        next_lstm = tuple(prior.index_copy(0, indices, blend(prior, fresh, g8))
                          for prior, fresh in zip(pred_lstm, obs_lstm))
        if collect_logits:
            logits = logits.index_copy(0, indices, raw_logits)
        return outputs, next_anchor, next_lstm, logits

    def step(self, rgb_features, event_features, img_ifnew, state, rgb_image=None, return_aux=False):
        if rgb_image is None:
            raise ValueError("FAOD-Preserve physical gating requires rgb_image")
        arrival = torch.as_tensor(img_ifnew, device=event_features[0].device, dtype=torch.bool)
        inputs = (rgb_features[:2], event_features, rgb_image, arrival, state.anchor, state.lstm,
                  return_aux and self.training)
        if self.with_cp and self.training and torch.is_grad_enabled():
            outputs, state.anchor, state.lstm, logits = checkpoint(self._advance_step, *inputs, use_reentrant=False)
        else:
            outputs, state.anchor, state.lstm, logits = self._advance_step(*inputs)
        return (outputs, outputs, None, logits) if return_aux else outputs
