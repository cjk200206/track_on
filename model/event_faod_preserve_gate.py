"""FAOD-Preserve with a shared soft gate for new RGB observations."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.event_faod_preserve import FAODPreserveEventFusion
from model.event_fspu import conv_block


class FAODPreserveGateEventFusion(FAODPreserveEventFusion):
    def __init__(self, event_channels, dim, encoder=None, with_cp=False,
                 rgb_gate_on_event_steps=True, gate_bias=3.5):
        super().__init__(event_channels, dim, encoder=encoder, with_cp=with_cp)
        self.rgb_gate_on_event_steps = rgb_gate_on_event_steps
        self.obs_gate = nn.Sequential(conv_block(3 * dim, 64), conv_block(64, 64, 3), nn.Conv2d(64, 1, 1))
        nn.init.zeros_(self.obs_gate[-1].weight)
        nn.init.constant_(self.obs_gate[-1].bias, gate_bias)

    def encode_events(self, events):
        encode = super().encode_events
        if self.training or len(events) == 1:
            return encode(events)
        return tuple(torch.cat(scale) for scale in zip(*(encode(frame[None]) for frame in events)))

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

    def _advance_step(self, rgb, event, arrival, anchor, lstm, collect_logits):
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
            rgb4 = self.rgb4_proj(new_rgb[0].float())
            raw_logits = self.obs_gate(torch.cat((rgb4, predicted[0][indices].float(), new_event[0].float()), dim=1))
            g4 = raw_logits.sigmoid()
            g8 = F.adaptive_avg_pool2d(g4, predicted[1].shape[-2:])

        def blend(prior, fresh, weight):
            return ((1 - weight) * prior[indices].float() + weight * fresh.float()).to(prior.dtype)

        out4 = blend(predicted[0], observation[0], g4)
        out8 = blend(predicted[1], observation[1], g8)
        out16 = self.down16(out8)
        outputs = tuple(prior.index_copy(0, indices, value) for prior, value in
                        zip(predicted, (out4, out8, out16, self.down32(out16))))
        next_anchor = tuple(old.index_copy(0, indices, blend(old, fresh, weight))
                            for old, fresh, weight in zip(anchor, new_rgb, (g4, g8)))
        next_lstm = tuple(prior.index_copy(0, indices, blend(prior, fresh, g8))
                          for prior, fresh in zip(pred_lstm, obs_lstm))
        if collect_logits:
            logits = logits.index_copy(0, indices, raw_logits)
        return outputs, next_anchor, next_lstm, logits

    def step(self, rgb_features, event_features, img_ifnew, state, return_aux=False):
        arrival = torch.as_tensor(img_ifnew, device=event_features[0].device, dtype=torch.bool)
        inputs = (rgb_features[:2], event_features, arrival, state.anchor, state.lstm, return_aux and self.training)
        if self.with_cp and self.training and torch.is_grad_enabled():
            outputs, state.anchor, state.lstm, logits = checkpoint(self._advance_step, *inputs, use_reentrant=False)
        else:
            outputs, state.anchor, state.lstm, logits = self._advance_step(*inputs)
        return (outputs, outputs, None, logits) if return_aux else outputs
