"""Stride-8 FAOD with RGB arrival-aware alignment and preservation gates."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.event_faod import FAODEventFusion, SpatialConvLSTM


class ArrivalConvLSTM(SpatialConvLSTM):
    def __init__(self, dim):
        super().__init__(dim)
        self.arrival_gates = nn.Conv2d(1, 4 * dim, 1, bias=False)
        nn.init.zeros_(self.arrival_gates.weight)

    def forward(self, feature, state, arrival):
        hidden, cell = (torch.zeros_like(feature), torch.zeros_like(feature)) if state is None else state
        mixed = self.gates(torch.cat((feature, self.hidden_conv(hidden)), dim=1))
        mixed = mixed + self.arrival_gates(arrival)
        forget, write, output, candidate = mixed.chunk(4, dim=1)
        cell = forget.sigmoid() * cell + write.sigmoid() * candidate.tanh()
        return output.sigmoid() * cell.tanh(), cell


class FAODPreserveEventFusion(FAODEventFusion):
    def __init__(self, event_channels, dim, encoder=None, with_cp=False, rgb4_on_event_steps=True):
        super().__init__(event_channels, dim, encoder)
        self.with_cp = with_cp
        self.rgb4_on_event_steps = rgb4_on_event_steps
        self.lstm = ArrivalConvLSTM(dim)
        self.rgb4_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 1), nn.GroupNorm(32, dim), nn.GELU(),
        )
        # hidden8 = o * tanh(c) is signed in [-1, 1]; omit trailing GELU to preserve negative channels.
        self.rgb8_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 1), nn.GroupNorm(32, dim),
        )
        for scale in (4, 8):
            gate = nn.Conv2d(3 * dim + 3, 1, 1)
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -2.5)
            setattr(self, f"rgb{scale}_gate", gate)

    def encode_events(self, events):
        event4, event8 = super().encode_events(events)
        activity = (events != 0).any(dim=1, keepdim=True).float()
        local4 = F.adaptive_max_pool2d(activity, event4.shape[-2:])
        local8 = F.adaptive_max_pool2d(local4, event8.shape[-2:])
        return (event4, event8, local4, F.avg_pool2d(local4, 7, 1, 3),
                local8, F.avg_pool2d(local8, 5, 1, 2))

    def step(self, rgb_features, event_features, img_ifnew, state):
        mask = torch.as_tensor(img_ifnew, device=event_features[0].device, dtype=torch.bool)
        state.anchor = (rgb_features if state.anchor is None else tuple(
            torch.where(mask[:, None, None, None], fresh, old)
            for fresh, old in zip(rgb_features, state.anchor)
        ))
        inputs = (*state.anchor[:2], *event_features, mask, state.lstm)
        if self.with_cp and self.training and torch.is_grad_enabled():
            features, lstm = checkpoint(self._fuse_and_decode, *inputs, use_reentrant=False)
        else:
            features, lstm = self._fuse_and_decode(*inputs)
        state.lstm = lstm
        return features

    def _align_rgb(self, anchor, event, arrival):
        # Fresh RGB keeps the learned channel transform, with no displacement or event modulation.
        aligned = torch.empty_like(anchor)
        fresh = arrival.nonzero().flatten()
        if fresh.numel():
            rgb = F.conv2d(1.5 * anchor[fresh], self.align.deform.weight, padding=1)
            aligned = aligned.index_copy(0, fresh, rgb)
        indices = (~arrival).nonzero().flatten()
        if indices.numel():
            aligned = aligned.index_copy(0, indices, self.align(anchor[indices], event[indices]))
        return aligned

    def _fuse_and_decode(self, anchor4, anchor8, event4, event8,
                         local4, neighbor4, local8, neighbor8, arrival, lstm):
        with torch.autocast(device_type=event8.device.type, enabled=False):
            aligned8 = self._align_rgb(anchor8.float(), event8.float(), arrival)
            fused8 = self.fusion(aligned8, event8.float())
        map8 = arrival[:, None, None, None].to(fused8.dtype).expand(-1, 1, *event8.shape[-2:])
        hidden8, cell8 = self.lstm(fused8, lstm, map8)
        rgb8 = self.rgb8_proj(aligned8)
        gate8 = self.rgb8_gate(torch.cat((hidden8, rgb8, event8, local8, neighbor8, map8), dim=1)).sigmoid()
        out8 = hidden8 + gate8 * (rgb8 - hidden8)
        up = F.interpolate(out8, size=event4.shape[-2:], mode="bilinear", align_corners=False)
        base4 = self.up4(torch.cat((up, event4), dim=1))
        rgb4 = self.rgb4_proj(anchor4)
        map4 = arrival[:, None, None, None].to(base4.dtype).expand(-1, 1, *event4.shape[-2:])
        gate4 = self.rgb4_gate(torch.cat((base4, rgb4, event4, local4, neighbor4, map4), dim=1)).sigmoid()
        if not self.rgb4_on_event_steps:
            gate4 = gate4 * map4
        feature4 = base4 + gate4 * (rgb4 - base4)
        feature16 = self.down16(out8)
        return (feature4, out8, feature16, self.down32(feature16)), (hidden8, cell8)
