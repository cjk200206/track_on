"""FAOD-style stride-8 alignment, event fusion, and spatial LSTM memory."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops import DeformConv2d

from model.event_encoder import build_event_encoder


@dataclass
class FAODState:
    anchor: tuple | None = None
    lstm: tuple | None = None


def conv_block(in_channels, dim, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, dim, 3, stride=stride, padding=1),
        nn.GroupNorm(32, dim),
        nn.GELU(),
    )


class EventGuidedAlignment(nn.Module):
    """Predict sampling offsets from both modalities; sample the RGB anchor."""

    def __init__(self, dim):
        super().__init__()
        self.context_score = nn.Conv2d(dim, 1, 1, bias=False)
        self.context_gate = nn.Sequential(
            nn.Conv2d(dim, dim // 8, 1, bias=False),
            nn.LayerNorm([dim // 8, 1, 1]),
            nn.ReLU(),
            nn.Conv2d(dim // 8, dim, 1, bias=False),
        )
        self.offset_context = nn.Conv2d(2 * dim, dim, 1)
        offset_channels = 2 * 8 * 3 * 3
        self.offset = nn.Sequential(
            nn.Conv2d(dim, 2 * offset_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(2 * offset_channels, offset_channels, 3, padding=1),
        )
        self.deform = DeformConv2d(dim, dim, 3, padding=1, deform_groups=8, bias=False)
        nn.init.zeros_(self.context_gate[-1].weight)

    def forward(self, anchor, event):
        weights = self.context_score(event).flatten(2).float().softmax(dim=-1).to(event.dtype)
        context = (event.flatten(2) * weights).sum(dim=-1)[:, :, None, None]
        guided_event = event * self.context_gate(context).sigmoid()
        rgb = anchor * (1 + guided_event.sigmoid())
        guide = event + guided_event

        # AdaIN helps predict offsets; retain RGB content in the sampling source.
        rgb_var, rgb_mean = torch.var_mean(rgb.float(), dim=(-2, -1), keepdim=True, unbiased=False)
        event_var, event_mean = torch.var_mean(guide.float(), dim=(-2, -1), keepdim=True, unbiased=False)
        transferred = (rgb.float() - rgb_mean) * torch.rsqrt(rgb_var + 1e-5)
        transferred = transferred * torch.sqrt(event_var + 1e-5) + event_mean
        context = self.offset_context(torch.cat((transferred.to(rgb.dtype), guide), dim=1))
        return self.deform(rgb, self.offset(context))


class ChannelGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1), nn.ReLU(), nn.Conv2d(dim // 16, dim, 1),
        )

    def forward(self, feature):
        return (self.projection(feature.mean(dim=(-2, -1), keepdim=True))
                + self.projection(feature.amax(dim=(-2, -1), keepdim=True))).sigmoid()


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, feature):
        summary = torch.cat((feature.amax(dim=1, keepdim=True), feature.mean(dim=1, keepdim=True)), dim=1)
        return self.projection(summary).sigmoid()


class CrossModalFusion(nn.Module):
    """FAOD's multiplicative interaction and cross-channel/spatial weighting."""

    def __init__(self, dim):
        super().__init__()
        self.rgb_projection = conv_block(dim, dim)
        self.event_projection = conv_block(dim, dim)
        self.rgb_channel = ChannelGate(dim)
        self.event_channel = ChannelGate(dim)
        self.rgb_spatial = SpatialGate()
        self.event_spatial = SpatialGate()
        self.output = conv_block(2 * dim, dim)

    def forward(self, rgb, event):
        rgb, event = self.rgb_projection(rgb), self.event_projection(event)
        interaction = rgb * event
        rgb, event = rgb + interaction, event + interaction
        rgb, event = rgb * (1 + self.event_channel(event)), event * (1 + self.rgb_channel(rgb))
        rgb, event = rgb * (1 + self.event_spatial(event)), event * (1 + self.rgb_spatial(rgb))
        return self.output(torch.cat((rgb * event, torch.maximum(rgb, event)), dim=1))


class SpatialConvLSTM(nn.Module):
    """FAOD's default cell: depthwise hidden mixing and pointwise LSTM gates."""

    def __init__(self, dim):
        super().__init__()
        self.hidden_conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.gates = nn.Conv2d(2 * dim, 4 * dim, 1)

    def forward(self, feature, state=None):
        hidden, cell = (torch.zeros_like(feature), torch.zeros_like(feature)) if state is None else state
        mixed = self.gates(torch.cat((feature, self.hidden_conv(hidden)), dim=1))
        forget, write, output, candidate = mixed.chunk(4, dim=1)
        cell = forget.sigmoid() * cell + write.sigmoid() * candidate.tanh()
        hidden = output.sigmoid() * cell.tanh()
        return hidden, cell


class FAODEventFusion(nn.Module):
    """Align fresh observations, then update dense memory before pyramid decoding."""

    def __init__(self, event_channels, dim, encoder=None):
        super().__init__()
        self.event_channels = event_channels
        self.encoder = encoder if encoder is not None else build_event_encoder(event_channels, dim)
        self.event_down = conv_block(dim, dim, stride=2)
        self.align = EventGuidedAlignment(dim)
        self.fusion = CrossModalFusion(dim)
        self.lstm = SpatialConvLSTM(dim)
        self.up4 = conv_block(2 * dim, dim)
        self.down16 = conv_block(dim, dim, stride=2)
        self.down32 = conv_block(dim, dim, stride=2)

    def encode_events(self, events):
        event4 = self.encoder(events)
        return event4, self.event_down(event4)

    def step(self, rgb_features, event_features, img_ifnew, state):
        mask = torch.as_tensor(img_ifnew, device=event_features[0].device, dtype=torch.bool)[:, None, None, None]
        state.anchor = (rgb_features if state.anchor is None else tuple(
            torch.where(mask, fresh, old) for fresh, old in zip(rgb_features, state.anchor)
        ))
        event4, event8 = event_features
        # Keep offset sampling and multiplicative fusion out of FP16 autocast.
        with torch.autocast(device_type=event8.device.type, enabled=False):
            aligned = self.align(state.anchor[1].float(), event8.float())
            feature8 = self.fusion(aligned, event8.float())
        # RGB arrivals refresh the anchor; dense history persists until reset.
        state.lstm = self.lstm(feature8, state.lstm)
        feature8 = state.lstm[0]
        up = F.interpolate(feature8, size=event4.shape[-2:], mode="bilinear", align_corners=False)
        feature4 = self.up4(torch.cat((up, event4), dim=1))
        feature16 = self.down16(feature8)
        feature32 = self.down32(feature16)
        return feature4, feature8, feature16, feature32
