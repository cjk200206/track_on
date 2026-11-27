"""Foundation-space prediction and RGB observation updates at stride four."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.etap_encoder import ETAPFeatureEncoder
from model.event_motion import resize_warp, warp_features


def conv_block(in_dim, out_dim, kernel=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_dim, out_dim, kernel, padding=kernel // 2, groups=groups),
        nn.GroupNorm(16, out_dim), nn.GELU(),
    )


def separable_conv(in_dim, out_dim):
    return nn.Sequential(nn.Conv2d(in_dim, in_dim, 3, padding=1, groups=in_dim),
                         nn.Conv2d(in_dim, out_dim, 1))


@dataclass
class FSPUState:
    anchor: tuple | None = None
    state4: torch.Tensor | None = None
    flow4: torch.Tensor | None = None
    motion: torch.Tensor | None = None
    has_event: torch.Tensor | None = None
    prev_scales: tuple | None = None


class MultiScaleETAPEncoder(nn.Module):
    def __init__(self, channels, motion_dim, pretrained_path, with_cp):
        super().__init__()
        self.fnet = ETAPFeatureEncoder(channels)
        if pretrained_path is not None:
            weights = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            weights = weights.get("state_dict", weights.get("model", weights))
            weights = {key.removeprefix("module."): value for key, value in weights.items()}
            fnet = {key.removeprefix("fnet."): value for key, value in weights.items()
                    if key.startswith("fnet.")}
            self.fnet.load_state_dict(fnet or weights, strict=True)
        for module in (self.fnet.conv2, self.fnet.conv3, self.fnet.norm2):
            module.requires_grad_(False)
        self.lateral = nn.ModuleList(conv_block(ch, motion_dim) for ch in (96, 128, 128))
        self.merge8 = conv_block(motion_dim, motion_dim, 3)
        self.merge4 = conv_block(motion_dim, motion_dim, 3)
        self.with_cp = with_cp

    def _encode(self, events):
        with torch.autocast(device_type=events.device.type, enabled=False):
            raw = self.fnet.forward_multiscale(events.float())
            e4, e8, e16 = (layer(value) for layer, value in zip(self.lateral, raw))
            e8 = self.merge8(e8 + F.interpolate(e16, size=e8.shape[-2:], mode="bilinear", align_corners=False))
            return self.merge4(e4 + F.interpolate(e8, size=e4.shape[-2:], mode="bilinear", align_corners=False))

    def forward(self, events):
        if self.with_cp and self.training and torch.is_grad_enabled():
            return checkpoint(self._encode, events, use_reentrant=False)
        return self._encode(events)


class MotionGRU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gates = separable_conv(2 * dim + 2, 2 * dim)
        self.candidate = separable_conv(2 * dim + 2, dim)

    def forward(self, hidden, inputs):
        reset, update = self.gates(torch.cat((hidden, inputs), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((reset * hidden, inputs), dim=1)).tanh()
        return (1 - update) * hidden + update * candidate


class FSPUEventFusion(nn.Module):
    def __init__(self, event_channels, dim, pretrained_path=None, motion_dim=64,
                 warp_mode="cumulative", gate_bias=3.5, with_cp=False, flow_tv=True):
        super().__init__()
        if warp_mode not in {"cumulative", "recursive"}:
            raise ValueError(f"Unknown fspu_warp_mode: {warp_mode}")
        self.event_channels = event_channels
        self.motion_dim = motion_dim
        self.warp_mode = warp_mode
        self.with_cp = with_cp
        self.collect_flow_tv = flow_tv
        self.flow_tv_loss = None
        self.encoder = MultiScaleETAPEncoder(event_channels, motion_dim, pretrained_path, with_cp)
        self.state_proj = conv_block(dim, motion_dim)
        self.flow_net = nn.Sequential(
            separable_conv(3 * motion_dim, motion_dim), nn.GroupNorm(16, motion_dim), nn.GELU(),
            separable_conv(motion_dim, motion_dim), nn.GroupNorm(16, motion_dim), nn.GELU(),
        )
        self.flow_head = nn.Conv2d(motion_dim, 2, 3, padding=1)
        self.motion_gru = MotionGRU(motion_dim)
        self.refine = nn.Sequential(
            conv_block(dim + 2 * motion_dim + 2, 96), conv_block(96, 96, 3, groups=96),
            nn.Conv2d(96, dim, 1),
        )
        self.obs_gate = nn.Sequential(
            conv_block(2 * dim + motion_dim, 64), conv_block(64, 64, 3), nn.Conv2d(64, 1, 1),
        )
        for layer in (self.flow_head, self.refine[-1], self.obs_gate[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.obs_gate[-1].bias, gate_bias)

    def encode_events(self, events):
        if not self.training and len(events) > 1:
            # Use the streaming batch size for reproducible evaluation kernels.
            encoded = torch.cat([self.encoder(event[None]) for event in events], dim=0)
        else:
            encoded = self.encoder(events)
        return encoded, events.ne(0).flatten(1).any(dim=1)

    def _predict(self, event, active, state4, motion, flow4, *source):
        mask = active[:, None, None, None]
        # Detach visual context to prevent exponential BPTT blowup across state4 -> flow -> warp -> state4.
        context = self.state_proj(state4.detach())
        velocity = self.flow_head(self.flow_net(torch.cat((event, motion, context), dim=1)))
        velocity = velocity * mask
        hidden = warp_features(motion, velocity)
        flow = velocity + warp_features(flow4, velocity)
        displacement = flow if self.warp_mode == "cumulative" else velocity
        warped = tuple(warp_features(value, resize_warp(displacement, value.shape[-2:])) for value in source)
        hidden = self.motion_gru(hidden, torch.cat((event, velocity), dim=1))
        hidden = torch.where(mask, hidden, motion)
        refine_in = torch.cat((warped[0], hidden, event, flow), dim=1)
        delta = self.refine(refine_in) * mask
        return (warped[0] + delta, *warped[1:]), hidden, flow, velocity

    def _update(self, predicted, rgb, event, arrival):
        # Only arrival items run the observation network; GN is sample-local.
        indices = arrival.nonzero().flatten()
        gate = event.new_zeros(event.shape[0], 1, *event.shape[-2:])
        if indices.numel():
            inputs = torch.cat((rgb[0][indices], predicted[0][indices], event[indices]), dim=1)
            values = self.obs_gate(inputs).sigmoid()
            gate = gate.index_copy(0, indices, values)
        outputs = []
        for prior, observation in zip(predicted, rgb):
            weight = F.adaptive_avg_pool2d(gate, prior.shape[-2:])
            outputs.append((1 - weight) * prior + weight * observation)
        return tuple(outputs)

    def _advance(self, event, active, arrival, state4, motion, flow4, *features):
        # Keep the recurrent FSPU frontend in FP32 to avoid FP16 backward overflow.
        with torch.autocast(device_type=event.device.type, enabled=False):
            event, state4 = event.float(), state4.float()
            motion, flow4 = motion.float(), flow4.float()
            source = tuple(value.float() for value in features[:4])
            rgb = tuple(value.float() for value in features[4:])
            predicted, hidden, flow, velocity = self._predict(event, active, state4, motion, flow4, *source)
            return self._update(predicted, rgb, event, arrival), hidden, flow, velocity

    def step(self, rgb_features, event_features, img_ifnew, state):
        event, step_has_event = event_features
        if state.anchor is None:
            rgb_features = tuple(value.float() for value in rgb_features)
            state.anchor = rgb_features
            state.state4 = rgb_features[0]
            state.flow4 = event.new_zeros(event.shape[0], 2, *event.shape[-2:], dtype=torch.float32)
            state.motion = event.new_zeros(event.shape, dtype=torch.float32)
            state.has_event = torch.zeros_like(step_has_event)
            if self.warp_mode == "recursive":
                state.prev_scales = rgb_features
            return rgb_features
        active = state.has_event | step_has_event
        source = state.anchor if self.warp_mode == "cumulative" else state.prev_scales
        inputs = (event, active, img_ifnew, state.state4, state.motion, state.flow4, *source, *rgb_features)
        if self.with_cp and self.training and torch.is_grad_enabled():
            outputs, hidden, flow, velocity = checkpoint(self._advance, *inputs, use_reentrant=False)
        else:
            outputs, hidden, flow, velocity = self._advance(*inputs)
        mask = img_ifnew[:, None, None, None]
        state.anchor = tuple(torch.where(mask, value, old) for value, old in zip(outputs, state.anchor))
        state.state4, state.motion, state.has_event = outputs[0], hidden, active
        state.flow4 = torch.where(mask, torch.zeros_like(flow), flow)
        if self.warp_mode == "recursive":
            state.prev_scales = outputs
        if self.collect_flow_tv and self.training and torch.is_grad_enabled():
            tv = sum((difference.square() + 1e-6).sqrt().mean() for difference in (
                velocity[..., 1:] - velocity[..., :-1], velocity[..., 1:, :] - velocity[..., :-1, :]))
            self.flow_tv_loss = tv if self.flow_tv_loss is None else self.flow_tv_loss + tv
        return outputs
