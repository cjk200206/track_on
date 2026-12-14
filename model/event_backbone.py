"""Event extensions of the RGB TrackOn backbone."""

import torch

from model.backbone import Backbone
from model.event_encoder import build_event_encoder
from model.event_fspu import FSPUEventFusion, FSPUState
from model.event_fspu_v2 import FSPUV2EventFusion, FSPUV2State
from model.event_fspu_v3 import FSPUV3EventFusion, FSPUV3State
from model.event_fspu_v4 import FSPUV4EventFusion, FSPUV4State
from model.event_fusion import EventFeatureFusion
from model.event_faod import FAODEventFusion, FAODState
from model.event_faod_stride4 import FAODStride4EventFusion
from model.event_faod_preserve import FAODPreserveEventFusion
from model.event_faod_preserve_gate import FAODPreserveGateEventFusion
from model.event_faod_preserve_phys_gate import FAODPreservePhysGateEventFusion
from model.event_motion import MotionEventFusion, MotionState
from model.event_recurrent import RecurrentEventFusion, RecurrentState


FUSION_TYPES = {"simple", "motion_pool", "motion_state", "recurrent", "recurrent_warp", "faod", "faod_stride4",
                "faod_preserve", "faod_preserve_gate", "faod_preserve_phys_gate", "fspu", "fspu_v2", "fspu_v3", "fspu_v4"}


def build_backbone(args):
    """Select the RGB or event backbone without changing checkpoint key paths."""
    fusion_type = getattr(args, "event_fusion_type", "simple")
    if fusion_type not in FUSION_TYPES:
        raise ValueError(f"Unknown event_fusion_type: {fusion_type}")
    if getattr(args, "event_channels", 0):
        return EventBackbone(args)
    if fusion_type != "simple":
        raise ValueError("Stateful fusion requires event_channels")
    return Backbone(args)


class EventBackbone(Backbone):
    """RGB/event fusion with caller-owned streaming state."""

    def __init__(self, args):
        event_channels = getattr(args, "event_channels", 0)
        if event_channels < 1:
            raise ValueError("EventBackbone requires positive event_channels")
        fusion_type = getattr(args, "event_fusion_type", "simple")
        if fusion_type not in FUSION_TYPES:
            raise ValueError(f"Unknown event_fusion_type: {fusion_type}")
        super().__init__(args)
        encoder = None if fusion_type in {"fspu", "fspu_v2", "fspu_v3", "fspu_v4"} else build_event_encoder(
            event_channels, self.D,
            name=getattr(args, "event_encoder", "simple"),
            pretrained_path=getattr(args, "event_pretrained_path", None),
            with_cp=self.with_cp,
        )
        self.stateful_frontend = fusion_type != "simple"
        self.recurrent_frontend = fusion_type in {"recurrent", "recurrent_warp"}
        if fusion_type == "fspu_v4":
            self.event_fusion = FSPUV4EventFusion(
                event_channels, self.D, pretrained_path=getattr(args, "event_pretrained_path", None),
                motion_dim=getattr(args, "fspu_motion_dim", 64),
                hidden_dim=getattr(args, "fspu_hidden_dim", 128),
                gate_bias=getattr(args, "obs_gate_init_bias", 3.5), with_cp=self.with_cp,
                corr_radius=getattr(args, "fspu_corr_radius", 4),
                align_groups=getattr(args, "fspu_align_groups", 8),
                align_prev_offsets=getattr(args, "fspu_align_prev_offsets", 3),
                align_max_offset=getattr(args, "fspu_align_max_offset", 6.0),
                align_center_bias=getattr(args, "fspu_align_center_bias", 3.5),
                static_mix_init_bias=getattr(args, "fspu_static_mix_init_bias", -2.0),
                detach_prev_sample=getattr(args, "fspu_detach_prev_sample", False),
                obs_gate_type=getattr(args, "fspu_obs_gate_type", "semantic"),
                obs_gate_use_norm_ratio=getattr(args, "obs_gate_use_norm_ratio", True),
                obs_gate_prior_uncertainty=getattr(args, "obs_gate_prior_uncertainty", False))
        elif fusion_type == "fspu_v3":
            self.event_fusion = FSPUV3EventFusion(
                event_channels, self.D, pretrained_path=getattr(args, "event_pretrained_path", None),
                motion_dim=getattr(args, "fspu_motion_dim", 64),
                gate_bias=getattr(args, "obs_gate_init_bias", 3.5), with_cp=self.with_cp,
                corr_radius=getattr(args, "fspu_corr_radius", 4),
                align_anchor_offsets=getattr(args, "fspu_align_anchor_offsets", 3),
                align_max_offset=getattr(args, "fspu_align_max_offset", 6.0),
                align_center_bias=getattr(args, "fspu_align_center_bias", 3.5),
                detach_prev_sample=getattr(args, "fspu_detach_prev_sample", False))
        elif fusion_type in {"fspu", "fspu_v2"}:
            fusion_class = FSPUV2EventFusion if fusion_type == "fspu_v2" else FSPUEventFusion
            options = {}
            if fusion_type == "fspu_v2":
                options.update(corr_radius=getattr(args, "fspu_corr_radius", 4),
                               detach_coarse_warp=getattr(args, "fspu_detach_coarse_warp", True))
            self.event_fusion = fusion_class(
                event_channels, self.D, pretrained_path=getattr(args, "event_pretrained_path", None),
                motion_dim=getattr(args, "fspu_motion_dim", 64),
                warp_mode=getattr(args, "fspu_warp_mode", "cumulative"),
                gate_bias=getattr(args, "obs_gate_init_bias", 3.5), with_cp=self.with_cp,
                flow_tv=getattr(args, "lambda_flow_tv", 0.01) > 0, **options)
        elif fusion_type == "faod":
            self.event_fusion = FAODEventFusion(event_channels, self.D, encoder=encoder)
        elif fusion_type in {"faod_preserve_gate", "faod_preserve_phys_gate"}:
            fusion_class = (FAODPreservePhysGateEventFusion if fusion_type == "faod_preserve_phys_gate"
                            else FAODPreserveGateEventFusion)
            self.event_fusion = fusion_class(
                event_channels, self.D, encoder=encoder, with_cp=self.with_cp,
                rgb_gate_on_event_steps=getattr(args, "rgb_gate_on_event_steps", True),
                gate_bias=getattr(args, "obs_gate_init_bias", 3.5))
        elif fusion_type == "faod_preserve":
            self.event_fusion = FAODPreserveEventFusion(
                event_channels, self.D, encoder=encoder, with_cp=self.with_cp,
                rgb4_on_event_steps=getattr(args, "rgb4_on_event_steps", True))
        elif fusion_type == "faod_stride4":
            self.event_fusion = FAODStride4EventFusion(
                event_channels, self.D, encoder=encoder, with_cp=self.with_cp)
        elif self.recurrent_frontend:
            self.event_fusion = RecurrentEventFusion(
                event_channels, self.D, encoder=encoder,
                with_warp=fusion_type == "recurrent_warp",
                motion_dim=getattr(args, "event_motion_dim", 64),
            )
        elif self.stateful_frontend:
            self.event_fusion = MotionEventFusion(
                event_channels, self.D, fusion_type,
                motion_dim=getattr(args, "event_motion_dim", 64),
                history_size=getattr(args, "event_history_size", 8),
                encoder=encoder,
            )
        else:
            self.event_fusion = EventFeatureFusion(event_channels, self.D, encoder=encoder)

    def create_state(self):
        if isinstance(self.event_fusion, FSPUV4EventFusion):
            return FSPUV4State()
        if isinstance(self.event_fusion, FSPUV3EventFusion):
            return FSPUV3State()
        if isinstance(self.event_fusion, FSPUV2EventFusion):
            return FSPUV2State()
        if isinstance(self.event_fusion, FSPUEventFusion):
            return FSPUState()
        if isinstance(self.event_fusion, FAODEventFusion):
            return FAODState()
        if self.recurrent_frontend:
            return RecurrentState()
        return MotionState() if self.stateful_frontend else None

    def forward(self, video, events=None, img_ifnew=None, frontend_state=None,
                return_spatial=False, return_aux=False, return_step_aux=False, collect_logits=None):
        batch, time, _, height, width = video.shape
        assert (height, width) == (self.H, self.W), "Input video size must match input_size"
        if self.stateful_frontend:
            return self._stateful_features(video, events, img_ifnew, frontend_state, return_spatial,
                                           return_aux, return_step_aux, collect_logits)
        features = self._add_position(self._encode_rgb(video.reshape(batch * time, 3, height, width)))
        if events is not None:
            features = self.event_fusion(features, events)
        tokens = self._to_tokens(features, batch, time)
        return (tokens, {}) if return_step_aux else tokens

    def _stateful_features(self, video, events, img_ifnew, frontend_state, return_spatial=False,
                           return_aux=False, return_step_aux=False, collect_logits=None):
        """Encode each new RGB once; build current-grid features before adding PE."""
        batch, time, _, height, width = video.shape
        state = frontend_state if frontend_state is not None else self.create_state()
        if img_ifnew is None and events is not None:
            raise ValueError("Stateful fusion requires explicit img_ifnew flags")
        flags = (torch.ones(batch, time, device=video.device, dtype=torch.bool) if img_ifnew is None
                 else torch.as_tensor(img_ifnew, device=video.device, dtype=torch.bool))
        if time < 1:
            raise ValueError("Stateful fusion requires at least one time step")
        if flags.shape != (batch, time):
            raise ValueError("img_ifnew must have shape (B, T)")
        if state.anchor is None and not flags[:, 0].all():
            raise ValueError("Start a stateful clip at a new RGB anchor")
        if events is None:
            events = video.new_zeros(batch, time, self.event_fusion.event_channels, height, width)
        if events.shape != (batch, time, self.event_fusion.event_channels, height, width):
            raise ValueError("events must match the video and configured channels")

        indices = flags.reshape(-1).nonzero().flatten()
        anchors = state.anchor
        fspu_v4 = isinstance(self.event_fusion, FSPUV4EventFusion)
        uses_rgb_image = (isinstance(self.event_fusion, FAODPreservePhysGateEventFusion)
                          or (fspu_v4 and self.event_fusion.obs_gate_type == "innovation"))
        if indices.numel():
            images = video.reshape(batch * time, 3, height, width)[indices]
            if isinstance(self.event_fusion, (FSPUEventFusion, FSPUV2EventFusion, FSPUV3EventFusion,
                                              FSPUV4EventFusion, FAODPreserveGateEventFusion,
                                              FAODPreservePhysGateEventFusion)) and not self.training:
                # Match streaming RGB batch size; adapter kernels otherwise round differently.
                encoded_rgb = [self._encode_rgb(image[None]) for image in images]
                anchors = tuple(torch.cat(scale, dim=0) for scale in zip(*encoded_rgb))
            else:
                anchors = self._encode_rgb(images)
        fresh = tuple(
            feat.new_zeros(batch * time, *feat.shape[1:]).index_copy(0, indices, feat)
            if indices.numel() else feat.new_zeros(batch * time, *feat.shape[1:])
            for feat in anchors
        )
        fresh = tuple(feat.reshape(batch, time, *feat.shape[1:]) for feat in fresh)
        encoded = self.event_fusion.encode_events(events.reshape(batch * time, *events.shape[2:]))
        encoded = tuple(feat.reshape(batch, time, *feat.shape[1:]) for feat in encoded)
        if isinstance(self.event_fusion, FSPUEventFusion):
            self.event_fusion.flow_tv_loss = None
        steps = []
        predictions, flows, gate_logits = [], [], []
        step_v8, step_g4 = [], []
        for t in range(time):
            inputs = (tuple(feat[:, t] for feat in fresh), tuple(feat[:, t] for feat in encoded), flags[:, t], state)
            options = {"rgb_image": video[:, t]} if uses_rgb_image else {}
            if fspu_v4:
                options["collect_logits"] = collect_logits
            if return_aux:
                features, predicted, flow, logits = self.event_fusion.step(*inputs, return_aux=True, **options)
                steps.append(features)
                if return_spatial:
                    predictions.append(predicted)
                if flow is not None:
                    flows.append(flow)
                if logits is not None:
                    gate_logits.append(logits)
            else:
                steps.append(self.event_fusion.step(*inputs, **options))
            if return_step_aux and fspu_v4:
                step_v8.append(state.last_v8)
                step_g4.append(state.last_gate4)

        if isinstance(self.event_fusion, FSPUEventFusion) and self.event_fusion.flow_tv_loss is not None:
            self.event_fusion.flow_tv_loss = self.event_fusion.flow_tv_loss / time
        features = tuple(
            torch.stack([step[scale] for step in steps], dim=1).flatten(0, 1)
            for scale in range(4)
        )
        tokens = self._to_tokens(self._add_position(features), batch, time)
        if return_aux:
            predicted = tuple(torch.stack(scale, dim=1).flatten(0, 1) for scale in zip(*predictions))
            flows = tuple(torch.stack(scale, dim=1) for scale in zip(*flows)) if flows else None
            logits = torch.stack(gate_logits, dim=1) if gate_logits else None
            result = (tokens, features, predicted, flows, logits)
        else:
            result = (tokens, features) if return_spatial else tokens
        if return_step_aux:
            step_aux = {"v8": torch.stack(step_v8, dim=1), "gate4": torch.stack(step_g4, dim=1)} if fspu_v4 else {}
            return result, step_aux
        return result
