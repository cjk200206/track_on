import os

import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import torch

from model.event_backbone import EventBackbone, build_backbone
from model.modules import MHA_Block, SimpleFPN, multiscale_tokens
from model.prediction_head import Prediction_Head
from model.reranking import Rerank_Module
from model.trajectory_history import TrajectoryHistoryScorer, trajectory_entry
from model.candidate_history import CandidateHistoryScorer
from model.point_memory import PointMemory, RGBMemoryReader, read_memory, resize_time_embedding
from model.feature_distillation import dense_feature_loss
from model.event_faod_preserve_gate import FAODPreserveGateEventFusion
from model.event_faod_preserve_phys_gate import FAODPreservePhysGateEventFusion
from model.event_fspu_v2 import FSPUV2EventFusion
from model.event_fspu_v3 import FSPUV3EventFusion
from model.event_fspu_v4 import FSPUV4EventFusion

from utils.coord_utils import indices_to_coords

class Track_On2(nn.Module):
    def __init__(self, args, nhead=4):
        super().__init__()

        # === Hyper-parameters ===
        self.K = args.K                  # Top-K regions for re-ranking                 
        self.D = args.D                  # Feature dimension    
        self.M = args.M                  # Memory size
        self.rgb_write_mode = getattr(args, "rgb_write_mode", "rgb_only")
        if self.rgb_write_mode not in {"rgb_only", "every_step"}:
            raise ValueError("rgb_write_mode must be rgb_only or every_step")
        
        self.decoder_layer_num = args.decoder_layer_num     # Decoder layer num
        # === === ===

        # === Size related ===
        self.pixel_center_coords = bool(getattr(args, "pixel_center_coords", False))
        self.input_size = args.input_size
        self.stride = 4
        self.H = self.input_size[0]         # Original image size
        self.W = self.input_size[1]
        self.Hf = self.H // self.stride     # Feature map size:    
        self.Wf = self.W // self.stride
        self.P = int(self.Hf * self.Wf)     # Number of patches in the feature map:
        # === === ===

        # === Modules ===
        self.backbone = build_backbone(args)
        self.fpn = SimpleFPN(args)
        self.reranking_head = Rerank_Module(args, nhead)
        self.prediction_head = Prediction_Head(args, nhead)
        self.rerank_c2_weight = (nn.Parameter(torch.zeros(1))
                                 if getattr(args, "rerank_c2_fusion", False) else None)

        # Query Decoder Layers
        self.feature_attention = self._make_transformer_layer(self.decoder_layer_num, nhead)
        self.query_attention = self._make_transformer_layer(self.decoder_layer_num, nhead)
        self.memory_attention = self._make_transformer_layer(self.decoder_layer_num, nhead)

        self.projection1 = nn.Linear(args.D, args.D)
        self.projection2 = nn.Linear(args.D, args.D)
        self.ms_corr_proj = nn.Conv2d(4, 1, kernel_size=1, stride=1, padding=0)
        history_size = int(getattr(args, "trajectory_history_size", 0))
        if history_size > self.M:
            raise ValueError("trajectory_history_size must not exceed M")
        self.trajectory_scorer = (TrajectoryHistoryScorer(
            self.D, self.input_size, history_size,
            hidden_dim=int(getattr(args, "trajectory_history_dim", 32)),
            max_bias=float(getattr(args, "trajectory_history_max_bias", 0.5)),
        ) if history_size else None)
        self.trajectory_history_stages = getattr(args, "trajectory_history_stages", "both")
        if self.trajectory_history_stages not in {"both", "c1", "c2", "none"}:
            raise ValueError("trajectory_history_stages must be both, c1, c2, or none")
        # === === ===

        # === Time Positional Embedding for memory ===
        self.t_embedding = nn.Parameter(torch.zeros(1, self.M + 1, self.D))
        nn.init.trunc_normal_(self.t_embedding, std=0.02)
        # === === ===

        self.candidate_scorer = None
        self.memory_reliability = None
        self.modality_memory_reliability = bool(getattr(args, "modality_memory_reliability", False))
        self.history_dim = 6 if self.modality_memory_reliability else 4
        if getattr(args, "history_candidate_scoring", False):
            if self.trajectory_scorer is not None:
                raise ValueError("history_candidate_scoring replaces the optional trajectory scorer")
            self.candidate_scorer = CandidateHistoryScorer(
                self.D, self.input_size,
                hidden_dim=int(getattr(args, "candidate_score_dim", 64)),
                num_layers=int(getattr(args, "candidate_score_layers", 2)), num_heads=nhead)
        if self.modality_memory_reliability:
            self.memory_reliability = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, nhead))
            nn.init.zeros_(self.memory_reliability[-1].weight)
            nn.init.zeros_(self.memory_reliability[-1].bias)
        elif getattr(args, "memory_reliability_weighting", False) or self.candidate_scorer is not None:
            self.memory_reliability = nn.Linear(2, nhead)
            nn.init.zeros_(self.memory_reliability.weight)
            nn.init.zeros_(self.memory_reliability.bias)
        self.uses_history = (self.trajectory_scorer is not None or self.candidate_scorer is not None
                             or self.memory_reliability is not None)
        rgb_size = getattr(args, "rgb_memory_size", 0)
        if type(rgb_size) is not int or rgb_size < 0:
            raise ValueError("rgb_memory_size must be a nonnegative integer")
        self.rgb_memory_reader = (RGBMemoryReader(self.memory_attention, self.t_embedding, rgb_size, self.D)
                                  if rgb_size else None)
        distill = getattr(args, "feature_distill", {})
        self.distill_proj = (nn.ModuleList(nn.Conv2d(self.D, self.D, 1) for _ in range(4))
                             if distill.get("enabled", False) and distill.get("use_proj", True) else None)
        self.distill_weights = tuple(distill.get("scale_weights", (0.4, 0.3, 0.2, 0.1)))
        self.pred_distill_weight = float(distill.get("pred_distill_weight", 0.5))
        self.distill_chunk_size = int(distill.get("chunk_size", 8))
        self.collect_obs_gate_logits = float(getattr(args, "lambda_clean_gate", 0.0)) > 0

        self.freeze_rgb_tracker = getattr(args, "freeze_rgb_tracker", False)
        if self.freeze_rgb_tracker:
            for name, parameter in self.named_parameters():
                if not name.startswith("backbone.event_fusion."):
                    parameter.requires_grad_(False)
            self.train()

    def train(self, mode=True):
        if getattr(self, "freeze_rgb_tracker", False):
            super().train(False)
            self.training = mode
            self.backbone.event_fusion.train(mode)
            # Backbone checkpoint paths remain active without enabling RGB BN.
            self.backbone.training = mode
            return self
        return super().train(mode)

    def coords_to_grid_norm(self, xy, height, width):
        centers = xy + 0.5 if self.pixel_center_coords else xy
        return torch.stack((centers[..., 0] / width, centers[..., 1] / height), dim=-1) * 2 - 1

    def input_to_model_coords(self, xy, height, width):
        centers = xy + 0.5 if self.pixel_center_coords else xy
        coords = torch.stack((centers[..., 0] * (self.W / width),
                              centers[..., 1] * (self.H / height)), dim=-1)
        return coords - 0.5 if self.pixel_center_coords else coords

    def model_to_input_coords(self, xy, height, width):
        if self.pixel_center_coords:
            centers = xy + 0.5
            return torch.stack((centers[..., 0] * (width / self.W),
                                centers[..., 1] * (height / self.H)), dim=-1) - 0.5
        # Preserve arithmetic order for existing models.
        return torch.stack((xy[..., 0] / self.W * width, xy[..., 1] / self.H * height), dim=-1)

    @torch.no_grad()
    def _sample_step_map(self, step_map, xy):
        with torch.autocast(device_type=xy.device.type, enabled=False):
            grid = self.coords_to_grid_norm(xy.float(), self.H, self.W)[None, :, None]
            return F.grid_sample(step_map.float(), grid, mode="bilinear", padding_mode="border",
                                 align_corners=False)[0, :, :, 0].transpose(0, 1)

    @torch.no_grad()
    def _propagate_with_flow(self, prev_xy, has_prev, v8):
        prev_xy = prev_xy.detach().float()
        if v8 is None:
            return prev_xy, torch.zeros_like(prev_xy), torch.zeros_like(has_prev)
        limit = prev_xy.new_tensor([self.W - 1e-3, self.H - 1e-3])
        seed = (prev_xy - 8.0 * self._sample_step_map(v8, prev_xy)).clamp_min(0).minimum(limit)
        disp = -8.0 * self._sample_step_map(v8, seed)
        proposal = (prev_xy + disp).clamp_min(0).minimum(limit)
        valid = has_prev[:, None]
        return torch.where(valid, proposal, prev_xy), torch.where(valid, disp, 0.0), has_prev

    def _history_entry(self, position, visibility, uncertainty, size, is_rgb=True, gate4=None):
        if not self.uses_history:
            return None
        if not self.modality_memory_reliability:
            return trajectory_entry(position, visibility, uncertainty, size)
        gate = (is_rgb if gate4 is None else self._sample_step_map(gate4, position).squeeze(-1) * is_rgb)
        return trajectory_entry(position, visibility, uncertainty, size, is_rgb=is_rgb, obs_gate=gate)

    @property
    def rgb_memory_size(self):
        return self.rgb_memory_reader.size if self.rgb_memory_reader is not None else 0

    @property
    def pretrained_memory_prefixes(self):
        return (("memory_reliability.",) if self.memory_reliability is not None else ()) + (
            ("rgb_memory_reader.",) if self.rgb_memory_reader is not None else ())

    @property
    def stage2_new_prefixes(self):
        return tuple(prefix for enabled, prefix in (
            (self.reranking_head.flow_augmented, "reranking_head.motion_embed."),
            (self.prediction_head.local_corr_mode != "none", "prediction_head.corr_embed."),
            (self.rerank_c2_weight is not None, "rerank_c2_weight"),
            (self.modality_memory_reliability, "memory_reliability."),
        ) if enabled)

    def initialize_missing_memory(self, missing):
        """Only whole new components may be absent from an older checkpoint."""
        keys = set(self.state_dict())
        for prefix in self.pretrained_memory_prefixes:
            expected = {key for key in keys if key.startswith(prefix)}
            absent = expected.intersection(missing)
            if absent and absent != expected:
                raise RuntimeError(f"Incomplete memory component in checkpoint: {prefix}")
            if absent and prefix == "rgb_memory_reader.":
                self.rgb_memory_reader.initialize_from(self.memory_attention, self.t_embedding)

    def _decode_queries(self, query, features, bank, rgb_bank=None, p_mask=0):
        """Share causal decoding between training, online and streamed inference."""
        memory = bank.values
        bias = self._memory_bias(bank.history)
        rgb_memory = None if rgb_bank is None else rgb_bank.values
        rgb_bias = None if rgb_bank is None else self._memory_bias(rgb_bank.history)
        for index in range(self.decoder_layer_num):
            query = self.feature_attention[index](query, features, features)
            query = self.query_attention[index](query, query, query)
            recent, memory = read_memory(self.memory_attention[index], query, memory, bank.mask,
                                         self.t_embedding, bias, p_mask)
            if rgb_bank is not None:
                rgb, rgb_memory = self.rgb_memory_reader.read(
                    index, query, rgb_memory, rgb_bank.mask, rgb_bias, p_mask)
                query = self.rgb_memory_reader.fuse(index, recent, rgb, rgb_bank.mask)
            else:
                query = recent
        return self.projection1(query)

    def _memory_bias(self, history):
        if self.memory_reliability is None:
            return None
        if history is None:
            raise ValueError("Memory weighting requires synchronized xy/v/u history")
        quality = history[..., 2:].detach()
        if self.modality_memory_reliability and quality.shape[-1] == 2:
            quality = F.pad(quality, (0, 2))
        bias = self.memory_reliability(quality).transpose(1, 2)
        return F.pad(bias, (0, 1))  # The current query has no reliability bias.

    def _rgb_memory_value(self, query_init, query, features, positions, f_scales=None):
        """RGB write extension point; positions are in model-input pixels."""
        return query

    def _rerank(self, q, features, correlation, f_scales=None, prev_xy=None, has_prev=None, v8=None):
        options = {}
        if self.reranking_head.flow_augmented and prev_xy is not None:
            proposal, disp, valid = self._propagate_with_flow(prev_xy, has_prev, v8)
            options = {"flow_proposal": proposal, "flow_disp": disp, "flow_valid": valid}
        with_indices = self.rerank_c2_weight is not None
        result = self.reranking_head(q, *features, correlation, f_scales=f_scales,
                                     return_indices=with_indices, **options)
        return result if with_indices else (*result, None)

    def _predict_position(self, q, features, patches, rerank_scores, memory, history, mask,
                          f_scales=None, top_k_indices=None, q_init=None, f_fused=None):
        """Share localization between training, online and streaming inference."""
        c2 = None
        if self.candidate_scorer is None or self.prediction_head.local_corr_mode == "c2_window":
            c2 = self.multiscale_correlation(q, *features, trajectory_history=history,
                                            temporal_mask=mask, stage=1)
            if self.rerank_c2_weight is not None and top_k_indices is not None:
                bonus = self.rerank_c2_weight * F.softmax(rerank_scores.float(), dim=-1)
                c2 = c2.scatter_add(-1, top_k_indices, bonus.to(c2.dtype))
        head_inputs = dict(f_scales=f_scales, q_init=q_init, f_fused=f_fused, c2=c2)
        if self.candidate_scorer is None:
            patch = indices_to_coords(c2.detach().argmax(-1).unsqueeze(1),
                                     self.input_size, self.stride).squeeze(1)
            offsets, visibility, uncertainty = self.prediction_head(q, *features, patch, **head_inputs)
            return patch, offsets, visibility, uncertainty, c2, None

        offsets, visibility, uncertainty = self.prediction_head(q, *features, patches, **head_inputs)
        positions = patches[0] + offsets[-1]
        scores = self.candidate_scorer(positions, features, memory, history, mask, self.t_embedding)
        # Initialization uses the already supervised reranking head, not empty tokens.
        scores = torch.where(mask.all(-1, keepdim=True), rerank_scores[0], scores)
        best = scores.detach().argmax(-1)
        points = torch.arange(q.shape[1], device=q.device)
        patch = patches[:, points, best]
        selected_offsets = offsets[:, points, best]
        candidates = {"O_candidates": offsets, "S_candidates": scores,
                      "P_candidates": positions}
        return patch, selected_offsets, visibility, uncertainty, None, candidates

    def _backbone_features(self, video, events=None, img_ifnew=None, frontend_state=None,
                           return_spatial=False, return_aux=False, return_step_aux=False):
        """Keep event arguments out of the RGB backbone's interface."""
        if isinstance(self.backbone, EventBackbone):
            return self.backbone(video, events=events, img_ifnew=img_ifnew,
                                 frontend_state=frontend_state, return_spatial=return_spatial, return_aux=return_aux,
                                 return_step_aux=return_step_aux, collect_logits=self.collect_obs_gate_logits)
        if events is not None:
            raise ValueError("events were provided, but event_channels is not configured")
        features = self.backbone(video)
        return (features, {}) if return_step_aux else features

    def _make_transformer_layer(self, layer_num, nhead=4):
        layers = []
        for _ in range(layer_num):
            layer = MHA_Block(self.D, nhead)
            layers.append(layer)
        return nn.ModuleList(layers)


    def memory_extension(self, new_memory_size):
        if self.trajectory_scorer is not None and new_memory_size < self.trajectory_scorer.history_size:
            raise ValueError("Inference memory must contain at least trajectory_history_size slots")
        if type(new_memory_size) is not int or new_memory_size < 1:
            raise ValueError("Memory size must be a positive integer")
        self.t_embedding = nn.Parameter(resize_time_embedding(self.t_embedding.detach(), new_memory_size))

        self.M = new_memory_size
        
    def multiscale_correlation(self, q, h4, h8, h16, h32,
                              trajectory_history=None, temporal_mask=None, stage=0):
        # :args q: (1, N, D)
        # :args h4: (1, P, D)
        # :args f8: (1, P // 4, D)
        # :args f16: (1, P // 16, D)
        # :args f32: (1, P // 32, D)

        N = q.shape[1]                        # Number of queries
        _, P, D = h4.shape                    # Number of tokens

        q_normalized = F.normalize(q, p=2, dim=-1)    # (1, N, D)

        c4 = torch.einsum("bnd,bpd->bnp",  q_normalized, F.normalize(h4, p=2, dim=-1))    # (1, N, P)
        c8 = torch.einsum("bnd,bpd->bnp",  q_normalized, F.normalize(h8, p=2, dim=-1))    # (1, N, P // 4)
        c16 = torch.einsum("bnd,bpd->bnp",  q_normalized, F.normalize(h16, p=2, dim=-1))  # (1, N, P // 16)
        c32 = torch.einsum("bnd,bpd->bnp",  q_normalized, F.normalize(h32, p=2, dim=-1))  # (1, N, P // 32)

        c4 = c4.view(N, self.Hf, self.Wf)                      # (N, H4, W4)
        c8 = c8.view(N, self.Hf // 2, self.Wf // 2)            # (N, H8, W8)
        c16 = c16.view(N, self.Hf // 4, self.Wf // 4)          # (N, H16, W16)
        c32 = c32.view(N, self.Hf // 8, self.Wf // 8)          # (N, H32, W32)

        c4 = c4.unsqueeze(1) # (N, 1, H4, W4)
        c8 = F.interpolate(c8.unsqueeze(1), size=(self.Hf, self.Wf), mode="bilinear", align_corners=False)   # (N, 1, H4, W4)
        c16 = F.interpolate(c16.unsqueeze(1), size=(self.Hf, self.Wf), mode="bilinear", align_corners=False) # (N, 1, H4, W4)
        c32 = F.interpolate(c32.unsqueeze(1), size=(self.Hf, self.Wf), mode="bilinear", align_corners=False) # (N, 1, H4, W4)

        c = torch.cat([c4, c8, c16, c32], dim=1)     # (N, 4, H4, W)
        c = self.ms_corr_proj(c)                     # (N, 1, H4, W)

        c = c.view(1, N, self.P)                     # (N, P)

        if (self.trajectory_scorer is not None and trajectory_history is not None
                and self.trajectory_history_stages in {"both", f"c{stage + 1}"}):
            c = self.trajectory_scorer(c, q, trajectory_history, temporal_mask, stage)
        return c
    
    # Multiscale ViT-Adapter
    def forward(self, video, queries, p_mask=0.1, events=None, img_ifnew=None,
                warmup_steps=0, _state=None, teacher_features=None):
        if warmup_steps:
            if not 0 < warmup_steps < video.shape[1]:
                raise ValueError("warmup_steps must leave a nonempty supervised segment")
            state = {}
            with torch.no_grad():
                self.forward(video[:, :warmup_steps], queries.clone(), p_mask=p_mask,
                             events=None if events is None else events[:, :warmup_steps],
                             img_ifnew=None if img_ifnew is None else img_ifnew[:, :warmup_steps],
                             _state=state)
            # AMP must not reuse weight casts cached by the no-grad prefix.
            torch.clear_autocast_cache()
            queries = queries.clone()
            queries[..., 0] -= warmup_steps
            return self.forward(video[:, warmup_steps:], queries, p_mask=p_mask,
                                events=None if events is None else events[:, warmup_steps:],
                                img_ifnew=None if img_ifnew is None else img_ifnew[:, warmup_steps:],
                                _state=state, teacher_features=teacher_features)
        # :args video: (B, T, 3, H_in, W_in) in range [0, 255]
        # :args gt_tracks: (B, T, N, 2) in range [0, H_in] and [0, W_in]
        # :args queries: (B, N, 3) where 3 is (t, x, y) in range [0, 255]
        B, T, _, H_in, W_in = video.shape
        if self.rgb_memory_reader is not None and events is not None and img_ifnew is None:
            raise ValueError("Dual FE memory requires explicit img_ifnew")
        rgb_arrivals = (torch.ones(B, T, device=video.device, dtype=torch.bool) if img_ifnew is None
                        else torch.as_tensor(img_ifnew, device=video.device, dtype=torch.bool))
        if rgb_arrivals.shape != (B, T):
            raise ValueError("img_ifnew must have shape (B, T)")
        M = self.M
        D = self.D
        N = queries.shape[1]                        # Number of queries
        K = self.K
        layer_num_pred_head = self.prediction_head.layer_num
        device = video.device

        query_coords_norm = self.coords_to_grid_norm(queries[..., 1:], H_in, W_in)

        video = video.reshape(B * T, 3, H_in, W_in) / 255.0                        # (B * T, 3, H, W), to [0, 1]
        if (H_in, W_in) != (self.H, self.W):
            video = F.interpolate(video, size=self.input_size, mode="bilinear", align_corners=False)
        video = video.view(B, T, 3, self.H, self.W)                             # (B, T, 3, H, W)
        if events is not None:
            if events.shape[:2] != (B, T) or events.shape[-2:] != (H_in, W_in):
                raise ValueError("events must match the video batch, time, height, and width")
            event_channels = events.shape[2]
            if (H_in, W_in) != (self.H, self.W):
                events = F.interpolate(
                    events.reshape(B * T, event_channels, H_in, W_in),
                    size=self.input_size, mode="bilinear", align_corners=False,
                ).reshape(B, T, event_channels, self.H, self.W)
        # === === ===

        # == Feature Projection ==
        frontend_state = None
        if _state is not None and isinstance(self.backbone, EventBackbone):
            if "frontend" not in _state:
                _state["frontend"] = self.backbone.create_state()
            frontend_state = _state["frontend"]
        fusion = getattr(self.backbone, "event_fusion", None)
        supports_aux = isinstance(fusion, (FSPUV2EventFusion, FSPUV3EventFusion, FSPUV4EventFusion,
                                            FAODPreserveGateEventFusion, FAODPreservePhysGateEventFusion))
        needs_aux = (isinstance(fusion, (FSPUV2EventFusion, FSPUV3EventFusion, FSPUV4EventFusion))
                     or self.collect_obs_gate_logits)
        return_aux = supports_aux and needs_aux and self.training and torch.is_grad_enabled()
        use_flow = self.reranking_head.flow_augmented
        return_step_aux = use_flow or self.modality_memory_reliability
        backbone_output = self._backbone_features(
            video, events=events, img_ifnew=img_ifnew, frontend_state=frontend_state,
            return_spatial=teacher_features is not None, return_aux=return_aux, return_step_aux=return_step_aux)
        step_v8 = step_g4 = None
        if return_step_aux:
            backbone_output, step_aux = backbone_output
            step_v8, step_g4 = step_aux.get("v8"), step_aux.get("gate4")
        if return_aux:
            backbone_output, spatial_features, predicted, flows, gate_logits = backbone_output
        elif teacher_features is not None:
            backbone_output, spatial_features = backbone_output
        f4, f8, f16, f32 = backbone_output
        framewise_fpn = isinstance(fusion, (FSPUV3EventFusion, FSPUV4EventFusion,
                                           FAODPreserveGateEventFusion, FAODPreservePhysGateEventFusion))
        if (teacher_features is not None or framewise_fpn) and self.backbone.with_cp and self.training and torch.is_grad_enabled():
            f_fused = checkpoint(self.fpn, f4, f8, f16, f32, use_reentrant=False)
        elif framewise_fpn and not self.training and T > 1:
            # Match the streaming convolution kernels before discrete patch selection.
            f_fused = torch.cat([self.fpn(f4[:, t:t + 1], f8[:, t:t + 1], f16[:, t:t + 1], f32[:, t:t + 1])
                                 for t in range(T)], dim=1)
        else:
            f_fused = self.fpn(f4, f8, f16, f32)                          # (B, T, P, D)
        # === === ===

        # === Sample query features from f_fused ===
        query_init = torch.zeros(B, N, D, device=device)            # empty tensor of shape B, N, D
        if _state is not None and "query_init" in _state:
            query_init = _state["query_init"].clone()
        query_times = queries[:, :, 0].long()                       # (B, N)
        for b in range(B):

            for t in range(T):
                mask = (query_times[b] == t)        # (N,)
                if not mask.any():
                    continue

                f_b_t = f_fused[b, t].view(1, self.Hf, self.Wf, self.D)                     # (1, H4, W4, D)
                f_b_t = f_b_t.permute(0, 3, 1, 2)                                           # (1, D, H4, W4)
                idxs = mask.nonzero(as_tuple=True)[0]                           # (N_t,)
                pts = query_coords_norm[b, idxs].unsqueeze(0).unsqueeze(2)                                         # (1, N_t, 1, 2)

                # Sample Points
                centers = F.grid_sample(f_b_t, pts, mode='bilinear', padding_mode='border', align_corners=False)   # (1, D, N_t, 1)
                centers = centers.squeeze(-1).squeeze(0).permute(1, 0)                                             # (N_t, D)
                query_init[b, idxs] = centers                                                                      # (N_t, D)
            # === === ===

        memories = [PointMemory.empty(query_init, N, M, D, self.uses_history, self.history_dim) for _ in range(B)]
        rgb_memories = ([PointMemory.empty(query_init, N, self.rgb_memory_size, D, self.uses_history, self.history_dim)
                         for _ in range(B)] if self.rgb_memory_reader is not None else None)
        if _state is not None and "memories" in _state:
            memories, rgb_memories = _state["memories"], _state["rgb_memories"]
        if use_flow:
            query_xy_model = self.input_to_model_coords(queries[..., 1:].detach().float(), H_in, W_in)
            if _state is not None and "prev_xy" in _state:
                prev_xy, has_prev = _state["prev_xy"], _state["has_prev"]
            else:
                prev_xy = query_xy_model.clone()
                has_prev = torch.zeros_like(query_times, dtype=torch.bool)

        # === Output initialization ===
        C1 = torch.zeros(B, T, N, self.P, device=device)                        # (B, T, N, P)
        C2 = torch.zeros(B, T, N, self.P, device=device) if self.candidate_scorer is None else None
        O = torch.zeros(B, T, layer_num_pred_head, N, 2, device=device)         # (B, layer_num_pred_head, T, N, 2)

        V_logit = torch.zeros(B, T, N, device=device)      # (B, T, N)
        U_logit = torch.zeros(B, T, N, device=device)      # (B, T, N)
        
        P_patch = torch.zeros(B, T, N, 2, device=device)                        # (B, T, N, 2)

        U_logit_top_k = torch.zeros(B, T, N, K, device=device)                  # (B, T, N, K)
        S_logit_top_k = torch.zeros(B, T, N, K, device=device)                  # (B, T, N, K)
        P_patch_top_k = torch.zeros(B, T, N, K, 2, device=device)               # (B, T, N, K, 2)
        candidate_outputs = {}
        if self.candidate_scorer is not None:
            candidate_outputs = {
                "O_candidates": torch.zeros(B, T, layer_num_pred_head, N, K, 2, device=device),
                "S_candidates": torch.zeros(B, T, N, K, device=device),
                "P_candidates": torch.zeros(B, T, N, K, 2, device=device),
            }
        # === === ===

        for t in range(T):
            for b in range(B):
                available_queries = (query_times[b] <= t)                        # (N,)
            
                N_t = available_queries.sum().item()                             # Number of available queries in this batch
                if N_t == 0:
                    print(f"Warning: No available queries at time {t} for batch {b}. Skipping.")
                    continue
                
                bank = memories[b].select(available_queries)
                memory_mask_t, history_t = bank.mask, bank.history
                rgb_bank = None if rgb_memories is None else rgb_memories[b].select(available_queries)
                
                q_init = query_init[b, available_queries].unsqueeze(0)           # (1, N_t, D)

                f_fused_t = f_fused[b, t].unsqueeze(0)                           # (1, P, D)
                f4_t = f4[b, t].unsqueeze(0)                                     # (1, P, D)
                f8_t = f8[b, t].unsqueeze(0)                                     # (1, P // 4, D)
                f16_t = f16[b, t].unsqueeze(0)                                   # (1, P // 16, D)
                f32_t = f32[b, t].unsqueeze(0)                                   # (1, P // 64, D)

                q_t = self._decode_queries(q_init, f_fused_t, bank, rgb_bank, p_mask=p_mask)
                # === === ===

                # === Re-ranking ===
                c1 = self.multiscale_correlation(q_t, f4_t, f8_t, f16_t, f32_t,
                                                 trajectory_history=history_t, temporal_mask=memory_mask_t, stage=0)

                f_scales = multiscale_tokens((f4_t, f8_t, f16_t, f32_t))
                features = (f4_t, f8_t, f16_t, f32_t)
                motion = {}
                if use_flow:
                    born = query_times[b] == t
                    prev_xy[b, born] = query_xy_model[b, born]
                    has_prev[b, born] = False
                    motion = {"prev_xy": prev_xy[b, available_queries], "has_prev": has_prev[b, available_queries],
                              "v8": None if step_v8 is None else step_v8[b:b + 1, t]}
                q_t, p_patch_top_k, u_logit_top_k, s_logit_top_k, top_k_indices = self._rerank(
                    q_t, features, c1, f_scales=f_scales, **motion)
                q_t = self.projection2(q_t)                                                             # (1, N_t, D)
                p_patch, o, v_logit, u_logit, c2, candidates = self._predict_position(
                    q_t, (f4_t, f8_t, f16_t, f32_t), p_patch_top_k, s_logit_top_k,
                    bank.values, history_t, memory_mask_t, f_scales=f_scales, top_k_indices=top_k_indices,
                    q_init=q_init, f_fused=f_fused_t)
                # === === ===

                C1[b, t, available_queries] = c1.squeeze(0).float()         # (1, N_t, P) 
                if C2 is not None:
                    C2[b, t, available_queries] = c2.squeeze(0).float()
                if candidates is not None:
                    candidate_outputs["O_candidates"][b, t, :, available_queries] = candidates["O_candidates"].float()
                    candidate_outputs["S_candidates"][b, t, available_queries] = candidates["S_candidates"].float()
                    candidate_outputs["P_candidates"][b, t, available_queries] = candidates["P_candidates"].float()
                O[b, t, :, available_queries] = o.float()                                        # (N, 2)
                V_logit[b, t, available_queries] = v_logit.float()                # (N)
                U_logit[b, t, available_queries] = u_logit.float()                # (N)
                P_patch[b, t, available_queries] = p_patch.squeeze(1).float()                 # (N, 2)

                U_logit_top_k[b, t, available_queries] = u_logit_top_k.squeeze(0).float()      # (N, K)
                S_logit_top_k[b, t, available_queries] = s_logit_top_k.squeeze(0).float()      # (N, K)
                P_patch_top_k[b, t, available_queries] = p_patch_top_k.squeeze(0).float()      # (N, K, 2)

                p_model = p_patch[0] + o[-1]
                if use_flow:
                    prev_xy[b, available_queries] = p_model.detach()
                    has_prev[b, available_queries] = True
                gate4 = None if step_g4 is None else step_g4[b:b + 1, t]
                entry = self._history_entry(p_model, v_logit, u_logit, self.input_size,
                                            rgb_arrivals[b, t], gate4)
                memories[b] = memories[b].append(q_t[0], entry, available_queries)
                if rgb_memories is not None and (self.rgb_write_mode == "every_step" or rgb_arrivals[b, t]):
                    value = self._rgb_memory_value(
                        query_init[b, available_queries], q_t[0],
                        features, p_model, f_scales=f_scales)
                    rgb_memories[b] = rgb_memories[b].append(value, entry, available_queries)

            
        # P = indices_to_coords(torch.argmax(C1.detach(), dim=-1), self.input_size, self.stride)   # (B, T, N, 2), in range [H, W]
        P = self.model_to_input_coords(P_patch + O[:, :, -1], H_in, W_in)

        # === Output ===
        # disctionary
        out = {"P": P,
                "C1": C1, "O": O,
                "V_logit": V_logit, "U_logit": U_logit, 
                "P_patch": P_patch, 
                "U_logit_top_k": U_logit_top_k, "S_logit_top_k": S_logit_top_k, "P_patch_top_k": P_patch_top_k}
        if C2 is not None:
            out["C2"] = C2
        out.update(candidate_outputs)
        if teacher_features is not None:
            args = (teacher_features, self.distill_weights, self.distill_chunk_size, self.backbone.with_cp)
            distill = dense_feature_loss(self.distill_proj, spatial_features, *args)
            if return_aux:
                pred_distill = dense_feature_loss(self.distill_proj, predicted, *args)
                weight = self.pred_distill_weight
                out["pred_distill_loss"] = pred_distill.detach()
                out["post_distill_loss"] = distill.detach()
                distill = (1 - weight) * distill + weight * pred_distill
            out["distill_loss"] = distill
        if return_aux:
            if flows is not None:
                out["flow_predictions"] = flows
            if gate_logits is not None and self.collect_obs_gate_logits:
                out["obs_gate_logits"] = gate_logits
            if getattr(fusion, "collect_flow_tv", False):
                vel = flows[2]
                diff = (vel[..., 1:] - vel[..., :-1], vel[..., 1:, :] - vel[..., :-1, :])
                out["flow_tv_loss"] = sum((d.square() + 1e-6).sqrt().mean() for d in diff)
        if getattr(fusion, "flow_tv_loss", None) is not None:
            out["flow_tv_loss"] = fusion.flow_tv_loss
            fusion.flow_tv_loss = None
        if _state is not None:
            _state.update(query_init=query_init, memories=memories, rgb_memories=rgb_memories)
            if use_flow:
                _state.update(prev_xy=prev_xy, has_prev=has_prev)

        return out
    

    def forward_online(self, video, queries):

        B, T, _, H_in, W_in = video.shape
        M = self.M
        D = self.D
        N = queries.shape[1]                        # Number of queries
        K = self.K
        device = video.device

        query_coords_norm = self.coords_to_grid_norm(queries[..., 1:], H_in, W_in)

        video = video.reshape(B * T, 3, H_in, W_in) / 255.0                        # (B * T, 3, H, W), to [0, 1]
        video = F.interpolate(video, size=self.input_size, mode="bilinear", align_corners=False)
        video = video.view(B, T, 3, self.H, self.W)                             # (B, T, 3, H, W)
        # === === ===

        # === Sample query features from f_fused ===
        query_init = torch.zeros(B, N, D, device=device)            # empty tensor of shape B, N, D
        query_times = queries[:, :, 0].long()                       # (B, N)

        memories = [PointMemory.empty(query_init, N, M, D, self.uses_history, self.history_dim) for _ in range(B)]
        rgb_memories = ([PointMemory.empty(query_init, N, self.rgb_memory_size, D, self.uses_history, self.history_dim)
                         for _ in range(B)] if self.rgb_memory_reader is not None else None)

        # === Output initialization ===
        V_logit = torch.zeros(B, T, N, device=device)      # (B, T, N)
        U_logit = torch.zeros(B, T, N, device=device)      # (B, T, N)
        P = torch.zeros(B, T, N, 2, device=device)                        # (B, T, N, 2)
        # === === ===

        for t in range(T):
            for b in range(B):

                available_queries = (query_times[b] <= t)                        # (N,)

                N_t = available_queries.sum().item()                             # Number of available queries in this batch
                if N_t == 0:
                    continue
                
                bank = memories[b].select(available_queries)
                memory_mask_t, history_t = bank.mask, bank.history
                rgb_bank = None if rgb_memories is None else rgb_memories[b].select(available_queries)

                # === Visual Backbone Feedforward ===
                f4_t, f8_t, f16_t, f32_t = self._backbone_features(video[b, t].unsqueeze(0).unsqueeze(0))     # (1, 1, P, D), (1, 1, P // 4, D), (1, 1, P // 16, D), (1, 1, P // 64, D)
                f_fused_t = self.fpn(f4_t, f8_t, f16_t, f32_t)                                      # (1, 1, P, D)
                
                f4_t = f4_t.squeeze(0)                                                              # (1, P, D)
                f8_t = f8_t.squeeze(0)                                                              # (1, P // 4, D)
                f16_t = f16_t.squeeze(0)                                                            # (1, P // 16, D)
                f32_t = f32_t.squeeze(0)                                                            # (1, P // 64, D)
                f_fused_t = f_fused_t.squeeze(0)                                                    # (1, P, D)
                # === === ===

                # === Sample query features from f_fused ===
                queried_now = query_times[b] == t                                           # (N,)
                if queried_now.any():
                    f_b_t = f_fused_t.view(1, self.Hf, self.Wf, self.D)                     # (1, H4, W4, D)
                    f_b_t = f_b_t.permute(0, 3, 1, 2)                                       # (1, D, H4, W4)
                    idxs = queried_now.nonzero(as_tuple=True)[0]                            # (N_now_t,)
                    pts = query_coords_norm[b, idxs].unsqueeze(0).unsqueeze(2)                                         # (1, N_now_t, 1, 2)

                    # Sample Points
                    centers = F.grid_sample(f_b_t, pts, mode='bilinear', padding_mode='border', align_corners=False)   # (1, D, N_now_t, 1)
                    centers = centers.squeeze(-1).squeeze(0).permute(1, 0)                                             # (N_now_t, D)
                    query_init[b, idxs] = centers                                                                      # (N_now_t, D)
                # === === ===
                
                q_init = query_init[b, available_queries].unsqueeze(0)           # (1, N_t, D)


                q_t = self._decode_queries(q_init, f_fused_t, bank, rgb_bank, p_mask=0)
                # === === ===

                # === Re-ranking ===
                c1 = self.multiscale_correlation(q_t, f4_t, f8_t, f16_t, f32_t,
                                                 trajectory_history=history_t, temporal_mask=memory_mask_t, stage=0)
                q_t, p_patch_top_k, _, s_logit_top_k, top_k_indices = self._rerank(
                    q_t, (f4_t, f8_t, f16_t, f32_t), c1)
                q_t = self.projection2(q_t)                                                            # (1, N_t, D)

                p_patch, o, v_logit, u_logit, _, _ = self._predict_position(
                    q_t, (f4_t, f8_t, f16_t, f32_t), p_patch_top_k, s_logit_top_k,
                    bank.values, history_t, memory_mask_t, top_k_indices=top_k_indices,
                    q_init=q_init, f_fused=f_fused_t)
                # === === ===

                P[b, t, available_queries] = p_patch[0] + o[-1]                   # (1, N_t, 2)
                V_logit[b, t, available_queries] = v_logit.float()                # (N)
                U_logit[b, t, available_queries] = u_logit.float()                # (N)

                entry = self._history_entry(p_patch[0] + o[-1], v_logit, u_logit, self.input_size)
                memories[b] = memories[b].append(q_t[0], entry, available_queries)
                if rgb_memories is not None:
                    value = self._rgb_memory_value(
                        query_init[b, available_queries], q_t[0],
                        (f4_t, f8_t, f16_t, f32_t), p_patch[0] + o[-1])
                    rgb_memories[b] = rgb_memories[b].append(value, entry, available_queries)

        # === Output ===
        P = self.model_to_input_coords(P, H_in, W_in)
        out = {"P": P, "V_logit": V_logit, "U_logit": U_logit}

        return out

    # ==== Functions for Streaming inference below ==== #
    @torch.no_grad()
    def extract_frame_features(self, frame, events=None, img_ifnew=None, frontend_state=None):
        """
        Extract multi-scale features from a single frame.
        
        :args frame: Tensor of shape (1, 3, H_in, W_in) in range [0, 255]
        :args events: Optional time surface of shape (1, C, H_in, W_in)
        :args img_ifnew: New RGB arrival flag for motion fusion.
        :args frontend_state: Caller-owned motion state for streaming inference.
        :return: Tuple of (f4_t, f8_t, f16_t, f32_t, f_fused_t) where all are (1, P_x, D)
        """
        if events is not None:
            if events.ndim != 4 or events.shape[0] != frame.shape[0] or events.shape[-2:] != frame.shape[-2:]:
                raise ValueError("events must match the frame batch, height, and width")
            events = F.interpolate(events, size=self.input_size, mode="bilinear", align_corners=False)
            events = events.unsqueeze(1)
        # === Scaling ====
        frame = frame / 255.0                               # to [0, 1]
        frame = F.interpolate(frame, 
                              size=self.input_size, 
                              mode="bilinear", 
                              align_corners=False)          # (1, 3, H, W)
        frame = frame.unsqueeze(1)                          # (1, 1, 3, H, W)
        # === === ===
        
        # === Visual Backbone Feedforward ===
        flags = None if img_ifnew is None else torch.as_tensor(img_ifnew, device=frame.device).reshape(1, 1)
        f4_t, f8_t, f16_t, f32_t = self._backbone_features(
            frame, events=events, img_ifnew=flags, frontend_state=frontend_state,
        )
        f_fused_t = self.fpn(f4_t, f8_t, f16_t, f32_t)      # (1, 1, P, D)
        
        # Squeeze out batch dimension
        f4_t = f4_t.squeeze(0)                              # (1, P, D)
        f8_t = f8_t.squeeze(0)                              # (1, P // 4, D)
        f16_t = f16_t.squeeze(0)                            # (1, P // 16, D)
        f32_t = f32_t.squeeze(0)                            # (1, P // 64, D)
        f_fused_t = f_fused_t.squeeze(0)                    # (1, P, D)
        # === === ===
        
        return f4_t, f8_t, f16_t, f32_t, f_fused_t

    @torch.no_grad()
    def track_frame(self, q_init, temporal_mask, point_memory, frame_features, H_in, W_in,
                    trajectory_history=None, return_uncertainty=False, rgb_memory=None, *,
                    prev_xy=None, has_prev=None, v8=None, return_model_coords=False):
        """
        Track queries through one frame using pre-extracted features.
        
        :args q_init: (N, D) - Query features
        :args temporal_mask: (N, M) - Temporal mask (True if masked)
        :args point_memory: (N, M, D) - Point memory
        :args frame_features: Tuple of (f4_t, f8_t, f16_t, f32_t, f_fused_t)
        :args H_in: Original frame height
        :args W_in: Original frame width
        :args trajectory_history: Optional (N, M, 4), normalized xy and past v/u probabilities
        :args return_uncertainty: Include uncertainty logits in the returned tuple
        :return: (p, v_logit, q_new) where p is (N, 2), v_logit is (N,), q_new is (N, D)
        """
        f4_t, f8_t, f16_t, f32_t, f_fused_t = frame_features

        if self.rgb_memory_reader is not None and rgb_memory is None:
            raise ValueError("Dual memory requires the point's RGB history")
        bank = PointMemory(point_memory, temporal_mask, trajectory_history)
        memory_mask_t, history_t = bank.mask, bank.history
        q_t = self._decode_queries(q_init.unsqueeze(0), f_fused_t, bank, rgb_memory)
        # === === ===

        # === Re-ranking ===
        c1 = self.multiscale_correlation(q_t, f4_t, f8_t, f16_t, f32_t,
                                         trajectory_history=history_t, temporal_mask=memory_mask_t, stage=0)
        q_t, p_patch_top_k, _, s_logit_top_k, top_k_indices = self._rerank(
            q_t, (f4_t, f8_t, f16_t, f32_t), c1, prev_xy=prev_xy, has_prev=has_prev, v8=v8)
        q_t = self.projection2(q_t)                                                            # (1, N, D)

        p_patch, o, v_logit, u_logit, _, _ = self._predict_position(
            q_t, (f4_t, f8_t, f16_t, f32_t), p_patch_top_k, s_logit_top_k,
            point_memory, history_t, memory_mask_t, top_k_indices=top_k_indices,
            q_init=q_init.unsqueeze(0), f_fused=f_fused_t)
        # === === ===

        # === Final predictions (point_mechanism='a') ===
        p_model = p_patch[0] + o[-1]
        result = (self.model_to_input_coords(p_model, H_in, W_in), v_logit, q_t.squeeze(0))
        if return_uncertainty:
            result = (*result, u_logit)
        return (*result, p_model) if return_model_coords else result
