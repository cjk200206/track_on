
import os

import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

from model.modules import DMSMHA_Block, multiscale_tokens

class Prediction_Head(nn.Module):
    def __init__(self, args, nhead):
        super().__init__()

        self.nhead = nhead
        self.layer_num = args.predicton_head_layer_num 
        self.size = args.input_size
        self.stride = 4
        self.Hf = self.size[0] // self.stride
        self.Wf = self.size[1] // self.stride
        self.P = self.Hf * self.Wf

        self.D = args.D

        # === Offset Transformer ===
        self.num_level = 4

        self.offset_transformer = []
        for _ in range(self.layer_num):
            decoder_layer = DMSMHA_Block(self.D, nhead, self.num_level)
            self.offset_transformer.append(decoder_layer)
        self.offset_transformer = nn.ModuleList(self.offset_transformer)

        self.iterative = bool(getattr(args, "iterative_prediction_head", False))
        self.pixel_center_coords = bool(getattr(args, "pixel_center_coords", False))
        if self.iterative:
            self.offset_layers = nn.ModuleList(
                nn.Sequential(nn.LayerNorm(self.D), nn.Linear(self.D, 2), nn.Tanh())
                for _ in range(self.layer_num)
            )
            self.layer_radii = tuple(self.stride / 2.0 ** i for i in range(self.layer_num))
            for layer in self.offset_layers[1:]:
                nn.init.zeros_(layer[1].weight)
                nn.init.zeros_(layer[1].bias)
        else:
            self.offset_layer = nn.Sequential(nn.LayerNorm(self.D), nn.Linear(self.D, 2), nn.Tanh())
        # === === ===

        # === Visibility Transformer ===
        self.vis_layer = nn.Sequential(nn.Linear(self.D, self.D), nn.ReLU(), nn.Linear(self.D, 1))
        self.unc_layer = nn.Sequential(nn.Linear(self.D, self.D), nn.ReLU(), nn.Linear(self.D, 1))
        # === === ===

        # Deformable inputs into buffers
        spatial_shapes = torch.tensor([(self.Hf, self.Wf), 
                                            (self.Hf // 2, self.Wf // 2), 
                                            (self.Hf // 4, self.Wf // 4), 
                                            (self.Hf // 8, self.Wf // 8)]) # (4, 2)
        self.register_buffer("spatial_shapes", spatial_shapes, persistent=False)

        
        start_levels = torch.tensor([0, 
                                     self.P, 
                                     self.P + self.P // 4,  
                                     self.P + self.P // 4 + self.P // 16]) # (4)
        self.register_buffer("start_levels", start_levels, persistent=False)

        self.local_corr_mode = getattr(args, "local_corr_mode", "none")
        if self.local_corr_mode != "none":
            if not self.iterative or self.local_corr_mode not in {"q_init_fpn", "c2_window"}:
                raise ValueError("Local correlation requires iterative prediction and q_init_fpn or c2_window")
            window = getattr(args, "local_corr_window", 5)
            if window < 1 or window % 2 != 1:
                raise ValueError("local_corr_window must be positive and odd")
            spacings = getattr(args, "local_corr_spacings", None)
            self.local_corr_spacings = tuple(spacings) if spacings is not None else (0.0, 4.0, 2.0)
            if len(self.local_corr_spacings) != self.layer_num:
                raise ValueError("Expected one local_corr_spacings entry per offset layer")
            axis = torch.arange(window, dtype=torch.float32) - window // 2
            dy, dx = torch.meshgrid(axis, axis, indexing="ij")
            self.register_buffer("corr_grid", torch.stack((dx, dy), -1).reshape(-1, 2), persistent=False)
            self.corr_embed = nn.Sequential(nn.Linear(window ** 2, 64), nn.GELU(), nn.Linear(64, self.D))
            nn.init.zeros_(self.corr_embed[-1].weight)
            nn.init.zeros_(self.corr_embed[-1].bias)

    def _local_corr(self, centers, scale_wh, spacing, q_init, f_fused, c2):
        # centers already includes the optional half-pixel shift. Keep K candidates per query together.
        with torch.autocast(device_type=centers.device.type, enabled=False):
            grid = centers.float().unsqueeze(2) + self.corr_grid * spacing
            grid = 2 * (grid / scale_wh) - 1
            if self.local_corr_mode == "q_init_fpn":
                features = f_fused.float().transpose(1, 2).reshape(1, self.D, self.Hf, self.Wf)
                sampled = F.grid_sample(features, grid, padding_mode="border", align_corners=False)
                sampled = sampled.permute(0, 2, 3, 1).reshape(1, q_init.shape[1], -1, self.D)
                query = F.normalize(q_init.detach().float(), dim=-1)
                corr = (query.unsqueeze(2) * F.normalize(sampled, dim=-1)).sum(-1)
                return corr.reshape(grid.shape[:-1])

            maps = c2.detach().float().reshape(-1, 1, self.Hf, self.Wf)
            grid = grid.reshape(maps.shape[0], -1, grid.shape[2], 2)
            corr = F.grid_sample(maps, grid, padding_mode="border", align_corners=False)
            corr = corr.reshape(1, centers.shape[1], -1)
            std, mean = torch.std_mean(corr, dim=-1, correction=0, keepdim=True)
            return (corr - mean) / std.clamp_min(1e-6)

    def forward(self, q_t, h4, h8, h16, h32, target_coordinates, f_scales=None,
                q_init=None, f_fused=None, c2=None):
        # :args q_t: (1, N, D)
        # :args h4: (1, P, D)
        # :args f8: (1, P // 4, D)
        # :args f16: (1, P // 16, D)
        # :args f32: (1, P // 32, D)
        # :args target_coordinates: (1, N, 2) or (1, N, K, 2), in input pixels
        #
        # :return o_t: (#layers, N, 2)
        # :return v_logit: (N), visibility logits
        # :return u_logit: (N), uncertainty logits

        _, N, D = q_t.shape
        device = q_t.device
        layer_num = self.layer_num
        target_shape = target_coordinates.shape[1:-1]
        q_t_init = q_t.clone()
        if target_coordinates.ndim == 4:
            q_t = q_t[:, :, None].expand(-1, -1, target_shape[1], -1).reshape(1, -1, D)
        target_coordinates = target_coordinates.reshape(1, -1, 2)

        # Scale the target coordinates to [0, 1] range    
        scale_wh = torch.tensor([self.size[1], self.size[0]], device=device)
        if self.iterative:
            base_coords = target_coordinates.float()
            current_coords = base_coords
            cumulative = torch.zeros_like(base_coords)
        else:
            normalized = (target_coordinates / scale_wh).clamp(0, 1)
            reference_points = normalized.unsqueeze(2).expand(-1, -1, self.num_level, -1)

        if f_scales is None:
            f_scales = multiscale_tokens((h4, h8, h16, h32))

        q_t_offset = q_t.clone()                           # (1, N, D)

        o_t = torch.zeros((layer_num, *target_shape, 2), device=device,
                          dtype=torch.float32 if self.iterative else None)

        for i in range(self.layer_num):
            if self.iterative:
                centers = current_coords.detach() + 0.5 if self.pixel_center_coords else current_coords.detach()
                normalized = (centers / scale_wh).clamp(0, 1)
                reference_points = normalized.unsqueeze(2).expand(-1, -1, self.num_level, -1)
            q_t_offset = self.offset_transformer[i](q=q_t_offset, k=f_scales, v=f_scales, 
                                                    reference_points=reference_points, 
                                                    spatial_shapes=self.spatial_shapes, 
                                                    start_levels=self.start_levels)

            if self.iterative:
                if self.local_corr_mode != "none" and self.local_corr_spacings[i] > 0:
                    corr = self._local_corr(centers, scale_wh, self.local_corr_spacings[i], q_init, f_fused, c2)
                    q_t_offset = q_t_offset + self.corr_embed(corr).to(q_t_offset.dtype)
                cumulative = cumulative + self.offset_layers[i](q_t_offset).float() * self.layer_radii[i]
                current_coords = base_coords + cumulative
                offset = cumulative
            else:
                offset = self.offset_layer(q_t_offset) * self.stride
            o_t[i] = offset.reshape(*target_shape, 2)

        v_logit = self.vis_layer(q_t_init).squeeze(-1).squeeze(0)   # (N), visibility logits
        u_logit = self.unc_layer(q_t_init).squeeze(-1).squeeze(0)   # (N), uncertainty logits


        return o_t, v_logit, u_logit


