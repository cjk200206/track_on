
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


    def forward(self, q_t, h4, h8, h16, h32, target_coordinates, f_scales=None):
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
                cumulative = cumulative + self.offset_layers[i](q_t_offset).float() * self.layer_radii[i]
                current_coords = base_coords + cumulative
                offset = cumulative
            else:
                offset = self.offset_layer(q_t_offset) * self.stride
            o_t[i] = offset.reshape(*target_shape, 2)

        v_logit = self.vis_layer(q_t_init).squeeze(-1).squeeze(0)   # (N), visibility logits
        u_logit = self.unc_layer(q_t_init).squeeze(-1).squeeze(0)   # (N), uncertainty logits


        return o_t, v_logit, u_logit


