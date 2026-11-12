"""Write local visual evidence into the existing RGB query queue."""

import torch
from torch import nn

from model.modules import DMSMHA_Block, multiscale_tokens


class LocalMemoryWriter(nn.Module):
    def __init__(self, args, nhead=4):
        super().__init__()
        self.query_projection = nn.Linear(2 * args.D, args.D)
        self.local_attention = DMSMHA_Block(args.D, nhead, 4)
        self.output_projection = nn.Linear(args.D, args.D)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

        height, width = args.input_size
        self.register_buffer("image_size", torch.tensor([width, height]), persistent=False)
        shapes = torch.tensor([(height // stride, width // stride) for stride in (4, 8, 16, 32)])
        self.register_buffer("spatial_shapes", shapes, persistent=False)
        self.register_buffer("start_levels", torch.cat((torch.zeros(1, dtype=torch.long),
                                                       shapes.prod(-1).cumsum(0)[:-1])), persistent=False)

    def forward(self, query_init, query, features, positions, f_scales=None):
        """Positions use model-input pixels; gradients flow through written features."""
        reference = (positions.detach() / self.image_size).clamp(0, 1)
        reference = reference[None, :, None].expand(1, -1, 4, -1)
        seed = self.query_projection(torch.cat((query_init, query), dim=-1))[None]
        if f_scales is None:
            f_scales = multiscale_tokens(features)
        local = self.local_attention(seed, f_scales, f_scales, reference,
                                     self.spatial_shapes, self.start_levels)
        return query + self.output_projection(local[0])
