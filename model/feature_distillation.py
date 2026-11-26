"""Training-only dense supervision from the official frozen RGB backbone."""

import copy

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.backbone import Backbone


class FrozenRGBTeacher(Backbone):
    def __init__(self, args):
        from utils.train_utils import _extract_state_dict, _strip_module_prefix

        options = copy.copy(args)
        options.grad_checkpoint = False
        super().__init__(options)
        config = args.feature_distill
        raw = torch.load(config["teacher_checkpoint"], map_location="cpu", weights_only=False)
        weights = _strip_module_prefix(_extract_state_dict(raw))
        rgb_keys = self.state_dict().keys()
        weights = {key.removeprefix("backbone."): value for key, value in weights.items()
                   if key.startswith("backbone.") and key.removeprefix("backbone.") in rgb_keys}
        loaded = self.load_state_dict(weights, strict=False)
        # The official checkpoint omits frozen DINO weights, loaded above from the local pretrained model.
        if loaded.unexpected_keys or any(not key.startswith("vit_encoder.dinov3.") for key in loaded.missing_keys):
            raise RuntimeError(f"Incomplete official RGB teacher: {loaded}")
        self.chunk_size = int(config.get("chunk_size", 8))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, video):
        return encode_rgb_teacher(self, video, self.chunk_size)


@torch.no_grad()
def encode_rgb_teacher(backbone, video, chunk_size=4):
    images = video.flatten(0, 1) / 255.0
    chunks = [backbone._encode_rgb(chunk) for chunk in images.split(chunk_size)]
    return tuple(torch.cat(scale, dim=0) for scale in zip(*chunks))


def _scale_loss(student, teacher, projection):
    student = (student if projection is None else projection(student)).float()
    teacher = teacher.float()
    return ((1 - F.cosine_similarity(student, teacher, dim=1)).mean()
            + 0.2 * F.smooth_l1_loss(student, teacher))


def dense_feature_loss(projections, student, teacher, weights, chunk_size, with_cp):
    loss = student[0].new_zeros((), dtype=torch.float32)
    projections = projections if projections is not None else (None,) * len(student)
    for projection, source, target, weight in zip(projections, student, teacher, weights):
        for source_chunk, target_chunk in zip(source.split(chunk_size), target.split(chunk_size)):
            if with_cp and torch.is_grad_enabled():
                value = checkpoint(_scale_loss, source_chunk, target_chunk, projection, use_reentrant=False)
            else:
                value = _scale_loss(source_chunk, target_chunk, projection)
            loss = loss + weight * (len(source_chunk) / len(source)) * value
    return loss
