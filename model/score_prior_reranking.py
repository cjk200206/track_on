"""Per-point, per-head ranking priors for the existing candidate attention."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from model.reranking import Rerank_Module


class ScorePriorRerank(Rerank_Module):
    def __init__(self, args, nhead=4):
        super().__init__(args, nhead)
        if self.K < 2:
            raise ValueError("Score priors require at least two candidates")
        self.score_prior = nn.Sequential(
            nn.Linear(2 * self.D + 2, 64), nn.ReLU(), nn.Linear(64, nhead),
        )
        # Start with a weak, positive prior; learn its strength from each point.
        nn.init.zeros_(self.score_prior[-1].weight)
        nn.init.constant_(self.score_prior[-1].bias, math.log(math.expm1(0.1)))

    def _fuse_candidates(self, query, candidates, scores, attention_bias=None):
        log_probability = F.log_softmax(scores.float(), dim=-1)
        probability = log_probability.exp()
        summary = (probability[..., None] * candidates.float()).sum(-2)
        entropy = -(probability * log_probability).sum(-1, keepdim=True) / math.log(self.K)
        top_scores = scores.float().topk(2, dim=-1).values
        gap = top_scores[..., :1] - top_scores[..., 1:]
        context = torch.cat((query.float(), summary, entropy, gap), dim=-1)
        strength = F.softplus(self.score_prior(context).float())
        bias = strength[0, :, :, None] * log_probability[0, :, None, :]
        return super()._fuse_candidates(query, candidates, scores, attention_bias=bias)
