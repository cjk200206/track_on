"""Optional score-prior reranking and local RGB memory on top of Track-On2."""

from model.trackon import Track_On2
from model.score_prior_reranking import ScorePriorRerank
from model.local_memory import LocalMemoryWriter


class AdaptiveTrackOn(Track_On2):
    def __init__(self, args, nhead=4):
        super().__init__(args, nhead)
        if getattr(args, "rerank_score_prior", False):
            self.reranking_head = ScorePriorRerank(args, nhead)
        self.rgb_memory_writer = None
        if getattr(args, "rgb_local_memory", False):
            if not self.rgb_memory_size:
                raise ValueError("Local RGB memory requires rgb_memory_size > 0")
            self.rgb_memory_writer = LocalMemoryWriter(args, nhead)

    @property
    def pretrained_memory_prefixes(self):
        prefixes = super().pretrained_memory_prefixes
        if isinstance(self.reranking_head, ScorePriorRerank):
            prefixes += ("reranking_head.score_prior.",)
        if self.rgb_memory_writer is not None:
            prefixes += ("rgb_memory_writer.",)
        return prefixes

    def _rgb_memory_value(self, query_init, query, features, positions, f_scales=None):
        if self.rgb_memory_writer is None:
            return query
        return self.rgb_memory_writer(query_init, query, features, positions, f_scales=f_scales)


def build_tracker(args):
    adaptive = getattr(args, "rerank_score_prior", False) or getattr(args, "rgb_local_memory", False)
    return AdaptiveTrackOn(args) if adaptive else Track_On2(args)
