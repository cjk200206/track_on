"""Optional short backend adaptation followed by joint Frame–Event fine-tuning."""

import torch


def memory_parameter(name):
    return name.startswith(("memory_reliability.", "rgb_memory_reader.", "rgb_memory_writer.",
                            "reranking_head.score_prior."))


def build_ft_optimizer(model, args):
    parameters = [(name, parameter) for name, parameter in model.named_parameters()
                  if parameter.requires_grad]
    fusion_type = getattr(args, "event_fusion_type", None)
    if getattr(args, "freeze_rgb_tracker", False) and fusion_type != "faod_preserve_gate":
        groups = []
        prefix = "backbone.event_fusion.encoder.fnet."
        for pretrained, lr in ((True, getattr(args, "event_encoder_lr", args.lr)),
                               (False, getattr(args, "new_frontend_lr", args.lr))):
            selected = [parameter for name, parameter in parameters if name.startswith(prefix) == pretrained]
            if selected:
                groups.append({"params": selected, "lr": float(lr),
                               "name": "event_encoder" if pretrained else "new_frontend"})
        return torch.optim.AdamW(groups, weight_decay=args.wd)
    memory_lr = float(getattr(args, "memory_lr", args.lr))
    new_frontend_lr = getattr(args, "new_frontend_lr", None)
    event_encoder_lr = getattr(args, "event_encoder_lr", None)
    if fusion_type in {"fspu", "fspu_v2", "fspu_v3", "fspu_v4"} and (
            new_frontend_lr is not None or event_encoder_lr is not None):
        enc_prefix = "backbone.event_fusion.encoder.fnet."
        fe_prefix = "backbone.event_fusion."
        existing = [p for name, p in parameters if not name.startswith(fe_prefix) and not name.startswith("distill_proj.")]
        event_enc = [p for name, p in parameters if name.startswith(enc_prefix)]
        frontend = [p for name, p in parameters
                    if (name.startswith(fe_prefix) and not name.startswith(enc_prefix))
                    or name.startswith("distill_proj.")]
        groups = []
        for group_name, selected, lr in (
            ("existing", existing, args.lr),
            ("event_encoder", event_enc, args.lr if event_encoder_lr is None else event_encoder_lr),
            ("new_frontend", frontend, args.lr if new_frontend_lr is None else new_frontend_lr),
        ):
            if selected:
                groups.append({"params": selected, "lr": float(lr), "name": group_name})
        return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    if new_frontend_lr is not None:
        prefixes = tuple("backbone.event_fusion." + name for name in (
            "rgb8_proj.", "rgb8_gate.", "rgb4_proj.", "rgb4_gate.", "lstm.arrival_gates.",
        )) + ("distill_proj.",)
        if fusion_type == "faod_preserve_gate":
            prefixes = ("backbone.event_fusion.obs_gate.",)
        groups = []
        for is_new, lr in ((False, args.lr), (True, float(new_frontend_lr))):
            selected = [parameter for name, parameter in parameters if name.startswith(prefixes) == is_new]
            if selected:
                groups.append({"params": selected, "lr": lr, "name": "new_frontend" if is_new else "existing"})
        return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    if memory_lr == args.lr:
        return torch.optim.AdamW([parameter for _, parameter in parameters],
                                 lr=args.lr, weight_decay=args.wd)
    groups = []
    for is_memory, lr in ((False, args.lr), (True, memory_lr)):
        selected = [parameter for name, parameter in parameters if memory_parameter(name) == is_memory]
        if selected:
            groups.append({"params": selected, "lr": lr})
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)


class MemoryTrainingSchedule:
    def __init__(self, model, args):
        self.model = model
        self.freeze_rgb_tracker = getattr(args, "freeze_rgb_tracker", False)
        self.steps = int(getattr(args, "adaptation_steps", 0))
        self.length = int(getattr(args, "adaptation_T", args.T))
        self.full_length = args.T
        if self.steps < 0 or not 2 <= self.length <= args.T:
            raise ValueError("Require adaptation_steps >= 0 and 2 <= adaptation_T <= T")
        self.frontend = (model.backbone, model.fpn)
        # Capture the original policy before adaptation; the frozen DINO stays frozen.
        self.parameters = [(parameter, parameter.requires_grad)
                           for module in self.frontend for parameter in module.parameters()]

    def phase(self, updates):
        return "adaptation" if updates < self.steps else "joint"

    def apply(self, updates):
        if self.freeze_rgb_tracker:
            self.model.train(self.model.training)
            return self.full_length
        adapting = self.phase(updates) == "adaptation"
        for parameter, trainable in self.parameters:
            parameter.requires_grad_(trainable and not adapting)
        for module in self.frontend:
            module.train(not adapting)
        return self.length if adapting else self.full_length


def training_clip(batch, length):
    """Load/index one full-length dataset; shorten only adaptation forwards."""
    # Synthetic queries can start late. Keep a query and a following step in each
    # sample instead of producing a loss with no initialized points or gradients.
    prefix = int(batch["warmup_steps"][0]) if "warmup_steps" in batch else 0
    length += prefix
    first_query = batch["queries"][..., 0].amin(dim=1).max().item()
    length = min(batch["video"].shape[1], max(length, int(first_query) + 2))
    temporal = {"video", "events", "tracks", "visibility", "label_valid",
                "img_ifnew", "rgb_degraded", "frame_indices", "timestamps_us"}
    result = {key: value[:, :length] if key in temporal else value for key, value in batch.items()}
    if "teacher_video" in result:
        result["teacher_video"] = result["teacher_video"][:, :length - prefix]
    return result


def supervised_clip(batch):
    """Align targets and query times with the model's post-warmup outputs."""
    prefix = int(batch["warmup_steps"][0]) if "warmup_steps" in batch else 0
    temporal = {"video", "events", "tracks", "visibility", "label_valid",
                "img_ifnew", "rgb_degraded", "frame_indices", "timestamps_us"}
    result = {key: value[:, prefix:] if key in temporal else value for key, value in batch.items()}
    result["queries"] = batch["queries"].clone()
    result["queries"][..., 0] -= prefix
    return result
