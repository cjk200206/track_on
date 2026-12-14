"""Optional short backend adaptation followed by joint Frame–Event fine-tuning."""

import math

import torch


OBS_GATE_PREFIX = "backbone.event_fusion.obs_gate."
EVENT_ENCODER_PREFIX = "backbone.event_fusion.encoder.fnet."
LATER_OFFSETS_PREFIX = "prediction_head.offset_layers."


def stage2_new_parameter(name, model, args):
    if name.startswith(OBS_GATE_PREFIX):
        return getattr(args, "fspu_obs_gate_type", "semantic") == "innovation"
    if name.startswith(LATER_OFFSETS_PREFIX):
        layer = name[len(LATER_OFFSETS_PREFIX):].partition(".")[0]
        return layer.isdecimal() and int(layer) > 0
    return any(name == prefix or (prefix.endswith(".") and name.startswith(prefix))
               for prefix in model.stage2_new_prefixes)


def validate_stage2_warmup(args):
    steps = int(getattr(args, "stage2_warmup_steps", 0))
    if steps < 0 or (steps and (getattr(args, "gate_warmup_steps", 0)
                                or getattr(args, "adaptation_steps", 0)
                                or getattr(args, "freeze_rgb_tracker", False))):
        raise ValueError("Stage 2 warmup requires nonnegative steps and is exclusive with other freeze schedules")
    if steps or hasattr(args, "stage2_new_lr"):
        lr = float(getattr(args, "stage2_new_lr", 3e-4))
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("stage2_new_lr must be finite and positive")
    return steps


def memory_parameter(name):
    return name.startswith(("memory_reliability.", "rgb_memory_reader.", "rgb_memory_writer.",
                            "reranking_head.score_prior."))


def build_ft_optimizer(model, args):
    optimizer = _base_ft_optimizer(model, args)
    for group, prefix in (("obs_gate", OBS_GATE_PREFIX), ("local_corr", "prediction_head.corr_embed.")):
        lr = getattr(args, group + "_lr", None)
        if lr is None:
            continue
        selected = [p for name, p in model.named_parameters() if p.requires_grad and name.startswith(prefix)]
        if not selected or not math.isfinite(float(lr)) or float(lr) <= 0:
            raise ValueError(f"{group}_lr requires a positive rate and trainable {prefix} parameters")
        moved = set(selected)
        for base in optimizer.param_groups:
            base["params"] = [p for p in base["params"] if p not in moved]
        optimizer.param_groups = [base for base in optimizer.param_groups if base["params"]]
        optimizer.add_param_group({"name": group, "params": selected, "lr": float(lr)})
    return optimizer


def _base_ft_optimizer(model, args):
    parameters = [(name, parameter) for name, parameter in model.named_parameters()
                  if parameter.requires_grad]
    if validate_stage2_warmup(args) or hasattr(args, "stage2_new_lr"):
        rates = {"existing": args.lr, "event_encoder": getattr(args, "event_encoder_lr", args.lr),
                 "stage2_new": getattr(args, "stage2_new_lr", 3e-4)}
        groups = {name: [] for name in rates}
        for name, parameter in parameters:
            if stage2_new_parameter(name, model, args):
                group = "stage2_new"
            else:
                group = "event_encoder" if name.startswith(EVENT_ENCODER_PREFIX) else "existing"
            groups[group].append(parameter)
        if not groups["stage2_new"]:
            raise ValueError("Stage 2 optimizer requires at least one enabled Stage 2 module")
        return torch.optim.AdamW(
            [{"params": selected, "lr": float(rates[name]), "name": name}
             for name, selected in groups.items() if selected],
            lr=args.lr, weight_decay=args.wd,
        )
    fusion_type = getattr(args, "event_fusion_type", None)
    obs_gate_fusion = fusion_type in {"faod_preserve_gate", "faod_preserve_phys_gate"}
    if getattr(args, "freeze_rgb_tracker", False) and not obs_gate_fusion:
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
    if fusion_type == "faod_preserve_phys_gate" and new_frontend_lr is None:
        new_frontend_lr = args.lr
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
        if obs_gate_fusion:
            prefixes = (OBS_GATE_PREFIX,)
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
        self.gate_warmup_steps = int(getattr(args, "gate_warmup_steps", 0))
        self.stage2_warmup_steps = validate_stage2_warmup(args)
        self.length = int(getattr(args, "adaptation_T", args.T))
        self.full_length = args.T
        if self.steps < 0 or not 2 <= self.length <= args.T:
            raise ValueError("Require adaptation_steps >= 0 and 2 <= adaptation_T <= T")
        if self.gate_warmup_steps < 0 or (self.gate_warmup_steps and (self.steps or self.freeze_rgb_tracker)):
            raise ValueError("Require gate_warmup_steps >= 0 and no adaptation or tracker freeze during gate warmup")
        self.frontend = (model.backbone, model.fpn)
        # Capture the original policy before adaptation; the frozen DINO stays frozen.
        self.parameters = [(parameter, parameter.requires_grad)
                           for module in self.frontend for parameter in module.parameters()]
        if self.stage2_warmup_steps:
            named = list(model.named_parameters())
            names = {name for name, parameter in named
                     if parameter.requires_grad and stage2_new_parameter(name, model, args)}
            self.stage2_parameters = [(parameter, parameter.requires_grad, name in names)
                                      for name, parameter in named]
            self.stage2_modules = [module for name, module in model.named_modules()
                                   if stage2_new_parameter(name + ".", model, args)
                                   and not stage2_new_parameter(name.rpartition(".")[0] + ".", model, args)]
        if self.gate_warmup_steps:
            self.gate_parameters = [(name, param, param.requires_grad) for name, param in model.named_parameters()]

    def phase(self, updates):
        if updates < self.stage2_warmup_steps:
            return "stage2_warmup"
        if updates < self.gate_warmup_steps:
            return "gate_warmup"
        return "adaptation" if updates < self.steps else "joint"

    def apply(self, updates):
        if self.stage2_warmup_steps:
            warming = self.phase(updates) == "stage2_warmup"
            for parameter, trainable, is_new in self.stage2_parameters:
                parameter.requires_grad_(is_new if warming else trainable)
            self.model.train(not warming)
            if warming:
                self.model.training = True
                self.model.backbone.training = True
                self.model.backbone.event_fusion.training = True
                for module in self.stage2_modules:
                    module.train()
            return self.full_length
        if self.gate_warmup_steps:
            warming_gate = self.phase(updates) == "gate_warmup"
            for name, param, trainable in self.gate_parameters:
                param.requires_grad_(name.startswith(OBS_GATE_PREFIX) if warming_gate else trainable)
            self.model.train(not warming_gate)
            if warming_gate:
                self.model.training = True
                self.model.backbone.training = True
                fusion = self.model.backbone.event_fusion
                fusion.training = True
                fusion.obs_gate.train()
            return self.full_length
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
