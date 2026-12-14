import math
import numpy as np

import os
import sys
import random

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.backends.cudnn as cudnn

import yaml
from argparse import Namespace

from dataset.movi_f import Movi_F_Large
from dataset.event_kubric_rgb import (
    EventKubricTrain, EventKubricVal, WeightedDistributedSampler, build_sources,
)
from dataset.tapvid import TAPVid
from dataset.real_world_dataset import Real_World_Dataset
from dataset.epic_k import EpicK
from dataset.syn_real_dataset import SynRealDataset
from datetime import timedelta


EPS = 1e-6

def load_args_from_yaml(yaml_path: str):
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    return Namespace(**cfg)

def get_dataloaders(args, train_set="kubric"):
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    event_kubric_rgb = getattr(args, "train_dataset", None) == "event_kubric_rgb"
    if event_kubric_rgb:
        train_paths, val_paths, group_ids, group_weights = build_sources(args)
        train_dataset = EventKubricTrain(args, train_paths)
        val_dataset = EventKubricVal(args, val_paths)
    elif train_set == "kubric":
        train_dataset = Movi_F_Large(args)
    elif train_set == "epic_k":
        train_dataset = EpicK(args.epic_k_path, T=24, N=args.N, enable_aug=True)
    elif train_set == "real":
        real_dataset = Real_World_Dataset(args.rw_dataset_path,
                                          T=args.T,
                                          N=args.N,
                                          use_ovis=args.use_ovis,
                                          use_vspw=args.use_vspw,
                                          frame_rate=args.frame_sample_ratio)
        if getattr(args, "syn_real_training", False):
            syn_dataset   = Movi_F_Large(args)
            train_dataset = SynRealDataset(real_dataset, syn_dataset)
            print(f"SynReal training: {len(real_dataset)} real + {len(syn_dataset)} synthetic = {len(train_dataset)} total samples")
        else:
            # Wrap in SynRealDataset (real-only) so the training loop always
            # receives the unified 6-tuple format.
            train_dataset = SynRealDataset(real_dataset, syn_dataset=None)
            print(f"Real-only training: {len(real_dataset)} samples")

    if not event_kubric_rgb:
        val_dataset = TAPVid(args)

    # (#cpus * #gpus) in a node:
    num_workers = int(getattr(args, "num_workers", 8 * 4))
    if event_kubric_rgb:
        train_sampler = WeightedDistributedSampler(
            group_ids, group_weights, args.samples_per_epoch,
            args.rank, args.world_size, args.seed,
        )
    else:
        train_sampler = torch.utils.data.DistributedSampler(train_dataset,
                                                            rank=args.rank,
                                                            shuffle=True,
                                                            seed=args.seed)

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=args.bs,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=True,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        **({"prefetch_factor": 2} if num_workers > 0 else {}),
    )

    val_dataloader = torch.utils.data.DataLoader(val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(getattr(args, "val_num_workers", 8)),
        drop_last=False,
        pin_memory=False)

    return train_dataloader, val_dataloader


def get_scheduler(args, optimizer, train_loader, constant=False, warmup=False):
    updates_per_epoch = math.ceil(len(train_loader) / int(getattr(args, "grad_accum_steps", 1)))
    gate_warmup_steps = int(getattr(args, "gate_warmup_steps", 0))
    stage2_warmup_steps = int(getattr(args, "stage2_warmup_steps", 0))
    freeze_steps = stage2_warmup_steps or gate_warmup_steps
    if freeze_steps > 0:
        total = updates_per_epoch * args.epoch_num
        ratio = float(getattr(args, "warmup_ratio", 0.01))
        start = float(getattr(args, "warmup_start_factor", 1e-5))
        if not 0 < ratio < 1 or not 0 < start <= 1 or total - freeze_steps < 2:
            raise ValueError("Gate warmup requires valid LR warmup factors and at least two joint updates")
        names = {group.get("name") for group in optimizer.param_groups}
        new_group = "stage2_new" if stage2_warmup_steps else "new_frontend"
        allowed = ({new_group, "existing", "event_encoder"} if stage2_warmup_steps
                   else {new_group, "existing"})
        if new_group not in names or not names <= allowed or (not stage2_warmup_steps and names != allowed):
            raise ValueError(f"Warmup requires {new_group} and compatible optimizer groups")

        def lr_factor(offset):
            length = total - offset
            ramp = max(1, int(length * ratio))

            def factor(step):
                elapsed = step - offset
                if elapsed < 0:
                    return 0.0
                if elapsed < ramp:
                    return start + (1 - start) * elapsed / ramp
                progress = min(1.0, (elapsed - ramp) / (length - ramp))
                return 0.5 * (1 + math.cos(math.pi * progress))

            return factor

        return torch.optim.lr_scheduler.LambdaLR(optimizer, [
            lr_factor(0 if group["name"] == new_group else freeze_steps)
            for group in optimizer.param_groups
        ])

    if constant:
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=args.epoch_num)

    elif warmup:
        T_max = updates_per_epoch * args.epoch_num
        warmup_ratio = float(getattr(args, "warmup_ratio", 0.01))
        if not 0 < warmup_ratio < 1:
            raise ValueError("warmup_ratio must be between 0 and 1 when warmup is enabled")
        warmup_steps = max(1, int(T_max * warmup_ratio))
        steps = T_max - warmup_steps
        if steps < 1:
            raise ValueError("Training must have at least one step after warmup")

        linear_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=float(getattr(args, "warmup_start_factor", 1e-5)), total_iters=warmup_steps)
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[linear_scheduler, cosine_scheduler], milestones=[warmup_steps])
    else:
        T_max = updates_per_epoch * args.epoch_num
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)

    return scheduler


def restart_from_checkpoint(remove_module, checkpoint_path, run_variables, **kwargs):
    # open checkpoint file
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if remove_module:
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in checkpoint["model"].items():
            name = k[7:]
            new_state_dict[name] = v

        checkpoint["model"] = new_state_dict

    for key, value in kwargs.items():
        if key in checkpoint and value is not None:
            try:
                msg = value.load_state_dict(checkpoint[key], strict=False)
                print("=> loaded '{}' from checkpoint with msg {}".format(key, msg))
            except TypeError:
                try:
                    msg = value.load_state_dict(checkpoint[key])
                    print("=> loaded '{}' from checkpoint".format(key))
                except ValueError:
                    print("=> failed to load '{}' from checkpoint".format(key))
        else:
            print("=> key '{}' not found in checkpoint".format(key))

    # re load variable important for the run
    if run_variables is not None:
        for var_name in run_variables:
            if var_name in checkpoint:
                run_variables[var_name] = checkpoint[var_name]
                

    return checkpoint.get("scheduler", {})


# === Loading pretrained Track-On2 checkpoint ===

ALLOWED_MISSING_PREFIXES = (
    "backbone.vit_encoder.dinov2",
    "backbone.vit_encoder.dinov3",
)

def _strip_module_prefix(state_dict: dict) -> OrderedDict:
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return OrderedDict((k[len("module."):], v) if k.startswith("module.") else (k, v)
                       for k, v in state_dict.items())

def _extract_state_dict(obj) -> dict:
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "model_state", "ema_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        return obj
    return obj

def load_pretrained_weights(model, checkpoint_path, extra_allowed_missing_prefixes=()):
    from model.event_faod import FAODEventFusion
    from model.event_fspu import FSPUEventFusion
    from model.event_fspu_v2 import FSPUV2EventFusion
    from model.event_fspu_v3 import FSPUV3EventFusion
    from model.event_fspu_v4 import FSPUV4EventFusion
    from model.event_faod_stride4 import FAODStride4EventFusion
    from model.event_faod_preserve import FAODPreserveEventFusion
    from model.event_faod_preserve_gate import FAODPreserveGateEventFusion
    from model.event_faod_preserve_phys_gate import FAODPreservePhysGateEventFusion

    raw = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _strip_module_prefix(_extract_state_dict(raw))

    if getattr(model, "distill_proj", None) is None:
        state_dict = OrderedDict((key, value) for key, value in state_dict.items()
                                 if not key.startswith("distill_proj."))
    else:
        extra_allowed_missing_prefixes += ("distill_proj.",)

    frontend = getattr(getattr(model, "backbone", None), "event_fusion", None)
    prefix = "backbone.event_fusion."
    strict_fspu_v3 = False
    stage2_prefixes = tuple(getattr(model, "stage2_new_prefixes", ()))
    if isinstance(frontend, FSPUV4EventFusion):
        extra_allowed_missing_prefixes = tuple(p for p in extra_allowed_missing_prefixes
                                               if not (p.startswith(prefix) or prefix.startswith(p)))
        if not any(key.startswith(prefix) for key in state_dict):
            extra_allowed_missing_prefixes += (prefix,)
        if frontend.obs_gate_type == "innovation":
            gate_prefix = prefix + "obs_gate."
            source_gate = {key for key in state_dict if key.startswith(gate_prefix)}
            expected = model.state_dict()
            semantic_gate = {gate_prefix + suffix for suffix in (
                "0.0.weight", "0.0.bias", "0.1.weight", "0.1.bias",
                "1.0.weight", "1.0.bias", "1.1.weight", "1.1.bias", "2.weight", "2.bias",
            )}
            weight_key = gate_prefix + "head.0.weight"
            weight = state_dict.get(weight_key)
            target = expected[weight_key]
            if weight is not None and weight.shape == (target.shape[0], 20, 1, 1) and target.shape[1] != 20:
                # Legacy channels: contrast, cosine, norm ratio, event, event mean.
                adapted = weight.new_zeros(target.shape)
                adapted[:, :17] = weight[:, :17]
                if frontend.obs_gate.use_norm_ratio:
                    adapted[:, 17:20] = weight[:, 17:20]
                else:
                    adapted[:, 17:19] = weight[:, 18:20]
                state_dict[weight_key] = adapted
            if source_gate == semantic_gate:
                for key in source_gate:
                    del state_dict[key]
                stage2_prefixes += (gate_prefix,)
            elif source_gate and any(key not in expected or state_dict[key].shape != expected[key].shape
                                     for key in source_gate):
                raise RuntimeError(f"Incompatible FSPU-v4 observation gate: {sorted(source_gate)}")
    if isinstance(frontend, FSPUV3EventFusion):
        config = raw.get("config", {}) if isinstance(raw, dict) else {}
        source_fusion = config.get("event_fusion_type") if isinstance(config, dict) else None
        strict_fspu_v3 = (source_fusion in {"fspu_v2", "fspu_v3"}
                          or any(key.startswith(prefix) for key in state_dict))
        if strict_fspu_v3:
            legacy = tuple(prefix + name for name in (
                "state_proj4.", "flow4_net.", "flow4_head.", "refine8.", "refine4.",
            ))
            new = tuple(prefix + name for name in (
                "align_net.", "align_offset_head.", "align_weight_head.",
                "fuse8_in.", "fuse8_res.", "fuse8_out.", "fuse4_in.", "fuse4_res.", "fuse4_out.",
            ))
            warm_start = source_fusion != "fspu_v3" and not any(key.startswith(new) for key in state_dict)
            if warm_start:
                state_dict = OrderedDict((key, value) for key, value in state_dict.items()
                                         if not key.startswith(legacy))
            extra_allowed_missing_prefixes = new if warm_start else ()
            expected = model.state_dict()
            missing = [key for key in expected if key not in state_dict
                       and not key.startswith(extra_allowed_missing_prefixes)]
            unexpected = [key for key in state_dict if key not in expected]
            wrong_shape = [key for key in expected.keys() & state_dict.keys()
                           if expected[key].shape != state_dict[key].shape]
            if missing or unexpected or wrong_shape:
                raise RuntimeError(f"FSPU-v3 checkpoint mismatch: missing={missing}, "
                                   f"unexpected={unexpected}, wrong_shape={sorted(wrong_shape)}")
            if warm_start:
                print("Warm-starting FSPU-v3 from FSPU-v2 tracker and shared frontend weights")
        else:
            extra_allowed_missing_prefixes += (prefix,)
    if isinstance(frontend, (FSPUEventFusion, FSPUV2EventFusion)):
        extra_allowed_missing_prefixes += (prefix,)
    obs_gate_fusion = isinstance(frontend, (FAODPreserveGateEventFusion, FAODPreservePhysGateEventFusion))
    strict_phys_gate = isinstance(frontend, FAODPreservePhysGateEventFusion)
    if obs_gate_fusion:
        gate_prefix = prefix + "obs_gate."
        expected_gate = any(key.startswith(gate_prefix) for key in state_dict)
        extra_allowed_missing_prefixes = tuple(p for p in extra_allowed_missing_prefixes
                                               if not (p.startswith(prefix) or prefix.startswith(p)))
        if not expected_gate:
            extra_allowed_missing_prefixes += (gate_prefix,)
    elif isinstance(frontend, FAODPreserveEventFusion):
        extra_allowed_missing_prefixes += tuple(prefix + name for name in (
            "rgb8_proj.", "rgb8_gate.", "rgb4_proj.", "rgb4_gate.", "lstm.arrival_gates.",
        ))
    if (isinstance(frontend, FAODEventFusion) and not obs_gate_fusion
            and any(key.startswith(prefix + "layers.") for key in state_dict)):
        # Transfer the FE encoders and tracker; the new FAOD fusion starts fresh.
        state_dict = OrderedDict((key, value) for key, value in state_dict.items()
                                 if not key.startswith(prefix) or key.startswith(prefix + "encoder."))
        extra_allowed_missing_prefixes += (prefix,)
        print("Initializing FAOD fusion from recurrent FE encoders and tracker")

    if isinstance(frontend, FAODStride4EventFusion):
        state_dict = frontend.adapt_pretrained_weights(state_dict, prefix)

    prediction_head = getattr(model, "prediction_head", None)
    if getattr(prediction_head, "iterative", False):
        shared, iterative = "prediction_head.offset_layer.", "prediction_head.offset_layers."
        legacy_offsets = [key for key in state_dict if key.startswith(shared)]
        if legacy_offsets and not any(key.startswith(iterative) for key in state_dict):
            for key in legacy_offsets:
                state_dict[iterative + "0." + key[len(shared):]] = state_dict.pop(key)
            stage2_prefixes += tuple(f"{iterative}{i}." for i in range(1, prediction_head.layer_num))

    # Try load with strict=False, then validate missing keys
    load_result = model.load_state_dict(state_dict, strict=False)
    missing = list(load_result.missing_keys)
    unexpected = list(load_result.unexpected_keys)

    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint (not present in model): {unexpected}")

    allowed_missing_prefixes = (*extra_allowed_missing_prefixes, *stage2_prefixes)
    if strict_phys_gate:
        allowed_missing_prefixes = tuple(p for p in allowed_missing_prefixes if p == prefix + "obs_gate.")
    elif not strict_fspu_v3:
        allowed_missing_prefixes = (ALLOWED_MISSING_PREFIXES + allowed_missing_prefixes
                                    + tuple(getattr(model, "pretrained_memory_prefixes", ())))
    disallowed_missing = [
        k for k in missing
        if not any(k.startswith(pfx) for pfx in allowed_missing_prefixes)
    ]

    if disallowed_missing:
        raise RuntimeError(
            "Checkpoint is missing parameters outside the allowed encoders.\n"
            f"Disallowed missing keys:\n  {disallowed_missing}\n"
            f"(Allowed missing prefixes: {allowed_missing_prefixes})")

    if stage2_prefixes:
        model_keys = model.state_dict().keys()
        for prefix in stage2_prefixes:
            expected = {key for key in model_keys
                        if key == prefix or (prefix.endswith(".") and key.startswith(prefix))}
            absent = expected.intersection(missing)
            if absent and absent != expected:
                raise RuntimeError(f"Incomplete Stage 2 component in checkpoint: {prefix}")
    if hasattr(model, "initialize_missing_memory"):
        model.initialize_missing_memory(missing)
    print(f"Loaded model weights from {checkpoint_path}")
    if missing:
        prefixes = {".".join(key.split(".")[:3]) for key in missing}
        print(f"Info: missing (allowed) weights: {len(missing)} keys under {prefixes}")



# ===  Distributed Settings ===
def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True

def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()

def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()

def is_main_process():
    return get_rank() == 0

def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def init_distributed_mode(args):
    # From https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/utils.py#L467C1-L499C42

    os.environ["PYTHONHASHSEED"] = str(args.seed)

    # launched with torch.distributed.launch
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
        if args.rank == 0:
            print(f"First condition: {args.rank}, {args.world_size}, {args.gpu}")

    # launched with submitit on a slurm cluster
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.world_size = int(os.environ['SLURM_NPROCS'])   # 16 or 4
        args.gpu = args.rank % torch.cuda.device_count()
        if args.rank == 0:
            print(f"Second condition: {args.rank}, {args.world_size}, {args.gpu}")


    # launched naively with `python train.py`
    # we manually add MASTER_ADDR and MASTER_PORT to env variables
    elif torch.cuda.is_available():
        print('Will run the code on one GPU.')
        args.rank, args.gpu, args.world_size = 0, 0, 1
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '29500'
        if args.rank == 0:
            print(f"Third condition: {args.rank}, {args.world_size}, {args.gpu}")
    else:
        print('Does not support training without GPU.')
        sys.exit(1)

    torch.cuda.set_device(args.gpu)

    dist.init_process_group(
        backend="nccl",
        init_method='env://',
        world_size=args.world_size,
        rank=args.rank,
        timeout=timedelta(seconds=3000)
    )

    print('| distributed init (rank {}): {}'.format(args.rank, 'env://'), flush=True)
    dist.barrier()
    setup_for_distributed(args.rank == 0)


    print(f"World size: {args.world_size}")
    print(f"Device count: {torch.cuda.device_count()}")


def setup_for_distributed(is_master):
    # From https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/utils.py#L452C1-L464C30
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print

def fix_random_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True
