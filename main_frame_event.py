"""Train Track-On2 on paired Kubric frames and event time surfaces.

Use --check-data to inspect alignment and --max-steps for a short training check.
Use --gpus to select GPU IDs, or launch with torchrun.
Use --resume PATH to continue from a full-training checkpoint.
Use --eval-checkpoint PATH to repeat the three validation modes.
TensorBoard scalars are saved under each run's tensorboard/ directory.
"""

import argparse
from contextlib import nullcontext
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from dataset.event_kubric_rgb import WeightedDistributedSampler, build_sources
from dataset.frame_event_kubric import FrameEventKubric
from model.event_fspu_v2 import clean_obs_gate_loss
from model.event_fspu_v3 import coarse_flow_loss
from model.loss import Loss_Function
from model.trackon import Track_On2
from utils.coord_utils import get_queries
from utils.eval_utils import compute_tapvid_metrics
from utils.tensorboard_utils import FrameEventTensorBoard
from utils.train_utils import get_scheduler, load_args_from_yaml, load_pretrained_weights


def create_run_directory(base_dir):
    """Create one timestamped output directory shared by all training ranks."""
    run_dir = None
    if not dist.is_initialized() or dist.get_rank() == 0:
        base = Path(base_dir)
        base.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        for suffix in range(100):
            candidate = base / (timestamp if suffix == 0 else f"{timestamp}_{suffix:02d}")
            try:
                candidate.mkdir()
                run_dir = str(candidate)
                break
            except FileExistsError:
                continue
        if run_dir is None:
            raise RuntimeError(f"Could not create a unique run directory under {base}")
    if dist.is_initialized():
        paths = [run_dir]
        dist.broadcast_object_list(paths, src=0)
        run_dir = paths[0]
    return Path(run_dir)


def first_visible_queries(tracks, visibility):
    """Return (t, x, y) queries for tracks visible at least once."""
    batch, _, points, _ = tracks.shape
    first = visibility.long().argmax(dim=1)
    batch_index = torch.arange(batch, device=tracks.device)[:, None]
    point_index = torch.arange(points, device=tracks.device)[None, :]
    xy = tracks[batch_index, first, point_index]
    return torch.cat((first.unsqueeze(-1), xy), dim=-1)


def make_loader(args, training, rank=0, world_size=1):
    mixed_sources = hasattr(args, "event_kubric_sources")
    if mixed_sources:
        train_paths, val_paths, group_ids, group_weights = build_sources(args)
        paths = train_paths if training else val_paths
    else:
        paths = None
    dataset = FrameEventKubric(
        root=args.event_kubric_root if mixed_sources else (args.train_root if training else args.val_root),
        clip_length=args.T,
        warmup_steps=int(getattr(args, "warmup_steps", 0)) if training else 0,
        warmup_fallback=bool(getattr(args, "warmup_fallback", True)),
        num_points=args.N if training else getattr(args, "val_points", args.N),
        crop_size=args.input_size,
        frame_interval=args.frame_interval,
        frame_interval_weights=getattr(args, "frame_interval_weights", None),
        rgb_degradation=getattr(args, "rgb_degradation", None),
        max_sequences=None if mixed_sources else (args.train_sequences if training else args.val_sequences),
        training=training,
        seed=args.seed,
        eval_start=0 if training else getattr(args, "eval_start", 0),
        sequence_paths=paths,
        anchor_aligned=getattr(args, "event_fusion_type", "simple") != "simple",
        spatial_augmentation=getattr(args, "spatial_augmentation", False),
        spatial_scale_range=getattr(args, "spatial_scale_range", (1.0, 1.2)),
    )
    if training and mixed_sources:
        sampler = WeightedDistributedSampler(
            group_ids, group_weights, args.samples_per_epoch, rank, world_size, args.seed
        )
    elif training and world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    elif not training and world_size > 1:
        # Keep original dataset indices and never pad validation with duplicate clips.
        sampler = range(rank, len(dataset), world_size)
    else:
        sampler = None
    workers = args.num_workers if training else getattr(args, "val_num_workers", args.num_workers)
    return DataLoader(
        dataset,
        batch_size=getattr(args, "bs", 1),
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )


def inspect_data(args):
    sample = make_loader(args, training=False).dataset[0]
    for name, value in sample.items():
        print(f"{name}: shape={tuple(value.shape)}, dtype={value.dtype}")
    print(f"events range: {sample['events'].min().item():.4f} to {sample['events'].max().item():.4f}")
    print(f"new RGB steps: {sample['img_ifnew'].nonzero().flatten().tolist()}")
    print(f"annotation indices: {sample['frame_indices'].tolist()}")

    rgb = Image.fromarray(sample["video"][0].byte().permute(1, 2, 0).numpy())
    event_image = (sample["events"][0].amax(dim=0).clamp(0, 1) * 255).byte().numpy()
    event = Image.fromarray(event_image).convert("RGB")
    overlay = Image.new("RGB", (rgb.width * 2, rgb.height))
    overlay.paste(rgb, (0, 0))
    overlay.paste(event, (rgb.width, 0))
    draw = ImageDraw.Draw(overlay)
    for xy in sample["tracks"][0, sample["visibility"][0]][:32]:
        x, y = xy.tolist()
        for offset in (0, rgb.width):
            draw.ellipse((x + offset - 3, y - 3, x + offset + 3, y + 3), outline="red", width=2)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "sample_alignment.png"
    overlay.save(path)
    print(f"alignment preview: {path}")


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def build_model(args, device):
    model = Track_On2(args).to(device)
    if args.checkpoint_path is not None:
        load_pretrained_weights(
            model,
            args.checkpoint_path,
            extra_allowed_missing_prefixes=("backbone.event_fusion.",),
        )
    if getattr(args, "train_event_only", True):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("backbone.event_fusion."))
        model.eval()  # Keep the pretrained BatchNorm statistics fixed during event training.
    else:
        model.train()
    if int(os.environ.get("RANK", "0")) == 0:
        dino_path = getattr(args, "vit_pretrained_path", None)
        if dino_path is not None:
            print(f"DINOv3 initialized from {dino_path} and frozen", flush=True)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {trainable}", flush=True)
    return model


def load_event_checkpoint(model, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint["model"]
    # Accept checkpoints saved before event fusion moved into its own module.
    state = {
        key.replace("backbone.event_encoder.layers.", "backbone.event_fusion.encoder.")
           .replace("backbone.event_gates", "backbone.event_fusion.gates"): value
        for key, value in state.items()
    }
    model.load_state_dict(state)
    return checkpoint.get("step")


@torch.no_grad()
def evaluate(model, loader, args, device, event_mode):
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    if distributed:
        # Match rank 0's BatchNorm statistics after the last training forward.
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
    keys = ("average_jaccard", "occlusion_accuracy", "average_pts_within_thresh")
    totals = np.zeros((2, 4), dtype=np.float64)  # Sums and counts, including pixel errors.
    started = perf_counter()
    print(f"validation {event_mode}: rank={rank}, batches={len(loader)}", flush=True)
    for batch_index, raw_batch in enumerate(loader, 1):
        batch = move_batch(raw_batch, device)
        tracks = batch["tracks"]
        visibility = batch["visibility"]
        queries = first_visible_queries(tracks, visibility)
        if event_mode == "rgb":
            events = None
        elif event_mode == "zero":
            events = torch.zeros_like(batch["events"])
        else:
            events = batch["events"]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
            output = model(batch["video"], queries.clone(), p_mask=0, events=events, img_ifnew=batch["img_ifnew"])
        predicted = output["P"]
        predicted_visible = output["V_logit"].sigmoid() >= args.delta_v
        metric = compute_tapvid_metrics(
            queries[..., [0, 2, 1]].cpu().numpy(),
            (~visibility).permute(0, 2, 1).cpu().numpy(),
            tracks.permute(0, 2, 1, 3).cpu().numpy(),
            (~predicted_visible).permute(0, 2, 1).cpu().numpy(),
            predicted.permute(0, 2, 1, 3).cpu().numpy(),
            "first",
        )
        values = np.stack([metric[key] for key in keys])
        totals[0, :3] += np.nansum(values, axis=1)
        totals[1, :3] += (~np.isnan(values)).sum(axis=1)
        after_query = torch.arange(tracks.shape[1], device=device)[None, :, None] > queries[:, None, :, 0]
        scored = visibility & after_query
        errors = torch.linalg.vector_norm(predicted - tracks, dim=-1)[scored]
        totals[0, 3] += errors.double().sum().item()
        totals[1, 3] += errors.numel()
        if batch_index % 100 == 0 or batch_index == len(loader):
            print(f"validation {event_mode}: rank={rank}, batch={batch_index}/{len(loader)}, "
                  f"elapsed={perf_counter() - started:.1f}s", flush=True)

    if distributed:
        reduced = torch.as_tensor(totals, device=device)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        totals = reduced.cpu().numpy()
    means = np.divide(totals[0], totals[1], out=np.full(4, np.nan), where=totals[1] > 0)
    result = dict(zip(("AJ", "OA", "delta_avg", "mean_error_px"), means.tolist()))
    if rank == 0:
        print(f"{event_mode}: " + ", ".join(f"{key}={value:.4f}" for key, value in result.items()), flush=True)
    return result


def train(model, loader, args, device, steps, overfit_one_batch, logger, rank=0):
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=args.wd,
    )
    loss_fn = Loss_Function(args)
    iterator = iter(loader)
    epoch = 0
    fixed_batch = move_batch(next(iterator), device) if overfit_one_batch else None
    fixed_queries = (
        first_visible_queries(fixed_batch["tracks"], fixed_batch["visibility"])
        if fixed_batch is not None else None
    )
    loss_names = ("patch1", "patch2", "visibility", "offset", "uncertainty", "topk_uncertainty", "ranking")
    window_sums = torch.zeros(len(loss_names) + 1, device=device)
    running_sums = torch.zeros_like(window_sums)
    window_steps = 0
    running_steps = 0
    logger.start()

    for step in range(1, steps + 1):
        if fixed_batch is None:
            try:
                batch = move_batch(next(iterator), device)
            except StopIteration:
                epoch += 1
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(epoch)
                iterator = iter(loader)
                batch = move_batch(next(iterator), device)
            queries = get_queries(batch["tracks"], batch["visibility"])
        else:
            batch = fixed_batch
            queries = fixed_queries
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
            output = model(batch["video"], queries.clone(), events=batch["events"],
                           img_ifnew=batch["img_ifnew"], p_mask=0 if overfit_one_batch else 0.1)
            losses = loss_fn(output, batch["tracks"], batch["visibility"], queries[..., 0].long())
            loss = sum(losses)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad), max_norm=1.0
        )
        if not torch.isfinite(gradient_norm):
            raise RuntimeError(f"Non-finite event gradient at step {step}")
        optimizer.step()
        logger.training(step, lr=optimizer.param_groups[0]["lr"], epoch=epoch + 1,
                        grad_norm=gradient_norm, optimizer_updated=True, microbatches=1)
        window_sums += torch.stack((loss.detach().float(), *(part.detach().float() for part in losses)))
        window_steps += 1
        if step % args.log_every == 0 or step == steps:
            if dist.is_initialized():
                dist.all_reduce(window_sums, op=dist.ReduceOp.SUM)
            running_sums += window_sums
            running_steps += window_steps
            world_size = dist.get_world_size() if dist.is_initialized() else 1
            recent_means = (window_sums / (window_steps * world_size)).tolist()
            running_means = (running_sums / (running_steps * world_size)).tolist()
            if rank == 0:
                recent_components = dict(zip(loss_names, recent_means[1:]))
                running_components = dict(zip(loss_names, running_means[1:]))
                logger.training(step, loss=recent_means[0], components=recent_components)
                parts = ", ".join(f"{name}={value:.4f}" for name, value in recent_components.items())
                record = {
                    "step": step,
                    "window_steps": window_steps,
                    "loss_avg": running_means[0],
                    "loss_recent": recent_means[0],
                    "components_avg": running_components,
                    "components_recent": recent_components,
                }
                with (Path(args.output_dir) / "train_metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(
                    f"step={step}/{steps} loss_avg={running_means[0]:.5f} "
                    f"loss_recent={recent_means[0]:.5f} components_recent=[{parts}]",
                    flush=True,
                )
            window_sums.zero_()
            window_steps = 0


def _is_stage1_new_parameter(name, model):
    prefixes = ("backbone.event_fusion.", *getattr(model, "stage2_new_prefixes", ()))
    if name.startswith(prefixes):
        return True
    if getattr(getattr(model, "prediction_head", None), "iterative", False):
        if name.startswith("prediction_head.offset_layers.") and not name.startswith("prediction_head.offset_layers.0."):
            return True
    return False


def build_optimizer(model, args, rank=0):
    pretrained_lr = getattr(args, "pretrained_lr", None)
    if pretrained_lr is None:
        return torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.wd
        )
    if args.checkpoint_path is None:
        raise ValueError("pretrained_lr requires checkpoint_path to be set")
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    new_params, pretrained_params = [], []
    for name, parameter in raw_model.named_parameters():
        if not parameter.requires_grad:
            continue
        if _is_stage1_new_parameter(name, raw_model):
            new_params.append(parameter)
        else:
            pretrained_params.append(parameter)
    groups = []
    if new_params:
        groups.append({"name": "new", "params": new_params, "lr": float(args.lr)})
    if pretrained_params:
        groups.append({"name": "pretrained", "params": pretrained_params, "lr": float(pretrained_lr)})
    if rank == 0:
        print(
            f"Optimizer groups: new={sum(p.numel() for p in new_params)} params (lr={float(args.lr):g}), "
            f"pretrained={sum(p.numel() for p in pretrained_params)} params (lr={float(pretrained_lr):g})",
            flush=True,
        )
    return torch.optim.AdamW(groups, weight_decay=args.wd)


def train_full(model, loader, val_loader, args, device, rank, logger, max_steps=None, skip_eval=False, resume_path=None,
               reset_best=False):
    accumulation = args.grad_accum_steps
    if accumulation < 1:
        raise ValueError("grad_accum_steps must be positive")
    optimizer = build_optimizer(model, args, rank=rank)
    scheduler = get_scheduler(args, optimizer, loader, warmup=True)
    scaler = torch.GradScaler(enabled=args.amp, init_scale=float(getattr(args, "amp_init_scale", 65536)))
    skip_nonfinite_grad = getattr(args, "skip_nonfinite_grad", False)
    flow_weight = float(getattr(args, "lambda_flow_sup", 0.0))
    gate_weight = float(getattr(args, "lambda_clean_gate", 0.0))
    loss_fn = Loss_Function(args)
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    updates_per_epoch = (len(loader) + accumulation - 1) // accumulation
    if rank == 0:
        print(
            f"Effective batch: {args.bs * world_size * accumulation}; "
            f"up to {updates_per_epoch * args.epoch_num} optimizer updates",
            flush=True,
        )

    tracking_names = ("patch1", "patch2", "visibility", "offset", "uncertainty", "topk_uncertainty", "ranking")
    names = ("loss", *tracking_names)
    if flow_weight > 0:
        names += ("flow_sup_loss",)
    if gate_weight > 0:
        names += ("clean_gate_loss",)
    start_epoch = 0
    total_steps = 0
    best_aj = -1.0
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"])
        total_steps = int(checkpoint["step"])
        best_aj = -1.0 if reset_best else float(checkpoint["best_aj"])
        if rank == 0:
            print(f"Resumed from {resume_path}: epoch={start_epoch}, step={total_steps}, "
                  f"best AJ={best_aj:.4f}, AMP scale={scaler.get_scale():g}", flush=True)
    output_dir = Path(args.output_dir)
    logger.start(total_steps)
    for epoch in range(start_epoch, args.epoch_num):
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        remaining = None if max_steps is None else max_steps - total_steps
        if remaining is not None and remaining <= 0:
            break
        batch_limit = len(loader) if remaining is None else min(len(loader), remaining * accumulation)
        recent = torch.zeros(len(names), device=device)
        recent_batches = 0

        for batch_index, raw_batch in enumerate(loader):
            if batch_index >= batch_limit:
                break
            batch = move_batch(raw_batch, device)
            prefix = int(batch["warmup_steps"][0]) if "warmup_steps" in batch else 0
            tracks, visibility = batch["tracks"], batch["visibility"]
            query_end = prefix or tracks.shape[1]
            queries = get_queries(tracks[:, :query_end], visibility[:, :query_end])
            window_start = (batch_index // accumulation) * accumulation
            window_size = min(accumulation, batch_limit - window_start)
            update_now = batch_index - window_start + 1 == window_size
            sync = model.no_sync() if isinstance(model, DistributedDataParallel) and not update_now else nullcontext()
            with sync:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                    prediction = model(batch["video"], queries.clone(), events=batch["events"],
                                       img_ifnew=batch["img_ifnew"], warmup_steps=prefix)
                    losses = loss_fn(prediction, tracks[:, prefix:], visibility[:, prefix:],
                                     queries[..., 0].long() - prefix)
                    loss = sum(losses)
                    if flow_weight > 0:
                        flows = prediction.get("flow_predictions")
                        flow_loss = (coarse_flow_loss(
                            flows, batch["tracks"], batch["visibility"], batch.get("label_valid"),
                            batch["img_ifnew"], prefix, batch["video"].shape[-2:],
                            beta=getattr(args, "flow_sup_beta", 1.0),
                            scale_weights=getattr(args, "flow_scale_weights", (0.5, 0.5)))
                            if flows is not None else loss.new_zeros(()))
                        loss = loss + flow_weight * flow_loss
                        losses = (*losses, flow_loss)
                    if gate_weight > 0:
                        logits = prediction.get("obs_gate_logits")
                        gate_loss = (clean_obs_gate_loss(logits, batch["img_ifnew"], batch.get("rgb_degraded"), prefix)
                                     if logits is not None else loss.new_zeros(()))
                        loss = loss + gate_weight * gate_loss
                        losses = (*losses, gate_loss)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, batch {batch_index + 1}")
                scaler.scale(loss / window_size).backward()
            recent += torch.stack((loss.detach().float(), *(part.detach().float() for part in losses)))
            recent_batches += 1

            if update_now:
                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), max_norm=1.0
                )
                finite_norm = True
                if skip_nonfinite_grad:
                    finite = torch.isfinite(gradient_norm).to(device=device, dtype=torch.int32)
                    if dist.is_initialized():
                        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                    finite_norm = bool(finite.item())
                elif not args.amp and not torch.isfinite(gradient_norm):
                    raise RuntimeError(f"Non-finite gradient at epoch {epoch + 1}, batch {batch_index + 1}")
                previous_scale = scaler.get_scale()
                if finite_norm:
                    scaler.step(optimizer)
                    scaler.update()
                elif scaler.is_enabled():
                    scaler.update(new_scale=previous_scale * scaler.get_backoff_factor())
                optimizer_updated = finite_norm and scaler.get_scale() >= previous_scale
                if optimizer_updated:
                    scheduler.step()
                elif rank == 0:
                    reason = "" if finite_norm else f" (non-finite grad norm={float(gradient_norm)})"
                    print(
                        f"AMP skipped update at epoch {epoch + 1}, batch {batch_index + 1}{reason}; "
                        f"scale {previous_scale:g} -> {scaler.get_scale():g}", flush=True
                    )
                optimizer.zero_grad(set_to_none=True)
                total_steps += 1
                logger.training(total_steps, lr=optimizer.param_groups[0]["lr"], epoch=epoch + 1,
                                grad_norm=gradient_norm, optimizer_updated=optimizer_updated,
                                amp_scale=scaler.get_scale(), microbatches=window_size)
                if total_steps % args.log_every == 0 or batch_index + 1 == batch_limit:
                    if dist.is_initialized():
                        dist.all_reduce(recent, op=dist.ReduceOp.SUM)
                    means = (recent / (recent_batches * world_size)).tolist()
                    if rank == 0:
                        components = dict(zip(names[1:], means[1:]))
                        logger.training(total_steps, loss=means[0],
                                        components={name: components[name] for name in tracking_names},
                                        metrics={name: components[name] for name in names[1 + len(tracking_names):]})
                        record = {
                            "epoch": epoch + 1, "step": total_steps,
                            "loss_recent": means[0],
                            "components_recent": dict(zip(names[1:], means[1:])),
                            "lr": optimizer.param_groups[0]["lr"],
                        }
                        with (output_dir / "train_metrics.jsonl").open("a") as handle:
                            handle.write(json.dumps(record) + "\n")
                        print(
                            f"epoch={epoch + 1}/{args.epoch_num} step={total_steps} "
                            f"loss={means[0]:.5f} lr={record['lr']:.8g}", flush=True
                        )
                    recent.zero_()
                    recent_batches = 0

        raw_model.eval()
        score = evaluate(raw_model, val_loader, args, device, "fused") if not skip_eval else None
        if rank == 0:
            if score is not None:
                logger.evaluation(score, total_steps, epoch=epoch + 1)
                with (output_dir / "eval_history.jsonl").open("a") as handle:
                    handle.write(json.dumps({"epoch": epoch + 1, "step": total_steps, **score}) + "\n")
            improved = score is not None and score["AJ"] > best_aj
            if improved:
                best_aj = score["AJ"]
            state = {
                "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch + 1, "step": total_steps, "best_aj": best_aj,
            }
            paths = [output_dir / "last.pt"]
            if improved:
                paths.append(output_dir / "best.pt")
            if args.save_every and (epoch + 1) % args.save_every == 0:
                paths.append(output_dir / f"epoch_{epoch + 1:04d}.pt")
            for path in paths:
                temporary = path.with_suffix(path.suffix + ".tmp")
                torch.save(state, temporary)
                os.replace(temporary, path)
            print(f"checkpoint: {paths[0]}", flush=True)
        if dist.is_initialized():
            dist.barrier()
        if max_steps is not None and total_steps >= max_steps:
            break

    if not skip_eval:
        raw_model.eval()
        load_event_checkpoint(raw_model, output_dir / "best.pt", "cpu")
        results = {mode: evaluate(raw_model, val_loader, args, device, mode)
                   for mode in ("rgb", "fused", "zero")}
        if rank == 0:
            for mode, score in results.items():
                logger.evaluation(score, total_steps, mode=f"best/{mode}")
            with (output_dir / "metrics.json").open("w") as handle:
                json.dump(results, handle, indent=2)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/train_frame_event.yaml")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--gpus", nargs="+", type=int, metavar="ID", help="GPU IDs to use, e.g. --gpus 0 1 2 3")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--resume", type=str, help="Full-training checkpoint to resume in its original run directory")
    parser.add_argument("--reset-best", action="store_true", help="Reset best AJ and start a new run directory for changed validation data")
    parser.add_argument("--eval-checkpoint", type=str)
    parser.add_argument("--dist-timeout", type=int, default=3600, metavar="SECONDS",
                        help="Distributed operation timeout in seconds (default: 3600)")
    cli = parser.parse_args()
    if cli.dist_timeout <= 0:
        parser.error("--dist-timeout must be positive")
    if cli.reset_best and not cli.resume:
        parser.error("--reset-best requires --resume")
    if cli.resume:
        if cli.check_data or cli.overfit_one_batch or cli.eval_checkpoint or cli.output_dir:
            parser.error("--resume cannot be combined with --check-data, --overfit-one-batch, "
                         "--eval-checkpoint, or --output-dir")
        resume_path = Path(cli.resume).resolve()
        if not resume_path.is_file():
            parser.error(f"resume checkpoint does not exist: {resume_path}")
        cli.resume = str(resume_path)
    args = load_args_from_yaml(cli.config)
    if cli.output_dir:
        args.output_dir = cli.output_dir
    if cli.resume:
        if not hasattr(args, "epoch_num"):
            parser.error("--resume requires a full-training config with epoch_num")
        if not cli.reset_best:
            args.output_dir = str(Path(cli.resume).parent)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if cli.gpus is not None:
        if any(gpu < 0 for gpu in cli.gpus) or len(set(cli.gpus)) != len(cli.gpus):
            parser.error("--gpus requires distinct, non-negative GPU IDs")
        if len(cli.gpus) > 1 and cli.check_data:
            parser.error("multiple --gpus IDs are not supported with --check-data")
        selected = ",".join(map(str, cli.gpus))
        if os.environ.get("_TRACK_ON_FE_GPU_LAUNCHED") == "1":
            if os.environ.get("CUDA_VISIBLE_DEVICES") != selected or world_size != len(cli.gpus):
                parser.error("GPU launcher environment does not match --gpus")
        else:
            if world_size > 1:
                parser.error("use --gpus with python, or use torchrun without --gpus")
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                    check=True, capture_output=True, text=True,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                parser.error(f"cannot list GPU IDs with nvidia-smi: {exc}")
            available = {int(line.strip()) for line in result.stdout.splitlines() if line.strip()}
            missing = set(cli.gpus) - available
            if missing:
                parser.error(f"GPU IDs {sorted(missing)} are unavailable; available IDs: {sorted(available)}")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = selected
            environment["_TRACK_ON_FE_GPU_LAUNCHED"] = "1"
            print(f"Launching on GPU IDs: {selected}", flush=True)
            command = [sys.executable]
            if len(cli.gpus) > 1:
                command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={len(cli.gpus)}"]
            command += [str(Path(__file__).resolve()), *sys.argv[1:]]
            raise SystemExit(subprocess.call(command, env=environment))
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    if cli.check_data:
        if rank == 0:
            args.output_dir = str(create_run_directory(args.output_dir))
            print(f"run directory: {args.output_dir}", flush=True)
            inspect_data(args)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA GPU")

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(seconds=cli.dist_timeout))
        if rank == 0:
            print(f"Distributed timeout: {cli.dist_timeout}s", flush=True)
    device = torch.device("cuda", local_rank if world_size > 1 else 0)
    if not cli.resume or cli.reset_best:
        args.output_dir = str(create_run_directory(args.output_dir))
    if rank == 0:
        print(f"run directory: {args.output_dir}", flush=True)
        if not cli.resume or cli.reset_best:
            with (Path(args.output_dir) / "run_config.json").open("w") as handle:
                json.dump({"config_path": cli.config, "args": vars(args),
                           "resume": cli.resume, "reset_best": cli.reset_best}, handle, indent=2)
    logger = FrameEventTensorBoard(args, args.output_dir, rank)
    try:
        model = build_model(args, device)
        if cli.eval_checkpoint:
            checkpoint_step = load_event_checkpoint(model, cli.eval_checkpoint, "cpu")
            logger.start(checkpoint_step or 0)
        else:
            train_loader = make_loader(args, training=True, rank=rank, world_size=world_size)
            if world_size > 1:
                model = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
            if hasattr(args, "epoch_num") and not cli.overfit_one_batch:
                val_loader = make_loader(args, training=False, rank=rank, world_size=world_size) if not cli.skip_eval else None
                train_full(model, train_loader, val_loader, args, device, rank, logger,
                           max_steps=cli.max_steps, skip_eval=cli.skip_eval, resume_path=cli.resume,
                           reset_best=cli.reset_best)
                return
            steps = cli.max_steps if cli.max_steps is not None else (
                args.overfit_steps if cli.overfit_one_batch else args.max_steps
            )
            if steps < 1:
                raise ValueError("Training steps must be positive")
            train(model, train_loader, args, device, steps, cli.overfit_one_batch, logger, rank=rank)
            if world_size > 1:
                model = model.module
            if rank == 0:
                output = Path(args.output_dir)
                output.mkdir(parents=True, exist_ok=True)
                path = output / ("overfit.pt" if cli.overfit_one_batch else "frame_event_last.pt")
                torch.save({"model": model.state_dict(), "step": steps}, path)
                print(f"checkpoint: {path}")

        if not cli.overfit_one_batch and not cli.skip_eval:
            model.eval()
            val_loader = make_loader(args, training=False, rank=rank, world_size=world_size)
            results = {
                mode: evaluate(model, val_loader, args, device, mode)
                for mode in ("rgb", "fused", "zero")
            }
            if rank == 0:
                for mode, score in results.items():
                    logger.evaluation(score, mode=mode)
                with (Path(args.output_dir) / "metrics.json").open("w") as handle:
                    json.dump(results, handle, indent=2)

        if dist.is_initialized():
            dist.barrier()
    finally:
        logger.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
