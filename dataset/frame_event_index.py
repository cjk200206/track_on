"""Reusable startup indices; only rank zero reads or updates the cache."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

from dataset import event_kubric_rgb, frame_event_real


def _stamp(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _cached_index(directory, label, config, manifest, module, build, rebuild):
    started = perf_counter()
    config = {**config, "version": 2, "code": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    path = Path(directory) / f"{label}_{key}.json"
    if not rebuild:
        try:
            cached = json.loads(path.read_text())
            if cached["signature"] == manifest:
                print(f"{label}: index cache hit ({perf_counter() - started:.2f}s): {path}", flush=True)
                return cached["index"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    print(f"{label}: rebuilding index", flush=True)
    index = build()
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump({"signature": manifest, "index": index}, handle, separators=(",", ":"))
        os.replace(temporary, path)
    except OSError as error:
        print(f"{label}: could not save index cache: {error}", flush=True)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"{label}: index built ({perf_counter() - started:.2f}s): {path}", flush=True)
    return index


def load_real_index(args, sequences, directory, rebuild=False):
    started = perf_counter()
    print(f"{args.name}: checking index inputs", flush=True)
    fields = ("name", "dataset", "root", "label_root", "event_roots", "rgb_directory",
              "T", "N", "input_size", "min_visible_fraction")
    config = {name: getattr(args, name) for name in fields}
    config.update(warmup_steps=getattr(args, "warmup_steps", 0),
                  warmup_fallback=getattr(args, "warmup_fallback", True),
                  min_query_points=getattr(args, "min_query_points", args.N), sequences=sequences)
    manifest = []
    for name in sequences:
        sequence = Path(args.root) / name
        images = sequence / args.rgb_directory
        with os.scandir(images) as entries:
            filenames = sorted(entry.name for entry in entries if entry.name.endswith(".png"))
        manifest.append([_stamp(images), filenames])
        if args.dataset == "dsec":
            manifest.append(_stamp(sequence / "images/exposure_timestamps_left.txt"))
        for root in args.event_roots.values():
            manifest.append(_stamp(Path(root) / f"{name}.h5"))
        labels = Path(args.label_root) / name
        manifest.append(_stamp(labels))
        manifest.extend(_stamp(path) for path in sorted(labels.glob("*.npz")))
    print(f"{args.name}: input metadata checked ({perf_counter() - started:.2f}s)", flush=True)
    records, summary = _cached_index(
        directory, args.name, config, manifest, frame_event_real,
        lambda: frame_event_real.build_real_index(args, sequences), rebuild,
    )
    return records, summary


def load_synthetic_index(args, directory, rebuild=False):
    config = {"root": args.event_kubric_root, "sources": args.event_kubric_sources,
              "split_seed": args.split_seed}
    manifest = []
    for source in args.event_kubric_sources:
        root = Path(args.event_kubric_root) / source["name"]
        with os.scandir(root) as entries:
            members = sorted([entry.name, entry.inode()] for entry in entries if entry.is_dir())
        manifest.append([_stamp(root), members])

    def build():
        paths, _, groups, weights = event_kubric_rgb.build_sources(args)
        return {"paths": [str(path.resolve()) for path in paths],
                "group_ids": groups, "group_weights": weights}

    return _cached_index(directory, "synthetic", config, manifest, event_kubric_rgb, build, rebuild)
