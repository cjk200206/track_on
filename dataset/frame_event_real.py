"""Real Frame-Event clips with cached events and offline first-frame queries."""

from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.real_world_dataset import (
    _apply_brightness_contrast, _apply_gamma, _apply_saturation, _apply_hue,
    _apply_grayscale_blend, _apply_gaussian_noise, _apply_gaussian_blur,
    _apply_motion_blur, _apply_jpeg_compress,
)
from dataset.rgb_degradation import RGBDegradation, _SRGB_TO_LINEAR


def read_temporal_blur(path, rgb, frames, size):
    """Integrate past native RGB with four flow-interpolated samples per interval."""
    index = int(path.stem)
    count = min(frames, index + 1)
    if count == 1:
        return cv2.resize(rgb, size)
    grid = np.stack(np.meshgrid(np.arange(size[0]), np.arange(size[1])), axis=-1).astype(np.float32)
    total = np.zeros((*size[::-1], 3), dtype=np.float32)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    previous = previous_gray = None
    for frame in range(index - count + 1, index + 1):
        frame_path = path.with_name(f"{frame:0{len(path.stem)}d}{path.suffix}")
        image = rgb if frame == index else cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if image is None or image.shape != rgb.shape:
            raise ValueError(f"Unreadable RGB or changed image size: {frame_path}")
        if frame != index:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        linear = cv2.resize(_SRGB_TO_LINEAR[image], size)
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), size)
        if previous is not None:
            forward = flow.calc(previous_gray, gray, None)
            backward = flow.calc(gray, previous_gray, None)
            # Midpoint quadrature in time; both endpoint views fill the moving image.
            for alpha in (0.125, 0.375, 0.625, 0.875):
                left = cv2.remap(previous, grid - alpha * forward, None, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT101)
                right = cv2.remap(linear, grid - (1 - alpha) * backward, None, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT101)
                total += (1 - alpha) * left + alpha * right
        previous, previous_gray = linear, gray
    linear = total / (4 * (count - 1))
    return 255.0 * np.where(linear <= 0.0031308, 12.92 * linear,
                            1.055 * linear ** (1.0 / 2.4) - 0.055).clip(0.0, 1.0)


def real_source_args(args, source):
    """Normalize single-frequency and probability-sampled real sources once."""
    kind = source["dataset"].lower()
    if kind not in ("erf", "dsec"):
        raise ValueError(f"Unknown real dataset: {kind}")
    options = {**vars(args), **source, "dataset": kind,
               "rgb_directory": "processed_images" if kind == "erf" else "images/left/distorted"}
    weights = source.get("event_stride_weights")
    options["stride_weights"] = {int(key): float(value) for key, value in (
        weights if weights is not None else {options["event_native_stride"]: 1.0}).items()}
    interval = options["rgb_native_interval"]
    if (not options["stride_weights"] or not isinstance(interval, int) or interval < 1
            or any(stride < 1 or interval % stride or not math.isfinite(weight) or weight <= 0
                   for stride, weight in options["stride_weights"].items())):
        raise ValueError(f"{source['name']}: invalid event frequencies or weights")
    if kind == "dsec" and set(options["stride_weights"]) != {1}:
        raise ValueError("DSEC uses native stride-1 event windows; change only the RGB interval")
    options["event_roots"] = {
        stride: str(Path(options["event_root"]) / f"stride_{stride}") if weights is not None else options["event_root"]
        for stride in options["stride_weights"]
    }
    return SimpleNamespace(**options)


def sample_photometric_augmentation():
    """Track-On-R RGB defaults; sample once per clip and reuse at RGB arrivals.

    These are the published real-world loader's probabilities and strengths.
    Its extra Gamma/noise/motion-blur operations are included; geometry and
    verifier-only trajectory perturbations are not applied here.
    """
    transforms = []
    if np.random.rand() < 0.7:
        transforms.append((_apply_brightness_contrast, (np.random.uniform(0.8, 1.25),
                                                       np.random.uniform(-32.0, 32.0))))
    if np.random.rand() < 0.5:
        transforms.append((_apply_gamma, (np.random.uniform(0.8, 1.25),)))
    if np.random.rand() < 0.6:
        transforms.append((_apply_saturation, (np.random.uniform(0.7, 1.4),)))
    if np.random.rand() < 0.4:
        transforms.append((_apply_hue, (np.random.uniform(-10.0, 10.0),)))
    if np.random.rand() < 0.15:
        transforms.append((_apply_grayscale_blend, (np.random.uniform(0.1, 0.4),)))
    if np.random.rand() < 0.3:
        transforms.append((_apply_gaussian_noise, (np.random.uniform(2.0, 8.0),)))
    if np.random.rand() < 0.25:
        transforms.append((_apply_gaussian_blur, (int(np.random.choice((3, 5))),
                                                 np.random.uniform(0.2, 1.0))))
    if np.random.rand() < 0.2:
        transforms.append((_apply_motion_blur, (int(np.random.choice((5, 7, 9))),
                                               np.random.uniform(0.0, 360.0))))
    if np.random.rand() < 0.3:
        transforms.append((_apply_jpeg_compress, (int(np.random.randint(40, 91)),)))
    return transforms


def apply_photometric_augmentation(rgb, transforms):
    """Apply one clip's transforms to a new RGB; noise is sampled per arrival."""
    image = rgb.astype(np.float32, copy=True)
    for transform, parameters in transforms:
        if transform is _apply_jpeg_compress:
            # The OpenCV JPEG helper takes BGR and returns RGB.
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = transform(image, *parameters)
    return image


def matching_rows(available, requested, source):
    rows = np.searchsorted(available, requested)
    if (np.any(np.diff(available) <= 0) or np.any(rows >= len(available))
            or not np.array_equal(available[rows], requested)):
        raise ValueError(f"Missing or unordered native frame indices: {source}")
    return rows


def resize_labels(tracks, queries, valid, original_size, input_size):
    """Use the same pixel-center convention as teacher generation and OpenCV."""
    scale = np.asarray(input_size[::-1], dtype=np.float32) / original_size[::-1]
    tracks = ((tracks + 0.5) * scale - 0.5).astype(np.float32)
    queries = queries.copy()
    queries[:, 1:] = (queries[:, 1:] + 0.5) * scale - 0.5
    height, width = input_size
    valid = (valid & np.isfinite(tracks).all(-1)
             & (tracks[..., 0] >= 0) & (tracks[..., 0] < width)
             & (tracks[..., 1] >= 0) & (tracks[..., 1] < height))
    return tracks, queries, valid


def read_event_index(args, sequence, images, stride, exposures):
    path = Path(args.event_roots[stride]) / f"{sequence.name}.h5"
    with h5py.File(path, "r") as cache:
        indices = cache["frame_indices"][:]
        times = cache["timestamps_us"][:]
        size = tuple(int(value) for value in cache.attrs["image_size"])
        if (Path(cache.attrs["source"]).resolve() != sequence.resolve()
                or int(cache.attrs["native_rgb_stride"]) != stride
                or not np.array_equal(indices, np.arange(0, len(images), stride))
                or cache["time_surface"].shape != (len(indices), *size, 10)
                or cache["time_surface"].dtype != np.float32
                or times.shape != indices.shape or np.any(np.diff(times) <= 0)
                or int(cache.attrs["n_bins"]) != 5
                or str(cache.attrs["channel_order"]) != "bin0_p0,bin0_p1,...,bin4_p0,bin4_p1"):
            raise ValueError(f"Incompatible event cache: {path}")
        if exposures is not None:
            midpoints = exposures[:, 0] + (exposures[:, 1] - exposures[:, 0]) // 2
            if (size != (480, 640) or not np.array_equal(times, midpoints)
                    or not np.array_equal(cache["exposure_timestamps_us"][:], exposures)
                    or cache.attrs["rgb_directory"] != args.rgb_directory
                    or bool(cache.attrs["rgb_timestamps_estimated"])):
                raise ValueError(f"DSEC exposure/coordinate metadata mismatch: {path}")
    return indices, times, size


def build_real_index(args, sequences):
    """Choose warm or cold training and eligible points independently per frequency."""
    missing = [f"stride_{stride}/{name}" for stride, root in args.event_roots.items()
               for name in sequences if not (Path(root) / f"{name}.h5").is_file()]
    if missing:
        raise FileNotFoundError(f"{args.name}: {len(missing)} event caches missing; "
                                f"finish conversion first (e.g. {', '.join(missing[:5])})")
    records, summary = [], []
    warmup = getattr(args, "warmup_steps", 0)
    modes = [warmup, 0] if warmup and getattr(args, "warmup_fallback", True) else [warmup]
    # Preserve full pools for old configs; explicit null opts into half-size pools.
    min_points = getattr(args, "min_query_points", args.N)
    min_points = math.ceil(args.N / 2) if min_points is None else min_points
    if not isinstance(min_points, int) or not 1 <= min_points <= args.N:
        raise ValueError("min_query_points must be an integer between 1 and N")
    for name in sequences:
        sequence = Path(args.root) / name
        images = sorted((sequence / args.rgb_directory).glob("*.png"))
        if not images or [int(path.stem) for path in images] != list(range(len(images))):
            raise ValueError(f"Expected consecutive RGB filenames starting at zero: {sequence}")
        exposures = None
        if args.dataset == "dsec":
            exposures = np.loadtxt(sequence / "images/exposure_timestamps_left.txt", delimiter=",",
                                   comments="#", dtype=np.int64, ndmin=2)
            if exposures.shape != (len(images), 2) or np.any(exposures[:, 1] <= exposures[:, 0]):
                raise ValueError(f"Invalid DSEC exposure table: {sequence}")
        caches = {stride: read_event_index(args, sequence, images, stride, exposures)
                  for stride in args.stride_weights}
        sizes = {entry[2] for entry in caches.values()}
        if len(sizes) != 1:
            raise ValueError(f"Event frequencies disagree on image size: {sequence}")
        size = sizes.pop()
        labels = sorted((Path(args.label_root) / name).glob("*.npz"))
        if not labels:
            raise FileNotFoundError(f"No pseudo labels for {name}: {args.label_root}")
        kept = 0
        mode_counts = {str(stride): {"warmup": 0, "cold": 0} for stride in caches}
        for path in labels:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(data["metadata"].item())
                native = data["frame_indices"]
                tracks, visible = data["tracks"], data["pseudo_visibility"]
                valid, queries = data["label_valid"], data["queries"]
                if (metadata["schema_version"] != 1
                        or Path(metadata["sequence"]).resolve() != sequence.resolve()
                        or tuple(metadata["original_size"]) != size
                        or tracks.shape != (len(native), len(queries), 2)
                        or visible.shape != tracks.shape[:2] or valid.shape != visible.shape
                        or queries.shape != (tracks.shape[1], 3)
                        or np.any(queries[:, 0] != 0)
                        or visible.dtype != np.bool_ or valid.dtype != np.bool_
                        or native[0] != metadata["start_frame"]
                        or not np.array_equal(tracks[0], queries[:, 1:])):
                    raise ValueError(f"Incompatible first-frame pseudo labels: {path}")
                frequencies = {}
                for stride, (indices, times, _) in caches.items():
                    for prefix in modes:
                        requested = native[0] + np.arange(prefix + args.T) * stride
                        if requested[-1] > native[-1] or requested[-1] > indices[-1]:
                            continue
                        label_rows = matching_rows(native, requested, path)
                        event_rows = matching_rows(indices, requested, args.event_roots[stride])
                        if not np.array_equal(data["timestamps_us"][label_rows], times[event_rows]):
                            raise ValueError(f"Pseudo-label/event timestamp mismatch: {path}, stride={stride}")
                        if exposures is not None:
                            if (metadata["dataset"] != "DSEC" or metadata["rgb_directory"] != args.rgb_directory
                                    or metadata["rgb_timestamps_estimated"]
                                    or not np.array_equal(data["exposure_timestamps_us"][label_rows], exposures[requested])
                                    or np.any(np.diff(times[event_rows]) > 75000)):
                                raise ValueError(f"DSEC label exposure metadata or continuity mismatch: {path}")
                        _, _, scaled_valid = resize_labels(
                            tracks[label_rows], queries, valid[label_rows], size, tuple(args.input_size),
                        )
                        usable = scaled_valid & visible[label_rows]
                        supervised = usable[prefix if prefix else 1:]
                        required_steps = math.ceil(len(supervised) * args.min_visible_fraction)
                        points = np.flatnonzero(usable[0] & (supervised.sum(0) >= required_steps))
                        if len(points) < min_points:
                            continue
                        frequencies[str(stride)] = {
                            "warmup_steps": prefix, "points": points.tolist(),
                            "label_rows": label_rows.tolist(), "event_rows": event_rows.tolist(),
                            "frame_indices": requested.tolist(), "timestamps_us": times[event_rows].tolist(),
                            "rgb_files": [images[int(frame)].name for frame in requested],
                        }
                        mode_counts[str(stride)]["warmup" if prefix else "cold"] += 1
                        break
                if not frequencies:
                    continue
                record = {"sequence": name, "label": str(path), "image_size": list(size), "frequencies": frequencies}
                records.append(record)
                kept += 1
        summary.append({"sequence": name, "candidates": len(labels), "kept": kept,
                        "rejected": len(labels) - kept, "modes": mode_counts})
    return records, summary


class FrameEventReal(Dataset):
    """Fixed geometry and query origin, with training-only RGB augmentation.

    Photometric augmentation defaults to enabled for training. Set
    args.photometric_augmentation=False for the unaugmented control. Validation
    always uses clean RGB. Events, queries and label masks are unaffected.
    """

    def __init__(self, args, records, training, source_id=None, event_stride=None):
        self.args = args
        self.records = records
        self.training = training
        self.source_id = source_id
        self.strides = tuple(args.stride_weights)
        self.event_stride = event_stride
        self.photometric_augmentation = training and getattr(args, "photometric_augmentation", True)
        self.feature_distill = training and getattr(args, "feature_distill", {}).get("enabled", False)
        self.rgb_degradation = getattr(args, "rgb_degradation", {}) if training else {}
        self.temporal_blur = (getattr(args, "temporal_blur", {})
                              if self.photometric_augmentation and args.dataset == "erf" else {})
        if self.temporal_blur:
            probability = self.temporal_blur.get("probability", 0.0)
            frames = self.temporal_blur.get("frames", (3, 5, 7))
            if not 0 <= probability <= 1 or not frames or any(not isinstance(n, int) or n < 2 for n in frames):
                raise ValueError("temporal_blur needs probability in [0, 1] and frame counts >= 2")
        if not records:
            raise ValueError("No real clips survive trajectory screening")

    def __len__(self):
        return len(self.records)

    def for_stride(self, stride):
        if stride not in self.strides:
            raise ValueError(f"Unknown event stride: {stride}")
        view = copy.copy(self)
        view.event_stride = stride
        view.records = [record for record in self.records if str(stride) in record["frequencies"]]
        return view

    def __getitem__(self, index):
        args, record = self.args, self.records[index]
        rng = np.random if self.training else np.random.default_rng(args.seed + index)
        stride = self.event_stride
        if stride is None:
            available = [stride for stride in self.strides if str(stride) in record["frequencies"]]
            weights = np.asarray([args.stride_weights[stride] for stride in available], dtype=np.float64)
            stride = int(rng.choice(available, p=weights / weights.sum())) if self.training else available[0]
        timing = record["frequencies"][str(stride)]
        candidates = timing["points"]
        points = rng.choice(candidates, min(args.N, len(candidates)), replace=False)
        if len(points) < args.N:
            points = np.concatenate((points, rng.choice(candidates, args.N - len(points), replace=True)))
            rng.shuffle(points)
        rows = timing["label_rows"]
        with np.load(record["label"], allow_pickle=False) as data:
            tracks = data["tracks"][rows][:, points]
            visibility = data["pseudo_visibility"][rows][:, points]
            valid = data["label_valid"][rows][:, points]
            queries = data["queries"][points]
        tracks, queries, valid = resize_labels(
            tracks, queries, valid, tuple(record["image_size"]), tuple(args.input_size),
        )
        # Invalid labels remain absent supervision, including for uncertainty.
        tracks = np.where(valid[..., None], tracks, 0).astype(np.float32)
        height, width = args.input_size
        length = len(rows)
        rgb_only = getattr(args, "event_channels", 10) == 0
        rgb_degraded = np.zeros(length, dtype=np.bool_)
        video = np.empty((length, 3, height, width), dtype=np.float32)
        events = np.empty((length, 0 if rgb_only else 10, height, width), dtype=np.float32)
        if not rgb_only:
            events[0] = 0  # Discard events before this clip's RGB/query initialization.
        drop_weights = getattr(args, "rgb_drop_stride_weights", None) if self.training else None
        drop = 1
        if drop_weights and not rgb_only:
            weights = np.asarray(list(drop_weights.values()), dtype=np.float64)
            drop = int(rng.choice(list(drop_weights), p=weights / weights.sum()))
        new_rgb = (np.ones(length, dtype=np.bool_) if rgb_only
                   else np.arange(length) % (args.rgb_native_interval // stride * drop) == 0)
        sequence = Path(args.root) / record["sequence"] / args.rgb_directory
        event_path = Path(args.event_roots[stride]) / f"{record['sequence']}.h5"
        transforms = sample_photometric_augmentation() if self.photometric_augmentation else ()
        degradation = (RGBDegradation(self.rgb_degradation, new_rgb, transforms, rng)
                       if self.rgb_degradation else None)
        decoded = {}

        def read_rgb(path):
            if path not in decoded:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != tuple(record["image_size"]):
                    raise ValueError(f"Unreadable RGB or changed image size: {path}")
                decoded[path] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return decoded[path]

        teacher_frames = []
        blur_frames = 1
        probability = self.temporal_blur.get("probability", 0.0)
        if probability > 0 and rng.random() < probability:
            blur_frames = int(rng.choice(self.temporal_blur.get("frames", (3, 5, 7))))
            transforms = [(transform, parameters) for transform, parameters in transforms
                          if transform not in (_apply_gaussian_blur, _apply_motion_blur)]
        with (nullcontext() if rgb_only else h5py.File(event_path, "r")) as cache:
            for step, event_row in enumerate(timing["event_rows"]):
                need_teacher = self.feature_distill and step >= timing["warmup_steps"]
                raw_rgb = None
                if need_teacher or new_rgb[step]:
                    path = sequence / timing["rgb_files"][step]
                    raw_rgb = read_rgb(path)
                if need_teacher:
                    clean = cv2.resize(raw_rgb, (width, height))
                    if degradation is not None and degradation.align_teacher_color:
                        clean = degradation.apply_color(clean)
                    teacher_frames.append(clean.transpose(2, 0, 1))
                if new_rgb[step]:
                    rgb_degraded[step] = ((degradation is not None and degradation.is_hard_degraded(step))
                                          or (blur_frames > 1 and step > 0))
                    # Skip temporal blur at query initialization; held RGB is reused on event steps.
                    rgb = (read_temporal_blur(path, raw_rgb, blur_frames, (width, height))
                           if blur_frames > 1 and step else cv2.resize(raw_rgb, (width, height)))
                    # Augment each arrival once; held RGB includes the same noise realization.
                    if degradation is not None:
                        def previous(offset):
                            frame = max(0, int(path.stem) - offset)
                            past = path.with_name(f"{frame:0{len(path.stem)}d}{path.suffix}")
                            return cv2.resize(read_rgb(past), (width, height))
                        rgb = degradation(rgb, step, previous if args.dataset == "erf" else None)
                    elif self.photometric_augmentation:
                        rgb = apply_photometric_augmentation(rgb, transforms)
                video[step] = rgb.transpose(2, 0, 1)
                if step and not rgb_only:
                    # Read and resize one original-resolution surface at a time.
                    surface = cv2.resize(cache["time_surface"][event_row], (width, height))
                    events[step] = surface.transpose(2, 0, 1)
        sample = {
            "warmup_steps": torch.tensor(timing["warmup_steps"]),
            "video": torch.from_numpy(video), "events": torch.from_numpy(events),
            "tracks": torch.from_numpy(tracks), "queries": torch.from_numpy(queries),
            "visibility": torch.from_numpy(visibility.copy()), "label_valid": torch.from_numpy(valid),
            "img_ifnew": torch.from_numpy(new_rgb), "rgb_degraded": torch.from_numpy(rgb_degraded),
            "frame_indices": torch.tensor(timing["frame_indices"]),
            "timestamps_us": torch.tensor(timing["timestamps_us"]),
        }
        if self.feature_distill:
            sample["teacher_video"] = torch.from_numpy(np.stack(teacher_frames)).float()
        if len(self.strides) > 1:
            sample["event_stride"] = torch.tensor(stride)
        if self.source_id is not None:
            sample["source_id"] = torch.tensor(self.source_id)
        return sample
