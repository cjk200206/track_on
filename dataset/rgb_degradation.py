"""Clip-consistent color changes and sparse arrival-only RGB degradation."""

import cv2
import numpy as np

from dataset.real_world_dataset import (
    _apply_brightness_contrast, _apply_gamma, _apply_saturation, _apply_hue,
    _apply_grayscale_blend, _apply_motion_blur,
)


_SRGB_VALUES = np.arange(256, dtype=np.float32) / 255.0
_SRGB_TO_LINEAR = np.where(_SRGB_VALUES <= 0.04045, _SRGB_VALUES / 12.92,
                           ((_SRGB_VALUES + 0.055) / 1.055) ** 2.4)
_COLOR_TRANSFORMS = {_apply_brightness_contrast, _apply_gamma, _apply_saturation,
                     _apply_hue, _apply_grayscale_blend}


def linear_mean(images):
    linear = np.mean([_SRGB_TO_LINEAR[image] for image in images], axis=0)
    return 255.0 * np.where(linear <= 0.0031308, 12.92 * linear,
                            1.055 * linear ** (1 / 2.4) - 0.055).clip(0, 1)


class RGBDegradation:
    """A sample-local plan; decoded RGB stays untouched for the teacher."""

    def __init__(self, config, arrivals, transforms, rng):
        self.rng = rng
        self.align_teacher_color = config.get("align_teacher_color", False)
        self.overexp_local_prob = float(config.get("overexp_local_prob", 0.5))
        if not 0 <= self.overexp_local_prob <= 1:
            raise ValueError("overexp_local_prob must be between 0 and 1")
        weights = config.get("kind_weights")
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any() or not weights.any():
                raise ValueError("kind_weights must contain three finite nonnegative weights with a positive sum")
            weights = weights / weights.max()
            weights /= weights.sum()
        self.transforms = [(fn, args) for fn, args in transforms if fn in _COLOR_TRANSFORMS]
        self.hard = {}
        steps = np.flatnonzero(arrivals)[1:]
        if len(steps) and rng.random() < config.get("hard_degrade_clip_prob", 0.7):
            count = max(1, round(len(steps) * rng.uniform(0.3, 0.4)))
            selected = set()
            while len(selected) < count:
                start = int(rng.choice(len(steps)))
                selected.update(range(start, min(start + int(rng.choice((1, 2, 3))), len(steps))))
            for index in sorted(selected)[:count]:
                self.hard[int(steps[index])] = int(rng.choice(3) if weights is None else rng.choice(3, p=weights))

    def is_hard_degraded(self, step: int) -> bool:
        return bool(step != 0 and int(step) in self.hard)

    def _color(self, image):
        image = np.clip(image, 0, 255)
        for transform, parameters in self.transforms:
            image = transform(image, *parameters)
        return image

    def apply_color(self, rgb):
        return self._color(rgb.astype(np.float32)).clip(0, 255).astype(np.uint8)

    def __call__(self, rgb, step, read_previous=None):
        rng = self.rng
        kind = None if step == 0 else self.hard.get(step)
        image = rgb.astype(np.float32, copy=True)
        if kind == 0:
            if read_previous is not None:
                count = int(rng.choice((2, 3)))
                images = [rgb, *(read_previous(offset) for offset in range(1, count))]
                image = linear_mean(images)
            if read_previous is None or rng.random() < 0.5:
                image = _apply_motion_blur(image, int(rng.choice((11, 15, 19, 25))), rng.uniform(0, 360))
        image = self._color(image)
        if kind == 1:
            exposed = np.clip(image * rng.uniform(2.5, 5.0) + rng.uniform(30, 80), 0, 255)
            if rng.random() < self.overexp_local_prob:
                height, width = image.shape[:2]
                mask = np.zeros((height, width), dtype=np.float32)
                for _ in range(int(rng.choice((1, 2)))):
                    center = (int(rng.uniform(0, width)), int(rng.uniform(0, height)))
                    axes = (max(1, int(rng.uniform(0.1, 0.35) * width)),
                            max(1, int(rng.uniform(0.1, 0.35) * height)))
                    cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
                mask = cv2.GaussianBlur(mask, (0, 0), max(1, min(height, width) * 0.02))[..., None]
                image = image * (1 - mask) + exposed * mask
            else:
                image = exposed
        elif kind == 2:
            image = image * rng.uniform(0.15, 0.4)
            image += rng.normal(0, rng.uniform(10, 25), image.shape).astype(np.float32)
        return np.clip(image, 0, 255).astype(np.uint8)
