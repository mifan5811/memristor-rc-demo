from __future__ import annotations

import numpy as np


MASK_LEVEL_OPTIONS = (2, 3, 4, 8)


def label_for_levels(levels: int) -> str:
    labels = {
        2: "binary",
        3: "ternary",
        4: "4-level",
        8: "8-level",
    }
    if levels not in labels:
        raise ValueError(f"Unsupported mask level count: {levels}")
    return labels[levels]


def conductance_levels(levels: int) -> np.ndarray:
    if levels == 2:
        return np.array([-1.0, 1.0])
    if levels == 3:
        return np.array([-1.0, 0.0, 1.0])
    if levels in (4, 8):
        return np.linspace(-1.0, 1.0, levels)
    raise ValueError(f"Unsupported mask level count: {levels}")


def make_temporal_mask(levels: int, length: int, reservoir_size: int, rng) -> np.ndarray:
    values = conductance_levels(levels)
    return rng.choice(values, size=(length, reservoir_size)).astype(np.float64)


def apply_nonvolatile_mask_noise(mask: np.ndarray, mask_noise: float, rng) -> np.ndarray:
    if mask_noise <= 0:
        return mask.copy()
    noisy = mask + rng.normal(0.0, mask_noise, size=mask.shape)
    return np.clip(noisy, -1.15, 1.15)

