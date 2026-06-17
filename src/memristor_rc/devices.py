from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReservoirDevice:
    mask_noise: float = 0.03
    read_noise: float = 0.01
    memory_decay: float = 0.72
    input_gain: float = 1.35
    recurrent_gain: float = 0.35


def add_read_noise(states: np.ndarray, device: ReservoirDevice, rng) -> np.ndarray:
    if device.read_noise <= 0:
        return states
    return states + rng.normal(0.0, device.read_noise, size=states.shape)

