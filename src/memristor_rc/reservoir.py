from __future__ import annotations

import numpy as np

from .devices import ReservoirDevice, add_read_noise


def extract_states(series: np.ndarray, mask: np.ndarray, device: ReservoirDevice, rng) -> np.ndarray:
    n_samples, length = series.shape
    reservoir_size = mask.shape[1]
    states = np.zeros((n_samples, reservoir_size * 3), dtype=np.float64)

    for i in range(n_samples):
        trace = np.zeros((length, reservoir_size), dtype=np.float64)
        state = np.zeros(reservoir_size, dtype=np.float64)
        for t in range(length):
            drive = device.input_gain * series[i, t] * mask[t]
            nonlinear = np.tanh(drive + device.recurrent_gain * state)
            state = device.memory_decay * state + (1.0 - device.memory_decay) * nonlinear
            trace[t] = state
        states[i] = np.concatenate([trace[-1], trace.mean(axis=0), trace.std(axis=0)])

    return add_read_noise(states, device, rng)


def trace_states(sample: np.ndarray, mask: np.ndarray, device: ReservoirDevice, rng) -> np.ndarray:
    trace = np.zeros((len(sample), mask.shape[1]), dtype=np.float64)
    state = np.zeros(mask.shape[1], dtype=np.float64)
    for t, value in enumerate(sample):
        drive = device.input_gain * value * mask[t]
        nonlinear = np.tanh(drive + device.recurrent_gain * state)
        state = device.memory_decay * state + (1.0 - device.memory_decay) * nonlinear
        trace[t] = state
    return add_read_noise(trace, device, rng)


def fit_ridge_readout(states: np.ndarray, labels: np.ndarray, n_classes: int, alpha: float = 1e-2) -> np.ndarray:
    x = np.c_[states, np.ones(states.shape[0])]
    y = np.eye(n_classes)[labels]
    reg = alpha * np.eye(x.shape[1])
    reg[-1, -1] = 0.0
    return np.linalg.solve(x.T @ x + reg, x.T @ y)


def predict(states: np.ndarray, weights: np.ndarray) -> np.ndarray:
    x = np.c_[states, np.ones(states.shape[0])]
    return np.argmax(x @ weights, axis=1)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))
