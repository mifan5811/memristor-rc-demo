from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .datasets import make_dataset
from .devices import ReservoirDevice
from .masks import MASK_LEVEL_OPTIONS, apply_nonvolatile_mask_noise, label_for_levels, make_temporal_mask
from .reservoir import accuracy, extract_states, fit_ridge_readout, predict, trace_states


@dataclass(frozen=True)
class SweepConfig:
    kind: str
    task_name: str = "mitbih208"
    reservoir_size: int = 64
    seed: int = 7


def run_demo(
    task_name: str = "mitbih208",
    mask_levels: int = 8,
    reservoir_size: int = 64,
    seed: int = 7,
    mask_noise: float = 0.03,
    read_noise: float = 0.01,
    memory_decay: float = 0.72,
) -> dict:
    rng = np.random.default_rng(seed)
    dataset = make_dataset(task_name, seed=seed)
    ideal_mask = make_temporal_mask(mask_levels, dataset.x_train.shape[1], reservoir_size, rng)
    mask = apply_nonvolatile_mask_noise(ideal_mask, mask_noise, rng)
    device = ReservoirDevice(mask_noise=mask_noise, read_noise=read_noise, memory_decay=memory_decay)

    train_states = extract_states(dataset.x_train, mask, device, rng)
    test_states = extract_states(dataset.x_test, mask, device, rng)
    weights = fit_ridge_readout(train_states, dataset.y_train, len(dataset.class_names))
    y_pred = predict(test_states, weights)

    trace_rng = np.random.default_rng(seed + 101)
    sample_state = trace_states(dataset.x_test[0], mask, device, trace_rng)
    acc = accuracy(dataset.y_test, y_pred)

    return {
        "task_name": task_name,
        "dataset_name": dataset.name,
        "dataset_source": dataset.source,
        "dataset_notes": dataset.notes,
        "is_public_real_data": dataset.is_public_real_data,
        "n_train": int(dataset.x_train.shape[0]),
        "n_test": int(dataset.x_test.shape[0]),
        "mask_levels": mask_levels,
        "mask_label": label_for_levels(mask_levels),
        "reservoir_size": reservoir_size,
        "accuracy": acc,
        "confusion_matrix": _confusion_matrix(dataset.y_test, y_pred, len(dataset.class_names)),
        "class_names": dataset.class_names,
        "sample_series": dataset.x_test[0],
        "sample_label": dataset.class_names[int(dataset.y_test[0])],
        "sample_state": sample_state[:, : min(48, reservoir_size)],
        "mask_preview": mask[: min(64, mask.shape[0]), : min(48, mask.shape[1])],
        "device": device,
    }


def build_default_sweeps() -> list[SweepConfig]:
    return [
        SweepConfig("mask_levels", task_name="mitbih208", reservoir_size=64, seed=7),
        SweepConfig("read_noise", task_name="mitbih208", reservoir_size=64, seed=7),
        SweepConfig("reservoir_size", task_name="mitbih208", reservoir_size=64, seed=7),
    ]


def run_sweeps(configs: list[SweepConfig]) -> pd.DataFrame:
    rows = []
    for config in configs:
        if config.kind == "mask_levels":
            for levels in MASK_LEVEL_OPTIONS:
                result = run_demo(
                    task_name=config.task_name,
                    mask_levels=levels,
                    reservoir_size=config.reservoir_size,
                    seed=config.seed,
                    mask_noise=0.03,
                    read_noise=0.01,
                    memory_decay=0.72,
                )
                rows.append(_row(config.kind, result["mask_label"], result))
        elif config.kind == "read_noise":
            for noise in (0.0, 0.01, 0.03, 0.06, 0.10, 0.15):
                result = run_demo(
                    task_name=config.task_name,
                    mask_levels=8,
                    reservoir_size=config.reservoir_size,
                    seed=config.seed,
                    mask_noise=0.03,
                    read_noise=noise,
                    memory_decay=0.72,
                )
                rows.append(_row(config.kind, f"{noise:.2f}", result))
        elif config.kind == "reservoir_size":
            for size in (16, 32, 64, 96, 128):
                result = run_demo(
                    task_name=config.task_name,
                    mask_levels=8,
                    reservoir_size=size,
                    seed=config.seed,
                    mask_noise=0.03,
                    read_noise=0.01,
                    memory_decay=0.72,
                )
                rows.append(_row(config.kind, str(size), result))
        else:
            raise ValueError(f"Unknown sweep: {config.kind}")
    return pd.DataFrame(rows)


def _row(sweep: str, value: str, result: dict) -> dict:
    return {
        "sweep": sweep,
        "value": value,
        "task": result["task_name"],
        "mask_levels": result["mask_levels"],
        "reservoir_size": result["reservoir_size"],
        "accuracy": round(result["accuracy"], 4),
    }


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[int(truth), int(pred)] += 1
    return matrix
