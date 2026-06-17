from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np


@dataclass(frozen=True)
class Dataset:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    class_names: tuple[str, ...]
    source: str
    is_public_real_data: bool
    notes: str


def make_dataset(
    name: str,
    n_train: int = 180,
    n_test: int = 90,
    length: int = 256,
    seed: int = 0,
) -> Dataset:
    rng = np.random.default_rng(seed)
    if name in ("mitbih208", "real_ecg"):
        loaded = _try_load_mitbih208(n_train=n_train, n_test=n_test, length=length, seed=seed)
        if loaded is not None:
            return loaded
        name = "synthetic_ecg"
    if name == "ecg5000":
        loaded = _try_load_ecg5000(n_train=n_train, n_test=n_test, length=length, seed=seed)
        if loaded is not None:
            return loaded
        name = "synthetic_ecg"
    if name in ("ecg", "synthetic_ecg"):
        class_names = ("normal", "wide_qrs", "irregular")
        generator = _make_ecg_sample
        source = "synthetic fallback"
        is_public_real_data = False
        notes = "ECG5000 was not found in data/. Using synthetic ECG fallback so the demo remains runnable."
    elif name in ("speech", "synthetic_speech"):
        class_names = ("digit_0", "digit_1", "digit_2", "digit_3", "digit_4")
        generator = _make_speech_like_sample
        source = "synthetic fallback"
        is_public_real_data = False
        notes = "Speech-like signals are synthetic in this round; a real speech dataset can be added later."
    else:
        raise ValueError(f"Unknown task: {name}")

    n_classes = len(class_names)
    x_train, y_train = _balanced_samples(generator, n_train, n_classes, length, rng)
    x_test, y_test = _balanced_samples(generator, n_test, n_classes, length, rng)
    return Dataset(name, x_train, y_train, x_test, y_test, class_names, source, is_public_real_data, notes)


def _try_load_mitbih208(n_train: int, n_test: int, length: int, seed: int) -> Dataset | None:
    data_path = Path("data") / "ecg.dat"
    if not data_path.exists():
        return None
    with np.load(data_path) as file:
        ecg = file["ecg"].astype(int)
    ecg = (ecg - 1024) / 200.0
    fs = 360
    intervals = {
        "normal_like": [(9.0, 15.5)],
        "pvc_like": [(46.5, 50.0)],
        "artifact_like": [(207.0, 215.0)],
    }
    rng = np.random.default_rng(seed)
    class_names = tuple(intervals.keys())
    n_classes = len(class_names)
    x_train, y_train = _sample_interval_segments(ecg, fs, intervals, n_train, length, rng)
    x_test, y_test = _sample_interval_segments(ecg, fs, intervals, n_test, length, rng)
    return Dataset(
        name="mitbih208",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        class_names=class_names,
        source="SciPy ECG sample from PhysioNet MIT-BIH Arrhythmia Database record 208",
        is_public_real_data=True,
        notes="Real ECG waveform. Labels are weak demo labels from documented time regions: normal-like, PVC-like, and artifact-like.",
    )


def _sample_interval_segments(
    signal: np.ndarray,
    fs: int,
    intervals: dict[str, list[tuple[float, float]]],
    n_samples: int,
    length: int,
    rng,
) -> tuple[np.ndarray, np.ndarray]:
    n_classes = len(intervals)
    xs = np.zeros((n_samples, length), dtype=np.float64)
    ys = np.zeros(n_samples, dtype=np.int64)
    items = list(intervals.items())
    for i in range(n_samples):
        label = i % n_classes
        _, ranges = items[label]
        start_s, end_s = ranges[int(rng.integers(0, len(ranges)))]
        start = int(start_s * fs)
        end = int(end_s * fs) - length
        if end <= start:
            raise ValueError("Interval is too short for the requested segment length.")
        idx = int(rng.integers(start, end))
        xs[i] = _normalize(signal[idx: idx + length])
        ys[i] = label
    order = rng.permutation(n_samples)
    return xs[order], ys[order]


def _try_load_ecg5000(n_train: int, n_test: int, length: int, seed: int) -> Dataset | None:
    zip_path = Path("data") / "ECG5000.zip"
    if not zip_path.exists():
        return None

    with ZipFile(zip_path) as zf:
        names = zf.namelist()
        train_name = _find_member(names, "TRAIN")
        test_name = _find_member(names, "TEST")
        if train_name is None or test_name is None:
            return None
        with zf.open(train_name) as fh:
            x_train, y_train = _parse_ucr_or_ts(fh.read().decode("utf-8", errors="ignore"))
        with zf.open(test_name) as fh:
            x_test, y_test = _parse_ucr_or_ts(fh.read().decode("utf-8", errors="ignore"))

    x_train = _resample_rows(x_train, length)
    x_test = _resample_rows(x_test, length)
    labels = sorted(set(y_train.tolist()) | set(y_test.tolist()))
    label_map = {label: idx for idx, label in enumerate(labels)}
    y_train = np.array([label_map[y] for y in y_train], dtype=np.int64)
    y_test = np.array([label_map[y] for y in y_test], dtype=np.int64)
    class_names = tuple(f"class_{label}" for label in labels)

    rng = np.random.default_rng(seed)
    train_order = rng.permutation(len(y_train))[: min(n_train, len(y_train))]
    test_order = rng.permutation(len(y_test))[: min(n_test, len(y_test))]
    x_train, y_train = x_train[train_order], y_train[train_order]
    x_test, y_test = x_test[test_order], y_test[test_order]

    return Dataset(
        name="ecg5000",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        class_names=class_names,
        source="ECG5000 from UCR/UEA Time Series Classification Archive",
        is_public_real_data=True,
        notes="Real public ECG dataset. Original series are from PhysioNet BIDMC CHFDB record chf07 and are distributed as ECG5000.",
    )


def _find_member(names: list[str], split: str) -> str | None:
    candidates = [
        name for name in names
        if "ECG5000" in name.upper() and split in name.upper() and name.lower().endswith((".txt", ".ts", ".arff"))
    ]
    return candidates[0] if candidates else None


def _parse_ucr_or_ts(text: str) -> tuple[np.ndarray, np.ndarray]:
    data_lines = []
    in_data = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lower = line.lower()
        if lower.startswith("@data"):
            in_data = True
            continue
        if lower.startswith("@") and not in_data:
            continue
        if lower.startswith("@"):
            continue
        data_lines.append(line)

    rows = []
    labels = []
    for line in data_lines:
        if ":" in line and "," in line:
            parts = line.split(":")
            values = [float(v) for v in parts[0].split(",") if v.strip() not in ("", "?")]
            label = parts[-1].strip()
        elif "," in line:
            tokens = [token.strip() for token in line.split(",") if token.strip()]
            label = tokens[-1]
            values = [float(v) for v in tokens[:-1]]
        else:
            tokens = line.replace(",", " ").split()
            label = tokens[0]
            values = [float(v) for v in tokens[1:]]
        if values:
            rows.append(values)
            labels.append(label)
    if not rows:
        raise ValueError("No ECG5000 rows could be parsed.")
    return np.asarray(rows, dtype=np.float64), np.asarray(labels)


def _resample_rows(rows: np.ndarray, length: int) -> np.ndarray:
    if rows.shape[1] == length:
        return np.apply_along_axis(_normalize, 1, rows)
    old_x = np.linspace(0, 1, rows.shape[1])
    new_x = np.linspace(0, 1, length)
    out = np.zeros((rows.shape[0], length), dtype=np.float64)
    for i, row in enumerate(rows):
        out[i] = np.interp(new_x, old_x, row)
    return np.apply_along_axis(_normalize, 1, out)


def _balanced_samples(generator, n_samples: int, n_classes: int, length: int, rng) -> tuple[np.ndarray, np.ndarray]:
    xs = np.zeros((n_samples, length), dtype=np.float64)
    ys = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        label = i % n_classes
        xs[i] = generator(label, length, rng)
        ys[i] = label
    order = rng.permutation(n_samples)
    return xs[order], ys[order]


def _gaussian(t: np.ndarray, center: float, width: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((t - center) / width) ** 2)


def _make_ecg_sample(label: int, length: int, rng) -> np.ndarray:
    t = np.linspace(0, 1, length)
    beat_shift = rng.normal(0, 0.012)
    baseline = 0.04 * np.sin(2 * np.pi * (1.0 + rng.normal(0, 0.04)) * t + rng.uniform(-0.3, 0.3))

    if label == 0:
        signal = (
            _gaussian(t, 0.20 + beat_shift, 0.035, 0.20)
            - _gaussian(t, 0.38 + beat_shift, 0.014, 0.35)
            + _gaussian(t, 0.42 + beat_shift, 0.012, 1.10)
            - _gaussian(t, 0.46 + beat_shift, 0.016, 0.32)
            + _gaussian(t, 0.68 + beat_shift, 0.065, 0.36)
        )
    elif label == 1:
        signal = (
            _gaussian(t, 0.18 + beat_shift, 0.045, 0.15)
            - _gaussian(t, 0.36 + beat_shift, 0.030, 0.25)
            + _gaussian(t, 0.43 + beat_shift, 0.040, 0.85)
            - _gaussian(t, 0.50 + beat_shift, 0.035, 0.25)
            + _gaussian(t, 0.72 + beat_shift, 0.080, 0.28)
        )
    else:
        second = rng.uniform(0.72, 0.86)
        signal = (
            _gaussian(t, 0.15 + beat_shift, 0.030, 0.16)
            + _gaussian(t, 0.35 + beat_shift, 0.020, 0.95)
            - _gaussian(t, 0.40 + beat_shift, 0.018, 0.32)
            + _gaussian(t, second, 0.026, 0.72)
        )

    signal = signal + baseline + rng.normal(0, 0.035, length)
    return _normalize(signal)


def _make_speech_like_sample(label: int, length: int, rng) -> np.ndarray:
    t = np.linspace(0, 1, length)
    base_freq = 2.0 + 0.55 * label
    chirp = base_freq + (label % 3 + 1) * t
    phase = rng.uniform(0, 2 * np.pi)
    envelope_center = 0.30 + 0.10 * (label % 3)
    envelope = 0.25 + _gaussian(t, envelope_center, 0.18, 0.85)
    harmonic = 0.35 * np.sin(2 * np.pi * (base_freq * 1.9) * t + phase / 2)
    pulse_train = np.sin(2 * np.pi * chirp * t + phase) + harmonic
    if label in (2, 4):
        pulse_train += 0.35 * np.sign(np.sin(2 * np.pi * (3.0 + label) * t))
    if label == 3:
        pulse_train += _gaussian(t, 0.78, 0.045, 0.8)
    signal = envelope * pulse_train + rng.normal(0, 0.09, length)
    return _normalize(signal)


def _normalize(signal: np.ndarray) -> np.ndarray:
    signal = signal - signal.mean()
    scale = np.max(np.abs(signal))
    return signal / (scale + 1e-9)
