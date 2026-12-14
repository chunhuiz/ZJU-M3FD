
import json
from pathlib import Path

import numpy as np

FS = 51200
PULSES_PER_REV = 1
WINDOW = 24
STRIDE = 10
N_CHANNELS = 26
SPEED_COL = 0
RPM_MIN = 30.0
RPM_MAX = 4000.0

TRAIN_START = 200_000
TRAIN_LENGTH = 130_000
TEST_START = 1_800_000
TEST_LENGTH = 90_000

AD_TRAIN_HEALTHY = 10_000
AD_TEST_HEALTHY = 2_000
AD_TEST_FAULT = 2_000
FD_TRAIN_PER_CLASS = 1_000
FD_TEST_PER_CLASS = 2_000

STATES = [
    ("HH", "Healthy"),
    ("RU", "Rotor Unbalance"),
    ("RM", "Rotor Misalignment"),
    ("SW", "Stator Winding"),
    ("VU", "Voltage Unbalance"),
    ("BR", "Bowed Rotor"),
    ("KA", "Broken Rotor Bar"),
    ("FB", "Bearing Fault"),
]

DROPPED_CHANNELS = (12, 13, 14, 15, 16)
VIBRATION_CHANNELS = (7, 9, 10, 11)
ACOUSTIC_CHANNELS = tuple(range(17, 26))
MODEL_CHANNELS = [i for i in range(N_CHANNELS) if i not in DROPPED_CHANNELS]
VARIANTS = ("all", "without_vibration", "without_acoustic")

CHANNEL_NAMES = [
    "Motor Rotating Speed",
    "Motor Phase Voltage U",
    "Motor Phase Voltage V",
    "Motor Phase Voltage W",
    "Motor Phase Current U",
    "Motor Phase Current V",
    "Motor Phase Current W",
    "Motor Vibration",
    "Friction Torque",
    "Vibration X",
    "Vibration Y",
    "Vibration Z",
    "Bearing Outer Ring Temperature",
    "Motor Temperature",
    "Bearing Radial Load",
    "Bearing Axial Load",
    "Motor Torque",
    "Microphone (2, 3)",
    "Microphone (1, 3)",
    "Microphone (1, 1)",
    "Microphone (1, 2)",
    "Microphone (2, 1)",
    "Microphone (3, 1)",
    "Microphone (3, 2)",
    "Microphone (3, 3)",
    "Microphone (2, 2)",
]

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
SHARED_DIR = DATA_ROOT / "diagnosis"
TASK_DIRS = {
    "anomaly": SHARED_DIR,
    "diagnosis": SHARED_DIR,
    "fusion": SHARED_DIR,
    "acoustic": SHARED_DIR,
}

def channels_for(variant):
    if variant not in VARIANTS:
        raise KeyError("未知变量组合: {}".format(variant))
    chosen = list(MODEL_CHANNELS)
    if variant == "without_vibration":
        chosen = [i for i in chosen if i not in VIBRATION_CHANNELS]
    elif variant == "without_acoustic":
        chosen = [i for i in chosen if i not in ACOUSTIC_CHANNELS]
    return chosen

def square_wave_to_rpm(signal, fs=FS, pulses_per_rev=PULSES_PER_REV):
    signal = np.asarray(signal, dtype=np.float64)
    threshold = 0.5 * (float(np.max(signal)) + float(np.min(signal)))
    binary = (signal > threshold).astype(np.int8)
    rising = np.flatnonzero(np.diff(binary) == 1)
    rpm_series = np.full(signal.shape[0], np.nan, dtype=np.float64)
    n_intervals = 0
    n_rejected = 0
    if rising.size >= 2:
        intervals = np.diff(rising).astype(np.float64)
        rpm_values = (fs / intervals) * 60.0 / pulses_per_rev
        n_intervals = int(rpm_values.size)
        for i, rpm in enumerate(rpm_values):
            if not np.isfinite(rpm) or rpm < RPM_MIN or rpm > RPM_MAX:
                n_rejected += 1
                continue
            rpm_series[rising[i]:rising[i + 1]] = rpm
    valid = np.flatnonzero(np.isfinite(rpm_series))
    if valid.size == 0:
        raise RuntimeError("转速方波无法解析出有效脉冲，请检查转速列。")
    rpm_series[:valid[0]] = rpm_series[valid[0]]
    rpm_series[valid[-1] + 1:] = rpm_series[valid[-1]]
    missing = np.flatnonzero(~np.isfinite(rpm_series))
    if missing.size:
        rpm_series[missing] = np.interp(missing, valid, rpm_series[valid])
    stats = {
        "n_rising": int(rising.size),
        "n_intervals": n_intervals,
        "n_rejected": n_rejected,
        "rpm_mean": float(np.mean(rpm_series)),
        "rpm_std": float(np.std(rpm_series)),
        "rpm_min": float(np.min(rpm_series)),
        "rpm_max": float(np.max(rpm_series)),
    }
    return rpm_series.astype(np.float32), stats

def _rpm_medians(path, bin_size=FS):
    started = False
    prev = 0
    last_edge = None
    bins = []
    current = []
    index = 0
    bin_index = 0
    with open(path, "r", encoding="gb18030", errors="ignore") as handle:
        for line in handle:
            if "Data Channels" in line:
                started = True
                break
        if not started:
            raise RuntimeError("未找到数据起始标记: {}".format(path))
        for line in handle:
            tab = line.find("\t")
            tab2 = line.find("\t", tab + 1)
            if tab >= 0 and tab2 > tab:
                value = float(line[tab + 1:tab2])
                bit = 1 if value > 1.0 else 0
                if bit == 1 and prev == 0 and last_edge is not None:
                    interval = index - last_edge
                    if interval > 0:
                        rpm = (FS / float(interval)) * 60.0
                        if RPM_MIN <= rpm <= RPM_MAX:
                            current.append(rpm)
                if bit == 1 and prev == 0:
                    last_edge = index
                prev = bit
            index += 1
            if index // bin_size != bin_index:
                bins.append(current)
                current = []
                bin_index = index // bin_size
    bins.append(current)
    medians = []
    for values in bins:
        if len(values) < 15:
            medians.append(float("nan"))
            continue
        values.sort()
        medians.append(float(values[len(values) // 2]))
    return index, medians

def _longest_run(flags):
    best = (0, 0)
    start = None
    for index, flag in enumerate(flags):
        if flag and start is None:
            start = index
        if start is not None and (not flag or index == len(flags) - 1):
            end = index + 1 if flag and index == len(flags) - 1 else index
            if end - start > best[1] - best[0]:
                best = (start, end)
            start = None
    return best

def choose_segment_ranges(path, train_length=TRAIN_LENGTH, test_length=TEST_LENGTH):
    n_rows, medians = _rpm_medians(path)
    steady = [np.isfinite(rpm) and 2500.0 <= rpm <= 2900.0 for rpm in medians]
    start_sec, end_sec = _longest_run(steady)
    if end_sec - start_sec < 6:
        raise RuntimeError("{} 的高速平稳区太短，无法切出训练段和测试段".format(path))
    region_start = int((start_sec + 1) * FS)
    region_end = min(int(end_sec * FS), n_rows)
    if region_end - region_start < train_length + test_length + FS:
        raise RuntimeError("{} 的高速平稳区长度不够".format(path))
    train_start = region_start
    test_start = region_end - test_length
    if train_start + train_length > test_start:
        test_start = train_start + train_length + FS // 2
    return {
        "train_start": int(train_start),
        "test_start": int(test_start),
        "train_rpm": float(medians[min(len(medians) - 1, int(train_start / FS))]),
        "test_rpm": float(medians[min(len(medians) - 1, int(test_start / FS))]),
        "steady_from_sec": int(start_sec),
        "steady_to_sec": int(end_sec),
    }

def _rising_cross(medians, threshold):
    for index in range(1, len(medians)):
        prev, rpm = medians[index - 1], medians[index]
        if not (np.isfinite(prev) and np.isfinite(rpm)):
            continue
        if prev < threshold <= rpm and rpm >= prev + 60.0:
            return index
    return None

def choose_segment_ranges_46(path, train_length=TRAIN_LENGTH, test_length=TEST_LENGTH):
    n_rows, medians = _rpm_medians(path)
    train_sec = _rising_cross(medians, 2050.0)
    test_sec = _rising_cross(medians, 2750.0)
    climb_end = None
    for index in range(1, len(medians)):
        prev, rpm = medians[index - 1], medians[index]
        if np.isfinite(prev) and np.isfinite(rpm) and rpm >= 1900.0 and rpm >= prev + 60.0:
            climb_end = index
    if train_sec is None or test_sec is None or climb_end is None:
        raise RuntimeError("{} 找不到带载爬升段".format(path))
    climb_stop = min(int((climb_end + 1) * FS), n_rows)
    train_start = int(train_sec * FS)
    test_start = int(test_sec * FS)
    min_train = 110_000
    min_test = 40_000
    gap = FS // 2
    if test_start < train_start + min_train + gap:
        raise RuntimeError("{} 的爬升段里训练段和测试段放不下".format(path))
    train_length = min(train_length, test_start - train_start - gap)
    if climb_stop - test_start < min_test:
        raise RuntimeError("{} 的爬升段在测试转速之后太短".format(path))
    test_length = min(test_length, climb_stop - test_start)
    if train_start + train_length > test_start:
        raise RuntimeError("{} 的训练段和测试段重叠".format(path))

    def _rpm_at(sample):
        second = min(len(medians) - 1, max(0, int(sample / FS)))
        value = medians[second]
        return float(value) if np.isfinite(value) else float("nan")

    return {
        "train_start": int(train_start),
        "train_length": int(train_length),
        "test_start": int(test_start),
        "test_length": int(test_length),
        "train_rpm": _rpm_at(train_start),
        "test_rpm": _rpm_at(test_start),
        "ramp_from_sec": int(train_sec),
        "ramp_to_sec": int(climb_end),
    }

def _read_two_segments(path, train_start, train_length, test_start, test_length):
    train = np.empty((train_length, N_CHANNELS), dtype=np.float32)
    test = np.empty((test_length, N_CHANNELS), dtype=np.float32)
    train_end = train_start + train_length
    test_end = test_start + test_length
    n_train = 0
    n_test = 0
    started = False
    with open(path, "r", encoding="gb18030", errors="ignore") as handle:
        for line in handle:
            if "Data Channels" in line:
                started = True
                break
        if not started:
            raise RuntimeError("未找到数据起始标记: {}".format(path))
        for index, line in enumerate(handle):
            if index >= test_end:
                break
            if index and index % 400000 == 0:
                print("    已扫描 {} 行".format(index), flush=True)
            take_train = train_start <= index < train_end
            take_test = test_start <= index < test_end
            if not (take_train or take_test):
                continue
            row = np.fromstring(line, sep="\t", dtype=np.float32)
            if row.size < N_CHANNELS + 1:
                raise RuntimeError(
                    "{} 第 {} 行只有 {} 列，期望至少 {}".format(path, index, row.size, N_CHANNELS + 1)
                )
            values = row[1:N_CHANNELS + 1]
            if take_train:
                train[n_train] = values
                n_train += 1
            else:
                test[n_test] = values
                n_test += 1
    if n_train != train_length or n_test != test_length:
        raise RuntimeError(
            "{} 读到训练 {} / 测试 {} 行，期望 {} / {}".format(
                path, n_train, n_test, train_length, test_length
            )
        )
    return train, test

def _convert_speed(segment):
    rpm, stats = square_wave_to_rpm(segment[:, SPEED_COL])
    converted = segment.copy()
    converted[:, SPEED_COL] = rpm
    return converted, stats

def read_slice_txt(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline()
        if not header:
            raise RuntimeError("empty data file: {}".format(path))
        for line in handle:
            if not line.strip():
                continue
            row = np.fromstring(line, sep="\t", dtype=np.float32)
            if row.size < N_CHANNELS + 1:
                raise RuntimeError("{} row has {} columns".format(path, row.size))
            rows.append(row[1:N_CHANNELS + 1])
    if not rows:
        raise RuntimeError("no samples in {}".format(path))
    return np.asarray(rows, dtype=np.float32)

def build_or_load_segments(condition="0-1", force=False, task="diagnosis"):
    if condition != "0-1":
        raise ValueError("Only condition 0-1 is included.")
    if task not in TASK_DIRS:
        raise KeyError(task)
    folder = TASK_DIRS[task]
    segments = {}
    for code, _name in STATES:
        train_path = folder / "train" / "{}.txt".format(code)
        test_path = folder / "test" / "{}.txt".format(code)
        if not train_path.exists() or not test_path.exists():
            raise FileNotFoundError("{} or {}".format(train_path, test_path))
        train, _train_rpm = _convert_speed(read_slice_txt(train_path))
        test, _test_rpm = _convert_speed(read_slice_txt(test_path))
        segments[code] = (train, test)
    return segments

def center_windows(data):

    def _center(array):
        array = np.asarray(array, dtype=np.float32)
        return np.ascontiguousarray(array - array.mean(axis=1, keepdims=True), dtype=np.float32)

    centered = dict(data)
    centered["x_train"] = _center(data["x_train"])
    centered["x_test"] = _center(data["x_test"])
    return centered

def standardize_windows(data):
    def _zn(array):
        array = np.asarray(array, dtype=np.float32)
        mean = array.mean(axis=1, keepdims=True)
        std = np.maximum(array.std(axis=1, keepdims=True), 1e-5)
        return np.ascontiguousarray((array - mean) / std, dtype=np.float32)

    normalized = dict(data)
    normalized["x_train"] = _zn(data["x_train"])
    normalized["x_test"] = _zn(data["x_test"])
    return normalized

def windowize(series, window=WINDOW, stride=STRIDE):
    series = np.ascontiguousarray(series, dtype=np.float32)
    n_rows = (series.shape[0] - window) // stride + 1
    if n_rows <= 0:
        raise ValueError("序列长度不足以滑窗")
    stride_t, stride_c = series.strides
    view = np.lib.stride_tricks.as_strided(
        series,
        shape=(n_rows, window, series.shape[1]),
        strides=(stride * stride_t, stride_t, stride_c),
    )
    return view

def _fit_minmax(segments):
    lows = []
    highs = []
    for series in segments:
        lows.append(series.min(axis=0))
        highs.append(series.max(axis=0))
    low = np.min(np.stack(lows, axis=0), axis=0)
    high = np.max(np.stack(highs, axis=0), axis=0)
    span = high - low
    span = np.where(span < 1e-6, 1.0, span).astype(np.float32)
    return low.astype(np.float32), span

def _apply_minmax(series, low, span):
    return (series - low) / span

def _take(windows, count, rng):
    if windows.shape[0] < count:
        raise ValueError("窗口数 {} 少于需要的 {}".format(windows.shape[0], count))
    index = rng.choice(windows.shape[0], size=count, replace=False)
    return np.ascontiguousarray(windows[index])

def _model_view(series, channels):
    return np.ascontiguousarray(series[:, channels], dtype=np.float32)

def sample_fault_diagnosis(segments, seed=None, channels=None):
    if channels is None:
        channels = MODEL_CHANNELS
    rng = np.random.default_rng(seed)
    low, span = _fit_minmax([_model_view(segments[code][0], channels) for code, _ in STATES])
    xs_train = []
    ys_train = []
    xs_test = []
    ys_test = []
    for label, (code, _name) in enumerate(STATES):
        train_seq = _model_view(segments[code][0], channels)
        test_seq = _model_view(segments[code][1], channels)
        train_w = windowize(_apply_minmax(train_seq, low, span))
        test_w = windowize(_apply_minmax(test_seq, low, span))
        xs_train.append(_take(train_w, FD_TRAIN_PER_CLASS, rng))
        ys_train.append(np.full(FD_TRAIN_PER_CLASS, label, dtype=np.int64))
        xs_test.append(_take(test_w, FD_TEST_PER_CLASS, rng))
        ys_test.append(np.full(FD_TEST_PER_CLASS, label, dtype=np.int64))
    x_train = np.concatenate(xs_train, axis=0)
    y_train = np.concatenate(ys_train, axis=0)
    x_test = np.concatenate(xs_test, axis=0)
    y_test = np.concatenate(ys_test, axis=0)
    order = rng.permutation(y_train.shape[0])
    return {
        "x_train": x_train[order],
        "y_train": y_train[order],
        "x_test": x_test,
        "y_test": y_test,
    }

def _fault_quota(n_fault, n_classes):
    base = n_fault // n_classes
    extra = n_fault % n_classes
    return [base + (1 if i < extra else 0) for i in range(n_classes)]

def sample_anomaly(segments, seed=None, channels=None):
    if channels is None:
        channels = MODEL_CHANNELS
    rng = np.random.default_rng(seed)
    healthy_train = _model_view(segments["HH"][0], channels)
    healthy_test = _model_view(segments["HH"][1], channels)
    low, span = _fit_minmax([healthy_train])
    train_w = windowize(_apply_minmax(healthy_train, low, span))
    x_train = _take(train_w, AD_TRAIN_HEALTHY, rng)

    healthy_test_w = windowize(_apply_minmax(healthy_test, low, span))
    x_healthy = _take(healthy_test_w, AD_TEST_HEALTHY, rng)

    fault_codes = [(code, name) for code, name in STATES if code != "HH"]
    quotas = _fault_quota(AD_TEST_FAULT, len(fault_codes))
    fault_parts = []
    for (code, _name), quota in zip(fault_codes, quotas):
        test_seq = _model_view(segments[code][1], channels)
        test_w = windowize(_apply_minmax(test_seq, low, span))
        fault_parts.append(_take(test_w, quota, rng))
    x_fault = np.concatenate(fault_parts, axis=0)
    x_test = np.concatenate([x_healthy, x_fault], axis=0)
    y_test = np.concatenate(
        [
            np.zeros(x_healthy.shape[0], dtype=np.int64),
            np.ones(x_fault.shape[0], dtype=np.int64),
        ]
    )
    return {"x_train": x_train, "x_test": x_test, "y_test": y_test}

if __name__ == "__main__":
    data = build_or_load_segments("0-1")
    for variant in VARIANTS:
        cols = channels_for(variant)
        fd = sample_fault_diagnosis(data, seed=0, channels=cols)
        ad = sample_anomaly(data, seed=0, channels=cols)
        print(variant, "channels", len(cols), "FD", fd["x_train"].shape, "AD", ad["x_train"].shape)

def attach_fixed_validation(data, seed=None, ratio=0.1):
    x = data["x_train"]
    y = data["y_train"]
    rng = np.random.default_rng() if seed is None else np.random.default_rng(int(seed) + 10007)
    perm = rng.permutation(x.shape[0])
    n_val = max(1, int(round(x.shape[0] * ratio)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    held = dict(data)
    held["x_train"] = np.ascontiguousarray(x[tr_idx])
    held["y_train"] = np.ascontiguousarray(y[tr_idx])
    held["x_val"] = np.ascontiguousarray(x[val_idx])
    held["y_val"] = np.ascontiguousarray(y[val_idx])
    return held

def diagnosis_split(condition, seed, variant="all"):
    segments = build_or_load_segments(condition)
    data = sample_fault_diagnosis(segments, seed, channels_for(variant))
    return attach_fixed_validation(data, seed)

def anomaly_split(condition, seed, variant="all"):
    segments = build_or_load_segments(condition)
    return sample_anomaly(segments, seed, channels_for(variant))
