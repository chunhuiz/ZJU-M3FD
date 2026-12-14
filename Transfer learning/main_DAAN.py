# -*- coding: utf-8 -*-

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _path  # noqa: E402
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import math

import torch
from torch import nn
import torch.nn.functional as F

class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, alpha):
        ctx.alpha = alpha
        return features.view_as(features)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None

def reverse_gradient(features, alpha):
    return GradientReversalFn.apply(features, alpha)

class FeatureExtractor(nn.Module):

    def __init__(self, input_dim, hidden=128, feat_dim=100, dropout=0.5, batch_norm=False):
        super().__init__()
        first = [nn.Linear(input_dim, hidden)]
        second = [nn.Linear(hidden, feat_dim)]
        if batch_norm:
            first.append(nn.BatchNorm1d(hidden))
            second.append(nn.BatchNorm1d(feat_dim))
        self.net = nn.Sequential(
            *first,
            nn.ReLU(),
            nn.Dropout(dropout),
            *second,
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class LabelClassifier(nn.Module):
    def __init__(self, feat_dim=100, n_classes=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, features):
        return self.net(features)

class DomainClassifier(nn.Module):
    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, features):
        return self.net(features)

def dann_schedule(epoch, epochs):
    progress = float(epoch) / max(epochs, 1)
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0

def run_model(data, device, epochs, batch_size):

    feature_net = FeatureExtractor(data["x_source"].shape[1]).to(device)
    classifier = LabelClassifier().to(device)
    global_domain = DomainClassifier(100).to(device)
    local_domains = nn.ModuleList([DomainClassifier(100, hidden=32) for _ in range(N_CLASSES)]).to(device)
    state = {"global_weight": 0.5}

    def step(feature_net, classifier, xb, yb, tb, alpha, loss_fn):
        source_f = feature_net(xb)
        target_f = feature_net(tb)
        class_loss = loss_fn(classifier(source_f), yb)
        packed = torch.cat([source_f, target_f], dim=0)
        labels = _domain_labels(source_f, target_f, device)
        global_logits = global_domain(reverse_gradient(packed, alpha))
        global_loss = loss_fn(global_logits, labels)
        source_weight = F.one_hot(yb, N_CLASSES).float()
        target_weight = torch.softmax(classifier(target_f), dim=1).detach()
        local_loss = source_f.new_zeros(())
        local_error = source_f.new_zeros(())
        for class_index, head in enumerate(local_domains):
            source_gate = source_weight[:, class_index]
            target_gate = target_weight[:, class_index]
            source_pred = head(reverse_gradient(source_f, alpha) * source_gate.unsqueeze(1))
            target_pred = head(reverse_gradient(target_f, alpha) * target_gate.unsqueeze(1))
            source_term = torch.sum(
                F.cross_entropy(source_pred, torch.zeros_like(yb), reduction="none") * source_gate
            )
            target_term = torch.sum(
                F.cross_entropy(target_pred, torch.ones(tb.size(0), dtype=torch.long, device=device), reduction="none")
                * target_gate
            )
            local_loss = local_loss + 0.5 * (
                source_term / source_gate.sum().clamp_min(1e-6) + target_term / target_gate.sum().clamp_min(1e-6)
            )
            with torch.no_grad():
                source_wrong = (torch.argmax(source_pred, dim=1) != 0).float()
                target_wrong = (torch.argmax(target_pred, dim=1) != 1).float()
                local_error = local_error + 0.5 * (
                    torch.sum(source_wrong * source_gate) / source_gate.sum().clamp_min(1e-6)
                    + torch.sum(target_wrong * target_gate) / target_gate.sum().clamp_min(1e-6)
                )
        local_loss = local_loss / N_CLASSES
        local_error = local_error / N_CLASSES
        global_weight = state["global_weight"]
        with torch.no_grad():
            global_error = torch.mean((torch.argmax(global_logits, dim=1) != labels).float())
            distance_g = torch.clamp(2.0 * (1.0 - 2.0 * global_error), min=0.0)
            distance_l = torch.clamp(2.0 * (1.0 - 2.0 * local_error), min=0.0)
            state["global_weight"] = float(
                torch.clamp(distance_g / (distance_g + distance_l + 1e-6), 0.1, 0.9)
            )
        return class_loss + global_weight * global_loss + (1.0 - global_weight) * local_loss

    step.modules = [global_domain, local_domains]
    return _paired_epoch(feature_net, classifier, data, device, epochs, batch_size, step)

METHOD = "DAAN"

N_CLASSES = 8
CORAL_WEIGHT = 2.0
DSAN_WEIGHT = 0.2
METHOD_EPOCHS = {
    "DNN": 30,
    "DANN": 80,
    "CORAL": 40,
    "CDAN": 60,
    "DAAN": 40,
    "ADDA": 30,
    "RTN": 50,
    "DSAN": 60,
    "TFFN": 40,
}

def _schedule_unused(epoch, epochs):
    import math

    progress = float(epoch) / max(epochs, 1)
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0

def _tensors(data):
    import torch

    return (
        torch.from_numpy(data["x_source"]),
        torch.from_numpy(data["y_source"]),
        torch.from_numpy(data["x_target"]),
        torch.from_numpy(data["y_target"]),
    )

def _loaders(x_source, y_source, x_target, batch_size):
    from torch.utils.data import DataLoader, TensorDataset

    source_loader = DataLoader(TensorDataset(x_source, y_source), batch_size=batch_size, shuffle=True, drop_last=True)
    target_loader = DataLoader(TensorDataset(x_target), batch_size=batch_size, shuffle=True, drop_last=True)
    return source_loader, target_loader

def _next_target(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator

def _accuracy(feature_net, classifier, x_target, y_target, device, batch_size):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    feature_net.eval()
    classifier.eval()
    correct = 0
    total = 0
    loader = DataLoader(TensorDataset(x_target, y_target), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            pred = torch.argmax(classifier(feature_net(xb)), dim=1).cpu()
            correct += int((pred == yb).sum())
            total += yb.numel()
    return correct / max(total, 1)

def _domain_labels(source_batch, target_batch, device):
    import torch

    source_y = torch.zeros(source_batch.size(0), dtype=torch.long, device=device)
    target_y = torch.ones(target_batch.size(0), dtype=torch.long, device=device)
    return torch.cat([source_y, target_y], dim=0)

def _paired_epoch(feature_net, classifier, data, device, epochs, batch_size, step_fn, lr=1e-3):
    import torch
    from torch import nn

    x_source, y_source, x_target, y_target = _tensors(data)
    source_loader, target_loader = _loaders(x_source, y_source, x_target, batch_size)
    params = list(feature_net.parameters()) + list(classifier.parameters())
    extra = step_fn.__dict__.get("modules", [])
    for module in extra:
        params.extend(module.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        feature_net.train()
        classifier.train()
        for module in extra:
            module.train()
        alpha = dann_schedule(epoch, epochs)
        target_iter = iter(target_loader)
        total = 0.0
        count = 0
        for xb, yb in source_loader:
            (tb,), target_iter = _next_target(target_iter, target_loader)
            xb, yb, tb = xb.to(device), yb.to(device), tb.to(device)
            opt.zero_grad()
            loss = step_fn(feature_net, classifier, xb, yb, tb, alpha, loss_fn)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            total += float(loss.item())
            count += 1
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print("    epoch {}/{} loss {:.4f}".format(epoch + 1, epochs, total / max(count, 1)), flush=True)
    return _accuracy(feature_net, classifier, x_target, y_target, device, batch_size)

import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import get_device, parse_name_list
from data_pipeline import STATES

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT.parent / "data" / "transfer" / "source"
TARGET_DIR = ROOT.parent / "data" / "transfer" / "target"
RESULT_DIR = ROOT / "results" / "transfer" / "table_vii_raw"

N_SOURCE = 1000
N_TARGET = 500
CLIP_STD = 3.0
N_FEATURES = 120
HZ_BANDS = (
    (20.0, 80.0),
    (80.0, 160.0),
    (160.0, 320.0),
    (320.0, 520.0),
    (520.0, 800.0),
    (800.0, 1600.0),
)
VARIANTS = {
    "all": ("acoustic_shape", "vibration_shape"),
    "without_acoustic": ("vibration_shape",),
    "without_vibration": ("acoustic_shape",),
}
PROBE_SETS = {
    "shape_union": ("acoustic_shape", "vibration_shape"),
    "vibration_level": ("vibration_level",),
    "acoustic_shape": ("acoustic_shape",),
    "all_level": ("acoustic_shape", "vibration_level"),
    "with_voltage": ("acoustic_shape", "vibration_level", "voltage_level"),
    "acoustic_voltage": ("acoustic_shape", "voltage_level"),
}
VARIANT_ORDER = ("all", "without_acoustic", "without_vibration")
VARIANT_LABELS = {
    "all": "All variables",
    "without_acoustic": "Without Acoustic",
    "without_vibration": "Without Vibration",
}

def feature_slices(n_columns):
    widths = (9 * len(HZ_BANDS), 4 * len(HZ_BANDS), 4 * len(HZ_BANDS), 3 * len(HZ_BANDS))
    if sum(widths) != n_columns:
        raise RuntimeError("特征宽度 {} 与分组 {} 不一致".format(n_columns, sum(widths)))
    slices = {}
    start = 0
    for name, width in zip(("acoustic_shape", "vibration_shape", "vibration_level", "voltage_level"), widths):
        slices[name] = (start, start + width)
        start += width
    return slices

def take_groups(features, names):
    slices = feature_slices(features.shape[-1])
    return np.concatenate([features[..., slices[name][0]:slices[name][1]] for name in names], axis=-1)

def variant_features(features, variant):
    return take_groups(features, VARIANTS[variant])

def _read_features(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline()
        if not header:
            raise RuntimeError("empty data file: {}".format(path))
        for line in handle:
            if not line.strip():
                continue
            row = np.fromstring(line, sep="\t", dtype=np.float32)
            if row.size != N_FEATURES:
                raise RuntimeError("{} row has {} columns".format(path.name, row.size))
            rows.append(row)
    if not rows:
        raise RuntimeError("no samples in {}".format(path))
    return np.asarray(rows, dtype=np.float32)

def _read_rpm(path):
    values = {}
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline()
        if not header:
            raise RuntimeError("empty rpm file: {}".format(path))
        for line in handle:
            if not line.strip():
                continue
            code, rpm = line.split()
            values[code] = float(rpm)
    return values

def load_condition(condition, data_dir):
    features = []
    rpms = []
    rpm_map = _read_rpm(data_dir / "rpm.txt")
    for code, name in STATES:
        path = data_dir / "{}.txt".format(code)
        print("读取 {}".format(path), flush=True)
        extracted = _read_features(path)
        if code not in rpm_map:
            raise RuntimeError("missing rpm for {}".format(code))
        rpm = float(rpm_map[code])
        features.append(extracted)
        rpms.append(rpm)
        print("  特征 {} RPM {:.1f}".format(extracted.shape, rpm), flush=True)
    return np.stack(features, axis=0), rpms

def _indices(n_rows, n_keep, seed, salt):
    if n_rows < n_keep:
        raise RuntimeError("候选窗只有 {} 个，不够 {}".format(n_rows, n_keep))
    rng = np.random.default_rng() if seed is None else np.random.default_rng(10007 * int(seed) + int(salt))
    return np.sort(rng.choice(n_rows, size=n_keep, replace=False))

def assemble(source, target, seed=None):
    source_index = _indices(source.shape[1], N_SOURCE, seed, 1)
    target_index = _indices(target.shape[1], N_TARGET, seed, 2)
    source_block = np.ascontiguousarray(source[:, source_index])
    target_block = np.ascontiguousarray(target[:, target_index])
    x_source = source_block.reshape(-1, source_block.shape[-1])
    x_target = target_block.reshape(-1, target_block.shape[-1])
    y_source = np.repeat(np.arange(len(STATES), dtype=np.int64), N_SOURCE)
    y_target = np.repeat(np.arange(len(STATES), dtype=np.int64), N_TARGET)
    mean = x_source.mean(axis=0)
    std = x_source.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    x_source = np.clip((x_source - mean) / std, -CLIP_STD, CLIP_STD).astype(np.float32)
    x_target = np.clip((x_target - mean) / std, -CLIP_STD, CLIP_STD).astype(np.float32)
    order_rng = np.random.default_rng() if seed is None else np.random.default_rng(30011 + int(seed))
    order = order_rng.permutation(y_source.shape[0])
    return {
        "x_source": np.ascontiguousarray(x_source[order]),
        "y_source": np.ascontiguousarray(y_source[order]),
        "x_target": np.ascontiguousarray(x_target),
        "y_target": np.ascontiguousarray(y_target),
    }

def linear_accuracy(data):
    model = LogisticRegression(max_iter=800)
    model.fit(data["x_source"], data["y_source"])
    return float(model.score(data["x_target"], data["y_target"]))

def _load_done(path):
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    return frame.to_dict("records")

def _save(path, rows):
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["method"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return frame

def run_variant(variant, source, target, batch_size):
    methods = [METHOD]
    names = VARIANTS[variant]
    source = variant_features(source, variant)
    target = variant_features(target, variant)
    detail = RESULT_DIR / variant / "transfer_run.csv"
    rows = []
    device = get_device()
    print("{} | {} | 特征维 {}".format(VARIANT_LABELS[variant], ",".join(names), source.shape[-1]), flush=True)
    data = assemble(source, target, None)
    linear = linear_accuracy(data)
    rows.append(
        {
            "variant": variant,
            "method": "Linear",
            "accuracy": linear,
            "n_features": int(source.shape[-1]),
            "runtime_sec": 0.0,
            "error": "",
        }
    )
    _save(detail, rows)
    print("  随机划分 线性 {:.2f}%".format(100 * linear), flush=True)
    for name in methods:
        print("  >> {}".format(name), flush=True)
        started = time.time()
        try:
            accuracy = run_model(data, device, METHOD_EPOCHS[name], batch_size)
            error = ""
        except Exception:
            accuracy = np.nan
            error = traceback.format_exc()
            print(error, flush=True)
        rows.append(
            {
                "variant": variant,
                "method": name,
                "accuracy": accuracy,
                "n_features": int(source.shape[-1]),
                "runtime_sec": time.time() - started,
                "error": error,
            }
        )
        _save(detail, rows)
        if error == "":
            print("     目标域 Acc {:.2f}%".format(100 * accuracy), flush=True)
    return pd.DataFrame(rows)

def write_summary(frames):
    merged = pd.concat(frames, ignore_index=True)
    merged.to_csv(RESULT_DIR / "{}_run.csv".format(METHOD), index=False, encoding="utf-8-sig")
    rows = []
    methods = ["Linear", METHOD]
    for method in methods:
        record = {"method": method}
        for variant in VARIANT_ORDER:
            part = merged[(merged["method"] == method) & (merged["variant"] == variant)]
            acc = part["accuracy"].to_numpy(dtype=float) * 100
            record[variant + "_mean"] = float(np.nanmean(acc)) if acc.size else np.nan
            record[variant + "_std"] = float(np.nanstd(acc, ddof=1)) if np.sum(~np.isnan(acc)) > 1 else 0.0
        rows.append(record)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULT_DIR / "{}_run_summary.csv".format(METHOD), index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False), flush=True)
    return summary

def main():
    import argparse

    import numpy as np

    from common import parse_name_list

    parser = argparse.ArgumentParser(description=METHOD)
    parser.add_argument("--variants", default="all,without_acoustic,without_vibration")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    source, source_rpm = load_condition("0-1", SOURCE_DIR)
    target, target_rpm = load_condition("0-2", TARGET_DIR)
    print(
        "候选窗 {} | 0-1 {:.0f} RPM | 0-2 {:.0f} RPM".format(
            source.shape[1], float(np.mean(source_rpm)), float(np.mean(target_rpm))
        ),
        flush=True,
    )
    frames = []
    for variant in parse_name_list(args.variants):
        frames.append(run_variant(variant, source, target, args.batch_size))
    write_summary(frames)

if __name__ == "__main__":
    main()
