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

import numpy as np
from scipy.stats import skew

def flatten_windows(x):
    return np.asarray(x, dtype=np.float32).reshape(x.shape[0], -1)

def _tail_ecdf(train_col, values):
    order = np.sort(train_col)
    n = max(len(order), 1)
    left = np.searchsorted(order, values, side="right") / n
    right = 1.0 - np.searchsorted(order, values, side="left") / n
    return np.clip(left, 1e-6, 1.0), np.clip(right, 1e-6, 1.0)

class COPODDetector:

    def fit(self, x_train):
        x_train = np.asarray(x_train, dtype=np.float64)
        self.train = x_train
        self.skewness = np.nan_to_num(skew(x_train, axis=0, bias=False), nan=0.0)
        return self

    def score(self, x):
        x = np.asarray(x, dtype=np.float64)
        left = np.zeros_like(x)
        right = np.zeros_like(x)
        for j in range(x.shape[1]):
            left[:, j], right[:, j] = _tail_ecdf(self.train[:, j], x[:, j])
        skew_tail = np.where(self.skewness[None, :] >= 0, right, left)
        score = -np.sum(np.log(left), axis=1)
        score += -np.sum(np.log(right), axis=1)
        score += -np.sum(np.log(np.clip(skew_tail, 1e-6, 1.0)), axis=1)
        return score

def run_model(data, _device, _epochs, _batch_size):
    detector = COPODDetector().fit(flatten_windows(data["x_train"]))
    return detector.score(flatten_windows(data["x_train"])), detector.score(flatten_windows(data["x_test"]))

METHOD = "COPOD"

VARIANT_LABELS = {
    "all": "全部变量",
    "without_vibration": "去掉振动",
    "without_acoustic": "去掉声音",
}

def _loader(array, batch_size, shuffle):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    return DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=shuffle)

def _point_scores(model, array, device, batch_size, score_fn):
    import torch

    model.eval()
    chunks = []
    with torch.no_grad():
        for (batch,) in _loader(array, batch_size, shuffle=False):
            batch = batch.to(device)
            chunks.append(score_fn(model, batch).detach().cpu())
    return torch.cat(chunks).numpy()

def _recon_score(_model, batch, pred):
    import torch

    reduce_dims = tuple(range(1, batch.dim()))
    return torch.mean((batch - pred) ** 2, dim=reduce_dims)

def _fit_recon(model, x_train, device, epochs, batch_size, lr):
    import torch
    from torch import nn

    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        total = 0.0
        count = 0
        for (batch,) in _loader(x_train, batch_size, shuffle=True):
            batch = batch.to(device)
            opt.zero_grad()
            pred = model(batch)
            loss = loss_fn(pred, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * batch.size(0)
            count += batch.size(0)
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print("    epoch {}/{} recon {:.6f}".format(epoch + 1, epochs, total / max(count, 1)), flush=True)
    return model

def _paper_epochs(name, requested):
    budget = {
        "AE-AD": 40,
        "LSTM-AD": 60,
        "Deep-SVDD": 40,
        "DAGMM": 80,
        "GNN-AD": 80,
        "INP-former": 100,
    }
    return max(int(requested), budget.get(name, int(requested)))

def run_method(condition="0-1", variant="all", epochs=24, batch_size=128, quantile=0.95):
    import time
    import traceback
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from common import binary_metrics, get_device, threshold_from_train
    from data_pipeline import build_or_load_segments, channels_for, sample_anomaly, standardize_windows

    channels = channels_for(variant)
    device = get_device()
    print(
        "异常检测 | {} | 工况 {} | {} | 通道 {} | {}".format(
            METHOD, condition, VARIANT_LABELS.get(variant, variant), len(channels), device
        ),
        flush=True,
    )
    segments = build_or_load_segments(condition, task="anomaly")
    data = sample_anomaly(segments, None, channels)
    if condition == "4-6":
        data = standardize_windows(data)
    data["condition"] = condition
    print(
        "随机划分 训练 {} 测试 {} 异常 {}".format(
            data["x_train"].shape, data["x_test"].shape, int(data["y_test"].sum())
        ),
        flush=True,
    )
    started = time.time()
    try:
        train_scores, test_scores = run_model(data, device, epochs, batch_size)
        used_quantile = 0.97 if METHOD == "INP-former" else quantile
        threshold = threshold_from_train(train_scores, used_quantile)
        pred = (test_scores > threshold).astype(np.int64)
        metrics = binary_metrics(data["y_test"], pred)
        error = ""
    except Exception:
        metrics = {"accuracy": np.nan, "fpr": np.nan, "fnr": np.nan}
        threshold = np.nan
        error = traceback.format_exc()
        print(error, flush=True)
    elapsed = time.time() - started
    out = Path(__file__).resolve().parent / "results" / "anomaly" / condition / variant / "{}_run.csv".format(METHOD)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "condition": condition,
                "variant": variant,
                "method": METHOD,
                "n_channels": len(channels),
                "accuracy": metrics["accuracy"],
                "fpr": metrics["fpr"],
                "fnr": metrics["fnr"],
                "threshold": threshold,
                "runtime_sec": elapsed,
                "error": error,
            }
        ]
    ).to_csv(out, index=False, encoding="utf-8-sig")
    if error == "":
        print(
            "   Acc {:.2f}% | FPR {:.2f}% | FNR {:.2f}% | {:.1f}s".format(
                metrics["accuracy"] * 100, metrics["fpr"] * 100, metrics["fnr"] * 100, elapsed
            ),
            flush=True,
        )
    print("明细: {}".format(out), flush=True)

def main():
    import argparse

    parser = argparse.ArgumentParser(description=METHOD)
    parser.add_argument("--condition", default="0-1", choices=["0-1"])
    parser.add_argument("--variant", default="all", choices=["all", "without_vibration", "without_acoustic"])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    run_method(args.condition, args.variant, args.epochs, args.batch_size)

if __name__ == "__main__":
    main()
