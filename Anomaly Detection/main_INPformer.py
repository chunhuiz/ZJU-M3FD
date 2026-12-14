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

import torch
from torch import nn

class INPFormer(nn.Module):

    def __init__(self, n_vars, hidden=64, n_proto=8, n_heads=4):
        super().__init__()
        self.embed = nn.Linear(n_vars, hidden)
        self.protos = nn.Parameter(torch.randn(1, n_proto, hidden) * 0.02)
        self.gather = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        self.rebuild = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        self.proj = nn.Linear(hidden, n_vars)

    def forward(self, x):
        tokens = self.embed(x)
        protos = self.protos.expand(x.size(0), -1, -1)
        gathered, _ = self.gather(protos, tokens, tokens)
        rebuilt, _ = self.rebuild(tokens, gathered, gathered)
        return self.proj(rebuilt), gathered

def inp_loss(x, recon, protos, alpha=0.2):
    recon_loss = nn.functional.mse_loss(recon, x)
    normed = nn.functional.normalize(protos, p=2, dim=-1)
    similarity = torch.bmm(normed, normed.transpose(1, 2))
    count = similarity.size(1)
    eye = torch.eye(count, dtype=torch.bool, device=protos.device).unsqueeze(0)
    off = similarity.masked_select(~eye.expand(similarity.size(0), count, count))
    diversity = off.pow(2).mean()
    return recon_loss + alpha * diversity

def run_model(
    data,
    device,
    epochs,
    batch_size,
    hidden=128,
    n_proto=16,
    n_heads=4,
    alpha=0.1,
    lr=5e-4,
    weight_decay=1e-4,
):

    x_train = data["x_train"]
    x_test = data["x_test"]
    model = INPFormer(x_train.shape[-1], hidden=hidden, n_proto=n_proto, n_heads=n_heads).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=5)
    steps = _paper_epochs("INP-former", epochs)
    model.train()
    for epoch in range(steps):
        total = 0.0
        count = 0
        for (batch,) in _loader(x_train, batch_size, shuffle=True):
            batch = batch.to(device)
            opt.zero_grad()
            recon, protos = model(batch)
            loss = inp_loss(batch, recon, protos, alpha=alpha)
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.size(0)
            count += batch.size(0)
        mean_loss = total / max(count, 1)
        scheduler.step(mean_loss)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == steps:
            print("    epoch {}/{} inp {:.6f}".format(epoch + 1, steps, mean_loss), flush=True)

    def score_fn(net, batch):
        recon, _protos = net(batch)
        return _recon_score(net, batch, recon)

    return (
        _point_scores(model, x_train, device, batch_size, score_fn),
        _point_scores(model, x_test, device, batch_size, score_fn),
    )

METHOD = "INP-former"

def run_ablation():
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from common import binary_metrics, get_device, threshold_from_train
    from data_pipeline import build_or_load_segments, channels_for, sample_anomaly

    out = Path(__file__).resolve().parent / "results" / "anomaly" / "0-1" / "inp_wide_variants_run.csv"
    device = get_device()
    print("设备 {}".format(device), flush=True)
    segments = build_or_load_segments("0-1", task="anomaly")
    rows = []
    for variant in ("without_vibration", "without_acoustic"):
        channels = channels_for(variant)
        print(">> {} 随机划分".format(variant), flush=True)
        data = sample_anomaly(segments, None, channels)
        data["condition"] = "0-1"
        started = time.time()
        try:
            train_scores, test_scores = run_model(data, device, 100, 128)
            threshold = threshold_from_train(train_scores, 0.97)
            pred = (np.asarray(test_scores) > threshold).astype(np.int64)
            metrics = binary_metrics(data["y_test"], pred)
            error = ""
        except Exception:
            import traceback

            metrics = {"accuracy": float("nan"), "fpr": float("nan"), "fnr": float("nan")}
            error = traceback.format_exc()
            print(error, flush=True)
        rows.append(
            {
                "condition": "0-1",
                "variant": variant,
                "quantile": 0.97,
                "acc": metrics["accuracy"],
                "fpr": metrics["fpr"],
                "fnr": metrics["fnr"],
                "runtime_sec": time.time() - started,
                "error": error,
            }
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        if error == "":
            print(
                "   acc {:.2f}% FPR {:.2f}% MDR {:.2f}%".format(
                    100 * metrics["accuracy"], 100 * metrics["fpr"], 100 * metrics["fnr"]
                ),
                flush=True,
            )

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

def _unused_main():
    import argparse

    parser = argparse.ArgumentParser(description=METHOD)
    parser.add_argument("--condition", default="0-1", choices=["0-1"])
    parser.add_argument("--variant", default="all", choices=["all", "without_vibration", "without_acoustic"])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    run_method(args.condition, args.variant, args.epochs, args.batch_size)

def main():
    import argparse

    parser = argparse.ArgumentParser(description=METHOD)
    parser.add_argument("--condition", default="0-1", choices=["0-1"])
    parser.add_argument("--variant", default="all", choices=["all", "without_vibration", "without_acoustic"])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ablation", action="store_true", help="去掉振动、去掉声音的宽模型")
    args = parser.parse_args()
    if args.ablation:
        run_ablation()
        return
    run_method(args.condition, args.variant, args.epochs, args.batch_size)

if __name__ == "__main__":
    main()
