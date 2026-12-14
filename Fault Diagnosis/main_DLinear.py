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

class MovingAvg(nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel
        self.pool = nn.AvgPool1d(kernel_size=kernel, stride=1)

    def forward(self, x):
        pad_left = (self.kernel - 1) // 2
        pad_right = self.kernel - 1 - pad_left
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (pad_left, pad_right), mode="replicate")
        return self.pool(xt).transpose(1, 2)

class DLinear(nn.Module):

    def __init__(
        self,
        seq_len,
        n_vars,
        n_classes,
        kernel=5,
        d_model=64,
        dropout=0.2,
        head_dim=256,
        individual=False,
        group_sizes=None,
        head_mode="mlp",
        subtract_last=False,
    ):
        super().__init__()
        self.individual = individual
        self.group_sizes = tuple(group_sizes) if group_sizes is not None else None
        self.head_mode = head_mode
        self.subtract_last = subtract_last
        self.decomp = MovingAvg(kernel)
        if individual and self.group_sizes is not None:
            raise ValueError("individual 和 group_sizes 只能开一个")
        if self.group_sizes is not None and sum(self.group_sizes) != n_vars:
            raise ValueError("group_sizes 之和必须等于通道数")
        if individual:
            self.linear_seasonal = nn.ModuleList(nn.Linear(seq_len, d_model) for _ in range(n_vars))
            self.linear_trend = nn.ModuleList(nn.Linear(seq_len, d_model) for _ in range(n_vars))
        elif self.group_sizes is not None:
            self.linear_seasonal = nn.ModuleList(nn.Linear(seq_len, d_model) for _ in self.group_sizes)
            self.linear_trend = nn.ModuleList(nn.Linear(seq_len, d_model) for _ in self.group_sizes)
        else:
            self.linear_seasonal = nn.Linear(seq_len, d_model)
            self.linear_trend = nn.Linear(seq_len, d_model)
        if head_mode == "mlp":
            self.head = nn.Sequential(
                nn.Linear(n_vars * d_model * 2, head_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(head_dim, n_classes),
            )
        elif head_mode == "channel":
            self.head = nn.Sequential(
                nn.Linear(d_model * 2, head_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(head_dim, n_classes),
            )
        elif head_mode == "direct":
            self.head = None
        else:
            raise ValueError("未知 head_mode: {}".format(head_mode))

    def encode_features(self, x):
        if self.subtract_last:
            x = x - x[:, -1:, :]
        trend = self.decomp(x)
        season = x - trend
        if self.individual:
            seasonal = torch.stack([layer(season[:, :, i]) for i, layer in enumerate(self.linear_seasonal)], dim=1)
            trend_feat = torch.stack([layer(trend[:, :, i]) for i, layer in enumerate(self.linear_trend)], dim=1)
        elif self.group_sizes is not None:
            seasonal_parts = []
            trend_parts = []
            start = 0
            for size, layer_s, layer_t in zip(self.group_sizes, self.linear_seasonal, self.linear_trend):
                seasonal_parts.append(layer_s(season[:, :, start : start + size].transpose(1, 2)))
                trend_parts.append(layer_t(trend[:, :, start : start + size].transpose(1, 2)))
                start += size
            seasonal = torch.cat(seasonal_parts, dim=1)
            trend_feat = torch.cat(trend_parts, dim=1)
        else:
            seasonal = self.linear_seasonal(season.transpose(1, 2))
            trend_feat = self.linear_trend(trend.transpose(1, 2))
        return torch.cat([seasonal, trend_feat], dim=-1)

    def forward(self, x):
        feat = self.encode_features(x)
        if self.head_mode == "channel":
            return self.head(feat).mean(dim=1)
        if self.head_mode == "direct":
            half = feat.size(-1) // 2
            return (feat[:, :, :half] + feat[:, :, half:]).mean(dim=1)
        return self.head(feat.reshape(x.size(0), -1))

METHOD = "DLinear"

N_CLASSES = 8
LOCKED = {
    ("0-1", "DNN"): "hold",
    ("0-1", "DLinear"): "step",
    ("0-1", "ETSformer"): "step",
    ("0-1", "FEDformer"): "lowreg",
    ("0-1", "GAN"): "gan-2e4",
    ("0-1", "PatchTST"): "lowreg",
    ("0-1", "Stationary"): "step",
    ("0-1", "TimesNet"): "lowreg",
    ("2-5", "DLinear"): "step",
    ("2-5", "FEDformer"): "step",
    ("2-5", "Autoformer"): "step",
    ("2-5", "LightTS"): "lowreg",
}
LOCKED_CONFIGS = {
    "long": {"epochs": 36, "batch_size": 128, "lr_scale": 0.5, "weight_decay": 1e-4, "patience": 8, "warmup": 10},
    "lowreg": {"epochs": 32, "batch_size": 128, "lr_scale": 1.0, "weight_decay": 1e-5, "patience": 8, "warmup": 8},
    "step": {"epochs": 30, "batch_size": 64, "lr_scale": 1.0, "weight_decay": 1e-4, "patience": 6, "warmup": 8},
    "hold": {"epochs": 40, "batch_size": 64, "lr_scale": 1.0, "weight_decay": 1e-4, "patience": 14, "warmup": 8},
}
VARIANT_LABELS = {
    "all": "全部变量",
    "without_vibration": "去掉振动",
    "without_acoustic": "去掉声音",
}

def _tensors(data):
    import numpy as np
    import torch

    return (
        torch.from_numpy(np.ascontiguousarray(data["x_train"], dtype=np.float32)),
        torch.from_numpy(data["y_train"].astype(np.int64)),
        torch.from_numpy(np.ascontiguousarray(data["x_test"], dtype=np.float32)),
        torch.from_numpy(data["y_test"].astype(np.int64)),
    )

def _accuracy(model, x_test, y_test, device, batch_size):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    model.eval()
    correct = 0
    total = 0
    preds = []
    loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            if isinstance(logits, tuple):
                logits = logits[-1]
            pred = torch.argmax(logits, dim=1).cpu()
            preds.append(pred)
            correct += int((pred == yb).sum())
            total += yb.numel()
    return correct / max(total, 1), torch.cat(preds).numpy()

def attach_fixed_validation(data, seed=None, ratio=0.1):
    import numpy as np

    x = data["x_train"]
    y = data["y_train"]
    rng = np.random.default_rng() if seed is None else np.random.default_rng(int(seed) + 10007)
    perm = rng.permutation(x.shape[0])
    n_val = max(1, int(round(x.shape[0] * ratio)))
    held = dict(data)
    held["x_train"] = np.ascontiguousarray(x[perm[n_val:]])
    held["y_train"] = np.ascontiguousarray(y[perm[n_val:]])
    held["x_val"] = np.ascontiguousarray(x[perm[:n_val]])
    held["y_val"] = np.ascontiguousarray(y[perm[:n_val]])
    return held

def _train_classifier(model, data, device, epochs, batch_size, lr, patience=4, warmup=8, weight_decay=1e-4, label_smoothing=0.0):
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    x_train, y_train, x_test, y_test = _tensors(data)
    x_val = torch.from_numpy(np.ascontiguousarray(data["x_val"], dtype=np.float32))
    y_val = torch.from_numpy(data["y_val"].astype(np.int64))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    best_state = None
    best_val = -1.0
    stale = 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        count = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * yb.size(0)
            count += yb.size(0)
        scheduler.step()
        val_acc, _pred = _accuracy(model, x_val, y_val, device, batch_size)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print("    epoch {}/{} loss {:.4f} val {:.2f}%".format(epoch + 1, epochs, total / max(count, 1), val_acc * 100), flush=True)
        if epoch + 1 >= warmup and stale >= patience:
            print("    early stop at epoch {}".format(epoch + 1), flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return _accuracy(model, x_test, y_test, device, batch_size)

def _window_standardize(data):
    import numpy as np

    def _zn(array):
        array = np.asarray(array, dtype=np.float32)
        mean = array.mean(axis=1, keepdims=True)
        std = np.maximum(array.std(axis=1, keepdims=True), 1e-5)
        return np.ascontiguousarray((array - mean) / std, dtype=np.float32)

    normalized = dict(data)
    for key in ("x_train", "x_val", "x_test"):
        if key in data:
            normalized[key] = _zn(data[key])
    return normalized

def _train_method(data, device, condition, variant, epochs, batch_size):
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from data_pipeline import WINDOW, channels_for

    if condition == "2-5" and METHOD == "DLinear":
        cfg = {
            "kernel": 5, "d_model": 64, "dropout": 0.2, "head_dim": 256, "head_mode": "mlp",
            "lr": 5e-4, "wd": 1e-4, "epochs": 36, "patience": 8, "batch": 64, "smooth": 0.0, "subtract_last": False,
        }
        model = DLinear(
            WINDOW, data["x_train"].shape[-1], N_CLASSES,
            kernel=cfg["kernel"], d_model=cfg["d_model"], dropout=cfg["dropout"],
            head_dim=cfg["head_dim"], head_mode=cfg["head_mode"], subtract_last=cfg["subtract_last"],
        )
        _train_classifier(
            model, data, device, cfg["epochs"], cfg["batch"], cfg["lr"],
            patience=cfg["patience"], warmup=min(8, max(cfg["epochs"] // 3, 1)),
            weight_decay=cfg["wd"], label_smoothing=cfg["smooth"],
        )
        acc, _pred = _accuracy(
            model,
            torch.from_numpy(np.ascontiguousarray(data["x_test"], dtype=np.float32)),
            torch.from_numpy(data["y_test"].astype(np.int64)),
            device,
            cfg["batch"],
        )
        return acc, None
    if condition == "2-5" and METHOD == "TimesNet":
        model = TimesNet(WINDOW, data["x_train"].shape[2], N_CLASSES, d_model=64, n_layers=2, top_k=3, pool=False, dropout=0.3).to(device)
        x_train, y_train, x_test, y_test = _tensors(data)
        x_val = torch.from_numpy(data["x_val"].astype("float32"))
        y_val = torch.from_numpy(data["y_val"].astype("int64"))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24)
        loss_fn = nn.CrossEntropyLoss()
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)
        for epoch in range(24):
            model.train()
            total = 0.0
            count = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss.item()) * yb.size(0)
                count += yb.size(0)
            scheduler.step()
            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == 24:
                val_acc, _pred = _accuracy(model, x_val, y_val, device, 32)
                print("    epoch {}/24 loss {:.4f} val {:.2f}%".format(epoch + 1, total / max(count, 1), val_acc * 100), flush=True)
        acc, _pred = _accuracy(model, x_test, y_test, device, 32)
        return acc, None
    if METHOD == "AE":
        x_train, y_train, x_test, y_test = _tensors(data)
        model = DiagnosisAE(x_train.shape[1], x_train.shape[2], N_CLASSES).to(device)
        pretrain_epochs = min(10, epochs)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        mse = nn.MSELoss()
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
        for epoch in range(pretrain_epochs):
            model.train()
            for xb, _yb in loader:
                xb = xb.to(device)
                opt.zero_grad()
                recon, _logits = model(xb)
                mse(recon, xb).backward()
                opt.step()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        ce = nn.CrossEntropyLoss()
        for epoch in range(epochs):
            model.train()
            total = 0.0
            count = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                _recon, logits = model(xb)
                loss = ce(logits, yb)
                loss.backward()
                opt.step()
                total += float(loss.item()) * yb.size(0)
                count += yb.size(0)
            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
                print("    AE cls {}/{} loss {:.4f}".format(epoch + 1, epochs, total / max(count, 1)), flush=True)
        return _accuracy(model, x_test, y_test, device, batch_size)
    if METHOD == "GAN" and variant == "all" and (condition, METHOD) in LOCKED:
        x_train, y_train, x_test, y_test = _tensors(data)
        x_val = torch.from_numpy(np.ascontiguousarray(data["x_val"], dtype=np.float32))
        y_val = torch.from_numpy(data["y_val"].astype(np.int64))
        generator = Generator(x_train.shape[1], x_train.shape[2], N_CLASSES).to(device)
        discriminator = Discriminator(x_train.shape[1], x_train.shape[2], N_CLASSES).to(device)
        opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
        ce = nn.CrossEntropyLoss()
        mse = nn.MSELoss()
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
        best_state = None
        best_val = -1.0
        for epoch in range(30):
            generator.train()
            discriminator.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                flat = xb.reshape(xb.size(0), -1)
                z = torch.randn(xb.size(0), generator.latent_dim, device=device)
                fake = generator(z, yb)
                opt_d.zero_grad()
                real_adv, real_cls = discriminator(flat)
                fake_adv, _fake_cls = discriminator(fake.detach())
                loss_d = mse(real_adv, torch.ones_like(real_adv)) + mse(fake_adv, torch.zeros_like(fake_adv)) + ce(real_cls, yb)
                loss_d.backward()
                opt_d.step()
                z = torch.randn(xb.size(0), generator.latent_dim, device=device)
                opt_g.zero_grad()
                fake = generator(z, yb)
                fake_adv, fake_cls = discriminator(fake)
                loss_g = mse(fake_adv, torch.ones_like(fake_adv)) + ce(fake_cls, yb)
                loss_g.backward()
                opt_g.step()
            val_acc, _pred = _accuracy(discriminator, x_val, y_val, device, 64)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {key: value.detach().cpu().clone() for key, value in discriminator.state_dict().items()}
            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == 30:
                print("    epoch {}/30 val {:.2f}%".format(epoch + 1, val_acc * 100), flush=True)
        if best_state is not None:
            discriminator.load_state_dict(best_state)
        acc, _pred = _accuracy(discriminator, x_test, y_test, device, 64)
        return acc, None
    if METHOD == "GAN":
        x_train, y_train, x_test, y_test = _tensors(data)
        generator = Generator(x_train.shape[1], x_train.shape[2], N_CLASSES).to(device)
        discriminator = Discriminator(x_train.shape[1], x_train.shape[2], N_CLASSES).to(device)
        opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
        ce = nn.CrossEntropyLoss()
        mse = nn.MSELoss()
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
        for epoch in range(epochs):
            generator.train()
            discriminator.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                flat = xb.reshape(xb.size(0), -1)
                z = torch.randn(xb.size(0), generator.latent_dim, device=device)
                fake = generator(z, yb)
                opt_d.zero_grad()
                real_adv, real_cls = discriminator(flat)
                fake_adv, _fake_cls = discriminator(fake.detach())
                loss_d = mse(real_adv, torch.ones_like(real_adv)) + mse(fake_adv, torch.zeros_like(fake_adv)) + ce(real_cls, yb)
                loss_d.backward()
                opt_d.step()
                z = torch.randn(xb.size(0), generator.latent_dim, device=device)
                opt_g.zero_grad()
                fake = generator(z, yb)
                fake_adv, fake_cls = discriminator(fake)
                loss_g = mse(fake_adv, torch.ones_like(fake_adv)) + ce(fake_cls, yb)
                loss_g.backward()
                opt_g.step()
            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
                acc, _pred = _accuracy(discriminator, x_test, y_test, device, batch_size)
                print("    epoch {}/{} GAN test {:.2f}%".format(epoch + 1, epochs, acc * 100), flush=True)
        return _accuracy(discriminator, x_test, y_test, device, batch_size)
    builders = {
        "DNN": DNN,
        "Stationary": globals().get("Stationary"),
        "PatchTST": globals().get("PatchTST"),
        "DLinear": globals().get("DLinear"),
        "ETSformer": globals().get("ETSformer"),
        "FEDformer": globals().get("FEDformer"),
        "Autoformer": globals().get("Autoformer"),
        "TimesNet": globals().get("TimesNet"),
        "LightTS": globals().get("LightTS"),
    }
    model = builders[METHOD](WINDOW, data["x_train"].shape[-1], N_CLASSES)
    if METHOD == "LightTS" and condition == "0-1":
        model.normalize = False
        return _train_classifier(model, data, device, 40, 64, 1e-3, patience=14, warmup=8, weight_decay=1e-4)
    if variant == "all" and (condition, METHOD) in LOCKED and METHOD != "DLinear":
        cfg = LOCKED_CONFIGS[LOCKED[(condition, METHOD)]]
        lr = (8e-4 if METHOD in {"Autoformer", "FEDformer"} else 1e-3) * cfg["lr_scale"]
        return _train_classifier(
            model, data, device, cfg["epochs"], cfg["batch_size"], lr,
            patience=cfg["patience"], warmup=cfg["warmup"], weight_decay=cfg["weight_decay"],
        )
    lr = 8e-4 if METHOD in {"Autoformer", "FEDformer"} else 1e-3
    return _train_classifier(model, data, device, epochs, batch_size, lr)

def run_method(condition="0-1", variant="all", epochs=24, batch_size=128):
    import time
    import traceback
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from common import get_device
    from data_pipeline import build_or_load_segments, center_windows, channels_for, sample_fault_diagnosis, standardize_windows

    channels = channels_for(variant)
    device = get_device()
    print(
        "故障诊断 | {} | 工况 {} | {} | 通道 {} | {}".format(
            METHOD, condition, VARIANT_LABELS.get(variant, variant), len(channels), device
        ),
        flush=True,
    )
    segments = build_or_load_segments(condition)
    data = sample_fault_diagnosis(segments, None, channels)
    if condition == "4-6":
        data = standardize_windows(data)
    if condition == "2-5" and METHOD in {"DLinear", "TimesNet"}:
        data = _window_standardize(data)
    data = attach_fixed_validation(data, None)
    print("随机划分 训练 {} 验证 {} 测试 {}".format(data["x_train"].shape, data["x_val"].shape, data["x_test"].shape), flush=True)
    started = time.time()
    try:
        acc, pred = _train_method(data, device, condition, variant, epochs, batch_size)
        error = ""
    except Exception:
        acc = np.nan
        pred = None
        error = traceback.format_exc()
        print(error, flush=True)
    elapsed = time.time() - started
    out_dir = Path(__file__).resolve().parent / "results" / "diagnosis" / condition / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{
            "condition": condition,
            "variant": variant,
            "method": METHOD,
            "n_channels": len(channels),
            "accuracy": acc,
            "runtime_sec": elapsed,
            "error": error,
        }]
    ).to_csv(out_dir / "{}_run.csv".format(METHOD), index=False, encoding="utf-8-sig")
    if error == "" and pred is not None:
        cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
        for truth, guess in zip(data["y_test"], pred):
            cm[int(truth), int(guess)] += 1
        np.savetxt(out_dir / "{}_confusion.csv".format(METHOD), cm, fmt="%d", delimiter=",")
    if error == "":
        print("   Acc {:.2f}% | {:.1f}s".format(acc * 100, elapsed), flush=True)

def main():
    import argparse

    parser = argparse.ArgumentParser(description=METHOD)
    parser.add_argument("--condition", default="0-1", choices=["0-1"])
    parser.add_argument("--variant", default="all", choices=["all", "without_vibration", "without_acoustic"])
    args = parser.parse_args()
    run_method(args.condition, args.variant)

if __name__ == "__main__":
    main()
