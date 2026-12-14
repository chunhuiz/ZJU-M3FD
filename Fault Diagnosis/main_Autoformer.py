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

class AutoCorrelation(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, factor=1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.factor = factor
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        bsz, length, _ = x.shape
        q = self.q(x).view(bsz, length, self.n_heads, self.d_head).permute(0, 2, 3, 1)
        k = self.k(x).view(bsz, length, self.n_heads, self.d_head).permute(0, 2, 3, 1)
        v = self.v(x).view(bsz, length, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        corr = torch.fft.irfft(
            torch.fft.rfft(q, dim=-1) * torch.conj(torch.fft.rfft(k, dim=-1)),
            n=length,
            dim=-1,
        )
        delay_logit = corr.mean(dim=2)
        top_k = max(1, int(self.factor * math.log(max(length, 2))))
        top_k = min(top_k, length)
        weights, delays = torch.topk(delay_logit, k=top_k, dim=-1)
        weights = self.drop(torch.softmax(weights, dim=-1))
        time_index = torch.arange(length, device=v.device).view(1, 1, 1, length)
        source = (time_index - delays[:, :, :, None]) % length
        source = source.unsqueeze(-1).expand(-1, -1, -1, -1, self.d_head)
        chosen = torch.gather(
            v.unsqueeze(2).expand(-1, -1, top_k, -1, -1),
            3,
            source,
        )
        aggregated = torch.sum(chosen * weights[:, :, :, None, None], dim=2)
        aggregated = aggregated.permute(0, 2, 1, 3).contiguous().view(bsz, length, -1)
        return self.out(aggregated)

class AutoformerLayer(nn.Module):
    def __init__(self, d_model, n_heads, kernel=5, dropout=0.1, factor=1):
        super().__init__()
        self.corr = AutoCorrelation(d_model, n_heads, dropout, factor=factor)
        self.decomp1 = MovingAvg(kernel)
        self.decomp2 = MovingAvg(kernel)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.trend_proj = nn.Linear(d_model, d_model)

    def forward(self, seasonal):
        seasonal = self.norm1(seasonal + self.corr(seasonal))
        trend = self.decomp1(seasonal)
        seasonal = seasonal - trend
        seasonal = self.norm2(seasonal + self.ff(seasonal))
        trend2 = self.decomp2(seasonal)
        seasonal = seasonal - trend2
        return seasonal, self.trend_proj(trend + trend2)

class Autoformer(nn.Module):
    def __init__(self, seq_len, n_vars, n_classes, d_model=64, n_heads=4, n_layers=2, kernel=5, use_pos=False, dropout=0.2, factor=1):
        super().__init__()
        self.proj = nn.Linear(n_vars, d_model)
        self.use_pos = use_pos
        if use_pos:
            self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [AutoformerLayer(d_model, n_heads, kernel=kernel, dropout=dropout, factor=factor) for _ in range(n_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        seasonal = self.proj(x)
        if self.use_pos:
            seasonal = seasonal + self.pos
        trend = torch.zeros_like(seasonal)
        for layer in self.layers:
            seasonal, extra = layer(seasonal)
            trend = trend + extra
        fused = torch.cat([seasonal.mean(dim=1), trend.mean(dim=1)], dim=1)
        return self.head(fused)

METHOD = "Autoformer"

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
