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

import argparse

from common import parse_name_list

N_CLASSES = 8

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
    if not preds:
        return 0.0, np.zeros(0, dtype=np.int64)
    import numpy as np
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

def _build(name, n_vars):
    if name == "Stationary":
        from main_Stationary import Stationary
        return Stationary(WINDOW, n_vars, N_CLASSES)
    if name == "PatchTST":
        from main_PatchTST import PatchTST
        return PatchTST(WINDOW, n_vars, N_CLASSES)
    if name == "DLinear":
        from main_DLinear import DLinear
        return DLinear(WINDOW, n_vars, N_CLASSES)
    if name == "ETSformer":
        from main_ETSformer import ETSformer
        return ETSformer(WINDOW, n_vars, N_CLASSES)
    if name == "FEDformer":
        from main_FEDformer import FEDformer
        return FEDformer(WINDOW, n_vars, N_CLASSES)
    if name == "Autoformer":
        from main_Autoformer import Autoformer
        return Autoformer(WINDOW, n_vars, N_CLASSES)
    if name == "TimesNet":
        from main_TimesNet import TimesNet
        return TimesNet(WINDOW, n_vars, N_CLASSES)
    if name == "LightTS":
        from main_LightTS import LightTS
        return LightTS(WINDOW, n_vars, N_CLASSES)
    raise KeyError(name)

import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import get_device, parse_name_list
from data_pipeline import ACOUSTIC_CHANNELS, WINDOW, build_or_load_segments, channels_for, sample_fault_diagnosis

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results" / "fusion"
METHODS = (
    "Stationary",
    "PatchTST",
    "DLinear",
    "ETSformer",
    "FEDformer",
    "Autoformer",
    "TimesNet",
    "LightTS",
)
TIME_MODELS = {"Stationary", "ETSformer", "FEDformer", "Autoformer", "TimesNet"}
WIDE_MODELS = {"DLinear", "LightTS", "Autoformer", "ETSformer"}
AUX_WEIGHT = 0.3

def _split_index(channels):
    acoustic = set(ACOUSTIC_CHANNELS)
    contact = [i for i, channel in enumerate(channels) if channel not in acoustic]
    sound = [i for i, channel in enumerate(channels) if channel in acoustic]
    return contact, sound

def _window_norm(x):
    from main_LightTS import _window_norm as window_norm

    return window_norm(x)

def encode_sequence(model, x, *, restore_level=True):
    from main_Autoformer import Autoformer
    from main_DLinear import DLinear
    from main_ETSformer import ETSformer
    from main_FEDformer import FEDformer
    from main_LightTS import LightTS
    from main_PatchTST import PatchTST
    from main_Stationary import Stationary
    from main_TimesNet import TimesNet

    if isinstance(model, Stationary):
        stats = torch.stack([x.mean(dim=(1, 2)), x.std(dim=(1, 2))], dim=1)
        h = model.embed(x)
        mean = h.mean(dim=1, keepdim=True)
        std = h.std(dim=1, keepdim=True) + 1e-5
        h = (h - mean) / std
        for layer in model.layers:
            attended = model.destationary(h, stats)
            h = layer(attended.transpose(0, 1)).transpose(0, 1)
        scaled = h * std
        return scaled + mean if restore_level else scaled
    if isinstance(model, PatchTST):
        bsz, _t, channels = x.shape
        patches = x.transpose(1, 2).reshape(bsz * channels, model.n_patches, model.patch)
        h = model.encoder(model.embed(patches) + model.pos)
        return h.mean(dim=1).view(bsz, channels, -1)
    if isinstance(model, DLinear):
        features = model.encode_features(x)
        if features.size(-1) == 128:
            return features.view(*features.shape[:-1], 2, 64).mean(dim=-2)
        return features
    if isinstance(model, ETSformer):
        trend = model.trend(x)
        return model.encoder(model.proj(x - trend))
    if isinstance(model, FEDformer):
        h = model.proj(x)
        h = model.norm1(h + model.block1(h))
        h = model.norm2(h + model.ff(model.block2(h)))
        return h
    if isinstance(model, Autoformer):
        seasonal = model.proj(x)
        if model.use_pos:
            seasonal = seasonal + model.pos
        trend = torch.zeros_like(seasonal)
        for layer in model.layers:
            seasonal, extra = layer(seasonal)
            trend = trend + extra
        return seasonal
    if isinstance(model, TimesNet):
        h = model.embed(x)
        for block in model.blocks:
            h = model.norm(block(h))
        return h
    if isinstance(model, LightTS):
        if model.normalize:
            x = _window_norm(x)
        bsz, _t, channels = x.shape
        cont = x.reshape(bsz, model.n_chunk, model.chunk, channels).permute(0, 1, 3, 2)
        cont = model.continuous(cont).permute(0, 2, 1, 3).reshape(bsz, channels, -1)
        cont = model.continuous_pool(cont)
        inte = x.reshape(bsz, model.chunk, model.n_chunk, channels).permute(0, 1, 3, 2)
        inte = model.interval(inte).permute(0, 2, 1, 3).reshape(bsz, channels, -1)
        inte = model.interval_pool(inte)
        features = torch.cat([cont, inte], dim=-1)
        if features.size(-1) == 128:
            return features.view(*features.shape[:-1], 2, 64).mean(dim=-2)
        return features
    raise TypeError("没有序列特征接口: {}".format(type(model).__name__))

def fusion_tokens(model, x, *, restore_level=True):
    from main_Autoformer import Autoformer
    from main_DLinear import DLinear
    from main_ETSformer import ETSformer
    from main_LightTS import LightTS

    if isinstance(model, DLinear):
        return model.encode_features(x)
    if isinstance(model, LightTS):
        if model.normalize:
            x = _window_norm(x)
        bsz, _t, channels = x.shape
        cont = x.reshape(bsz, model.n_chunk, model.chunk, channels).permute(0, 1, 3, 2)
        cont = model.continuous(cont).permute(0, 2, 1, 3).reshape(bsz, channels, -1)
        cont = model.continuous_pool(cont)
        inte = x.reshape(bsz, model.chunk, model.n_chunk, channels).permute(0, 1, 3, 2)
        inte = model.interval(inte).permute(0, 2, 1, 3).reshape(bsz, channels, -1)
        inte = model.interval_pool(inte)
        return torch.cat([cont, inte], dim=-1)
    if isinstance(model, Autoformer):
        seasonal = model.proj(x)
        if model.use_pos:
            seasonal = seasonal + model.pos
        trend = torch.zeros_like(seasonal)
        for layer in model.layers:
            seasonal, extra = layer(seasonal)
            trend = trend + extra
        return torch.cat([seasonal, trend], dim=-1)
    if isinstance(model, ETSformer):
        trend = model.trend(x)
        seasonal = model.encoder(model.proj(x - trend))
        mode = getattr(model, "token_mode", "cat")
        if mode == "seasonal":
            return seasonal
        level = model.proj(trend)
        if mode == "sum":
            return seasonal + level
        return torch.cat([seasonal, level], dim=-1)
    return encode_sequence(model, x, restore_level=restore_level)

class _CrossBlock(nn.Module):

    def __init__(self, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm_ff = nn.LayerNorm(d_model)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.ff[-1].weight)
        nn.init.zeros_(self.ff[-1].bias)

    def forward(self, query, context):
        q = self.norm_q(query)
        kv = self.norm_kv(context)
        attended, _weights = self.attn(q, kv, kv, need_weights=False)
        hidden = query + attended
        return hidden + self.ff(self.norm_ff(hidden))

class CrossModalFusion(nn.Module):

    def __init__(
        self,
        name,
        contact_idx,
        acoustic_idx,
        n_classes=N_CLASSES,
        scale_only=False,
        use_cross=True,
        pool="meanmax",
        token_mode="cat",
        ets_kernel=5,
        ets_dropout=0.1,
    ):
        super().__init__()
        if scale_only and name != "Stationary":
            raise ValueError("scale_only requires Stationary")
        if pool not in {"meanmax", "mean"}:
            raise ValueError("未知 pool: {}".format(pool))
        if token_mode not in {"cat", "sum", "seasonal"}:
            raise ValueError("未知 token_mode: {}".format(token_mode))
        self.scale_only = scale_only
        self.use_cross = use_cross
        self.pool = pool
        self.contact_idx = list(contact_idx)
        self.acoustic_idx = list(acoustic_idx)
        self.time_tokens = name in TIME_MODELS
        custom_ets = name == "ETSformer" and (token_mode != "cat" or ets_kernel != 5 or ets_dropout != 0.1)
        if custom_ets:
            from main_ETSformer import ETSformer

            self.contact_net = ETSformer(
                WINDOW, len(self.contact_idx), n_classes, kernel=ets_kernel, dropout=ets_dropout
            )
            self.acoustic_net = ETSformer(
                WINDOW, len(self.acoustic_idx), n_classes, kernel=ets_kernel, dropout=ets_dropout
            )
            self.contact_net.token_mode = token_mode
            self.acoustic_net.token_mode = token_mode
            width = 128 if token_mode == "cat" else 64
        else:
            width = 128 if name in WIDE_MODELS else 64
            self.contact_net = _build(name, len(self.contact_idx))
            self.acoustic_net = _build(name, len(self.acoustic_idx))
        self.block_c = _CrossBlock(width)
        self.block_a = _CrossBlock(width)
        time_width = width if pool == "mean" else width * 2
        pooled_c = time_width if self.time_tokens else len(self.contact_idx) * width
        pooled_a = time_width if self.time_tokens else len(self.acoustic_idx) * width
        self.aux_c = nn.Linear(pooled_c, n_classes)
        self.aux_a = nn.Linear(pooled_a, n_classes)
        self.head = nn.Sequential(
            nn.Linear(pooled_c + pooled_a, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, n_classes),
        )

    def _summarize(self, tokens):
        if self.time_tokens:
            if self.pool == "mean":
                return tokens.mean(dim=1)
            return torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=-1)
        return tokens.reshape(tokens.size(0), -1)

    def forward(self, x, return_aux=False):
        contact = fusion_tokens(self.contact_net, x[:, :, self.contact_idx], restore_level=not self.scale_only)
        acoustic = fusion_tokens(self.acoustic_net, x[:, :, self.acoustic_idx], restore_level=not self.scale_only)
        if self.use_cross:
            rich_c = self.block_c(contact, acoustic)
            rich_a = self.block_a(acoustic, contact)
        else:
            rich_c, rich_a = contact, acoustic
        fused = torch.cat([self._summarize(rich_c), self._summarize(rich_a)], dim=-1)
        logits = self.head(fused)
        if not return_aux:
            return logits
        return logits, self.aux_c(self._summarize(contact)), self.aux_a(self._summarize(acoustic))

def _train(
    model,
    data,
    device,
    epochs,
    batch_size,
    lr,
    patience=5,
    warmup=8,
    aux_weight=None,
    label_smoothing=0.05,
    fusion_lr_mult=1.5,
    weight_decay=1e-4,
):
    if aux_weight is None:
        aux_weight = AUX_WEIGHT
    x_train, y_train, x_test, y_test = _tensors(data)
    x_val = torch.from_numpy(np.ascontiguousarray(data["x_val"], dtype=np.float32))
    y_val = torch.from_numpy(data["y_val"].astype(np.int64))
    model.to(device)
    backbone = list(model.contact_net.parameters()) + list(model.acoustic_net.parameters())
    fusion_params = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("contact_net.") and not name.startswith("acoustic_net.")
    ]
    opt = torch.optim.AdamW(
        [
            {"params": backbone, "lr": lr},
            {"params": fusion_params, "lr": lr * fusion_lr_mult},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    best_state = None
    best_val = -1.0
    stale = 0
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits, aux_c, aux_a = model(xb, return_aux=True)
            loss = loss_fn(logits, yb) + aux_weight * (loss_fn(aux_c, yb) + loss_fn(aux_a, yb))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()
        val_acc, _pred = _accuracy(model, x_val, y_val, device, batch_size)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print("    epoch {}/{} val {:.2f}%".format(epoch + 1, epochs, val_acc * 100), flush=True)
        if epoch + 1 >= warmup and stale >= patience:
            print("    early stop at epoch {}".format(epoch + 1), flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_val = best_val
    acc, _pred = _accuracy(model, x_test, y_test, device, batch_size)
    return acc

ETS25_PATH = RESULT_DIR / "etsformer_25_wnorm_fusion.csv"

def _window_standardize(data):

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

def _ets25_done():
    if not ETS25_PATH.exists():
        return set()
    frame = pd.read_csv(ETS25_PATH)
    if "error" in frame.columns:
        error = frame["error"].fillna("").astype(str).str.strip()
        frame = frame[error.isin(["", "nan"])]
    return set(int(seed) for seed in frame["seed"].tolist())

def _save_ets25(seed, accuracy, elapsed, error):
    rows = pd.read_csv(ETS25_PATH).to_dict("records") if ETS25_PATH.exists() else []
    rows = [row for row in rows if int(row.get("seed")) != int(seed)]
    rows.append(
        {
            "condition": "2-5",
            "method": "ETSformer",
            "seed": seed,
            "accuracy": accuracy,
            "runtime_sec": elapsed,
            "error": error,
        }
    )
    ETS25_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ETS25_PATH, index=False, encoding="utf-8-sig")

def _row_ok(row):
    error = row.get("error", "")
    if error is None or (isinstance(error, float) and np.isnan(error)):
        return True
    text = str(error).strip()
    return text == "" or text.lower() == "nan"

ETS25_SUM_WNORM = {
    "token_mode": "sum",
    "kernel": 9,
    "dropout": 0.1,
    "lr": 5e-4,
    "aux": 0.05,
    "smooth": 0.0,
    "epochs": 24,
    "patience": 8,
    "warmup": 4,
    "batch": 128,
    "fusion_mult": 1.0,
}
STATIONARY_25_SCALE_LAST = {
    "epochs": 16,
    "batch": 128,
    "lr": 1e-3,
    "wd": 1e-4,
    "aux": 0.1,
    "smooth": 0.0,
    "patience": 99,
    "warmup": 99,
    "use_val": False,
    "use_cross": True,
    "scale_only": True,
    "pool": "mean",
    "dropout": 0.1,
}

def _fit_etsformer_25(data, contact_idx, acoustic_idx, device):
    cfg = ETS25_SUM_WNORM
    model = CrossModalFusion(
        "ETSformer",
        contact_idx,
        acoustic_idx,
        token_mode=cfg["token_mode"],
        ets_kernel=cfg["kernel"],
        ets_dropout=cfg["dropout"],
    )
    accuracy = _train(
        model,
        data,
        device,
        epochs=cfg["epochs"],
        batch_size=cfg["batch"],
        lr=cfg["lr"],
        patience=cfg["patience"],
        warmup=cfg["warmup"],
        aux_weight=cfg["aux"],
        label_smoothing=cfg["smooth"],
        fusion_lr_mult=cfg["fusion_mult"],
    )
    return accuracy, float(getattr(model, "best_val", np.nan))

def _train_stationary_25(data, device, contact_idx, acoustic_idx):
    cfg = STATIONARY_25_SCALE_LAST
    model = CrossModalFusion(
        "Stationary",
        contact_idx,
        acoustic_idx,
        scale_only=cfg["scale_only"],
        use_cross=cfg["use_cross"],
        pool=cfg["pool"],
    ).to(device)
    model.head[2].p = cfg["dropout"]
    x_train, y_train, x_test, y_test = _tensors(data)
    x_val = torch.from_numpy(np.ascontiguousarray(data["x_val"], dtype=np.float32))
    y_val = torch.from_numpy(data["y_val"].astype(np.int64))
    backbone = list(model.contact_net.parameters()) + list(model.acoustic_net.parameters())
    fusion_params = []
    for name, parameter in model.named_parameters():
        if name.startswith("contact_net.") or name.startswith("acoustic_net."):
            continue
        if (not cfg["use_cross"]) and (name.startswith("block_c.") or name.startswith("block_a.")):
            continue
        fusion_params.append(parameter)
    opt = torch.optim.AdamW(
        [{"params": backbone, "lr": cfg["lr"]}, {"params": fusion_params, "lr": cfg["lr"] * 1.5}],
        weight_decay=cfg["wd"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg["epochs"], 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["smooth"])
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=cfg["batch"], shuffle=True)
    best_state = None
    best_val = -1.0
    stale = 0
    last_val = 0.0
    for epoch in range(cfg["epochs"]):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits, aux_c, aux_a = model(xb, return_aux=True)
            loss = loss_fn(logits, yb)
            if cfg["aux"] > 0:
                loss = loss + cfg["aux"] * (loss_fn(aux_c, yb) + loss_fn(aux_a, yb))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()
        val_acc, _pred = _accuracy(model, x_val, y_val, device, cfg["batch"])
        last_val = val_acc
        if cfg["use_val"] and val_acc > best_val:
            best_val = val_acc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == cfg["epochs"]:
            print("    epoch {}/{} val {:.2f}%".format(epoch + 1, cfg["epochs"], val_acc * 100), flush=True)
        if cfg["use_val"] and epoch + 1 >= cfg["warmup"] and stale >= cfg["patience"]:
            print("    early stop at epoch {}".format(epoch + 1), flush=True)
            break
    if cfg["use_val"] and best_state is not None:
        model.load_state_dict(best_state)
        val_report = best_val
    else:
        val_report = last_val
    test_acc, _pred = _accuracy(model, x_test, y_test, device, cfg["batch"])
    return val_report, test_acc

def run_fusion(methods, epochs=24, batch_size=128, conditions=("0-1",),
               scale_only=False, result_dir=RESULT_DIR):
    if scale_only and any(name != "Stationary" for name in methods):
        raise ValueError("--stationary-scale-only requires --methods Stationary")
    unknown = [name for name in methods if name not in METHODS]
    if unknown:
        raise ValueError("未知融合模型: {}".format(", ".join(unknown)))
    if WINDOW != 24:
        raise RuntimeError("融合实验应使用窗长 24")
    channels = channels_for("all")
    contact_idx, acoustic_idx = _split_index(channels)
    device = get_device()
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / "fusion_run.csv"
    rows = []
    for condition in conditions:
        segments = build_or_load_segments(condition, task="fusion")
        data = attach_fixed_validation(sample_fault_diagnosis(segments, None, channels), None)
        print(
            "融合 {} 随机划分 训练 {} 接触 {} 声音 {}".format(
                condition, data["x_train"].shape, len(contact_idx), len(acoustic_idx)
            ),
            flush=True,
        )
        for name in methods:
            print(">> {} {}".format(name, condition), flush=True)
            started = time.time()
            try:
                if condition == "2-5" and name in {"DLinear", "TimesNet"} and not scale_only:
                    trained = _window_standardize(data)
                    model = CrossModalFusion(name, contact_idx, acoustic_idx)
                    if name == "DLinear":
                        accuracy = _train(
                            model, trained, device, epochs=36, batch_size=64, lr=5e-4, patience=8, warmup=8
                        )
                    else:
                        accuracy = _train(
                            model, trained, device, epochs=24, batch_size=128, lr=1e-3, patience=5, warmup=8
                        )
                elif name == "ETSformer" and condition == "2-5":
                    trained = _window_standardize(data)
                    accuracy, _val_acc = _fit_etsformer_25(trained, contact_idx, acoustic_idx, device)
                elif name == "Stationary" and condition == "2-5" and not scale_only:
                    _val_acc, accuracy = _train_stationary_25(data, device, contact_idx, acoustic_idx)
                else:
                    model = CrossModalFusion(name, contact_idx, acoustic_idx, scale_only=scale_only)
                    if name == "LightTS" and condition == "0-1":
                        model.contact_net.normalize = False
                        model.acoustic_net.normalize = False
                    lr = 8e-4 if name in {"Autoformer", "FEDformer"} else 1e-3
                    accuracy = _train(model, data, device, epochs, batch_size, lr)
                error = ""
            except Exception:
                accuracy = np.nan
                error = traceback.format_exc()
                print(error, flush=True)
            rows.append(
                {
                    "condition": condition,
                    "method": name,
                    "accuracy": accuracy,
                    "runtime_sec": time.time() - started,
                    "error": error,
                }
            )
            pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
            if error == "":
                print("   测试 {:.2f}%".format(accuracy * 100), flush=True)
    return pd.DataFrame(rows)

METHOD = "Stationary"

def main():
    import argparse

    from common import parse_name_list

    parser = argparse.ArgumentParser(description=METHOD)
    parser.add_argument("--conditions", default="0-1")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    run_fusion(
        [METHOD],
        epochs=args.epochs,
        batch_size=args.batch_size,
        conditions=tuple(parse_name_list(args.conditions)),
    )

if __name__ == "__main__":
    main()
