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

def flatten_windows(x):
    return np.asarray(x, dtype=np.float32).reshape(x.shape[0], -1)

class DAGMM(nn.Module):

    def __init__(self, input_dim, z_dim=3, n_gmm=3, hidden=(128, 32), dropout=0.5):
        super().__init__()
        self.n_gmm = n_gmm
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden[0]),
            nn.Tanh(),
            nn.Linear(hidden[0], hidden[1]),
            nn.Tanh(),
            nn.Linear(hidden[1], z_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, hidden[1]),
            nn.Tanh(),
            nn.Linear(hidden[1], hidden[0]),
            nn.Tanh(),
            nn.Linear(hidden[0], input_dim),
        )
        self.estimation = nn.Sequential(
            nn.Linear(z_dim + 2, hidden[1]),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], n_gmm),
            nn.Softmax(dim=1),
        )

    def forward(self, x):
        z_c = self.encoder(x)
        x_hat = self.decoder(z_c)
        rec_cos = nn.functional.cosine_similarity(x, x_hat, dim=1).unsqueeze(1)
        rec_euc = torch.norm(x - x_hat, p=2, dim=1) / torch.norm(x, p=2, dim=1).clamp_min(1e-6)
        z = torch.cat([z_c, rec_euc.unsqueeze(1), rec_cos], dim=1)
        gamma = self.estimation(z)
        return x_hat, z, gamma

class SequenceDAGMM(nn.Module):

    def __init__(self, n_vars, hidden=64, n_gmm=3):
        super().__init__()
        self.lstm = nn.LSTM(n_vars, hidden, num_layers=1, batch_first=True)
        self.pred = nn.Linear(hidden, n_vars)
        self.estimation = nn.Sequential(
            nn.Linear(2, 16),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(16, n_gmm),
            nn.Softmax(dim=1),
        )

    def forward(self, x):
        out, _state = self.lstm(x)
        pred = self.pred(out[:, :-1, :])
        target = x[:, 1:, :]
        flat_pred = pred.reshape(x.size(0), -1)
        flat_true = target.reshape(x.size(0), -1)
        rec_euc = torch.norm(flat_pred - flat_true, p=2, dim=1) / torch.norm(flat_true, p=2, dim=1).clamp_min(1e-6)
        rec_cos = nn.functional.cosine_similarity(flat_pred, flat_true, dim=1)
        z = torch.stack([rec_euc, rec_cos], dim=1)
        return pred, target, z, self.estimation(z)

def dagmm_statistics(z, gamma):
    denom = gamma.sum(dim=0).clamp_min(1e-6)
    phi = (denom / gamma.size(0)).clamp_min(1e-6)
    mu = torch.einsum("nk,nd->kd", gamma, z) / denom.unsqueeze(1)
    eye = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    covs = []
    penalty = z.new_zeros(())
    for index in range(gamma.size(1)):
        diff = z - mu[index]
        cov = torch.einsum("n,nd,ne->de", gamma[:, index], diff, diff) / denom[index]
        cov = cov + eye * 1e-6
        covs.append(cov)
        penalty = penalty + torch.sum(1.0 / torch.diagonal(cov).clamp_min(1e-6))
    return phi, mu, torch.stack(covs, dim=0), penalty

def dagmm_energy(z, phi, mu, cov):
    dim = z.size(1)
    terms = []
    for index in range(phi.numel()):
        diff = z - mu[index]
        solved = torch.linalg.solve(cov[index], diff.transpose(0, 1)).transpose(0, 1)
        dist = torch.sum(diff * solved, dim=1)
        _sign, logdet = torch.linalg.slogdet(cov[index])
        log_norm = 0.5 * (dim * math.log(2.0 * math.pi) + logdet)
        terms.append(torch.log(phi[index]) - log_norm - 0.5 * dist)
    return -torch.logsumexp(torch.stack(terms, dim=1), dim=1)

def _dagmm_forward_all(model, array, device, batch_size):
    zs = []
    gammas = []
    model.eval()
    with torch.no_grad():
        for (batch,) in _loader(array, batch_size, shuffle=False):
            _recon, z, gamma = model(batch.to(device))
            zs.append(z)
            gammas.append(gamma)
    return torch.cat(zs, dim=0), torch.cat(gammas, dim=0)

def _run_dagmm_sequence(data, device, batch_size):
    x_train = data["x_train"]
    x_test = data["x_test"]
    model = SequenceDAGMM(x_train.shape[-1]).to(device)
    opt = torch.optim.Adam(list(model.lstm.parameters()) + list(model.pred.parameters()), lr=1e-3)
    loss_fn = nn.MSELoss()
    pretrain_epochs = 40
    estimate_epochs = 20
    model.train()
    for epoch in range(pretrain_epochs):
        total = 0.0
        count = 0
        for (batch,) in _loader(x_train, batch_size, shuffle=True):
            batch = batch.to(device)
            opt.zero_grad()
            pred, target, _z, _gamma = model(batch)
            loss = loss_fn(pred, target)
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.size(0)
            count += batch.size(0)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == pretrain_epochs:
            print(
                "    DAGMM pretrain {}/{} pred {:.6f}".format(epoch + 1, pretrain_epochs, total / max(count, 1)),
                flush=True,
            )

    for parameter in list(model.lstm.parameters()) + list(model.pred.parameters()):
        parameter.requires_grad_(False)
    opt = torch.optim.Adam(model.estimation.parameters(), lr=1e-3)
    estimate_batch = max(int(batch_size), 256)
    for epoch in range(estimate_epochs):
        total = 0.0
        count = 0
        model.train()
        for (batch,) in _loader(x_train, estimate_batch, shuffle=True):
            batch = batch.to(device)
            opt.zero_grad()
            _pred, _target, z, gamma = model(batch)
            try:
                phi, mu, cov, penalty = dagmm_statistics(z, gamma)
                energy = dagmm_energy(z, phi, mu, cov)
                loss = energy.mean() + 0.005 * penalty
            except RuntimeError:
                continue
            if not torch.isfinite(loss):
                continue
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.size(0)
            count += batch.size(0)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == estimate_epochs:
            print(
                "    DAGMM estimate {}/{} energy {:.6f}".format(epoch + 1, estimate_epochs, total / max(count, 1)),
                flush=True,
            )

    zs = []
    gammas = []
    model.eval()
    with torch.no_grad():
        for (batch,) in _loader(x_train, estimate_batch, shuffle=False):
            _pred, _target, z, gamma = model(batch.to(device))
            zs.append(z)
            gammas.append(gamma)
    phi, mu, cov, _penalty = dagmm_statistics(torch.cat(zs), torch.cat(gammas))

    def scores(array):
        chunks = []
        with torch.no_grad():
            for (batch,) in _loader(array, estimate_batch, shuffle=False):
                _pred, _target, z, _gamma = model(batch.to(device))
                chunks.append(dagmm_energy(z, phi, mu, cov).cpu())
        return torch.cat(chunks).numpy()

    return scores(x_train), scores(x_test)

def run_model(data, device, epochs, batch_size):
    if data.get("condition") == "4-6":
        return _run_dagmm_sequence(data, device, batch_size)
    flat_train = flatten_windows(data["x_train"])
    flat_test = flatten_windows(data["x_test"])
    model = DAGMM(flat_train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rec_loss = nn.MSELoss()
    steps = _paper_epochs("DAGMM", epochs)
    model.train()
    for epoch in range(20):
        total = 0.0
        count = 0
        for (batch,) in _loader(flat_train, batch_size, shuffle=True):
            batch = batch.to(device)
            opt.zero_grad()
            recon, _z, _gamma = model(batch)
            loss = rec_loss(recon, batch)
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.size(0)
            count += batch.size(0)
        if epoch == 0 or epoch + 1 == 20:
            print("    DAGMM pretrain {}/20 recon {:.6f}".format(epoch + 1, total / max(count, 1)), flush=True)
    for epoch in range(steps):
        total = 0.0
        count = 0
        for (batch,) in _loader(flat_train, batch_size, shuffle=True):
            batch = batch.to(device)
            opt.zero_grad()
            recon, z, gamma = model(batch)
            try:
                phi, mu, cov, penalty = dagmm_statistics(z, gamma)
                energy = dagmm_energy(z, phi, mu, cov)
                loss = rec_loss(recon, batch) + 0.1 * energy.mean() + 0.005 * penalty
            except RuntimeError:
                opt.zero_grad()
                continue
            if not torch.isfinite(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * batch.size(0)
            count += batch.size(0)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == steps:
            print("    epoch {}/{} dagmm {:.6f}".format(epoch + 1, steps, total / max(count, 1)), flush=True)

    z_train, gamma_train = _dagmm_forward_all(model, flat_train, device, batch_size)
    phi, mu, cov, _penalty = dagmm_statistics(z_train, gamma_train)
    z_test, _gamma_test = _dagmm_forward_all(model, flat_test, device, batch_size)
    with torch.no_grad():
        train_scores = dagmm_energy(z_train, phi, mu, cov).cpu().numpy()
        test_scores = dagmm_energy(z_test, phi, mu, cov).cpu().numpy()
    return train_scores, test_scores

METHOD = "DAGMM"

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
