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
import torch
from torch import nn

def flatten_windows(x):
    return np.asarray(x, dtype=np.float32).reshape(x.shape[0], -1)

class _GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, edge_index):
        x = self.lin(x)
        num_nodes = x.size(0)
        loops = torch.arange(num_nodes, device=x.device)
        loops = torch.stack([loops, loops], dim=0)
        edges = torch.cat([edge_index, loops], dim=1)
        src, dst = edges[0], edges[1]
        ones = torch.ones(dst.size(0), device=x.device, dtype=x.dtype)
        degree = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
        degree.index_add_(0, dst, ones)
        scale = degree.clamp_min(1e-12).pow(-0.5)
        norm = scale[src] * scale[dst]
        messages = x[src] * norm.unsqueeze(1)
        out = torch.zeros_like(x)
        out.index_add_(0, dst, messages)
        return out + self.bias

class GNNAD(nn.Module):

    def __init__(self, in_dim, hidden=32, latent=16):
        super().__init__()
        self.conv1 = _GCNLayer(in_dim, hidden)
        self.conv2 = _GCNLayer(hidden, latent)
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, x, edge_index):
        hidden = torch.relu(self.conv1(x, edge_index))
        latent = self.conv2(hidden, edge_index)
        return self.decoder(latent)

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

def knn_edges(features, k):
    from sklearn.neighbors import NearestNeighbors

    k = min(k, features.shape[0] - 1)
    knn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    knn.fit(features)
    indices = knn.kneighbors(features, return_distance=False)
    src = np.repeat(np.arange(features.shape[0]), k)
    dst = indices[:, 1:].reshape(-1)
    pairs = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])], axis=0)
    return torch.from_numpy(pairs.astype(np.int64))

def build_adjacency(edge_index, n_nodes):
    adj = [[] for _ in range(n_nodes)]
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    for source, target in zip(src, dst):
        adj[source].append(target)
    return adj

def query_subgraph_edges(neighbor_ids, adj):
    local = {int(node): index for index, node in enumerate(neighbor_ids)}
    query = len(neighbor_ids)
    src = []
    dst = []
    for index, node in enumerate(neighbor_ids):
        node = int(node)
        for other in adj[node]:
            mapped = local.get(int(other))
            if mapped is not None and mapped != index:
                src.append(mapped)
                dst.append(index)
        src.append(index)
        dst.append(query)
        src.append(query)
        dst.append(index)
    return torch.tensor([src, dst], dtype=torch.long)

def run_model(data, device, epochs, batch_size):
    del batch_size
    flat_train = flatten_windows(data["x_train"])
    flat_test = flatten_windows(data["x_test"])
    train_x = torch.from_numpy(flat_train).to(device)
    edges = knn_edges(flat_train, k=10).to(device)
    adjacency = build_adjacency(edges.detach().cpu(), flat_train.shape[0])
    model = GNNAD(flat_train.shape[1], hidden=64, latent=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    steps = _paper_epochs("GNN-AD", epochs)
    model.train()
    for epoch in range(steps):
        opt.zero_grad()
        recon = model(train_x, edges)
        loss = nn.functional.mse_loss(recon, train_x)
        loss.backward()
        opt.step()
        if epoch == 0 or (epoch + 1) % 20 == 0 or epoch + 1 == steps:
            print("    epoch {}/{} gnn {:.6f}".format(epoch + 1, steps, float(loss.item())), flush=True)

    model.eval()
    from sklearn.neighbors import NearestNeighbors

    knn = NearestNeighbors(n_neighbors=11, metric="euclidean")
    knn.fit(flat_train)
    train_neighbors = knn.kneighbors(flat_train, return_distance=False)[:, 1:]
    test_neighbors = knn.kneighbors(flat_test, n_neighbors=10, return_distance=False)
    train_scores = _subgraph_scores(model, flat_train, flat_train, train_neighbors, adjacency, device)
    test_scores = _subgraph_scores(model, flat_train, flat_test, test_neighbors, adjacency, device)
    return train_scores, test_scores

def _subgraph_scores(model, base, queries, neighbor_ids, adjacency, device):
    scores = np.empty(queries.shape[0], dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for index in range(queries.shape[0]):
            chosen = neighbor_ids[index]
            nodes = torch.from_numpy(np.concatenate([base[chosen], queries[index : index + 1]], axis=0)).to(device)
            edge_index = query_subgraph_edges(chosen, adjacency).to(device)
            recon = model(nodes, edge_index)
            scores[index] = float(torch.mean((recon[-1] - nodes[-1]) ** 2).item())
    return scores

METHOD = "GNN-AD"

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
