
import os
import random

import numpy as np
import torch

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    threads = max(1, min(8, os.cpu_count() or 1))
    torch.set_num_threads(threads)
    return torch.device("cpu")

def binary_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = max(tp + tn + fp + fn, 1)
    acc = (tp + tn) / total
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    return {
        "accuracy": float(acc),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }

def threshold_from_train(train_scores, quantile):
    return float(np.quantile(np.asarray(train_scores, dtype=np.float64), quantile))

def parse_seed_list(text):
    seeds = [int(part.strip()) for part in str(text).split(",") if part.strip()]
    if not seeds:
        raise ValueError("至少提供一个随机种子")
    return seeds

def parse_name_list(text):
    return [part.strip() for part in str(text).split(",") if part.strip()]
