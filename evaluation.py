"""Metrics, uncertainty (bootstrap confidence intervals), resource tracking, saving results."""
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(y_true, y_pred):
    """Invalid predictions (-1, the model answered something else) count as wrong."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    invalid = y_pred == -1
    y_eval = np.where(invalid, 1 - y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_eval)),
        "macro_f1": float(f1_score(y_true, y_eval, average="macro")),
        "f1_hateful": float(f1_score(y_true, y_eval, pos_label=1)),
        "invalid_rate": float(invalid.mean()),
        "n": int(len(y_true)),
    }


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=0):
    """95% confidence interval for macro-F1 by resampling the test set.
    Tells you how much of a difference between two settings could just be noise
    from which test examples you happened to have."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.where(np.asarray(y_pred) == -1, 1 - y_true, np.asarray(y_pred))
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        stats.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


@contextmanager
def track_resources():
    """Measure wall-clock time and peak GPU memory of the code inside the `with` block."""
    stats = {}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    yield stats
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        stats["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    stats["seconds"] = time.perf_counter() - t0


def save_result(path, record):
    """Append one experiment's settings + metrics as a line in a .jsonl file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")