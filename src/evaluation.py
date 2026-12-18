"""Ranking metrics, random seeds, and run provenance."""
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import average_precision_score
import torch


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def expected_topk(y, scores, k):
    """Expected recall and disease hit probability under uniform random ties."""
    y = np.asarray(y)
    scores = np.asarray(scores)
    assert y.sum() > 0 and len(y) == len(scores)
    k = min(k, len(y))
    threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = scores > threshold
    boundary = scores == threshold
    remaining = k - int(above.sum())
    block_n, block_pos = int(boundary.sum()), int(y[boundary].sum())
    recovered_above = int(y[above].sum())
    expected_recovered = recovered_above + remaining * block_pos / block_n
    if recovered_above:
        hit = 1.0
    elif remaining > block_n - block_pos:
        hit = 1.0
    else:
        miss = 1.0
        for i in range(remaining):
            miss *= (block_n - block_pos - i) / (block_n - i)
        hit = 1.0 - miss
    return float(expected_recovered / y.sum()), float(hit)


def per_disease_metrics(labels, scores):
    assert labels.shape == scores.shape and labels.ndim == 2
    assert np.isfinite(scores).all() and (labels.sum(axis=1) > 0).all()
    result = {"ap": np.array([average_precision_score(y, s) for y, s in zip(labels, scores)])}
    for k in (10, 20):
        metrics = [expected_topk(y, s, k) for y, s in zip(labels, scores)]
        result[f"recall_at_{k}"] = np.array([a for a, _ in metrics])
        result[f"disease_hit_rate_at_{k}"] = np.array([b for _, b in metrics])
    return result
