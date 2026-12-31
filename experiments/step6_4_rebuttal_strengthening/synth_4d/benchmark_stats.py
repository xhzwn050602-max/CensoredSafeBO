"""Benchmark metrics and exact paired Wilcoxon statistics."""
import math

import numpy as np
from scipy.stats import rankdata


METRICS = {
    "feas75": "Feas75",
    "safe_success": "Safe Succ.",
    "true_safety": "True Safety",
    "feasible": "Feas %",
    "damage": "Damage (N·steps)",
    "severe": "Severe Eps",
    "underrun": "Underrun (steps)",
    "auroc": "AUROC",
    "brier": "Brier",
    "episodes": "Episodes",
    "bo_cpu_ms": "BO CPU ms/step",
}


def probability_metrics(predicted, truth):
    # Weighted Mann-Whitney U, with half credit for ties and fractional labels.
    _, group = np.unique(predicted, return_inverse=True)
    positive = np.bincount(group, truth)
    negative = np.bincount(group, 1 - truth)
    wins = positive @ (negative.cumsum() - 0.5 * negative)
    auc = wins / (positive.sum() * negative.sum())
    brier = np.mean(truth * (1 - predicted)**2 + (1 - truth) * predicted**2)
    return float(auc), float(brier)


def wilcoxon(difference):
    """Two-sided conditional sign permutation of average ranks, excluding zeros."""
    nonzero = difference[difference != 0]
    if not len(nonzero):
        return 1.0
    ranks = np.rint(2 * rankdata(np.abs(nonzero))).astype(int)
    observed = ranks[nonzero > 0].sum()
    tail = min(observed, ranks.sum() - observed)
    counts = np.zeros(ranks.sum() + 1, dtype=np.int64)
    counts[0] = 1
    for rank in ranks:
        counts[rank:] += counts[:-rank]
    return min(1.0, int(counts[:tail + 1].sum()) * 2 / 2**len(ranks))


def summary(values):
    return {"mean": float(np.mean(values)), "se": float(np.std(values, ddof=1) / math.sqrt(len(values))),
            "n": len(values)}


def compare(rows, reference):
    stats = {}
    for metric in METRICS:
        values = np.asarray([row[metric] for row in rows])
        # Rounding differences removes floating-point artifacts in tied absolute ranks.
        delta = np.round([row[metric] - base[metric] for row, base in zip(rows, reference)], 12)
        stats[metric] = dict(
            **summary(values), delta=float(np.mean(-delta)), p=wilcoxon(delta),
            reference_higher=int(np.sum(delta < 0)), ties=int(np.sum(delta == 0)), reference_lower=int(np.sum(delta > 0)),
        )
    return stats
