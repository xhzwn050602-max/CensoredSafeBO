"""Shared finite-grid BO, budget accounting, and evaluation."""
from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.special import ndtr

from censored_gp import CensoredLaplaceGP, ExactGaussianGP, ProbitLaplaceGP

METHODS = (
    "Ours-DualCensored", "Ours-Tobit", "Ablation-No-M1", "EA-Probit-01",
    "EA-Clipped-Naive", "EA-Drop-Aborted", "MeanDelay-CBO", "Unsafe-EI-BO",
    "Random", "Default-(4,10)", "EA-Probit-No-M1",
)
M1 = {METHODS[i] for i in (0, 1, 3, 4, 5)} | {"CostDiv-Trap"}
EARLY = M1 | {"Ablation-No-M1", "EA-Probit-No-M1"}
DUAL = {"Ours-DualCensored", "Ablation-No-M1", "CostDiv-Trap"}


@dataclass
class Episode:
    wall: float
    steps: int
    safe: bool
    reward: int
    phys: float | None
    censored: bool
    combined: float | None
    combined_censored: bool
    survival: float | None
    survival_censored: bool
    binary_phys: int | None
    damage: float
    severe: int
    underrun: int
    abort: str = ""
    damage_lower: float | None = None
    severe_lower: int | None = None


def timing_profile(configs, profile, rng, estimate):
    return np.array([estimate(*profile[k], s, 0.10, 160, rng) for s, k in configs])


def safety_prediction(method, X, indices, rows, timing):
    if method in {"Unsafe-EI-BO", "Random", "Default-(4,10)"}:
        return None, None
    if method in {"EA-Probit-01", "EA-Probit-No-M1"}:
        labels = [r.binary_phys if method in M1 else int(r.safe) for r in rows]
        keep = np.array([v is not None for v in labels], bool)
        gp = ProbitLaplaceGP().fit(X[indices[keep]], [v for v in labels if v is not None])
        p = gp.predict_proba(X)
        return p * timing if method in M1 else p, None

    combined = method in {"MeanDelay-CBO", "Ablation-No-M1"}
    values = [r.combined if combined else r.phys for r in rows]
    censor = np.array([r.combined_censored if combined else r.censored for r in rows], bool)
    keep = np.array([v is not None for v in values], bool)
    if method == "EA-Drop-Aborted":
        keep &= np.array([not r.abort for r in rows], bool) & ~censor
    y = np.array(values, float)[keep]
    if method in DUAL or method == "Ours-Tobit":
        gp = CensoredLaplaceGP().fit(X[indices[keep]], y, censor[keep])
    else:
        gp = ExactGaussianGP().fit(X[indices[keep]], y)
    p = gp.predict_prob_below(X)
    expected_wall = None
    if method in DUAL:
        keep = np.array([r.survival is not None for r in rows], bool)
        times = [r.survival for r in rows if r.survival is not None]
        scensor = np.array([r.survival_censored for r in rows if r.survival is not None], bool)
        # Only fuse survival GP when at least one uncensored abort time is observed;
        # otherwise (e.g., all-safe so far or unobserved physical abort times), avoid
        # diluting calibrated Tobit probabilities with an uninformed prior (~0.5).
        if len(times) and np.any(~scensor):
            survival = CensoredLaplaceGP().fit(X[indices[keep]], times, scensor)
            mu, var = survival.predict(X)
            sigma = np.sqrt(var + survival.noise**2)
            ps = ndtr(mu / sigma)
            p = np.sqrt(p * ps)
            if method == "CostDiv-Trap":
                duration = np.exp(mu + sigma**2 / 2) * ndtr((-mu - sigma**2) / sigma) + ps
                expected_wall = 1.5 + 0.08 * 160 * duration + 1.5 * (1 - ps)
    return p * timing if method in M1 else p, expected_wall


def bo_run(configs, method, anchor, timing, get_episode, seed, checkpoints, max_repeats=None):
    configs = np.asarray(configs)
    X = (configs - configs.min(axis=0)) / np.ptp(configs, axis=0)
    default = np.flatnonzero(np.all(configs == (4, 10), axis=1))[0]
    order = np.random.default_rng(seed).permutation(len(configs))
    counts = np.zeros(len(configs), int)
    indices, rows, elapsed = [], [], []
    total = 0.
    snapshots = {}
    reward_prior = 0.5

    def posterior():
        ids = np.asarray(indices, int)
        mu, var = ExactGaussianGP(mean=reward_prior).fit(X[ids], [r.reward for r in rows]).predict(X)
        p, cost = safety_prediction(method, X, ids, rows, timing)
        return ids, mu, var, p, cost

    def snapshot(mu, p):
        if method == "Default-(4,10)":
            rec = default
        elif method == "Random":
            observed = order[counts[order] > 0]
            rec = observed[np.argmax(mu[observed])] if len(observed) else anchor
        elif p is None:
            rec = order[np.argmax(mu[order])] if rows else anchor
        elif np.any(p >= 0.75):
            eligible = order[p[order] >= 0.75]
            rec = eligible[np.argmax(mu[eligible])]
        else:
            rec = order[np.argmax(p[order])]
        return {
            "recommendation": int(rec), "predicted_safety": None if p is None else p.tolist(),
            "episodes": len(rows), "wall_seconds": total,
            "damage": sum(r.damage for r in rows), "severe": sum(r.severe for r in rows),
            "damage_lower": sum(r.damage if r.damage_lower is None else r.damage_lower for r in rows),
            "severe_lower": sum(r.severe if r.severe_lower is None else r.severe_lower for r in rows),
            "violations": sum(not r.safe for r in rows),
            "violation_rate": sum(not r.safe for r in rows) / max(1, len(rows)),
            "steps": sum(r.steps for r in rows), "underrun": sum(r.underrun for r in rows),
        }

    checkpoints = sorted(set(checkpoints))
    pending = iter(checkpoints)
    budget = next(pending, None)
    while budget is not None:
        ids, mu, var, p, cost = posterior()
        available = order if max_repeats is None else order[counts[order] < max_repeats]
        if method == "Default-(4,10)" and rows:
            available = available[available == default]
        if not len(available):
            break
        if not rows:
            query = anchor
        elif method in {"Random", "Default-(4,10)"}:
            query = available[np.argmin(counts[available])]
        else:
            good = np.array([r.safe for r in rows], bool)
            if p is not None and not good.any():
                acquisition = p
            else:
                incumbent = np.max(mu[ids if p is None else ids[good]])
                sd = np.sqrt(np.maximum(var, 1e-15))
                z = (mu - incumbent) / sd
                ei = (mu - incumbent) * ndtr(z) + sd * np.exp(-z**2 / 2) / math.sqrt(2 * math.pi)
                acquisition = ei if p is None else ei * p
                if cost is not None:
                    acquisition = acquisition / cost
            query = available[np.argmax(acquisition[available])]
        row = get_episode(query, counts[query], method in EARLY)
        while budget is not None and total + row.wall > budget + 1e-10:
            snapshots[str(budget)] = snapshot(mu, p)
            budget = next(pending, None)
        if budget is None:
            break
        counts[query] += 1
        total += row.wall
        elapsed.append(total)
        indices.append(query)
        rows.append(row)
    while budget is not None:
        snapshots[str(budget)] = snapshot(mu, p)
        budget = next(pending, None)
    return snapshots, [dict(config=int(i), elapsed=t, **asdict(r)) for i, t, r in zip(indices, elapsed, rows)]


def score(snapshot, safety, reward):
    rec = snapshot["recommendation"]
    snapshot["safe_success"] = float(reward[rec])
    snapshot["true_safety"] = float(safety[rec])
    snapshot["recommendation_accuracy"] = int(reward[rec] == reward.max())
    p = snapshot["predicted_safety"]
    if p is None:
        snapshot.update(auroc=None, brier=None, probability_mse=None)
        return
    # Fractional positive/negative weights give the trial-level AUROC,
    # including half-credit ties within a configuration.
    p = np.asarray(p)
    delta = p[:, None] - p[None, :]
    pair = (delta > 0) + 0.5 * (delta == 0)
    den = safety.sum() * (1 - safety).sum()
    snapshot["auroc"] = float(safety @ pair @ (1 - safety) / den) if den else None
    snapshot["brier"] = float(np.mean(safety * (1 - p)**2 + (1 - safety) * p**2))
    snapshot["probability_mse"] = float(np.mean((p - safety)**2))


def summarize(rows):
    result = {}
    for field, value in rows[0].items():
        if isinstance(value, (int, float)) or value is None:
            values = [r[field] for r in rows if r[field] is not None]
            if values and isinstance(values[0], (int, float)):
                result[field] = dict(mean=float(np.mean(values)),
                                     se=float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.,
                                     n=len(values))
    return result
