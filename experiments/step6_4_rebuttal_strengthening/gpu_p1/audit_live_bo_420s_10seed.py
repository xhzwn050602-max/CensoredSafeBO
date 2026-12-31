"""Independently audit the completed live BO ledger, checkpoints, and paired tests."""

import hashlib
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

import numpy as np
from scipy.stats import PermutationMethod, wilcoxon


OUT = Path(__file__).resolve().parent
STEM = "live_bo_420s_10seed"
REFERENCE = OUT.parents[1] / "step6_2_online_libero"


def verify():
    result = json.loads((OUT / f"{STEM}_summary.json").read_bytes())
    assert result["complete"] and result["pairs_completed"] == result["pairs_total"] == 30
    assert result["protocol"]["seeds"] == list(range(10))
    methods = ["Ours-Tobit", "EA-Probit-01", "MeanDelay-CBO"]
    assert result["protocol"]["methods"] == methods
    for seed in range(10):
        offset = seed % 3
        assert result["protocol"]["method_orders"][str(seed)] == methods[offset:] + methods[:offset]

    raw = (OUT / f"{STEM}_episodes.jsonl").read_bytes()
    assert raw.endswith(b"\n") and hashlib.sha256(raw).hexdigest() == result["episode_ledger_sha256"]
    episodes = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        episodes[(str(row["bo_seed"]), row["method"])].append(row)
    assert sum(map(len, episodes.values())) == result["episodes_logged"]
    assert list(episodes) == [(str(seed), method) for seed in range(10)
                              for method in result["protocol"]["method_orders"][str(seed)]]

    traces = (REFERENCE / "full_traces.jsonl").read_bytes()
    assert hashlib.sha256(traces).hexdigest() == result["protocol"]["frozen_trace_sha256"]
    truth = defaultdict(list)
    for line in traces.splitlines():
        row = json.loads(line)
        safe = (row["peak_contact_force"] <= 50 and row["max_eef_jerk"] <= 55
                and row["steady_underrun_ratio"] <= 0.10)
        truth[(row["s"], row["K"])].append((safe, safe and row["success"]))

    assert len(result["profiles"]) == 10
    assert set(result["checkpoints"]) == {"180", "240", "300", "420"}
    checks = dict(result["checkpoints"], full=result["runs"])
    for (seed, method), rows in episodes.items():
        profile = result["profiles"][seed]
        assert set(profile) == {"realized_step_delays", "profile_wall_s"}
        assert set(profile["realized_step_delays"]) == {"2", "4", "7", "10"}
        assert all(len(values) == 10 and all(type(x) is int and x >= 1 for x in values)
                   for values in profile["realized_step_delays"].values())
        cost = 0.0 if method == "MeanDelay-CBO" else profile["profile_wall_s"]
        assert result["runs"][seed][method]["profile_wall_s"] == cost
        assert result["runs"][seed][method]["e2e_wall_seconds"] >= 420.0 - 1e-8
        assert all(r["early_abort"] == (method != "MeanDelay-CBO") for r in rows)
        assert [r["episode_index"] for r in rows] == list(range(len(rows)))
        assert all(a["active_wall_seconds"] < b["active_wall_seconds"] for a, b in zip(rows, rows[1:]))
        assert all(r["bo_observed"] == (r["abort_reason"] != "budget" and r["active_wall_seconds"] + cost <= 420.0)
                   for r in rows)

        for cutoff, saved in checks.items():
            included = rows if cutoff == "full" else [
                r for r in rows if r["bo_observed"] and r["active_wall_seconds"] + cost <= float(cutoff)
            ]
            stats = saved[seed][method]
            assert stats["episodes_started"] == len(included)
            assert stats["training_episodes"] == sum(r["bo_observed"] for r in included)
            fields = {
                "cumulative_excess_force": sum(r["cum_excess_force"] for r in included),
                "severe_episodes": sum(r["peak_contact_force"] > 100 for r in included),
                "steady_underrun_steps": sum(r["steady_underrun_steps"] for r in included),
                "budget_interruptions": sum(r["abort_reason"] == "budget" for r in included),
            }
            for key, expected in fields.items():
                assert isclose(stats[key], expected, abs_tol=1e-10), (key, seed, method, cutoff)
            assert tuple(stats["x_rec"]) in {(r["s"], r["K"]) for r in included if r["bo_observed"]}
            frozen = truth[tuple(stats["x_rec"])]
            assert len(frozen) == 8
            safety, reward = np.mean(frozen, axis=0)
            assert (safety, reward, reward if safety >= 0.75 else 0.0) == (
                stats["true_safety"], stats["safe_success"], stats["feasible_safe_success_75"])

    def values(saved, method, key):
        if key == "feasible_75":
            return np.array([saved[str(seed)][method]["true_safety"] >= 0.75 for seed in range(10)], float)
        return np.array([saved[str(seed)][method][key] for seed in range(10)], float)

    comparisons = 0
    for cutoff, saved in checks.items():
        aggregates = result["aggregate"] if cutoff == "full" else result["checkpoint_aggregates"][cutoff]
        for method in methods:
            for key in ("training_episodes", "feasible_safe_success_75", "safe_success", "true_safety",
                        "cumulative_excess_force", "severe_episodes", "steady_underrun_steps", "feasible_75"):
                vec = values(saved, method, key)
                assert isclose(aggregates[method][key]["mean"], float(vec.mean()), abs_tol=1e-12)
                assert isclose(aggregates[method][key]["se"], float(vec.std(ddof=1) / np.sqrt(10)), abs_tol=1e-12)
        if cutoff == "full":
            continue
        for baseline, fields in result["paired_wilcoxon"][cutoff].items():
            for key, stats in fields.items():
                delta = values(saved, methods[0], key) - values(saved, baseline, key)
                n = np.count_nonzero(delta)
                expected = wilcoxon(delta, method=PermutationMethod(n_resamples=np.inf)).pvalue if n else 1.0
                assert stats["n_pairs"] == 10 and stats["n_nonzero"] == n
                assert stats["p_two_sided"] == expected, (cutoff, baseline, key, expected)
                comparisons += 1
    assert comparisons == 64
    phases = Counter(r["budget_phase"] for rows in episodes.values() for r in rows if r["abort_reason"] == "budget")
    print(f"Independently verified 30 runs, 120 prefixes, {comparisons} exact p-values, and {result['episodes_logged']} episode rows.")
    print(f"Budget interruption phases: {dict(phases)}")


if __name__ == "__main__":
    verify()
