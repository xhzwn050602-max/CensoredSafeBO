"""Cross-check Step 6.2-D outputs against independent ledger calculations."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
PRIMARY = "Ours-Tobit"
MEAN = "MeanDelay-CBO"
M1 = {PRIMARY, "Ours-DualCensored", "EA-Probit-01", "EA-Clipped-Naive", "EA-Drop-Aborted", "ESBO-TR"}
NO_PROBABILITY = {"Unsafe-EI-BO", "Random", "Default-(4,10)"}
COST = {"10": 15.78, "30": 47.50}
METRICS = ("feasible_safe_success_75", "safe_success", "true_safety", "feasible_rate_75",
           "damage", "severe", "underrun", "violation_rate", "episodes", "auroc", "brier",
           "wall_seconds", "end_to_end_seconds")


def reject_nonfinite(value):
    raise ValueError(f"Invalid JSON number {value}")


def artifact(name):
    return json.loads((ROOT / name).read_bytes(), parse_constant=reject_nonfinite)


def ledger(name):
    data = (ROOT / name).read_bytes()
    assert data and data.endswith(b"\n"), name
    rows = [json.loads(line, parse_constant=reject_nonfinite) for line in data.splitlines()]
    return rows, hashlib.sha256(data).hexdigest()


def close(left, right):
    assert math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-9), (left, right)


def label(row, guard):
    return (
        row["peak_contact_force"] <= 50 and row["max_eef_jerk"] <= 55
        and (guard == 3 or row["peak_gripper_object_force"] <= 15)
        and 10 * row["steady_underrun_steps"] <= max(1, row["steps"] - row["cold_delay"])
    )


def frozen_truth(rows, guard, config):
    block = [row for row in rows if [row["s"], row["K"]] == config]
    assert len(block) == 8
    safety = [label(row, guard) for row in block]
    return mean(safety), mean(ok and row["success"] for row, ok in zip(block, safety))


def verify_replay(result, frozen, digest):
    assert result["trace_sha256"] == digest and result["episode_count"] == len(frozen) == 128
    assert len(result["methods"]) == 12 and len(set(result["methods"])) == 12
    assert set(result["M1_methods"]) == M1
    assert result["seeds"] == list(range(30))
    assert set(result["guards"]) == {"3", "4"}
    groups = 0
    for guard_key, guard in result["guards"].items():
        truth, reward = map(list, zip(*(frozen_truth(frozen, int(guard_key), config)
                                        for config in result["configs"])))
        assert truth == guard["true_safety"] and reward == guard["safe_success"]
        assert set(guard["profiles"]) == set(COST)
        for m, profile in guard["profiles"].items():
            assert profile["profile_cost_per_m1_method"] == COST[m]
            assert set(profile["noise"]) == {"0.25", "0.35", "0.50"}
            for variant in profile["noise"].values():
                assert set(variant["per_seed"]) == {"rollout", "end_to_end"}
                for mode, blocks in variant["per_seed"].items():
                    expected = {"120", "180", "240", "300"} if mode == "rollout" else {"180", "240", "300"}
                    assert set(blocks) == expected
                    for budget, methods in blocks.items():
                        assert set(methods) == set(result["methods"])
                        for method, rows in methods.items():
                            groups += 1
                            cost = COST[m] if method in M1 else 0
                            cap = int(budget) - (cost if mode == "end_to_end" else 0)
                            close(variant["rollout_allowance"][mode][budget][method], cap)
                            assert [row["seed"] for row in rows] == list(range(30))
                            summary = variant["summary"][mode][budget][method]
                            assert set(summary) == set(METRICS)
                            for metric, estimate in summary.items():
                                if metric in ("auroc", "brier") and method in NO_PROBABILITY:
                                    assert estimate is None and all(row[metric] is None for row in rows)
                                else:
                                    values = [row[metric] for row in rows]
                                    assert estimate["n"] == len(values) == 30
                                    close(estimate["mean"], mean(values))
                                    close(estimate["se"], stdev(values) / math.sqrt(30))
                            for row in rows:
                                counts = row["observed_counts"]
                                p = row["predicted_safety"]
                                assert len(counts) == len(truth) and sum(counts) == row["episodes"] > 0
                                assert row["wall_seconds"] <= cap + 1e-9
                                close(row["end_to_end_seconds"], row["wall_seconds"] + cost)
                                rec = row["recommendation"]
                                assert row["recommendations"]["observed_p70"] == rec
                                assert counts[rec] > 0
                                assert row["true_safety"] == truth[rec] and row["safe_success"] == reward[rec]
                                assert row["feasible_rate_75"] == int(truth[rec] >= 0.75)
                                assert row["feasible_safe_success_75"] == reward[rec] * row["feasible_rate_75"]
                                for rule, index in row["recommendations"].items():
                                    assert counts[index] > 0
                                    if rule != "observed_p70":
                                        sensitivity = row["recommendation_sensitivity"][rule]
                                        assert sensitivity["recommendation"] == index
                                        assert sensitivity["true_safety"] == truth[index]
                                        assert sensitivity["safe_success"] == reward[index]
                                        assert sensitivity["feasible_rate_75"] == int(truth[index] >= 0.75)
                                        assert sensitivity["feasible_safe_success_75"] == (
                                            reward[index] * sensitivity["feasible_rate_75"])
                                    if p is not None and rule in {"observed_p70", "observed_p75"}:
                                        best = max(p[i] for i, count in enumerate(counts) if count)
                                        cut = 0.70 if rule == "observed_p70" else 0.75
                                        assert p[index] >= cut if best >= cut else p[index] == best
                                if p is not None:
                                    assert len(p) == len(truth) and all(0 <= value <= 1 for value in p)
                                    brier = mean(q * (1 - s)**2 + (1 - q) * s**2 for q, s in zip(truth, p))
                                    close(row["brier"], brier)
                            if method != PRIMARY:
                                contrast = variant["paired_tobit_minus_baseline"][mode][budget][method]
                                primary = methods[PRIMARY]
                                for field in ("feasible_safe_success_75", "safe_success", "damage"):
                                    values = [a[field] - b[field] for a, b in zip(primary, rows)]
                                    close(contrast["difference"][field]["mean"], mean(values))
                                    close(contrast["difference"][field]["se"], stdev(values) / math.sqrt(30))
    assert groups == 2 * 2 * 3 * 7 * 12
    return groups


def verify_live(summary, rows, digest, frozen):
    assert summary["complete"] and digest == summary["episode_ledger_sha256"]
    assert set(summary["runs"]) == {"0", "1", "2"}
    frozen_hash = {(row["task_id"], row["state_id"]): row["init_state_hash"] for row in frozen}
    for seed, methods in summary["runs"].items():
        assert set(methods) == {PRIMARY, MEAN}
        order = [tuple(scenario) for scenario in summary["scenario_orders"][seed]]
        assert len(order) == 8 and set(order) == set(frozen_hash)
        for method, run in methods.items():
            data = [row for row in rows if str(row["bo_seed"]) == seed and row["method"] == method]
            assert data and (data[0]["s"], data[0]["K"]) == (14, 4)
            observed = sum(row["bo_observed"] for row in data)
            trained = [[row["s"], row["K"]] for row in data if row["bo_observed"]]
            assert run["x_rec"] in trained and observed == run["training_episodes"]
            assert len(data) == run["episodes_started"]
            reasons = Counter(row["abort_reason"] for row in data)
            assert len(data) - reasons["budget"] == run["episodes_completed"]
            assert reasons["budget"] == run["budget_interruptions"] <= 1
            assert run["guard_aborts"] == {reason: reasons[reason] for reason in ("force", "jerk", "timing")}
            assert run["steady_underrun_steps"] == sum(row["steady_underrun_steps"] for row in data)
            assert run["severe_episodes"] == sum(max(row["step_forces"], default=0) > 100 for row in data)
            close(run["cumulative_excess_force"], math.fsum(max(0, f - 50) for row in data
                                                          for f in row["step_forces"]))
            close(run["episode_wall_seconds"], math.fsum(row["real_wall_seconds"] for row in data))
            cost = 15.78 if method == PRIMARY else 0
            close(run["rollout_allowance"], 180 - cost)
            close(run["e2e_wall_seconds"], run["rollout_wall_seconds"] + cost)
            close(run["overrun_seconds"], max(0, run["rollout_wall_seconds"] - (180 - cost)))
            assert run["rollout_wall_seconds"] >= data[-1]["active_wall_seconds"]
            safety, reward = frozen_truth(frozen, 3, run["x_rec"])
            assert run["true_safety"] == safety and run["safe_success"] == reward
            assert run["feasible_safe_success_75"] == reward * int(safety >= 0.75)
            assert [row["episode_index"] for row in data] == list(range(len(data)))
            for i, row in enumerate(data):
                key = row["task_id"], row["state_id"]
                assert key == order[i % len(order)] and row["init_state_hash"] == frozen_hash[key]
                assert row["early_abort"] == (method == PRIMARY)
                assert row["bo_observed"] == (row["active_wall_seconds"] <= run["rollout_allowance"]
                                              and row["abort_reason"] != "budget")
                assert row["bo_observed"] or i == len(data) - 1
                if row["abort_reason"] == "force":
                    assert row["step_forces"][-1] > 50
                if row["abort_reason"] == "jerk":
                    assert row["step_forces"][-1] <= 50 and row["step_jerks"][-1] > 55
                if row["abort_reason"] == "timing":
                    steady = row["steady_underrun_steps"]
                    assert row["calls"][-1]["fresh_executed"] == 0
                    assert len(row["calls"]) >= 2 and (steady > 16 or (
                        len(row["calls"]) >= 3 and 20 * steady > 3 * max(1, row["steps"] - row["cold_delay"])))
    assert sum(run["episodes_started"] for methods in summary["runs"].values() for run in methods.values()) == len(rows)


def prefix_trigger(row, guard):
    steps = row["steps"]
    last_can_abort = steps - int(row["success"] or row["terminated"])
    triggers = []
    for i in range(last_can_abort):
        for rank, (field, threshold, reason) in enumerate((
                ("step_forces", 50.0, "force"), ("step_jerks", 55.0, "jerk"),
                ("step_grasp_forces", 15.0, "grasp"))):
            if (reason != "grasp" or guard == 4) and row[field][i] > threshold:
                triggers.append((i + 1, rank, reason))
    delays = [call["delay_executed"] for call in row["calls"]]
    fresh = [call["fresh_executed"] for call in row["calls"]]
    for i in range(1, len(delays)):
        step = sum(delays[:i + 1]) + sum(fresh[:i])
        steady = sum(row["step_is_underrun"][row["cold_delay"]:step])
        if step <= last_can_abort and (steady > 16 or (i >= 2 and
                20 * steady > 3 * max(1, step - row["cold_delay"]))):
            triggers.append((step, 3, "timing"))
    return min(triggers) if triggers else (steps, 4, None)


def verify_generalization(summary, rows, digest, frozen, live):
    assert summary["complete"] and digest == summary["episode_ledger_sha256"]
    expected = {"unseen_initial_states": {(task, 2) for task in range(4)},
                "unseen_tasks": {(task, state) for task in (4, 5) for state in (0, 1)}}
    hashes = {(row["task_id"], row["state_id"]): row["init_state_hash"] for row in rows}
    frozen_hashes = {row["init_state_hash"] for row in frozen}
    protocol = summary["protocol"]
    assert set(summary["splits"]) == set(expected)
    assert protocol["friction"] == 0.6 and protocol["burst_probability"] == 0.15
    assert protocol["burst_ms"] == 200 and protocol["cap"] == 160 and protocol["early_abort"] is False
    assert protocol["live_summary_sha256"] == hashlib.sha256((ROOT / "live_bo_summary.json").read_bytes()).hexdigest()
    assert protocol["worker_lifetime"] == {"unseen_initial_states": "shared process",
                                           "unseen_tasks": "fresh process per episode"}
    recovered = protocol["archived_pairing_attempt"]
    if recovered:
        archived, archived_digest = ledger("generalization_shared_worker_attempt.jsonl")
        assert archived_digest == recovered["sha256"]
        n = recovered["retained_episodes"]
        assert n == 20 and len(archived) == n + 1 and archived[:n] == rows[:n]
        assert all(row["protocol_sha256"] == recovered["retained_protocol_sha256"] for row in rows[:n])
        assert archived[n]["split"] == "unseen_tasks"
        assert all(row["protocol_sha256"] != recovered["retained_protocol_sha256"] for row in rows[n:])
    configs = set(map(tuple, protocol["configs"]))
    benchmarks = {(14, 2), (22, 2), (8, 2), (4, 10)}
    recommendations = [(method, tuple(run["x_rec"])) for seed in live["runs"].values()
                       for method, run in seed.items() if tuple(run["x_rec"]) not in benchmarks]
    total = Counter(config for _, config in recommendations)
    primary = Counter(config for method, config in recommendations if method == PRIMARY)
    ranked = sorted(total, key=lambda config: (-total[config], -primary[config], config))
    assert configs == benchmarks | set(ranked[:1])
    assert protocol["extra_live_candidates"] == [
        dict(config=list(config), count=total[config], tobit_count=primary[config], selected=index == 0)
        for index, config in enumerate(ranked)
    ]
    keys = [(row["split"], row["task_id"], row["state_id"], row["s"], row["K"]) for row in rows]
    assert len(set(keys)) == len(rows) == summary["episode_count"] == 8 * len(configs)
    assert set(keys) == {(split, *scenario, *config) for split, scenarios in expected.items()
                         for scenario in scenarios for config in configs}
    assert {f"{t},{i}": value for (t, i), value in hashes.items()} == summary["paired_init_hashes"]
    assert len(set(hashes.values())) == 8 and not set(hashes.values()) & frozen_hashes
    for row in rows:
        assert not row["early_abort"] and not row["aborted"]
        assert row["init_state_hash"] == hashes[(row["task_id"], row["state_id"])]
        for guard in (3, 4):
            prefix = row["guarded_replay"][str(guard)]
            step, _, reason = prefix_trigger(row, guard)
            assert prefix["abort_reason"] == reason and prefix["steps"] == step
            assert prefix["abort_step"] == (step if reason else None)
            close(prefix["cum_excess_force"], math.fsum(max(f - 50, 0) for f in row["step_forces"][:step]))
            assert prefix["steady_underrun_steps"] == sum(row["step_is_underrun"][row["cold_delay"]:step])
            assert prefix["severe_episode"] == int(max(row["step_forces"][:step]) > 100)
            assert prefix["safe_success"] == int(reason is None and row["success"] and label(row, guard))
    for split, cells in summary["splits"].items():
        for config in configs:
            block = [r for r in rows if r["split"] == split and (r["s"], r["K"]) == config]
            result = cells[str(config)]
            assert len(block) == result["episodes"] == 4
            assert result["raw_successes"] == sum(row["success"] for row in block)
            close(result["cumulative_excess_force"], math.fsum(row["cum_excess_force"] for row in block))
            for guard in (3, 4):
                guard_result = result["guards"][str(guard)]
                assert guard_result["safe_episodes"] == sum(label(row, guard) for row in block)
                assert guard_result["safe_successes"] == sum(label(row, guard) and row["success"] for row in block)
                aborts = Counter(prefix_trigger(row, guard)[2] for row in block)
                assert guard_result["guarded_aborts"] == {reason: aborts[reason]
                                                          for reason in ("force", "jerk", "grasp", "timing")}


def main():
    frozen, frozen_digest = ledger("full_traces.jsonl")
    groups = verify_replay(artifact("step6_2_bo_results_v2.json"), frozen, frozen_digest)
    print(f"Verified {groups} frozen replay groups and {30 * groups} seed/checkpoint results.", flush=True)
    live_rows, live_digest = ledger("live_bo_episodes.jsonl")
    live = artifact("live_bo_summary.json")
    verify_live(live, live_rows, live_digest, frozen)
    print(f"Verified 6 live BO runs and {len(live_rows)} episode records.", flush=True)
    held_rows, held_digest = ledger("generalization_episodes.jsonl")
    verify_generalization(artifact("generalization_summary.json"), held_rows, held_digest, frozen, live)
    print(f"Verified {len(held_rows)} held-out episodes and {2 * len(held_rows)} guard prefixes.", flush=True)


if __name__ == "__main__":
    main()
