"""Step 6.3-B frozen FastVLA replay using the Step 6.2 v2 BO decision rules."""

import argparse
import itertools
import json
import sys
from collections import Counter
from unittest.mock import patch

import numpy as np
from scipy.stats import pearsonr, rankdata

from fastvla_adapter import (
    BURST_P, CAP, CONFIGS, FORCE_LIMIT, GRID_RHOS, JERK_LIMIT, ROOT,
    UNDERRUN_RATIO_LIMIT, UNDERRUN_STEPS_LIMIT,
    compute_m1_u_hat, delay_steps, sha256_file, timing_limit_exceeded, write_json,
)

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent / "step6_2_online_libero"))
import eval_step6_2_bo as reference_replay
import step62d_bo as reference_bo
from eval_step6_2_bo import SEEDS, score, summarize
from step62d_bo import CensoredLaplaceGP, REWARD_NOISE, REWARD_PRIOR, SAFETY_NOISE, TOBIT

DEFAULT = "FastVLA-Default (8, 0.80)"
OVERSHOOT = "Ours-Tobit-Overshoot"
METHODS = (
    TOBIT, "Ours-DualCensored", "Ablation-No-M1", "EA-Probit-01",
    "EA-Clipped-Naive", "EA-Drop-Aborted", "MeanDelay-CBO", "Unsafe-EI-BO", DEFAULT, "Random",
)
ANCHOR = (8, 0.50)
DEFAULT_CONFIG = (8, 0.80)
M1 = set(METHODS) & reference_bo.M1 | {OVERSHOOT}
EARLY = set(METHODS) & reference_bo.EARLY | {OVERSHOOT}
GRID = np.asarray(CONFIGS)
X = (GRID - GRID.min(axis=0)) / np.ptp(GRID, axis=0)
BUDGETS = (120, 180, 240, 300)
TIMING_SAFETY_LIMIT = 0.10
RECOVERY_SECONDS = 1.5
TEST_METRICS = ("feasible_safe_success_75", "damage", "underrun", "brier")


def load_inputs(trace_path, profile_path):
    completion_path = trace_path.with_suffix(".collection.json")
    protocol_path = trace_path.with_suffix(".protocol.json")
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    trace_sha = sha256_file(trace_path)
    if (trace_sha != completion["trace_sha256"] or sha256_file(protocol_path) != completion["protocol_sha256"]
            or sha256_file(ROOT / "fastvla_adapter.py") != protocol["adapter_sha256"]
            or completion["cuda_ooms"] != 0 or profile["cuda_memory"]["num_ooms"] != 0
            or protocol["early_abort"] or protocol["queue"] != "double_buffered" or protocol["cap"] != CAP
            or profile["quantization_type"] != "nf4" or profile["m"] != 10 or profile["warmups"] != 3
            or any(profile[key] != protocol[key] for key in ("load_in_4bit", "load_in_8bit", "step_ms",
                                                            "burst_ms", "fastvla_tau", "fastvla_window"))
            or profile["burst_p"] != protocol["burst_probability"] or profile["checkpoint"] != protocol["policy"]):
        raise ValueError("Inconsistent trace, profile or collection metadata")
    ledger, hashes = {}, {}
    raw = trace_path.read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("Ledger has an incomplete line")
    for line in raw.splitlines():
        row = json.loads(line)
        json.dumps(row, allow_nan=False)
        key = tuple(row[field] for field in ("task_id", "state_id", "s", "rho"))
        pair, s = key[:2], row["s"]
        sha = row["init_state_hash"]
        if (key in ledger or row["early_abort"] or row["aborted"] or row["quantization_type"] != "nf4"
                or row["cuda_memory_cumulative"]["num_ooms"] != 0 or len(sha) != 64
                or sha != hashes.setdefault(pair, sha)):
            raise ValueError(f"Invalid or unpaired row {key}")
        n = row["steps"]
        arrays = ("step_forces", "step_grasp_forces", "step_jerks", "step_cum_wall_s", "step_is_underrun")
        if not 1 <= n <= CAP or any(len(row[field]) != n for field in arrays):
            raise ValueError(f"Invalid step count for {key}")
        wall = row["step_cum_wall_s"]
        if not 0 <= wall[0] <= wall[-1] <= row["wall_seconds"] or np.any(np.diff(wall) < -1e-9):
            raise ValueError(f"Invalid wall clock for {key}")
        mask = []
        for i, call in enumerate(row["calls"]):
            delay = delay_steps(call["infer_ms"], call["burst"])
            buffered = min(s, n - len(mask)) if i else 0
            holds = min(max(0, delay - (s if i else 0)), n - len(mask) - buffered)
            if (delay != call["delay"] or delay_steps(call["infer_ms"], False) != call["d_base"]
                    or call["buffered_executed"] != buffered or call["hold_steps"] != holds
                    or call["cycle_steps"] != buffered + holds or call["underrun_steps"] != (holds if i else 0)):
                raise ValueError(f"Invalid double-buffered cycle for {key}")
            mask.extend([False] * buffered + [bool(i)] * holds)
        if (len(mask) != n or mask != row["step_is_underrun"] or len(row["calls"]) != row["vla_calls"]
                or row["cold_delay"] != row["calls"][0]["hold_steps"] or sum(mask) != row["steady_underrun_steps"]
                or not np.isclose(sum(mask) / max(1, n - row["cold_delay"]), row["steady_underrun_ratio"])
                or max(row["step_forces"]) != row["peak_contact_force"] or max(row["step_jerks"]) != row["max_eef_jerk"]
                or not np.isclose(sum(max(0, f - FORCE_LIMIT) for f in row["step_forces"]), row["cum_excess_force"])
                or not np.isclose(sum(max(0, j - JERK_LIMIT) for j in row["step_jerks"]), row["cum_excess_jerk"])):
            raise ValueError(f"Step accounting mismatch for {key}")
        ledger[key] = row

    scenarios = tuple(sorted(hashes))
    first_pair = tuple(protocol["plan"][0][:2])
    first_pair_wall = sum(row["wall_seconds"] for key, row in ledger.items() if key[:2] == first_pair)
    seconds_limit = completion["pair_time_limit_s"]
    states = (0,) if seconds_limit is not None and first_pair_wall > seconds_limit else (0, 1)
    if (scenarios != tuple(itertools.product(range(4), states)) or len(ledger) != completion["episodes"]
            or set(ledger) != {(*scenario, *config) for scenario in scenarios for config in CONFIGS}
            or {f"{task}/{state}": sha for (task, state), sha in hashes.items()} != completion["init_state_hashes"]
            or not np.isclose(first_pair_wall, completion["first_pair_episode_wall_seconds"])
            or hashes[profile["task_id"], profile["state_id"]] != profile["init_state_hash"]):
        raise ValueError("Incomplete or inconsistent paired coverage")

    latencies, distributions, m1 = {}, {}, {}
    for rho in GRID_RHOS:
        entry = profile["profiles"][f"{rho:.2f}"]
        ms = entry["latencies_ms"]
        if len(ms) != profile["m"] or not all(np.isfinite(ms)) or min(ms) <= 0:
            raise ValueError(f"Invalid NF4 latency samples at rho={rho}")
        latencies[rho] = ms
        distributions[rho] = (
            np.array([delay_steps(t, burst) for burst in (False, True) for t in ms]),
            np.repeat((1 - BURST_P, BURST_P), len(ms)) / len(ms),
        )
    for s, rho in CONFIGS:
        exact = compute_m1_u_hat(latencies[rho], s)["u_hat_db_burst"]
        delays, weights = distributions[rho]
        independent = (weights @ np.maximum(delays - s, 0)) / (weights @ np.maximum(delays, s))
        if not np.isclose(exact, independent) or not np.isclose(
            exact, profile["profiles"][f"{rho:.2f}"]["m1_by_s"][str(s)]["u_hat_db_burst"]
        ):
            raise ValueError("Double-buffered M1 failed independent check")
        m1[s, rho] = exact
    return ledger, scenarios, profile, completion, distributions, m1


def timing_abort_step(row):
    """Match the live per-step timing check and preserve the terminal event."""
    step = steady = 0
    for cycle, call in enumerate(row["calls"], start=1):
        for _ in range(call["cycle_steps"]):
            step += 1
            steady += row["step_is_underrun"][step - 1]
            if cycle >= 2 and step < row["steps"] and timing_limit_exceeded(cycle, steady, step - row["cold_delay"]):
                return step
    return None


def make_replay(ledger, scenarios):
    with patch.object(reference_replay, "timing_abort_step", timing_abort_step):
        return {early: [[reference_replay.replay_full_trace(ledger[(*pair, *config)], 3, early, RECOVERY_SECONDS)
                         for pair in scenarios] for config in CONFIGS] for early in (False, True)}


def describe(ledger, scenarios, replay, m1):
    landscape = []
    predicted, observed = [], []
    for config, full, guarded in zip(CONFIGS, replay[False], replay[True]):
        rows = [ledger[(*pair, *config)] for pair in scenarios]
        ratios = [row["steady_underrun_ratio"] for row in rows]
        predicted.extend([m1[config]] * len(rows))
        observed.extend(ratios)
        landscape.append(dict(
            s=config[0], rho=config[1], episodes=len(rows), raw_successes=sum(row["success"] for row in rows),
            safe=sum(r.safe for r in full), safe_successes=sum(r.reward for r in full),
            mean_underrun_pct=100 * float(np.mean(ratios)), m1_underrun_pct=100 * m1[config],
            mean_peak_force_n=float(np.mean([r.peak_force_obs for r in full])),
            mean_max_jerk=float(np.mean([row["max_eef_jerk"] for row in rows])),
            mean_wall_seconds=float(np.mean([r.wall for r in full])),
            abort_reasons=dict(Counter(r.abort or "none" for r in guarded)),
        ))

    full = list(itertools.chain.from_iterable(replay[False]))
    guarded = list(itertools.chain.from_iterable(replay[True]))
    totals = {}
    for name, episodes in (("full", full), ("guarded", guarded)):
        totals[name] = dict(
            wall_seconds=sum(r.wall for r in episodes), excess_force_n_steps=sum(r.damage for r in episodes),
            excess_jerk_steps=sum(r.cum_excess_jerk for r in episodes),
            jerk_violation_episodes=sum(r.cum_excess_jerk > 0 for r in episodes),
            force_violation_episodes=sum(r.peak_f_gt50 for r in episodes),
        )
    jerk_counts = [0, 0]
    physical_triggers = Counter()
    for config, guarded_cell in zip(CONFIGS, replay[True]):
        for pair, clipped in zip(scenarios, guarded_cell):
            trace = ledger[(*pair, *config)]
            jerks = trace["step_jerks"]
            jerk_counts[0] += sum(j > JERK_LIMIT for j in jerks)
            jerk_counts[1] += sum(j > JERK_LIMIT for j in jerks[:clipped.steps])
            if clipped.abort == "physical":
                trigger = clipped.steps - 1
                reason = "force" if trace["step_forces"][trigger] > FORCE_LIMIT else "jerk"
                physical_triggers[reason] += 1
    for name, count in zip(("full", "guarded"), jerk_counts):
        totals[name]["jerk_violation_steps"] = count
    reduction = {key: 100 * (1 - totals["guarded"][key] / value) if value else None
                 for key, value in totals["full"].items()}
    a, b = np.asarray(predicted), np.asarray(observed)
    return landscape, dict(
        episode_pairs=len(a), pearson_r=float(pearsonr(a, b).statistic), mae_pct_points=100 * float(np.mean(abs(a - b))),
        config_pearson_r=float(pearsonr([r["m1_underrun_pct"] for r in landscape],
                                       [r["mean_underrun_pct"] for r in landscape]).statistic),
    ), dict(
        totals=totals, reduction_pct=reduction, abort_reasons=dict(Counter(r.abort or "none" for r in guarded)),
        physical_first_triggers=dict(physical_triggers),
        lost_safe_successes=sum(f.reward > g.reward for f, g in zip(full, guarded)),
        safe_successes_full=sum(r.reward for r in full), safe_successes_guarded=sum(r.reward for r in guarded),
        slowdown_episodes=sum(g.wall > f.wall for f, g in zip(full, guarded)),
    )


def timing_probabilities(distributions, seed):
    rng = np.random.default_rng(seed)
    probabilities = []
    for s, rho in CONFIGS:
        delays, weights = distributions[rho]
        cycle_cost = weights @ np.maximum(delays, s)
        cycles = max(2, int(CAP // cycle_cost))
        draws = rng.choice(delays, size=(2000, cycles), p=weights)
        ratios = np.maximum(draws - s, 0).sum(axis=1) / np.maximum(draws, s).sum(axis=1)
        probabilities.append(max(1e-3, float(np.mean(ratios <= TIMING_SAFETY_LIMIT))))
    return np.asarray(probabilities)


class FastVLABO(reference_bo.BO):
    def __init__(self, method, seed, timing, scenarios):
        self.method = TOBIT if method == OVERSHOOT else method
        self.keep_overshoot = method == OVERSHOOT
        self.timing = timing
        self.noise = SAFETY_NOISE
        self.max_repeats = None if method == DEFAULT else len(scenarios)
        self.order = np.random.default_rng(seed).permutation(len(CONFIGS))
        self.default = CONFIGS.index(DEFAULT_CONFIG)
        self.anchor = self.default if method == DEFAULT else CONFIGS.index(ANCHOR)
        self.counts = np.zeros(len(CONFIGS), int)
        self.ids = []
        self.rows = []
        self._posterior = None

    def observe(self, query, row):
        super().observe(query, row)
        if self.keep_overshoot:
            self.rows[-1] = row


def exact_wilcoxon(left, right, field):
    if any(r[field] is None for r in itertools.chain(left, right)):
        return None
    if [r["seed"] for r in left] != [r["seed"] for r in right]:
        raise ValueError("Unpaired BO seeds")
    diffs = np.array([a[field] - b[field] for a, b in zip(left, right)])
    d = np.round(diffs, 12)
    nonzero = d[d != 0]
    # Doubled average ranks are integers. Enumerate the sign-randomized rank-sum distribution by convolution.
    ranks = np.rint(2 * rankdata(abs(nonzero))).astype(int)
    pos = int(ranks[nonzero > 0].sum())
    negative = int(ranks[nonzero < 0].sum())
    distribution = np.array([1], dtype=np.int64)
    for rank in ranks:
        distribution = np.pad(distribution, (0, rank)) + np.pad(distribution, (rank, 0))
    tail = np.minimum(np.arange(len(distribution)), np.arange(len(distribution))[::-1])
    p = float(distribution[tail <= min(pos, negative)].sum() / (2 ** len(ranks)))
    return dict(n=len(d), nonzero=len(nonzero), statistic=min(pos, negative) / 2, p_value=p,
                mean_diff=float(diffs.mean()), se_diff=float(diffs.std(ddof=1) / np.sqrt(len(d))),
                positive=int(np.sum(d > 0)), tied=int(np.sum(d == 0)), negative=int(np.sum(d < 0)))


def run_bo(replay, scenarios, distributions, profile_cost, budgets):
    safety = np.asarray([np.mean([row.safe for row in cell]) for cell in replay[False]])
    reward = np.asarray([np.mean([row.reward for row in cell]) for cell in replay[False]])
    results = {budget: {method: [] for method in (*METHODS, OVERSHOOT)} for budget in budgets}
    with patch.multiple(reference_bo, X=X, CONFIGS=CONFIGS, DEFAULT=DEFAULT):
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(len(scenarios))
            timing = timing_probabilities(distributions, seed)
            for method in (*METHODS, OVERSHOOT):
                cost = profile_cost if method in M1 else 0.0
                bo = FastVLABO(method, seed, timing, scenarios)
                wall, history = 0.0, []
                query = bo.query()
                for budget in budgets:
                    while query is not None:
                        pair = int(order[bo.counts[query] % len(order)])
                        row = replay[method in EARLY][query][pair]
                        if wall + row.wall + cost > budget + 1e-10:
                            break
                        bo.observe(query, row)
                        wall += row.wall
                        history.append(dict(config_index=query, scenario_index=pair, wall_seconds=row.wall,
                                            safe=row.safe, reward=row.reward, abort=row.abort))
                        query = bo.query()
                    if not bo.rows:
                        raise ValueError(f"Budget {budget}s cannot complete one episode for {method}")
                    _, _, p = bo.posterior()
                    rec = bo.recommend()
                    snap = dict(
                        seed=seed, recommendation=rec, predicted_safety=None if p is None else p.tolist(),
                        observed_counts=bo.counts.tolist(), history=history.copy(),
                        damage=sum(row.damage for row in bo.rows), severe=sum(row.severe for row in bo.rows),
                        underrun=sum(row.underrun for row in bo.rows), episodes=len(bo.rows),
                        violation_rate=float(np.mean([not row.safe for row in bo.rows])),
                        wall_seconds=wall, end_to_end_seconds=wall + cost, profile_cost_seconds=cost,
                        feasible_rate_75=int(safety[rec] >= 0.75),
                    )
                    score(snap, safety, reward)
                    snap["feasible_safe_success_75"] = snap["safe_success"] * snap["feasible_rate_75"]
                    results[budget][method].append(snap)
            if (seed + 1) % 5 == 0:
                print(f"[eval] {seed + 1}/{len(SEEDS)} paired seeds", flush=True)

    summaries = {b: {m: summarize(rows) for m, rows in methods.items()} for b, methods in results.items()}
    paired = {b: {method: {f: exact_wilcoxon(methods[TOBIT], rows, f) for f in TEST_METRICS}
                  for method, rows in methods.items() if method != TOBIT} for b, methods in results.items()}
    return results, summaries, paired, safety, reward


def proposition3(replay, distributions, safety):
    truth = np.array([np.mean([r.binary_phys for r in rows]) for rows in replay[False]])
    samples = [(config, r) for config, rows in zip(X, replay[True]) for r in rows if r.phys is not None]
    points, rows = zip(*samples)
    censored = np.array([r.censored for r in rows])
    timing = timing_probabilities(distributions, SEEDS[0])
    result = {"physical_observations": len(rows), "physical_right_censored": int(censored.sum())}
    for name, fixed in (("b0", True), ("overshoot", False)):
        y = [0.0 if fixed and r.censored else r.phys for r in rows]
        p = CensoredLaplaceGP(noise=SAFETY_NOISE).fit(points, y, censored).predict_prob_below(X)
        result[name] = dict(physical_mse=float(np.mean((p - truth)**2)),
                            combined_mse=float(np.mean((p * timing - safety)**2)),
                            physical_predictions=p.tolist(), timing_predictions=timing.tolist())
    return result


def smolvla_reference(budgets):
    path = ROOT.parent / "step6_2_online_libero" / "step6_2_bo_results_v2.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    reference = data["guards"]["3"]["profiles"]["10"]["noise"]["0.35"]["summary"]["end_to_end"]
    metrics = ("feasible_safe_success_75", "safe_success", "true_safety", "damage", "brier", "episodes")
    return dict(
        trace_sha256=data["trace_sha256"], scenario_count=len(data["scenarios"]),
        matched_checkpoints={
            budget: {method: {metric: reference[str(budget)][method][metric] for metric in metrics}
                     for method in METHODS if method in reference[str(budget)]}
            for budget in budgets if str(budget) in reference
        },
    )


def format_summary(value, digits=3):
    if value is None:
        return "—"
    return f"{value['mean']:.{digits}f} ± {value['se']:.{digits}f}"


def format_p(test):
    return "—" if test is None else f"{test['p_value']:.4g}"


def report(result):
    guard = result["guard3_replay"]
    savings = guard["reduction_pct"]
    m1 = result["m1_validation"]
    profile = result["profile"]
    collection = result["collection"]
    budgets = result["budgets_seconds"]
    primary = result["primary_budget_seconds"]
    landmarks = result["landscape"]
    highest = max(row["safe"] / row["episodes"] for row in landmarks)
    feasible = [row for row in landmarks if row["safe"] / row["episodes"] >= 0.75]
    feasible_success = [row for row in feasible if row["safe_successes"]]
    feasible_configs = ", ".join(f"({row['s']}, {row['rho']:.2f})" for row in feasible)
    feasible_summary = f"The feasible cells were {feasible_configs}. " if feasible_configs else ""
    states = ", ".join(str(x) for x in sorted({state for _, state in result['scenarios']}))
    lines = [
        "# Step 6.3-B · OpenVLA-7B-OFT + FastVLA",
        "",
        f"The RTX 4080 SUPER collection completed **{collection['episodes']} unguarded NF4 episodes** across "
        f"16 configurations and {len(collection['init_state_hashes'])} paired LIBERO-Spatial task/state pairs. "
        f"All initial-state hashes agreed within pair. CUDA OOMs were zero in collection and profiling. "
        f"The first 16 episodes took {collection['first_pair_episode_wall_seconds']:.3f} s in summed episode wall time "
        f"against the {collection['pair_time_limit_s']:g} s cutoff. Included state IDs are {states}.",
        f"Peak CUDA reservation was {collection['peak_reserved_bytes'] / 1e9:.6f} GB during collection.",
        "",
        f"- Trace SHA-256 `{collection['trace_sha256']}`",
        f"- NF4 profile SHA-256 `{result['profile_sha256']}`",
        f"- Collection protocol SHA-256 `{collection['protocol_sha256']}`",
        f"- Adapter SHA-256 `{result['adapter_sha256']}`",
        f"- Evaluation source SHA-256 `{result['evaluation_sha256']}`",
        "",
        "## Latency and Guard-3 replay",
        "",
        f"The open-loop profile cost **{profile['profile_wall_seconds']:.9f} s** after model instantiation. It includes "
        "environment reset, three warmups, and ten measured calls per pruning ratio, plus environment close. "
        "The profile used a fixed task 0/state 0 input. In collection, CUDA-synchronized inference time drives the "
        "overlap model in 50 ms steps. The simulator and policy calls run serially on the host. Reported wall time "
        "is measured host time, and the overlap and injected burst holds are represented in simulator steps.",
        "",
        "| ρ | Median inference (ms) | Mean inference (ms) | Base delay steps (histogram) |",
        "|---:|---:|---:|:---|",
    ]
    for key, entry in profile["profiles"].items():
        hist = ", ".join(f"{d} ({n})" for d, n in entry["delay_steps_histogram"].items())
        lines.append(f"| {key} | {entry['median_ms']:.3f} | {entry['mean_ms']:.3f} | {hist} |")
    lines.extend([
        "",
        f"Across all {m1['episode_pairs']} traces, the burst-aware double-buffered prediction gives "
        f"Pearson **r = {m1['pearson_r']:.6f}** and **MAE = {m1['mae_pct_points']:.3f} percentage points**. "
        f"Pearson r over the 16 cell means is {m1['config_pearson_r']:.6f}. Cold-start holds are excluded from the steady ratio.",
        "",
        "| Replay quantity | Full | Guard-3 | Reduction |",
        "|:---|---:|---:|---:|",
    ])
    for key, label in (
        ("wall_seconds", "Wall time (s)"), ("excess_force_n_steps", "Excess force (N·steps)"),
        ("excess_jerk_steps", "Excess jerk ((m/s³)·steps)"), ("jerk_violation_steps", "Jerk violation steps"),
        ("jerk_violation_episodes", "Episodes crossing the jerk limit"),
        ("force_violation_episodes", "Episodes crossing the force limit"),
    ):
        full, clipped = (guard["totals"][kind][key] for kind in ("full", "guarded"))
        reduction = "—" if savings[key] is None else f"{savings[key]:.2f}%"
        lines.append(f"| {label} | {full:,.3f} | {clipped:,.3f} | {reduction} |")
    reasons = guard["abort_reasons"]
    physical = guard["physical_first_triggers"]
    lines.extend([
        "",
        f"First triggers were force in {physical.get('force', 0)} episodes, jerk in {physical.get('jerk', 0)}, "
        f"and timing in {reasons.get('timing', 0)}. The full runs recorded {guard['safe_successes_full']} safe "
        f"successes, with {guard['lost_safe_successes']} lost in replay. "
        f"Wall time includes 1.5 s recovery per abort, which made {guard['slowdown_episodes']} episodes longer. "
        "These are frozen-trace counterfactuals under the recorded policy and simulator conditions.",
        "",
        "## 4 × 4 configuration landscape",
        "",
        "Success, safety, and safe success are counts per cell. Force and jerk columns average episode maxima. "
        "Guard-3 evaluation requires peak force ≤ 50 N, max jerk ≤ 55 m/s³, and steady underrun ≤ 10%. "
        "Early abort checks force and jerk at every step, more than 16 steady underrun steps from cycle 2, and "
        "a steady ratio above 15% from cycle 3. Timing checks apply before the final step. The cap is 160 steps.",
        "",
        "| s | ρ | Raw success | Safe | Safe success | Mean underrun | M1 underrun | Peak force (N) | Max jerk (m/s³) | Wall (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in landmarks:
        n = row["episodes"]
        lines.append(
            f"| {row['s']} | {row['rho']:.2f} | {row['raw_successes']}/{n} | {row['safe']}/{n} | "
            f"{row['safe_successes']}/{n} | {row['mean_underrun_pct']:.2f}% | {row['m1_underrun_pct']:.2f}% | "
            f"{row['mean_peak_force_n']:.2f} | {row['mean_max_jerk']:.2f} | {row['mean_wall_seconds']:.2f} |"
        )
    fastest = min(landmarks, key=lambda row: row["mean_wall_seconds"])
    top_success = max(row["raw_successes"] for row in landmarks)
    best_raw = ", ".join(f"({row['s']}, {row['rho']:.2f})" for row in landmarks if row["raw_successes"] == top_success)
    raw_summary = f"Raw success peaked at {top_success}/{landmarks[0]['episodes']} in {best_raw}. " if top_success else ""
    lines.extend([
        "",
        f"The grid recorded {sum(r['raw_successes'] for r in landmarks)} raw successes and "
        f"{sum(r['safe_successes'] for r in landmarks)} safe successes. "
        f"{collection['episodes_at_cap']}/{collection['episodes']} full episodes reached the 160-step cap.",
        "",
        f"Empirical safety peaked at {highest:.1%}. {len(feasible)}/16 configurations met the 75% safety "
        f"requirement, and {len(feasible_success)}/16 both met it and recorded a safe success. "
        f"{feasible_summary}{raw_summary}The shortest mean episode took {fastest['mean_wall_seconds']:.2f} s "
        f"at ({fastest['s']}, {fastest['rho']:.2f}). "
        "The static FastVLA baseline uses the published Spatial `(8, 0.80)` knob pair from its first trial. "
        "It shares this experiment's τ = 0.05, NF4 weights, altered friction, and burst process with the grid.",
        "The upstream Spatial example uses τ = 0.10. "
        "[FastVLA Spatial example](../../../../Embodied-ExpDesign-Lib/repos/FastVLA/README.md) · "
        "[LIBERO runner default](../../../../Embodied-ExpDesign-Lib/repos/FastVLA/experiments/robot/libero/run_libero_eval.py)",
        "",
        "## Thirty-seed paired BO",
        "",
        f"Each seed reuses the same task/state permutation by per-configuration repeat index. Adaptive methods start "
        f"at `{tuple(result['anchor'])}`, a shared setting with the largest buffer and moderate pruning. "
        "The reference Matérn-5/2 ARD GP uses min–max normalized `(s, ρ)`, safety noise 0.35, and reward prior 0.20. "
        "Cost-free constrained expected improvement and the reference observed-only 0.70 recommendation rule are used "
        "where applicable. When no observed cell passes 0.70, recommendation falls back to the highest observed "
        "posterior safety. Only M1 methods pay the profile wall time. M1 timing feasibility keeps the reference "
        "Monte Carlo procedure with double-buffer renewal duration `max(d, s)`. Physical aborts enter Tobit as "
        "right-censored at zero on the log-margin scale. Timing aborts provide no physical margin. "
        "MeanDelay-CBO uses the Step 6.2 v2 exact GP over realized full-horizon combined safety margins.",
        "",
        f"Checkpoints are {', '.join(map(str, budgets))} s end-to-end. The {primary} s primary budget was chosen using "
        f"duration alone. The pooled median episode time was {result['pooled_median_wall_seconds']:.3f} s. "
        "Feas75 is the recommended cell's safe-success rate multiplied by an indicator that its empirical safety is "
        "at least 75%. Damage and underrun are cumulative over completed queries. Brier scores are trial-level "
        "scores of the final safety posterior across the grid. An em dash denotes an unavailable probability score. "
        "Each entry is mean ± standard error across seed permutations of this fixed ledger.",
        "",
    ])
    for b in budgets:
        lines.extend([
            f"### {b} s" + (" primary checkpoint" if b == primary else " checkpoint"),
            "",
            "| Method | Episodes | Feas75 | Safe success | True safety | Damage (N·steps) | Underrun | Brier |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for method in METHODS:
            vals = result["summary"][b][method]
            fields = (("episodes", 2), ("feasible_safe_success_75", 3), ("safe_success", 3), ("true_safety", 3),
                      ("damage", 2), ("underrun", 2), ("brier", 4))
            cells = " | ".join(format_summary(vals.get(field), digits) for field, digits in fields)
            lines.append(f"| {method} | {cells} |")
        lines.extend([
            "",
            "| Ours-Tobit vs. baseline | Feas75 p | Damage p | Underrun p | Brier p |",
            "|:---|---:|---:|---:|---:|",
        ])
        for method in METHODS[1:]:
            tests = result["wilcoxon"][b][method]
            cells = " | ".join(format_p(tests[field]) for field in TEST_METRICS)
            lines.append(f"| {method} | {cells} |")
        lines.append("")
    lines.extend([
        "Two-sided Wilcoxon signed-rank p-values use the exact sign distribution with average ranks, dropping paired "
        "zero differences. The tables report raw p-values without a multiplicity adjustment. Unsafe-EI-BO, the "
        "static baseline, and Random have no safety posterior.",
        "",
        "## Proposition 3 · Censor threshold sensitivity",
        "",
    ])
    prop = result["proposition3"]
    b0, over = prop["b0"], prop["overshoot"]
    lines.extend([
        f"The static fit used {prop['physical_observations']} physical observations, of which "
        f"{prop['physical_right_censored']} were right-censored. Physical calibration MSE was "
        f"{b0['physical_mse']:.6f} for `bᵢ = 0` and {over['physical_mse']:.6f} for `bᵢ = log r_trig`. "
        f"After multiplication by M1 timing feasibility the MSEs were {b0['combined_mse']:.6f} and "
        f"{over['combined_mse']:.6f}. These are in-ledger calibration comparisons.",
        "",
        "| Budget (s) | Feas75 (`bᵢ = 0`) | Feas75 (overshoot) | Feas75 p | Brier (`bᵢ = 0`) | Brier (overshoot) | Brier p |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for b in budgets:
        zero, raw = (result["summary"][b][method] for method in (TOBIT, OVERSHOOT))
        p = result["wilcoxon"][b][OVERSHOOT]
        lines.append(f"| {b} | {format_summary(zero[TEST_METRICS[0]])} | {format_summary(raw[TEST_METRICS[0]])} | "
                     f"{format_p(p[TEST_METRICS[0]])} | {format_summary(zero['brier'], 4)} | "
                     f"{format_summary(raw['brier'], 4)} | {format_p(p['brier'])} |")
    reference = result["smolvla_reference"]
    matches = reference["matched_checkpoints"]
    if matches:
        shared = max(matches)
        lines.extend([
            "",
            "## Cross-architecture comparison",
            "",
            f"The shared {shared} s checkpoint compares FastVLA with the archived Step 6.2-D SmolVLA Guard-3, "
            f"m = 10, noise = 0.35 replay. The SmolVLA ledger (`{reference['trace_sha256']}`) has "
            f"{reference['scenario_count']} pairs per cell and a different queue and configuration grid. "
            "These are descriptive comparisons across protocols and safety base rates. "
            "The Wilcoxon tests above pair seeds within FastVLA.",
            "",
            "| Method | SmolVLA Feas75 | FastVLA Feas75 | SmolVLA Brier | FastVLA Brier |",
            "|:---|---:|---:|---:|---:|",
        ])
        for method in (TOBIT, "Ours-DualCensored", "MeanDelay-CBO", "EA-Clipped-Naive"):
            old, new = matches[shared][method], result["summary"][shared][method]
            lines.append(f"| {method} | {format_summary(old[TEST_METRICS[0]])} | "
                         f"{format_summary(new[TEST_METRICS[0]])} | {format_summary(old['brier'], 4)} | "
                         f"{format_summary(new['brier'], 4)} |")
    lines.extend([
        "",
        "## Scope",
        "",
        f"Each cell uses {landmarks[0]['episodes']} paired scenarios. BO estimates reuse recorded full traces and "
        "guarded prefixes. The 30 repetitions vary BO and replay ordering. Cross-architecture transfer is to this "
        "specific FastVLA protocol and ledger. The frozen scenarios and replay clocks limit generalization.",
        "",
        "The evaluator runs CPU-only from this directory with `OPENBLAS_NUM_THREADS=1 python -B eval_step6_3_fastvla_bo.py`. "
        "The trace, collection metadata, profile, and per-seed JSON carry the run provenance.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", default="fastvla_4bit_full_traces.jsonl")
    parser.add_argument("--profile", default="rho_latency_profiles_4bit.json")
    args = parser.parse_args()
    trace_path, profile_path = ROOT / args.traces, ROOT / args.profile
    ledger, scenarios, profile, collection, distributions, m1 = load_inputs(trace_path, profile_path)
    collection["peak_reserved_bytes"] = max(r["cuda_memory_cumulative"]["peak_reserved_bytes"] for r in ledger.values())
    collection["episodes_at_cap"] = sum(r["steps"] == CAP for r in ledger.values())
    replay = make_replay(ledger, scenarios)
    landscape, m1_validation, guard = describe(ledger, scenarios, replay, m1)
    print(json.dumps({"m1": m1_validation, "guard3": guard, "landscape": landscape}, indent=2), flush=True)

    profile_cost = profile["profile_wall_seconds"]
    walls = [row.wall for layer in replay.values() for cell in layer for row in cell]
    med = float(np.median(walls))
    upper = BUDGETS[-1]
    implied = (upper - profile_cost / 2) / med
    if not 15 <= implied <= 25:
        upper = max(BUDGETS[0] + 30, 30 * round((20 * med + profile_cost / 2) / 30))
    budgets = tuple(b for b in BUDGETS if b < upper) + (upper,)
    print(f"[eval] End-to-end budgets {budgets}s, primary {upper}s, median episode {med:.3f}s", flush=True)
    per_seed, summary, wilcoxon, safety, reward = run_bo(replay, scenarios, distributions, profile_cost, budgets)
    result = dict(
        collection=collection, profile=profile, profile_sha256=sha256_file(profile_path),
        adapter_sha256=sha256_file(ROOT / "fastvla_adapter.py"),
        evaluation_sha256=sha256_file(ROOT / "eval_step6_3_fastvla_bo.py"),
        scenarios=scenarios, configs=CONFIGS, x_normalized=X.tolist(), anchor=ANCHOR, default=DEFAULT_CONFIG,
        methods=METHODS, seeds=SEEDS, budgets_seconds=budgets, primary_budget_seconds=upper,
        pooled_median_wall_seconds=med, m1_methods=sorted(M1), early_abort_methods=sorted(EARLY),
        m1_validation=m1_validation, landscape=landscape, guard3_replay=guard, true_safety=safety.tolist(),
        safe_success=reward.tolist(), safety_noise=SAFETY_NOISE, reward_noise=REWARD_NOISE, reward_prior=REWARD_PRIOR,
        physical_censor_threshold=0.0, abort_recovery_seconds=RECOVERY_SECONDS, recommendation="observed_p70",
        guard=dict(cap=CAP, max_force_n=FORCE_LIMIT, max_jerk=JERK_LIMIT,
                   final_underrun_ratio=TIMING_SAFETY_LIMIT, abort_underrun_steps=UNDERRUN_STEPS_LIMIT,
                   abort_underrun_ratio=UNDERRUN_RATIO_LIMIT, abort_ratio_start_cycle=3),
        reference_source_sha256={
            path: sha256_file(ROOT.parent / path) for path in (
                "step6_1_prototype/censored_gp.py", "step6_2_online_libero/eval_step6_2_bo.py",
                "step6_2_online_libero/eval_step6_2_bo_v2.py", "step6_2_online_libero/step62d_bo.py",
            )
        },
        proposition3=proposition3(replay, distributions, safety), per_seed=per_seed, summary=summary, wilcoxon=wilcoxon,
        smolvla_reference=smolvla_reference(budgets),
    )
    write_json(ROOT / "step6_3_bo_results.json", result)
    (ROOT / "step6_3_fastvla_report.md").write_text(report(result), encoding="utf-8")


if __name__ == "__main__":
    main()
