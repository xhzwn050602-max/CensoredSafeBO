"""Step 6.3-C CPU evaluation of the frozen JIT-causal FastVLA ledger."""

import itertools
import json
import random
from unittest.mock import patch

import numpy as np
from scipy.stats import pearsonr

from eval_step6_3_fastvla_bo import (
    DEFAULT, DEFAULT_CONFIG, EARLY, M1, METHODS, OVERSHOOT, RECOVERY_SECONDS, REWARD_NOISE,
    REWARD_PRIOR, SAFETY_NOISE, SEEDS, TOBIT, CensoredLaplaceGP, describe as describe_grid,
    exact_wilcoxon, format_p,
    format_summary, reference_bo, reference_replay, score, summarize,
)
from fastvla_adapter import timing_limit_exceeded
from fastvla_jit10hz_adapter import (
    BURST_P, CAP, CONFIGS, DT, FORCE_LIMIT, GRID_RHOS, GRID_SS, JERK_LIMIT, KEY_FIELDS, NUM_ACTIONS_CHUNK, PROFILE_PATH,
    PROFILE_SAMPLES, ROOT, STEP_MS, TIMING_SAFETY_LIMIT, TRACE_PATH, WARMUPS, causal_length,
    delay_distribution, delay_steps, deployment_metadata, episode_seed, renewal_underrun, sha256_file,
    write_json,
)

ANCHOR = (4, 0.50)
BUDGETS = (120, 180, 240, 300)
METRICS = ("feasible_safe_success_75", "safe_success", "damage", "underrun", "brier")
LABELS = ("Feas75", "Safe success", "Damage", "Underrun", "Brier")
GRID = np.asarray(CONFIGS)
X = (GRID - GRID.min(axis=0)) / np.ptp(GRID, axis=0)
N_RENEWAL = 2000


def verify_trace(row):
    key = tuple(row[field] for field in KEY_FIELDS)
    n, s = row["steps"], row["s"]
    arrays = ("step_forces", "step_grasp_forces", "step_jerks", "step_cum_wall_s", "step_is_underrun")
    if not 1 <= n <= CAP or any(len(row[field]) != n for field in arrays):
        raise ValueError(f"Invalid step arrays at {key}")
    walls = row["step_cum_wall_s"]
    if not 0 <= walls[0] <= walls[-1] <= row["wall_seconds"] or np.any(np.diff(walls) < 0):
        raise ValueError(f"Invalid step clock at {key}")
    if not (n == CAP or row["success"] or row["terminated"]):
        raise ValueError(f"Missing terminal event at {key}")
    calls = row["calls"]
    if not calls or len(calls) != row["vla_calls"]:
        raise ValueError(f"Invalid inference count at {key}")

    mask = []
    length, previous = s, 0
    rng = random.Random(episode_seed(*key[:2]) + 50000)
    for i, call in enumerate(calls):
        left = n - len(mask)
        if call["infer_ms"] <= 0 or call["burst"] is not (rng.random() < BURST_P):
            raise ValueError(f"Invalid latency or burst at {key}, cycle {i + 1}")
        d = delay_steps(call["infer_ms"], call["burst"])
        if i == 0:
            pre = rem = 0
            holds = min(d, left)
        else:
            pre = max(0, length - previous)
            if not left > pre:
                raise ValueError(f"Inference after termination at {key}, cycle {i + 1}")
            rem = min(length - pre, left - pre)
            holds = min(max(0, d - (length - pre)), left - pre - rem)
        expected_call = (d, delay_steps(call["infer_ms"], False), pre, rem, holds,
                         pre + rem + holds, holds if i else 0)
        fields = ("delay", "d_base", "pre_steps", "rem_steps", "hold_steps", "cycle_steps", "underrun_steps")
        if expected_call != tuple(call[field] for field in fields):
            raise ValueError(f"Invalid causal step accounting at {key}, cycle {i + 1}")
        mask.extend([False] * (pre + rem) + [bool(i)] * holds)
        length = min(s, max(1, NUM_ACTIONS_CHUNK - d)) if i else s
        previous = d
    tail = row["terminal_pre_steps"]
    if not 0 <= tail <= max(0, length - previous):
        raise ValueError(f"Invalid terminal prefix at {key}")
    mask.extend([False] * tail)
    cold = calls[0]["hold_steps"]
    if (len(mask) != n or mask != row["step_is_underrun"] or cold != row["cold_delay"]
            or sum(mask) != row["steady_underrun_steps"]
            or not np.isclose(sum(mask) / max(1, n - cold), row["steady_underrun_ratio"])):
        raise ValueError(f"Invalid underrun accounting at {key}")
    for field, peak, excess, limit in (
        ("step_forces", "peak_contact_force", "cum_excess_force", FORCE_LIMIT),
        ("step_jerks", "max_eef_jerk", "cum_excess_jerk", JERK_LIMIT),
        ("step_grasp_forces", "peak_gripper_object_force", None, None),
    ):
        values = np.asarray(row[field])
        if values.min() < 0 or values.max() != row[peak]:
            raise ValueError(f"Invalid {peak} at {key}")
        if excess and not np.isclose(np.maximum(values - limit, 0).sum(), row[excess]):
            raise ValueError(f"Invalid {excess} at {key}")


def read_inputs():
    protocol_path = TRACE_PATH.with_suffix(".protocol.json")
    collection_path = TRACE_PATH.with_suffix(".collection.json")
    protocol, collection, profile = (
        json.loads(path.read_text(encoding="utf-8")) for path in (protocol_path, collection_path, PROFILE_PATH)
    )
    for name, value in deployment_metadata().items():
        if protocol[name] != value or profile[name] != value:
            raise ValueError(f"Protocol or profile field {name} changed")
    if (sha256_file(TRACE_PATH) != collection["trace_sha256"]
            or sha256_file(protocol_path) != collection["protocol_sha256"]
            or collection["cuda_ooms"] or profile["cuda_memory"]["num_ooms"]
            or profile["checkpoint"] != protocol["checkpoint"] or profile["m"] != PROFILE_SAMPLES
            or profile["warmups"] != WARMUPS or protocol["warmups"] != WARMUPS
            or protocol["pair_time_limit_s"] != collection["pair_time_limit_s"]
            or not 0 < profile["profile_wall_seconds"] < BUDGETS[0]):
        raise ValueError("Inconsistent collection, trace or profile provenance")

    requested = {
        (task, state, *config) for task, state in itertools.product(range(4), range(2)) for config in CONFIGS
    }
    plan = [tuple(key) for key in protocol["plan"]]
    if (len(plan) != len(requested) or set(plan) != requested
            or any(key[:2] != (0, 0) for key in plan[:len(CONFIGS)])):
        raise ValueError("Unexpected requested grid")
    ledger, hashes = {}, {}
    raw = TRACE_PATH.read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete final trace line")
    for line in raw.splitlines():
        row = json.loads(line)
        json.dumps(row, allow_nan=False)
        key = tuple(row[field] for field in KEY_FIELDS)
        digest = row["init_state_hash"]
        if (key in ledger or key not in requested or row["early_abort"] or row["aborted"]
                or row["quantization_type"] != "nf4" or row["cuda_memory_cumulative"]["num_ooms"]
                or len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest)
                or digest != hashes.setdefault(key[:2], digest) or row["seed"] != episode_seed(*key[:2])):
            raise ValueError(f"Unpaired or invalid trace at {key}")
        verify_trace(row)
        ledger[key] = row
    first_pair_wall = sum(ledger[key]["wall_seconds"] for key in plan[:len(CONFIGS)])
    states = (0, 1) if first_pair_wall <= protocol["pair_time_limit_s"] else (0,)
    scenarios = tuple(itertools.product(range(4), states))
    selected = [key for key in plan if key[1] in states]
    if (list(ledger) != selected or len(ledger) != collection["episodes"]
            or {f"{t}/{s}": digest for (t, s), digest in hashes.items()} != collection["init_state_hashes"]
            or not np.isclose(first_pair_wall, collection["first_pair_episode_wall_seconds"])
            or profile["init_state_hash"] != hashes[profile["task_id"], profile["state_id"]]
            or collection["peak_reserved_bytes"] != max(
                row["cuda_memory_cumulative"]["peak_reserved_bytes"] for row in ledger.values())):
        raise ValueError("Grid coverage, first-pair time, memory, or initial-state hashes disagree")

    distributions, predictions = {}, {}
    for rho in GRID_RHOS:
        entry = profile["profiles"][f"{rho:.2f}"]
        ms = entry["latencies_ms"]
        if len(ms) != PROFILE_SAMPLES or not np.all(np.isfinite(ms)) or min(ms) <= 0:
            raise ValueError(f"Invalid latency samples at rho={rho}")
        d, p = distributions[rho] = delay_distribution(ms)
        pmf = {int(delay): weight for delay, weight in entry["delay_pmf"].items()}
        if set(pmf) != set(d) or any(not np.isclose(p[d == delay].sum(), weight) for delay, weight in pmf.items()):
            raise ValueError(f"Delay PMF mismatch at rho={rho}")
        for s in GRID_SS:
            n_hold, n_step = 0.0, 0.0
            for (a, pa), (b, pb) in itertools.product(pmf.items(), repeat=2):
                length = min(s, NUM_ACTIONS_CHUNK - min(a, NUM_ACTIONS_CHUNK - 1))
                missed = max(0, b - min(length, a))
                n_hold += pa * pb * missed
                n_step += pa * pb * (length + missed)
            value = predictions[s, rho] = n_hold / n_step
            if not (np.isclose(value, renewal_underrun(s, d, p))
                    and np.isclose(value, entry["u_hat_jit_by_s"][str(s)])):
                raise ValueError(f"Renewal mean mismatch at {(s, rho)}")
    collection["collection_sha256"] = sha256_file(collection_path)
    return ledger, scenarios, profile, collection, distributions, predictions


def timing_abort_step(row):
    """Apply the Step 6.2 timing thresholds to actual JIT execution prefixes."""
    n, step, missed = row["steps"], 0, 0
    lengths = [call["cycle_steps"] for call in row["calls"]] + [row["terminal_pre_steps"]]
    for cycle, length in enumerate(lengths, 1):
        for _ in range(length):
            missed += row["step_is_underrun"][step]
            step += 1
            if cycle >= 2 and step < n and timing_limit_exceeded(cycle, missed, step - row["cold_delay"]):
                return step
    return None


def timing_probabilities(distributions, seed):
    rng = np.random.default_rng(seed)
    probabilities = []
    for s, rho in CONFIGS:
        delays, weights = distributions[rho]
        previous = rng.choice(delays, size=N_RENEWAL, p=weights)
        cold = np.minimum(previous, CAP)
        used = cold.copy()
        length = np.full(N_RENEWAL, s)
        missed = np.zeros(N_RENEWAL, dtype=int)
        while np.any(used < CAP):
            now = rng.choice(delays, size=N_RENEWAL, p=weights)
            active = np.flatnonzero(used < CAP)
            d = now[active]
            available = CAP - used[active]
            buffered = np.minimum(length[active], available)
            remaining = np.minimum(previous[active], length[active])
            holds = np.minimum(available - buffered, np.maximum(0, d - remaining))
            missed[active] += holds
            used[active] += buffered + holds
            previous[active] = d
            length[active] = causal_length(s, d)
        feasible = missed / np.maximum(1, used - cold) <= TIMING_SAFETY_LIMIT
        probabilities.append(max(1e-3, float(feasible.mean())))
    return np.asarray(probabilities)


class JitBO(reference_bo.BO):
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


def run_bo(replay, scenarios, distributions, profile_cost, safety, reward):
    methods = (*METHODS, OVERSHOOT)
    results = {budget: {method: [] for method in methods} for budget in BUDGETS}
    timing_by_seed = {}
    with patch.multiple(reference_bo, X=X, CONFIGS=CONFIGS, DEFAULT=DEFAULT):
        for seed in SEEDS:
            timing = timing_probabilities(distributions, seed)
            timing_by_seed[seed] = timing.tolist()
            order = np.random.default_rng(seed).permutation(len(scenarios))
            for method in methods:
                cost = profile_cost if method in M1 else 0.0
                bo = JitBO(method, seed, timing, scenarios)
                history = []
                wall = 0.0
                query = bo.query()
                for budget in BUDGETS:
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
                        raise ValueError(f"{method} completed no observations by {budget}s")
                    _, _, p = bo.posterior()
                    rec = bo.recommend(rule="observed_p70")
                    snap = dict(
                        seed=seed, recommendation=rec, predicted_safety=None if p is None else p.tolist(),
                        observed_counts=bo.counts.tolist(), history=history.copy(),
                        damage=sum(row.damage for row in bo.rows), underrun=sum(row.underrun for row in bo.rows),
                        episodes=len(bo.rows), wall_seconds=wall, end_to_end_seconds=wall + cost,
                        profile_cost_seconds=cost, feasible_rate_75=int(safety[rec] >= 0.75),
                    )
                    score(snap, safety, reward)
                    snap["feasible_safe_success_75"] = snap["safe_success"] * snap["feasible_rate_75"]
                    results[budget][method].append(snap)
            if (seed + 1) % 5 == 0:
                print(f"[eval] {seed + 1}/{len(SEEDS)} paired seeds", flush=True)
    summary = {b: {m: summarize(rows) for m, rows in methods.items()} for b, methods in results.items()}
    tests = {b: {m: {field: exact_wilcoxon(methods[TOBIT], rows, field) for field in METRICS}
                 for m, rows in methods.items() if m != TOBIT} for b, methods in results.items()}
    return results, summary, tests, timing_by_seed


def proposition3(replay, timing, safety):
    truth = np.array([np.mean([r.binary_phys for r in rows]) for rows in replay[False]])
    samples = [(config, r) for config, rows in zip(X, replay[True]) for r in rows if r.phys is not None]
    result = dict(physical_observations=len(samples), physical_right_censored=sum(r.censored for _, r in samples))
    for label, fixed in (("b0", True), ("overshoot", False)):
        p = CensoredLaplaceGP(noise=SAFETY_NOISE).fit(
            np.asarray([point for point, _ in samples]).reshape(-1, X.shape[1]),
            [0.0 if fixed and row.censored else row.phys for _, row in samples],
            [row.censored for _, row in samples],
        ).predict_prob_below(X)
        result[label] = dict(physical_mse=float(np.mean((p - truth)**2)),
                             combined_mse=float(np.mean((p * timing - safety)**2)),
                             physical_predictions=p.tolist())
    return result


def report(result):
    c, profile, guard = (result[key] for key in ("collection", "profile", "guard3_replay"))
    m1, landscape = (result[key] for key in ("m1_validation", "landscape"))
    feasible = [row for row in landscape if row["safe"] / row["episodes"] >= 0.75]
    feasible_sentence = (
        "The following cells reached 75% empirical safety. "
        + ", ".join(f"({r['s']}, {r['rho']:.2f})" for r in feasible) + "."
        if feasible else "No cell reached 75% empirical safety."
    )
    peak_raw = max(r["raw_successes"] for r in landscape)
    peak_safe = max(r["safe_successes"] for r in landscape)
    scenario_count = landscape[0]["episodes"]
    best_raw = ", ".join(f"({r['s']}, {r['rho']:.2f})" for r in landscape if r["raw_successes"] == peak_raw)
    best_safe = ", ".join(f"({r['s']}, {r['rho']:.2f})" for r in landscape if r["safe_successes"] == peak_safe)
    lines = [
        "# Step 6.3-C · OpenVLA-7B-OFT + FastVLA at 10 Hz",
        "",
        f"The {profile['gpu']} ran {c['episodes']} unguarded NF4 episodes on LIBERO-Spatial in WSL "
        f"Ubuntu-22.04. Each of the 16 cells used the same {len(c['init_state_hashes'])} task/state pairs. "
        f"Every within-pair initial-state SHA-256 matched. The first 16 episodes took "
        f"{c['first_pair_episode_wall_seconds']:.3f} s in summed episode wall time against the "
        f"{c['pair_time_limit_s']:g} s cutoff. The selected state IDs were "
        f"{', '.join(map(str, sorted({s for _, s in result['scenarios']})))}. "
        f"Profiling and collection each recorded zero CUDA OOMs. Peak collection reservation was "
        f"{c['peak_reserved_bytes'] / 2**30:.3f} GiB.",
        "",
        "The scheduler converts CUDA-synchronized inference latency plus a 200 ms injected burst "
        "(probability 0.15) into 100 ms delay steps. LIBERO uses its native 50 ms control timestep for "
        "jerk. The host executes model calls and simulator steps serially, and the simulated clock accounts "
        "for their overlap. The burst contributes hold steps through this model. Episode wall time measures "
        "elapsed host time from before reset. Cold-start holds are excluded from steady underrun. "
        "Friction was scaled by 0.6 and the step cap was 160.",
        "",
        "The grid follows the specified cold-start holds, fresh prefetch observations even when the prefix "
        "is empty, and τ = 0.04. The diagnostic used τ = 0.05 and started its JIT loop without cold-start holds. "
        "The static baseline uses FastVLA's Spatial knob pair (8, 0.80) with the same NF4, JIT and "
        "τ = 0.04 conditions as every grid cell. The upstream example uses τ = 0.10. "
        "[FastVLA README](../../../../Embodied-ExpDesign-Lib/repos/FastVLA/README.md) · "
        "[LIBERO runner](../../../../Embodied-ExpDesign-Lib/repos/FastVLA/experiments/robot/libero/run_libero_eval.py)",
        "",
        "## SHA-256",
        "",
    ]
    lines.extend(f"- `{filename}` · `{digest}`" for filename, digest in result["sha256"].items())
    lines.extend([
        "",
        "## M1 timing prior",
        "",
        f"The open-loop profile cost {profile['profile_wall_seconds']:.9f} s after policy and environment "
        "instantiation, including the reset, three warmups and ten measured calls per pruning rate, "
        "and environment close. The input was task 0/state 0. Only M1 methods paid the profile cost.",
        "",
        "| ρ | Mean inference (ms) | Median (ms) | Median visual tokens | Base delay histogram |",
        "|---:|---:|---:|---:|:---|",
    ])
    for rho, entry in profile["profiles"].items():
        hist = ", ".join(f"{d} steps × {n}" for d, n in entry["delay_steps_histogram"].items())
        lines.append(f"| {rho} | {entry['mean_ms']:.2f} | {entry['median_ms']:.2f} | "
                     f"{np.median(entry['kept_visual_tokens']):g} | {hist} |")
    lines.extend([
        "",
        "The burst-augmented empirical delay PMF gives the exact two-cycle renewal mean "
        "`E[underrun steps] / E[executed steps]`. Timing feasibility is estimated with "
        f"{N_RENEWAL:,} renewal episodes per cell and seed, including the cold-start transition and "
        "truncating the final transition at 160 steps. The reference probability floor is 0.001.",
        "",
        f"Across {m1['episode_pairs']} empirical traces, Pearson **r = {m1['pearson_r']:.6f}** "
        f"and MAE = **{m1['mae_pct_points']:.3f} percentage points**. Across the 16 cell means, "
        f"r = {m1['config_pearson_r']:.6f} and MAE = {m1['config_mae_pct_points']:.3f} percentage points.",
        "",
        "## Counterfactual Guard-3",
        "",
        "Physical crossings use the first step with force >50 N or jerk >55 m/s³. Timing "
        "abort checks use more than 16 steady holds from cycle 2 or a steady ratio above 15% "
        "from cycle 3, before the terminal step. Guard-3 safety scoring requires force ≤50 N, "
        "jerk ≤55 m/s³, and steady underrun ≤10%. The replay charges 1.5 s recovery per abort.",
        "",
        "| Quantity | Full | Guard-3 | Reduction |",
        "|:---|---:|---:|---:|",
    ])
    for field, label in (
        ("wall_seconds", "Wall time (s)"),
        ("excess_force_n_steps", "Excess force (N·steps)"),
        ("excess_jerk_steps", "Excess jerk ((m/s³)·steps)"),
        ("force_violation_episodes", "Force violation episodes"),
        ("jerk_violation_episodes", "Jerk violation episodes"),
        ("jerk_violation_steps", "Jerk violation steps"),
    ):
        full, clipped = (guard["totals"][kind][field] for kind in ("full", "guarded"))
        reduction = guard["reduction_pct"][field]
        pct = "—" if reduction is None else f"{reduction:.2f}%"
        lines.append(f"| {label} | {full:,.3f} | {clipped:,.3f} | {pct} |")
    triggers = guard["physical_first_triggers"]
    # Simultaneous force/jerk crossings use force as the display label.
    lines.extend([
        "",
        f"First abort triggers were force in {triggers.get('force', 0)} episodes, "
        f"jerk in {triggers.get('jerk', 0)}, and timing in {guard['abort_reasons'].get('timing', 0)}. "
        f"Guard-3 retained {guard['safe_successes_guarded']}/{guard['safe_successes_full']} full-trace "
        f"safe successes and lost {guard['lost_safe_successes']}. "
        f"Following recovery, wall time exceeded the full rollout in "
        f"{guard['slowdown_episodes']} of {c['episodes']} replays.",
        "",
        "## Configuration landscape",
        "",
        f"The full grid recorded {sum(r['raw_successes'] for r in landscape)} raw successes and "
        f"{sum(r['safe_successes'] for r in landscape)} safe successes. {feasible_sentence}",
        f"Raw success peaked at {peak_raw}/{scenario_count} at {best_raw}. "
        f"Safe success peaked at {peak_safe}/{scenario_count} at {best_safe}. "
        f"Across all episodes, the highest contact force was {max(r['max_peak_force_n'] for r in landscape):.2f} N "
        f"and the highest jerk was {max(r['max_jerk'] for r in landscape):.2f} m/s³. "
        "The table gives the mean and maximum of episode peaks within each cell.",
        "",
        "| s | ρ | Raw success | Safe | Safe success | Underrun | M1 underrun | "
        "Force mean / max (N) | Jerk mean / max (m/s³) | Mean wall (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in landscape:
        n = row["episodes"]
        lines.append(
            f"| {row['s']} | {row['rho']:.2f} | {row['raw_successes']}/{n} | {row['safe']}/{n} | "
            f"{row['safe_successes']}/{n} | {row['mean_underrun_pct']:.2f}% | {row['m1_underrun_pct']:.2f}% | "
            f"{row['mean_peak_force_n']:.2f} / {row['max_peak_force_n']:.2f} | "
            f"{row['mean_max_jerk']:.2f} / {row['max_jerk']:.2f} | {row['mean_wall_seconds']:.2f} |"
        )
    lines.extend([
        "",
        "## Paired BO across 30 seeds",
        "",
        "All adaptive methods start at (4, 0.50). Static FastVLA starts at (8, 0.80). Each seed "
        "shares a task/state permutation across methods by configuration repeat index. The Step 6.2 v2 "
        "GP uses normalized (s, ρ), safety and reward noise 0.35, reward prior 0.20, and its "
        "observed-only safety threshold 0.70 with the highest-posterior-safety fallback. "
        "Tobit uses physical right-censoring at log margin zero. Timing aborts provide no physical margin.",
        "",
        "Feas75 multiplies the recommended cell's safe-success rate by its indicator for at least 75% "
        "empirical safety. Damage and underrun count excess force in N·steps and steady hold steps, "
        "respectively, over completed queries. Brier scores assess the final trial-level safety posterior over "
        "the full grid. Estimates are mean ± standard error over seed permutations of the same ledger. "
        "Exact two-sided Wilcoxon signed-rank tests use the sign distribution of the nonzero paired "
        "differences with average ranks for ties. P-values are unadjusted. A dash denotes an unavailable score.",
        "",
    ])
    if not any(r["safe_successes"] for r in feasible):
        lines.extend([
            "Feas75 is zero for every seed and method at every budget. The grid contains no cell with "
            "both at least 75% empirical safety and a safe success.",
            "",
        ])
    for budget in BUDGETS:
        lines.extend([
            f"### {budget} s end-to-end",
            "",
            "| Method | Episodes | Feas75 | Safe success | True safety | Damage | Underrun | Brier |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        fields = ("episodes", *METRICS[:2], "true_safety", *METRICS[2:])
        for method, values in result["summary"][budget].items():
            cells = " | ".join(format_summary(values.get(field), digits)
                               for field, digits in zip(fields, (2, 3, 3, 3, 2, 2, 4)))
            lines.append(f"| {method} | {cells} |")
        lines.extend([
            "",
            "| Ours-Tobit vs. | " + " | ".join(f"{label} p" for label in LABELS) + " |",
            "|:---|---:|---:|---:|---:|---:|",
        ])
        for method, tests in result["wilcoxon"][budget].items():
            lines.append(f"| {method} | " + " | ".join(format_p(tests[field]) for field in METRICS) + " |")
        lines.append("")

    prop = result["proposition3"]
    zero, over = prop["b0"], prop["overshoot"]
    lines.extend([
        "## Proposition 3 censor-threshold comparison",
        "",
        f"The static in-ledger calibration fit used {prop['physical_observations']} physical "
        f"observations, with {prop['physical_right_censored']} right-censored. Physical calibration MSE "
        f"was {zero['physical_mse']:.6f} at the boundary bᵢ = 0 and {over['physical_mse']:.6f} at the "
        f"observed overshoot. After applying M1 timing feasibility, MSE was {zero['combined_mse']:.6f} "
        f"and {over['combined_mse']:.6f}, respectively. The BO tables above include paired overshoot "
        "comparisons at each budget.",
        "",
        "The experimental unit in the BO comparison is a seed permutation of a fixed trace grid. "
        "The reported p-values describe replay variation on these task/state pairs. Physical outcomes "
        "and safety thresholds refer to the LIBERO simulator.",
        "",
        "Reproduce with `OPENBLAS_NUM_THREADS=1 python -B eval_step6_3_jit10hz_bo.py`.",
        "",
    ])
    return "\n".join(lines)


def main():
    ledger, scenarios, profile, collection, distributions, m1 = read_inputs()
    with patch.object(reference_replay, "timing_abort_step", timing_abort_step):
        replay = {
            early: [[reference_replay.replay_full_trace(ledger[(*pair, *config)], 3, early, RECOVERY_SECONDS)
                     for pair in scenarios] for config in CONFIGS] for early in (False, True)
        }
    with patch("eval_step6_3_fastvla_bo.CONFIGS", CONFIGS):
        landscape, m1_validation, guard = describe_grid(ledger, scenarios, replay, m1)
    for config, row in zip(CONFIGS, landscape):
        traces = [ledger[(*pair, *config)] for pair in scenarios]
        row["max_peak_force_n"] = max(t["peak_contact_force"] for t in traces)
        row["max_jerk"] = max(t["max_eef_jerk"] for t in traces)
    predicted = np.array([r["m1_underrun_pct"] for r in landscape])
    empirical = np.array([r["mean_underrun_pct"] for r in landscape])
    m1_validation["config_mae_pct_points"] = float(np.mean(abs(predicted - empirical)))
    direct = np.array([(m1[s, rho], row["steady_underrun_ratio"]) for (_, _, s, rho), row in ledger.items()])
    if not np.allclose(
        [m1_validation["pearson_r"], m1_validation["mae_pct_points"]],
        [np.corrcoef(direct.T)[0, 1], 100 * np.mean(np.abs(direct[:, 0] - direct[:, 1]))],
    ) or not np.isclose(m1_validation["config_pearson_r"], pearsonr(predicted, empirical).statistic):
        raise ValueError("Independent M1 correlation or error check failed")
    safety = np.array([np.mean([r.safe for r in cell]) for cell in replay[False]])
    reward = np.array([np.mean([r.reward for r in cell]) for cell in replay[False]])
    print(json.dumps(dict(episodes=len(ledger), m1=m1_validation, guard3=guard), indent=2), flush=True)
    per_seed, summary, tests, timing = run_bo(
        replay, scenarios, distributions, profile["profile_wall_seconds"], safety, reward,
    )
    files = (TRACE_PATH, TRACE_PATH.with_suffix(".protocol.json"), TRACE_PATH.with_suffix(".collection.json"),
             PROFILE_PATH, ROOT / "fastvla_jit10hz_adapter.py", ROOT / "eval_step6_3_jit10hz_bo.py")
    result = dict(
        sha256={file.name: sha256_file(file) for file in files},
        reference_sha256={file.name: sha256_file(file) for file in (
            ROOT / "fastvla_adapter.py", ROOT / "eval_step6_3_fastvla_bo.py",
            ROOT.parent / "step6_2_online_libero" / "eval_step6_2_bo.py",
            ROOT.parent / "step6_2_online_libero" / "step62d_bo.py",
            ROOT.parent / "step6_1_prototype" / "bo.py", ROOT.parent / "step6_1_prototype" / "censored_gp.py",
        )},
        collection=collection, profile=profile, scenarios=scenarios, configs=CONFIGS, anchor=ANCHOR,
        default=DEFAULT_CONFIG, methods=(*METHODS, OVERSHOOT), seeds=SEEDS, budgets_seconds=BUDGETS,
        cap=CAP, step_ms=STEP_MS, libero_control_dt=DT, safety_noise=SAFETY_NOISE, reward_noise=REWARD_NOISE,
        reward_prior=REWARD_PRIOR, physical_censor_threshold=0.0, abort_recovery_seconds=RECOVERY_SECONDS,
        recommendation="observed_p70", m1_methods=sorted(M1), early_abort_methods=sorted(EARLY),
        n_renewal=N_RENEWAL, timing_probabilities_by_seed=timing, m1_validation=m1_validation,
        landscape=landscape, guard3_replay=guard, safety=safety.tolist(), safe_success=reward.tolist(),
        per_seed=per_seed, summary=summary, wilcoxon=tests,
        proposition3=proposition3(replay, np.array(timing[SEEDS[0]]), safety),
    )
    write_json(ROOT / "step6_3_jit10hz_bo_results.json", result)
    (ROOT / "step6_3_jit10hz_report.md").write_text(report(result), encoding="utf-8")
    print("[eval] Wrote results and report", flush=True)


if __name__ == "__main__":
    main()
