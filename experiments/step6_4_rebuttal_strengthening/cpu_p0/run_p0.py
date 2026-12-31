
"""Run the P0 suite against the read-only 128- and 64-trace ledgers."""
from __future__ import annotations

import gc
import os
import platform
import sys
from collections import Counter, defaultdict
from functools import partial
from itertools import chain
from unittest.mock import patch

sys.dont_write_bytecode = True
# Fix CPU parallelism for reproducible small-matrix timing. Set before NumPy/SciPy load.
for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import json
import numpy as np
import scipy
import yaml

from replay_inputs import (
    CALIBRATED, HERE, OPEN_DIR, SMOL_DIR, SMOL_NAME, TRANSFER, Environment,
    correlation, empirical_distribution, hash_inputs, heavy_traces, jit,
    profile_base_samples, read_architectures, read_json, simulate_profile, smol, verify_schedule,
)
from policies import (
    AblatedBO, AdaptiveBO, CensoredLaplaceGP, ComputeTimer, DROBO, ExactGaussianGP,
    IndependentArms, ReplayBO, SafeOpt, TOBIT, cvar_bounds, reference, scaled_gp,
)

ANCHOR = "A Burst-aware m=10"
BLIND = "B Burst-blind m=10"
LIGHT = "D Light-load m=10"
ADAPTIVE_BLIND = "D Adaptive M1+M2 (idle)"
ADAPTIVE_LIGHT = "D Adaptive M1+M2 (light)"
M2 = "D Pure M2 (combined Tobit)"
CEI = "No-M1 CEI"
EIPU = "No-M1 EIpu"
METRICS = (
    "feasible_safe_success_75", "safe_success", "true_safety", "damage", "underrun",
    "violation_rate", "brier", "episodes", "feasible_rate_75", "wall_seconds", "end_to_end_seconds",
)
PAIR_METRICS = METRICS[:7] + ("episodes",)


def same(actual, expected, label):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10, err_msg=label)


class CombinedTobit(ReplayBO):
    """Fixed-threshold single Tobit GP over combined physical/timing log-risk."""

    def posterior(self):
        if self._posterior is None:
            ids = np.asarray(self.ids, int)
            x = reference.X
            mean, var = ExactGaussianGP(noise=reference.REWARD_NOISE, mean=reference.REWARD_PRIOR).fit(
                x[ids], [r.reward for r in self.rows]).predict(x)
            p = CensoredLaplaceGP(noise=self.noise).fit(
                x[ids], [r.combined for r in self.rows], [r.combined_censored for r in self.rows]
            ).predict_prob_below(x)
            self._posterior = mean, var, p
        return self._posterior


def run(env, bo, seed, budgets, cost, *, guarded=True, compute=None, diagnostics=None):
    a = env.architecture
    schedule = np.random.default_rng(seed).permutation(len(a.scenarios))
    wall = 0.0
    history = []
    query_fn = bo.query if compute is None else partial(compute.query, bo)
    query = query_fn()
    out = {}
    for b in budgets:
        cap = b - cost if a.jit_causal else round(b - cost, 2)
        while query is not None:
            scenario = int(schedule[bo.counts[query] % len(schedule)])
            row = env.replay[guarded][query][scenario]
            if wall + row.wall > cap + 1e-10:
                break
            bo.observe(query, row)
            wall += row.wall
            history.append((query, scenario, row.abort or "complete"))
            query = query_fn()
        _, _, p = bo.posterior()
        rec = bo.recommend()
        row = dict(
            seed=seed, recommendation=rec, predicted_safety=p.tolist(), counts=bo.counts.tolist(),
            damage=sum(r.damage for r in bo.rows), severe=sum(r.severe for r in bo.rows),
            underrun=sum(r.underrun for r in bo.rows), violation_rate=sum(not r.safe for r in bo.rows) / len(bo.rows),
            episodes=len(bo.rows), wall_seconds=wall, end_to_end_seconds=wall + cost, profile_cost_seconds=cost,
            feasible_rate_75=int(env.safety[rec] >= 0.75), timing_aborts=sum(r.abort == "timing" for r in bo.rows),
            physical_aborts=sum(r.abort == "physical" for r in bo.rows),
        )
        if b == budgets[-1]:
            row["history"] = history.copy()
        if diagnostics is not None:
            row.update(diagnostics)
        if isinstance(bo, AdaptiveBO):
            row.update(adaptive_fallback_cells=np.flatnonzero(bo.switched).tolist(),
                       timing_probability_after_update=bo.timing.tolist(),
                       timing_labels=bo.labels.tolist(), timing_passes=bo.passes.tolist())
        if isinstance(bo, SafeOpt):
            row.update(safe_set=bo.safe_set.tolist(), expanders=bo.expanders.tolist(),
                       maximizers=bo.maximizers.tolist(), safety_lcb=bo.lower[1].tolist())
        smol.score(row, env.safety, env.reward)
        row["feasible_safe_success_75"] = row["safe_success"] * row["feasible_rate_75"]
        out[b] = row
    return out


def register(results, method, rows):
    for b, row in rows.items():
        results[b][method].append(row)


def archived_parity(groups, hashes):
    s_archive = read_json(SMOL_DIR / "step6_2_bo_results_v2.json")
    j_archive = read_json(OPEN_DIR / "step6_3_jit10hz_bo_results.json")
    c_archive = read_json(OPEN_DIR / "step6_3_jit10hz_sensitivity_j80.json")
    for path, archived in (
        ("experiments/step6_2_online_libero/full_traces.jsonl", s_archive["trace_sha256"]),
        ("experiments/step6_3_fastvla/fastvla_jit10hz_traces.jsonl", j_archive["sha256"]["fastvla_jit10hz_traces.jsonl"]),
        ("experiments/step6_3_fastvla/fastvla_jit10hz_traces.jsonl", c_archive["trace_sha256"]),
        ("experiments/step6_3_fastvla/rho_latency_profiles_jit10hz.json", c_archive["profile_sha256"]),
    ):
        if hashes[path] != archived:
            raise ValueError(f"Archived hash mismatch: {path}")
    smol_ref = s_archive["guards"]["3"]["profiles"]["10"]["noise"]["0.35"]
    sources = {
        SMOL_NAME: (smol_ref["summary"]["end_to_end"], smol_ref["per_seed"]["end_to_end"]),
        TRANSFER: (j_archive["summary"], j_archive["per_seed"]),
        CALIBRATED: (c_archive["summaries"], None),
    }
    parity = {}
    for title, budgets in groups.items():
        summary, seed_rows = sources[title]
        parity[title] = {}
        for budget, methods in budgets.items():
            actual = smol.summarize(methods[ANCHOR])
            target = summary[str(budget)][TOBIT]
            compared = {metric: target[metric]["mean"] for metric in METRICS if metric in target}
            for metric in compared:
                for stat in ("mean", "se", "n"):
                    same(actual[metric][stat], target[metric][stat], f"{title}/{budget}/{metric}/{stat}")
                if seed_rows:
                    old = seed_rows[str(budget)][TOBIT]
                    same([r[metric] for r in methods[ANCHOR]], [r[metric] for r in old],
                         f"{title}/{budget}/{metric}/paired seeds")
            if seed_rows:
                for field in ("seed", "recommendation", "predicted_safety", "observed_counts"):
                    same([r["counts" if field == "observed_counts" else field] for r in methods[ANCHOR]],
                         [r[field] for r in old], f"{title}/{budget}/{field}")
            parity[title][budget] = compared
    headline = ("feasible_safe_success_75", "damage", "underrun")
    same([parity[SMOL_NAME][300][k] for k in headline], [0.4375, 530.19858, 24.6], "SmolVLA target")
    same(parity[CALIBRATED][300][headline[0]], 0.75, "OpenVLA calibrated target")
    gc.collect()
    return parity


def dro_sweep(env, settings):
    a = env.architecture
    # Common observed support across knobs, to avoid choosing the ceiling per arm.
    support = np.concatenate([d for d, _ in a.reference_distribution.values()])
    d_min, d_max = int(support.min()), int(support.max())
    out = {}
    for radius in settings["radii"]:
        rows = []
        for s, knob in a.configs:
            d, w = a.reference_distribution[knob]
            exact, bound, empirical = cvar_bounds(np.asarray(d), np.asarray(w), s, radius,
                                                 settings["tail_mass"], d_min, d_max)
            rows.append(dict(config=(s, knob), exact=exact, theorem_upper_bound=bound, empirical=empirical))
        out[radius] = dict(
            support=[d_min, d_max], cells=rows,
            exact_feasible_count=sum(r["exact"] <= env.limit for r in rows),
            theorem_feasible_count=sum(r["theorem_upper_bound"] <= env.limit for r in rows),
            empirical_feasible_count=sum(r["empirical"] <= env.limit for r in rows),
        )
    return out


def profile_instances(a, seed, config):
    settings = config["profile"]
    m = settings["base_samples"]
    base = profile_base_samples(a)
    step = a.profile["step_ms"]
    blind = {k: np.ceil(ms[:m] / step).astype(int) for k, ms in base.items()}
    if not a.jit_causal:
        blind = {int(key): np.asarray(row["d_base"][:m]) for key, row in a.profile["profiles"].items()}
    profiles = {ANCHOR: (a.reference_distribution, a.cost), BLIND: (empirical_distribution(blind), a.cost)}
    for label, rate, count in [
        *[(f"C Empirical bootstrap m={size}", settings["nominal_rate"], size)
          for size in settings["empirical_samples"]],
        (LIGHT, settings["light_rate"], m),
    ]:
        delays, raw_cost = simulate_profile(base, step, settings["burst_ms"], rate,
                                            seed, settings["sample_rng_stream"], count)
        if a.jit_causal:
            # Keep the measured warmup/session overhead and replace its measured
            # base-pass charge with simulated wall time for the actual sample count.
            raw_cost += a.cost - sum(sum(ms) for ms in base.values()) / 1000
        profiles[label] = empirical_distribution(delays), raw_cost if a.jit_causal else round(raw_cost, 2)
    return profiles


def benchmarks(a, envs, config, out, shifts, timing_log):
    budgets = tuple(config["budgets"])
    repeats = len(a.scenarios)
    seeds = range(config["seeds"])
    x = np.asarray(a.configs)
    x = (x - x.min(axis=0)) / np.ptp(x, axis=0)
    safe = config["safeopt"]["open_seed" if a.jit_causal else "smol_seed"]
    known_safe = a.configs.index(tuple(safe))
    scans = {e.name: dro_sweep(e, config["dro"]) for e in envs}
    for env in envs:
        print(f"Running {env.name} ({len(a.traces)} frozen traces)", flush=True)
        label = env.name
        normal = out[label]
        heavy = shifts[label]
        for seed in seeds:
            profiles = profile_instances(a, seed, config)
            profiles_timing = {name: (*a.timings(dist, seed, env.limit), cost, dist)
                               for name, (dist, cost) in profiles.items()}
            ref_p = profiles_timing[ANCHOR][1]
            with patch.multiple(reference, X=x, CONFIGS=a.configs, ANCHOR=a.configs[a.anchor]):
                for name, (steady, p, cost, dist) in profiles_timing.items():
                    bo = ReplayBO(TOBIT, seed, p, repeats=repeats)
                    timer = ComputeTimer() if name == ANCHOR and not a.jit_causal else None
                    diag = dict(correlation(steady, env.timing_truth), m1_steady=steady.tolist(),
                                m1_initial_probability=p.tolist(),
                                profile_delay_steps={str(k): list(map(int, sample)) for k, (sample, _) in dist.items()})
                    register(normal, name, run(env, bo, seed, budgets, cost, compute=timer, diagnostics=diag))
                    if timer:
                        timing_log.append(dict(seed=seed, steps=timer.steps))
                register(normal, M2, run(env, CombinedTobit(TOBIT, seed, np.ones_like(ref_p), repeats=repeats),
                                         seed, budgets, 0.0))
                for base, name in ((BLIND, ADAPTIVE_BLIND), (LIGHT, ADAPTIVE_LIGHT)):
                    steady, p, cost, _ = profiles_timing[base]
                    bo = AdaptiveBO(seed, p, repeats, config["adaptive"])
                    diag = dict(correlation(steady, env.timing_truth),
                                m1_steady=steady.tolist(), m1_initial_probability=p.tolist())
                    register(normal, name, run(env, bo, seed, budgets, cost, diagnostics=diag))
                for radius in config["dro"]["bo_radii"]:
                    for field, tag in (("exact", ""), ("theorem_upper_bound", " (bound)")):
                        risk = np.array([r[field] for r in scans[label][radius]["cells"]])
                        bo = DROBO(seed, repeats, risk, env.limit)
                        register(normal, f"M1-Wasserstein-DRO eps={radius:.2f}{tag}",
                                 run(env, bo, seed, budgets, a.cost))
                for bandit, name in [(False, "Guarded-RoundRobin"), (True, "Safe-UCB-Bandit")]:
                    register(normal, name, run(env, IndependentArms(seed, ref_p, repeats, bandit, config),
                                               seed, budgets, 0.0))
                for guarded, name in [(False, "SafeOpt"), (True, "Guarded-SafeOpt")]:
                    register(normal, name, run(env, SafeOpt(seed, ref_p, repeats, known_safe, config),
                                               seed, budgets, 0.0, guarded=guarded))
                if not a.jit_causal:
                    for punit, name in [(False, CEI), (True, EIPU)]:
                        register(normal, name, run(env, AblatedBO(seed, np.ones_like(ref_p), repeats, punit),
                                                   seed, budgets, 0.0))
                    for scale in config["ard_scales"]:
                        name = f"ARD {scale:.1f}x"
                        if scale == 1.0:
                            register(normal, name, {b: normal[b][ANCHOR][-1] for b in budgets})
                            continue
                        with patch.multiple(reference, CensoredLaplaceGP=scaled_gp(CensoredLaplaceGP, scale),
                                            ExactGaussianGP=scaled_gp(ExactGaussianGP, scale)):
                            bo = ReplayBO(TOBIT, seed, ref_p, repeats=repeats)
                            register(normal, name, run(env, bo, seed, budgets, a.cost))
                shifted, extra = heavy_traces(a, seed, config)
                synthetic = Environment(label, a, shifted, env.limit)
                for name in (*profiles_timing, ADAPTIVE_BLIND, ADAPTIVE_LIGHT, M2):
                    base = {ADAPTIVE_BLIND: BLIND, ADAPTIVE_LIGHT: LIGHT}.get(name, name)
                    diag = dict(extra_synthetic_calls=extra, synthetic_cell_safety=synthetic.safety.tolist(),
                                synthetic_cell_safe_success=synthetic.reward.tolist())
                    if name == M2:
                        bo, cost = CombinedTobit(TOBIT, seed, np.ones_like(ref_p), repeats=repeats), 0.0
                    else:
                        steady, p, cost, _ = profiles_timing[base]
                        diag.update(correlation(steady, synthetic.timing_truth),
                                    m1_steady=steady.tolist(), m1_initial_probability=p.tolist())
                        bo = (AdaptiveBO(seed, p, repeats, config["adaptive"])
                              if name in (ADAPTIVE_BLIND, ADAPTIVE_LIGHT)
                              else ReplayBO(TOBIT, seed, p, repeats=repeats))
                    register(heavy, name, run(synthetic, bo, seed, budgets, cost, diagnostics=diag))
            if (seed + 1) % 5 == 0:
                print(f"  {seed + 1}/{len(seeds)} seeds", flush=True)
    return scans


def stats(groups):
    return {env: {b: {name: smol.summarize(rows) for name, rows in methods.items()}
                  for b, methods in result.items()} for env, result in groups.items()}


def contrasts(groups):
    return {env: {b: {name: {field: jit.exact_wilcoxon(methods[ANCHOR], rows, field)
                            for field in PAIR_METRICS}
                      for name, rows in methods.items() if name != ANCHOR}
                  for b, methods in result.items()} for env, result in groups.items()}


def verify_signed_ranks():
    # Two equal magnitudes and one zero have four conditional outcomes.
    right = [{"seed": i, "x": 0.0} for i in range(3)]
    left = [{"seed": i, "x": value} for i, value in enumerate([1.0, 1.0, 0.0])]
    same(jit.exact_wilcoxon(left, right, "x")["p_value"], 0.5, "tied ranks")
    same(jit.exact_wilcoxon(right, right, "x")["p_value"], 1.0, "zero differences")


def verify_cvar():
    # Half the mass is in the tail. Moving the d=3 atom half a tick raises
    # its loss by 0.25 with s=2; no transport is allowed at radius zero.
    for radius, want in [(0, 0.5), (0.25, 0.75), (10, 1.0)]:
        value, _, _ = cvar_bounds(np.array([1, 3]), np.array([0.5, 0.5]), 2, radius, 0.5, 1, 4)
        same(value, want, "exact discrete CVaR")
    # The draft's equality is strict if transport must first cross a zero-loss segment.
    value, bound, _ = cvar_bounds(np.array([1]), np.array([1.0]), 2, 0.1, 0.5, 1, 3)
    same(value, 0.05, "CVaR with a flat loss segment")
    same(bound, 0.10, "Lipschitz upper bound")


def compute_summary(timings):
    def describe(values):
        return dict(mean=float(np.mean(values)), median=float(np.median(values)), p95=float(np.percentile(values, 95)))

    rows = list(chain.from_iterable(t["steps"] for t in timings))
    fields = rows[0]
    components = {k.removesuffix("_ns"): describe([r[k] / 1e6 for r in rows]) for k in fields}
    for label, columns in (("fit_plus_cei", ("tobit_fit_ns", "reward_fit_ns", "acquisition_ns")),
                           ("total", ("posterior_ns", "acquisition_ns"))):
        components[label] = describe([sum(r[k] for k in columns) / 1e6 for r in rows])
    for trace in timings:
        trace["total_ms"] = sum(step["posterior_ns"] + step["acquisition_ns"] for step in trace["steps"]) / 1e6
        trace["fit_plus_cei_ms"] = sum(
            step["tobit_fit_ns"] + step["reward_fit_ns"] + step["acquisition_ns"]
            for step in trace["steps"]) / 1e6
    totals = np.array([t["total_ms"] for t in timings])
    return dict(
        steps=len(rows), per_step_ms=components, per_run_total_ms=describe(totals),
        per_run_fit_plus_cei_ms=describe([t["fit_plus_cei_ms"] for t in timings]),
        per_run_pct_300s=describe(100 * totals / 300_000), per_seed=timings,
    )


def main():
    import argparse
    from p0_report import build_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((HERE / "p0_config.yaml").read_text(encoding="utf-8"))
    before = hash_inputs()
    verify_cvar()
    verify_signed_ranks()
    smol_a, open_a = read_architectures(config["profile"]["base_samples"])
    for a in (smol_a, open_a):
        verify_schedule(a)
    envs = [Environment(SMOL_NAME, smol_a, smol_a.traces, 0.10),
            Environment(TRANSFER, open_a, open_a.traces, 0.10),
            Environment(CALIBRATED, open_a, open_a.traces, 0.15)]
    def empty():
        return {e.name: {b: defaultdict(list) for b in config["budgets"]} for e in envs}
    ref = empty()
    # Run and assert parity before any new method runs.
    for env in envs:
        a = env.architecture
        x = np.asarray(a.configs)
        x = (x - x.min(axis=0)) / np.ptp(x, axis=0)
        with patch.multiple(reference, X=x, CONFIGS=a.configs, ANCHOR=a.configs[a.anchor]):
            for seed in range(config["seeds"]):
                _, timing = a.timings(a.reference_distribution, seed, env.limit)
                bo = ReplayBO(TOBIT, seed, timing, repeats=len(a.scenarios))
                register(ref[env.name], ANCHOR, run(env, bo, seed, config["budgets"], a.cost))
    parity = archived_parity(ref, before)
    print("Reference parity verified at all nine dataset/budget combinations.", flush=True)
    if args.parity_only:
        if before != hash_inputs():
            raise ValueError("Frozen inputs changed")
        return
    out, shifts, timing_log = empty(), empty(), []
    scans = benchmarks(smol_a, envs[:1], config, out, shifts, timing_log)
    scans.update(benchmarks(open_a, envs[1:], config, out, shifts, timing_log))
    for env, rows in ref.items():
        for budget, record in rows.items():
            for metric in METRICS:
                same([r[metric] for r in out[env][budget][ANCHOR]],
                     [r[metric] for r in record[ANCHOR]], f"Instrumented reference {env}/{budget}/{metric}")
    after = hash_inputs()
    if before != after:
        raise ValueError(f"Frozen input SHA-256 changed: {sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))}")
    summary, synthetic_summary = stats(out), stats(shifts)
    paired, paired_synthetic = contrasts(out), contrasts(shifts)
    ablation = {
        b: {field: jit.exact_wilcoxon(methods[CEI], methods[EIPU], field)
            for field in ("damage", "underrun", "violation_rate", "feasible_safe_success_75")}
        for b, methods in out[SMOL_NAME].items()
    }
    inputs = {e.name: dict(configs=e.architecture.configs, scenarios=e.architecture.scenarios,
                           true_safety=e.safety.tolist(), safe_success=e.reward.tolist(), timing_limit=e.limit,
                           timing_truth=e.timing_truth.tolist()) for e in envs}
    result = dict(
        protocol=config, inputs=inputs, parity=parity, frozen_sha256_before=before,
        frozen_sha256_after=after, frozen_sha256_match=True, summary=summary, per_seed=out,
        wilcoxon_tobit_minus_method=paired, shifted_30pct_summary=synthetic_summary,
        shifted_30pct_per_seed=shifts, shifted_30pct_wilcoxon_tobit_minus_method=paired_synthetic,
        discrete_dro=scans, no_m1_cei_minus_eipu=ablation, cpu_compute=compute_summary(timing_log),
        runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, cpu=platform.processor(),
                     platform=platform.platform(), matrix_threads=1),
    )
    (HERE / "p0_rebuttal_results.json").write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (HERE / "p0_rebuttal_report.md").write_text(build_report(result), encoding="utf-8")
    print(f"Results and report written to {HERE}. Verified {len(before)} frozen SHA-256 hashes.", flush=True)


if __name__ == "__main__":
    main()
