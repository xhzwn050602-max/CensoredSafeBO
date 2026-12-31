"""Unified experiment task dispatchers for CPU benchmarks, tests, and GPU VLA runs."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.utils import REPO_ROOT, resolve_pilot_data_dir, save_json

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def _ensure_sys_path(path: Path) -> None:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def _plot_method_tradeoff(
    per_method: dict[str, dict[str, Any]],
    primary_method: str,
    metric_key: str,
    title: str,
    save_path: Path,
    logger: logging.Logger,
) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available; skipping figure generation.")
        return None

    methods = list(per_method.keys())
    if not methods:
        return None

    def _mean(m: str, key: str) -> float:
        entry = per_method[m].get(key)
        if isinstance(entry, dict):
            return float(entry.get("mean", 0.0) or 0.0)
        return float(entry or 0.0)

    scores = [_mean(m, metric_key) for m in methods]
    damages = [_mean(m, "damage") for m in methods]
    colors = ["#1f77b4" if m == primary_method else "#8c96a0" for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
    y_pos = np.arange(len(methods))

    axes[0].barh(y_pos, scores, color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(methods, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel(metric_key)
    axes[0].set_title("Primary Objective (Higher is Better)")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y_pos, damages, color=colors)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(methods))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Cumulative Excess Damage")
    axes[1].set_title("Exploration Physical Damage (Lower is Better)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return str(save_path)


def run_synth_bo(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: logging.Logger,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run synthetic early-abort safe BO benchmark (Step 6.1 prototype)."""
    proto_dir = REPO_ROOT / "experiments" / "step6_1_prototype"
    _ensure_sys_path(proto_dir)

    import bo as proto_bo  # type: ignore
    import censored_gp as cgp  # type: ignore
    import run_synth_early_abort as synth  # type: ignore

    t0 = time.perf_counter()
    primary_method = str(cfg.get("primary_method", "Ours-Tobit"))
    methods = list(cfg.get("methods", list(synth.METHODS)))
    if primary_method not in methods:
        methods.insert(0, primary_method)

    budgets = [float(b) for b in cfg.get("budgets", list(synth.BUDGETS))]
    anchor = tuple(cfg.get("anchor", list(synth.ANCHOR)))
    num_seeds = int(cfg.get("seeds", 10))
    base_seed = int(cfg.get("seed", 0))
    profile_samples = int(cfg.get("profile_samples", 20))
    truth_draws = int(cfg.get("truth_draws", synth.TRUTH_DRAWS))
    configs = list(synth.CONFIGS)

    if max_steps is not None:
        step_cap = max(1, int(max_steps))
        num_seeds = min(num_seeds, step_cap)
        truth_draws = min(truth_draws, int(cfg.get("smoke_truth_draws", 256)))
        budgets = [min(b, float(cfg.get("smoke_max_budget", 90.0))) for b in budgets[-1:]]
        logger.info(
            "Smoke cap active (--max_steps=%d): seeds=%d, truth_draws=%d, budgets=%s",
            step_cap,
            num_seeds,
            truth_draws,
            budgets,
        )

    logger.info(
        "Starting synth_bo | primary=%s | methods=%d | seeds=%d | configs=%d | budgets=%s",
        primary_method,
        len(methods),
        num_seeds,
        len(configs),
        budgets,
    )

    truth = []
    for s, k in configs:
        rng = np.random.default_rng(119503)
        _, p, t_stop, u, y, _, _ = synth.trajectories(s, k, rng, truth_draws)
        safe = (p > synth.T) & (u <= 0.10) & (t_stop == synth.T)
        truth.append([float(safe.mean()), float((safe & y).mean())])
    safety, reward = np.asarray(truth).T

    runs: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    last_primary_pred_safety = None
    best_rec_idx = configs.index(anchor)

    for offset in range(num_seeds):
        seed = base_seed + offset
        rng = np.random.default_rng(np.random.SeedSequence([790, seed]))
        profile = {}
        cost = 0.0
        for k in range(2, 11):
            d = synth.base_delay(k, rng, profile_samples)
            profile[k] = (
                np.r_[d, d + 4],
                np.repeat([0.85 / profile_samples, 0.15 / profile_samples], profile_samples),
            )
            cost += float(d.sum()) * 0.05
        ptime = proto_bo.timing_profile(configs, profile, rng, cgp.estimate_timing_feasibility)

        for method in methods:
            end_budget = max(15.0, budgets[-1] - cost) if method in proto_bo.M1 else budgets[-1]
            snapshots, _ = proto_bo.bo_run(
                configs,
                method,
                configs.index(anchor),
                ptime[:, 1],
                lambda i, n, early, _seed=seed: synth.get_episode(configs[i], i, _seed, n, early),
                seed,
                [*budgets, end_budget],
            )
            for snap in snapshots.values():
                proto_bo.score(snap, safety, reward)
            e2e_snap = snapshots[str(end_budget)]
            runs[method].append(e2e_snap)
            if method == primary_method:
                best_rec_idx = int(e2e_snap["recommendation"])
                last_primary_pred_safety = e2e_snap.get("predicted_safety")

        primary_rows = runs[primary_method]
        prim_summary = proto_bo.summarize(primary_rows)
        logger.info(
            "Seed %d/%d (id=%d) | %s E2E safe_success=%.4f | damage=%.2f | brier=%s",
            offset + 1,
            num_seeds,
            seed,
            primary_method,
            prim_summary["safe_success"]["mean"],
            prim_summary["damage"]["mean"],
            f"{prim_summary['brier']['mean']:.4f}" if prim_summary.get("brier") else "n/a",
        )

        # Write incremental metrics.json after each seed
        partial_tables = {m: proto_bo.summarize(rr) for m, rr in runs.items()}
        partial_metrics = _pack_bo_metrics(
            task="synth_bo",
            primary_method=primary_method,
            primary_metric_key="safe_success",
            e2e_budget=budgets[-1],
            seeds_completed=offset + 1,
            seeds_total=num_seeds,
            per_method=partial_tables,
            recommended_config=list(configs[best_rec_idx]),
            elapsed_seconds=time.perf_counter() - t0,
            status="running",
        )
        save_json(partial_metrics, out_dir / "metrics.json")

    final_tables = {m: proto_bo.summarize(rr) for m, rr in runs.items()}
    fig_path = _plot_method_tradeoff(
        final_tables,
        primary_method=primary_method,
        metric_key="safe_success",
        title=f"Synthetic Early-Abort BO (E2E Budget={budgets[-1]:.0f}s, Seeds={num_seeds})",
        save_path=out_dir / "figures" / "synth_bo_summary.png",
        logger=logger,
    )

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best_surrogate.npz"
    np.savez(
        ckpt_path,
        configs=np.asarray(configs),
        truth_safety=safety,
        truth_reward=reward,
        recommended_config=np.asarray(configs[best_rec_idx]),
        predicted_safety=(
            np.asarray(last_primary_pred_safety, dtype=float)
            if last_primary_pred_safety is not None
            else np.array([], dtype=float)
        ),
    )

    metrics = _pack_bo_metrics(
        task="synth_bo",
        primary_method=primary_method,
        primary_metric_key="safe_success",
        e2e_budget=budgets[-1],
        seeds_completed=num_seeds,
        seeds_total=num_seeds,
        per_method=final_tables,
        recommended_config=list(configs[best_rec_idx]),
        elapsed_seconds=time.perf_counter() - t0,
        status="completed",
        artifacts={
            "figure": fig_path,
            "checkpoint": str(ckpt_path),
        },
    )
    save_json(metrics, out_dir / "metrics.json")
    return metrics


def run_libero_replay_bo(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: logging.Logger,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run offline BO evaluation on the 128 frozen LIBERO traces (Step 6.2)."""
    step62_dir = REPO_ROOT / "experiments" / "step6_2_online_libero"
    step61_dir = REPO_ROOT / "experiments" / "step6_1_prototype"
    _ensure_sys_path(step62_dir)
    _ensure_sys_path(step61_dir)

    import eval_step6_2_bo as eval62  # type: ignore
    import step62d_bo as bo62d  # type: ignore

    t0 = time.perf_counter()
    pilot_dir = resolve_pilot_data_dir()
    profile_path = pilot_dir / "latency_profiles.json"
    traces_path = Path(
        cfg.get("traces_path", step62_dir / "full_traces.jsonl")
    )
    if not traces_path.is_absolute():
        traces_path = REPO_ROOT / traces_path

    primary_method = str(cfg.get("primary_method", bo62d.TOBIT))
    methods = list(cfg.get("methods", list(eval62.METHODS)))
    if primary_method not in methods:
        methods.insert(0, primary_method)

    profile_m = int(cfg.get("profile_m", 10))
    safety_noise = float(cfg.get("safety_noise", bo62d.SAFETY_NOISE))
    guard_metrics = int(cfg.get("guard_metrics", 3))
    rule = str(cfg.get("recommendation_rule", "observed_p70"))
    e2e_budget = float(cfg.get("e2e_budget", 300.0))
    num_seeds = int(cfg.get("seeds", 30))
    base_seed = int(cfg.get("seed", 0))

    if max_steps is not None:
        num_seeds = min(num_seeds, max(1, int(max_steps)))
        logger.info("Smoke cap active (--max_steps=%d): seeds=%d", max_steps, num_seeds)

    logger.info(
        "Starting libero_replay_bo | traces=%s | profile=%s (m=%d) | budget=%.0fs | seeds=%d",
        traces_path,
        profile_path,
        profile_m,
        e2e_budget,
        num_seeds,
    )

    ledger, trace_sha = eval62.load_ledger(traces_path)
    profile, _profile_cost = eval62.load_profile(profile_path, profile_m)
    replay = {
        early: [
            [
                eval62.replay_full_trace(ledger[(t, st, s, k)], guard_metrics, early)
                for t, st in eval62.SCENARIOS
            ]
            for s, k in eval62.CONFIGS
        ]
        for early in (False, True)
    }
    safety = np.array([np.mean([r.safe for r in cell]) for cell in replay[False]])
    reward = np.array([np.mean([r.reward for r in cell]) for cell in replay[False]])

    def _cost_for(method_name: str, m: int) -> float:
        return float(eval62.PROFILE_COST[m]) if method_name in bo62d.M1 else 0.0

    def _run_checkpoint(method_name: str, seed_val: int, timing_vec, order_vec, allowance: float):
        bo = bo62d.BO(
            method_name,
            seed_val,
            timing_vec,
            safety_noise,
            max_repeats=None if method_name == eval62.DEFAULT else len(eval62.SCENARIOS),
        )
        total = 0.0
        next_query = bo.query()
        while next_query is not None:
            repeat = bo.counts[next_query]
            row = replay[method_name in bo62d.EARLY][next_query][order_vec[repeat % len(order_vec)]]
            if total + row.wall > allowance + 1e-10:
                break
            bo.observe(next_query, row)
            total += row.wall
            next_query = bo.query()
        _, _, p_vec = bo.posterior()
        return dict(
            predicted_safety=None if p_vec is None else p_vec.tolist(),
            recommendations={r_name: bo.recommend(r_name) for r_name in bo62d.RULES},
            observed_counts=bo.counts.tolist(),
            damage=sum(row.damage for row in bo.rows),
            severe=sum(row.severe for row in bo.rows),
            underrun=sum(row.underrun for row in bo.rows),
            violation_rate=sum(not row.safe for row in bo.rows) / max(1, len(bo.rows)),
            episodes=len(bo.rows),
            wall_seconds=total,
        )

    blocks: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    last_pred_safety = None
    best_rec_idx = eval62.CONFIGS.index(eval62.ANCHOR)

    for offset in range(num_seeds):
        seed = base_seed + offset
        order = np.random.default_rng(seed).permutation(len(eval62.SCENARIOS))
        timing = eval62.timing_profile(
            eval62.CONFIGS,
            profile,
            np.random.default_rng(seed),
            eval62.estimate_timing_feasibility,
        )[:, 1]
        for method in methods:
            cost = _cost_for(method, profile_m)
            cap = round(e2e_budget - cost, 2)
            snap = _run_checkpoint(method, seed, timing, order, cap)
            rec = snap["recommendations"][rule]
            row = dict(
                snap,
                seed=seed,
                recommendation=rec,
                end_to_end_seconds=snap["wall_seconds"] + cost,
            )
            eval62.score(row, safety, reward)
            row["feasible_rate_75"] = int(safety[rec] >= 0.75)
            row["feasible_safe_success_75"] = row["safe_success"] * row["feasible_rate_75"]
            blocks[method].append(row)
            if method == primary_method:
                best_rec_idx = int(rec)
                last_pred_safety = snap.get("predicted_safety")

        prim_summary = eval62.summarize(blocks[primary_method])
        logger.info(
            "Seed %d/%d (id=%d) | %s Feas75=%.4f | damage=%.1f | underrun=%.1f | brier=%s",
            offset + 1,
            num_seeds,
            seed,
            primary_method,
            prim_summary["feasible_safe_success_75"]["mean"],
            prim_summary["damage"]["mean"],
            prim_summary["underrun"]["mean"],
            f"{prim_summary['brier']['mean']:.4f}" if prim_summary.get("brier") else "n/a",
        )

    final_tables = {m: eval62.summarize(rr) for m, rr in blocks.items()}
    fig_path = _plot_method_tradeoff(
        final_tables,
        primary_method=primary_method,
        metric_key="feasible_safe_success_75",
        title=f"LIBERO-128 Replay BO (E2E={e2e_budget:.0f}s, m={profile_m}, Seeds={num_seeds})",
        save_path=out_dir / "figures" / "libero_replay_bo.png",
        logger=logger,
    )

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best_surrogate.npz"
    np.savez(
        ckpt_path,
        configs=np.asarray(eval62.CONFIGS),
        truth_safety=safety,
        truth_reward=reward,
        recommended_config=np.asarray(eval62.CONFIGS[best_rec_idx]),
        predicted_safety=(
            np.asarray(last_pred_safety, dtype=float)
            if last_pred_safety is not None
            else np.array([], dtype=float)
        ),
    )

    metrics = _pack_bo_metrics(
        task="libero_replay_bo",
        primary_method=primary_method,
        primary_metric_key="feasible_safe_success_75",
        e2e_budget=e2e_budget,
        seeds_completed=num_seeds,
        seeds_total=num_seeds,
        per_method=final_tables,
        recommended_config=list(eval62.CONFIGS[best_rec_idx]),
        elapsed_seconds=time.perf_counter() - t0,
        status="completed",
        artifacts={
            "figure": fig_path,
            "checkpoint": str(ckpt_path),
            "trace_sha256": trace_sha,
        },
    )
    save_json(metrics, out_dir / "metrics.json")
    return metrics


def run_unit_tests(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: logging.Logger,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run core mathematical and prototype unit tests on CPU."""
    del cfg, max_steps
    t0 = time.perf_counter()
    proto_dir = REPO_ROOT / "experiments" / "step6_1_prototype"
    _ensure_sys_path(proto_dir)

    import run_libero_step6_1_replay as replay61  # type: ignore
    import test_censored_gp as test_gp  # type: ignore

    # Point frozen pilot ledger ROOT to vendored data/libero_pilot so repo is self-contained
    pilot_dir = resolve_pilot_data_dir()
    replay61.ROOT = pilot_dir
    test_gp.ROOT = pilot_dir

    checks: dict[str, str] = {}
    for name, fn in [
        ("tobit_derivatives", test_gp.test_derivatives),
        ("tobit_laplace_map", test_gp.test_map),
        ("probit_laplace_map", test_gp.test_probit),
        ("m1_timing_correlation", test_gp.test_m1),
        ("timing_prefix_replay", test_gp.test_timing_replay),
    ]:
        fn()
        checks[name] = "passed"
        logger.info("Unit check %-24s : PASSED", name)

    fisher_script = REPO_ROOT / "theory" / "verify_fisher_theorem.py"
    if fisher_script.is_file():
        proc = subprocess.run(
            [sys.executable, str(fisher_script)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            logger.error("verify_fisher_theorem.py failed:\n%s\n%s", proc.stdout, proc.stderr)
            raise RuntimeError("theory/verify_fisher_theorem.py failed")
        checks["fisher_theorem_verification"] = "passed"
        logger.info("Unit check %-24s : PASSED", "fisher_theorem_verification")

    metrics = {
        "task": "unit_tests",
        "status": "completed",
        "checks_passed": len(checks),
        "checks_total": len(checks),
        "checks": checks,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    save_json(metrics, out_dir / "metrics.json")
    return metrics


def _pack_bo_metrics(
    task: str,
    primary_method: str,
    primary_metric_key: str,
    e2e_budget: float,
    seeds_completed: int,
    seeds_total: int,
    per_method: dict[str, dict[str, Any]],
    recommended_config: list[Any],
    elapsed_seconds: float,
    status: str,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prim = per_method.get(primary_method, {})
    best_val = None
    if primary_metric_key in prim and isinstance(prim[primary_metric_key], dict):
        best_val = prim[primary_metric_key].get("mean")

    compact_summary: dict[str, dict[str, Any]] = {}
    keep_keys = (
        "feasible_safe_success_75",
        "safe_success",
        "true_safety",
        "damage",
        "severe",
        "underrun",
        "violation_rate",
        "episodes",
        "auroc",
        "brier",
        "wall_seconds",
    )
    for method, stats in per_method.items():
        compact_summary[method] = {
            k: stats[k] for k in keep_keys if k in stats and stats[k] is not None
        }

    return {
        "task": task,
        "status": status,
        "primary_method": primary_method,
        "primary_metric_key": primary_metric_key,
        "best_val_metric": best_val,
        "e2e_budget_seconds": e2e_budget,
        "seeds_completed": seeds_completed,
        "seeds_total": seeds_total,
        "recommended_config": recommended_config,
        "elapsed_seconds": round(float(elapsed_seconds), 3),
        "methods": compact_summary,
        "artifacts": artifacts or {},
    }


def dispatch_task(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: logging.Logger,
    max_steps: int | None = None,
) -> dict[str, Any]:
    task = str(cfg.get("task", "synth_bo"))
    if task == "synth_bo":
        return run_synth_bo(cfg, out_dir, logger, max_steps=max_steps)
    if task == "libero_replay_bo":
        return run_libero_replay_bo(cfg, out_dir, logger, max_steps=max_steps)
    if task == "unit_tests":
        return run_unit_tests(cfg, out_dir, logger, max_steps=max_steps)
    if task == "smolvla_libero_gpu":
        from src.colab_vla_bridge import run_smolvla_libero_gpu

        return run_smolvla_libero_gpu(cfg, out_dir, logger, max_steps=max_steps)
    if task == "fastvla_libero_gpu":
        from src.colab_vla_bridge import run_fastvla_libero_gpu

        return run_fastvla_libero_gpu(cfg, out_dir, logger, max_steps=max_steps)
    raise ValueError(
        f"Unknown task {task!r}. Expected one of: "
        "synth_bo, libero_replay_bo, unit_tests, smolvla_libero_gpu, fastvla_libero_gpu."
    )
