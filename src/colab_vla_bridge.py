"""Non-invasive Colab & WSL GPU bridges for SmolVLA (Step 6.2) and FastVLA (Step 6.3).

Frozen ledger harnesses (`online_libero_runner.py`, `fastvla_jit10hz_adapter.py`) are
SHA-256 hashed in `protocol.json`. This module adapts their runtime parameters
(GPU assertion, simulator Python path, HuggingFace cache policy, and output paths)
in memory so Colab T4/L4/A100 runs work cleanly without mutating frozen scripts.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from src.utils import REPO_ROOT, save_json


def _ensure_sys_path(path: Path) -> None:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def run_smolvla_libero_gpu(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: logging.Logger,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run guarded SmolVLA + LIBERO experiments on Colab or local WSL GPU."""
    if os.name == "nt":
        raise RuntimeError(
            "smolvla_libero_gpu requires a Linux CUDA environment (Google Colab or WSL2)."
        )

    step62_dir = REPO_ROOT / "experiments" / "step6_2_online_libero"
    _ensure_sys_path(step62_dir)
    _ensure_sys_path(REPO_ROOT / "experiments" / "step6_1_prototype")

    import torch  # type: ignore
    import online_libero_runner as runner  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("smolvla_libero_gpu requires an active CUDA GPU.")

    gpu_name = torch.cuda.get_device_name(0)
    strict_gpu = cfg.get("strict_gpu_name")
    if strict_gpu and gpu_name != strict_gpu:
        raise RuntimeError(f"Expected GPU {strict_gpu!r}, found {gpu_name!r}")

    sim_python = cfg.get("sim_python") or os.environ.get("LIBERO_SIM_PYTHON") or sys.executable
    local_only = bool(cfg.get("local_files_only", False))
    mode = str(cfg.get("mode", "smoke"))
    tasks = list(cfg.get("tasks", [0]))
    states = list(cfg.get("states", [0]))
    early_abort = bool(cfg.get("early_abort", True))
    model_id = str(cfg.get("model_id", runner.MODEL))
    revision = cfg.get("revision", runner.REVISION)
    configs = [tuple(c) for c in cfg.get("configs", [[4, 10], [14, 2]])]

    runner.SIM = str(sim_python)
    runner.GPU = gpu_name

    logger.info(
        "SmolVLA GPU Bridge | mode=%s | gpu=%s | sim_python=%s | local_files_only=%s",
        mode,
        gpu_name,
        sim_python,
        local_only,
    )

    from huggingface_hub import snapshot_download  # type: ignore
    from lerobot.policies.factory import make_pre_post_processors  # type: ignore
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # type: ignore
    from lerobot.processor.env_processor import LiberoProcessorStep  # type: ignore
    import numpy as np

    class PortableSmolVLAPolicy(runner.Policy):
        def __init__(self) -> None:
            checkpoint = snapshot_download(
                model_id,
                revision=revision,
                local_files_only=local_only,
            )
            self.model = (
                SmolVLAPolicy.from_pretrained(checkpoint, local_files_only=local_only)
                .to("cuda")
                .eval()
            )
            if self.model.model.config is not self.model.config:
                raise RuntimeError("Denoising step config is not shared with the sampler")
            self.prepare, self.unnormalize = make_pre_post_processors(
                self.model.config, pretrained_path=checkpoint
            )
            self.processor = LiberoProcessorStep()
            self.torch, self.np = torch, np
            self.chunk_size = self.model.config.chunk_size

    t0 = time.perf_counter()
    policy = PortableSmolVLAPolicy()
    sim_log = out_dir / "sim_worker.log"
    traces_path = out_dir / "smolvla_traces.jsonl"

    plan: list[tuple[int, int, int, int, bool]] = []
    if mode == "smoke":
        plan = [(0, 0, 4, 10, False), (0, 0, 4, 10, True), (0, 0, 14, 2, True)]
    else:
        for task in tasks:
            for state in states:
                for s, k in configs:
                    plan.append((int(task), int(state), int(s), int(k), early_abort))

    if max_steps is not None:
        plan = plan[: max(1, int(max_steps))]

    rows: list[dict[str, Any]] = []
    with runner.simulator(sim_log) as rpc, traces_path.open("a", encoding="utf-8") as fp:
        runner.warmups(rpc, policy, plan[0][0], plan[0][1])
        for idx, (task, state, s, k, ea) in enumerate(plan, start=1):
            row = runner.run_episode(rpc, policy, task, state, s, k, early_abort=ea)
            rows.append(row)
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            fp.flush()
            logger.info(
                "[%d/%d] task=%d state=%d (s=%d,K=%d) early=%s -> success=%s aborted=%s(%s) steps=%d wall=%.2fs Fmax=%.1fN",
                idx,
                len(plan),
                task,
                state,
                s,
                k,
                ea,
                row["success"],
                row["aborted"],
                row["abort_reason"],
                row["steps"],
                row["wall_seconds"],
                row["peak_contact_force"],
            )
            partial = _summarize_smolvla_rows(rows, gpu_name, mode, time.perf_counter() - t0)
            save_json(partial, out_dir / "metrics.json")

    metrics = _summarize_smolvla_rows(rows, gpu_name, mode, time.perf_counter() - t0)
    save_json(metrics, out_dir / "metrics.json")
    return metrics


def _summarize_smolvla_rows(
    rows: list[dict[str, Any]],
    gpu_name: str,
    mode: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "task": "smolvla_libero_gpu",
        "mode": mode,
        "gpu_name": gpu_name,
        "episodes_completed": len(rows),
        "success_rate": sum(bool(r["success"]) for r in rows) / n,
        "abort_rate": sum(bool(r["aborted"]) for r in rows) / n,
        "mean_wall_seconds": sum(float(r["wall_seconds"]) for r in rows) / n,
        "mean_cum_excess_force": sum(float(r["cum_excess_force"]) for r in rows) / n,
        "mean_steady_underrun_steps": sum(int(r["steady_underrun_steps"]) for r in rows) / n,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "status": "completed",
    }


def run_fastvla_libero_gpu(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: logging.Logger,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run FastVLA (OpenVLA-7B-OFT NF4 10Hz) selftest / profiling / collection."""
    step63_dir = REPO_ROOT / "experiments" / "step6_3_fastvla"
    _ensure_sys_path(step63_dir)

    mode = str(cfg.get("mode", "selftest"))
    t0 = time.perf_counter()

    if os.name == "nt" and mode != "selftest":
        raise RuntimeError(
            "fastvla_libero_gpu GPU modes require Linux CUDA (Google Colab or WSL2)."
        )

    import fastvla_jit10hz_adapter as jit_adapter  # type: ignore

    if mode == "selftest":
        logger.info("Running FastVLA 10Hz JIT-causal CPU selftest...")
        jit_adapter.selftest()
        metrics = {
            "task": "fastvla_libero_gpu",
            "mode": "selftest",
            "selftest_passed": True,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "status": "completed",
        }
        save_json(metrics, out_dir / "metrics.json")
        return metrics

    import argparse

    checkpoint = str(
        cfg.get("checkpoint", "moojink/openvla-7b-oft-finetuned-libero-spatial")
    )
    fastvla_repo = cfg.get("fastvla_repo") or os.environ.get("FASTVLA_REPO")
    tasks = list(cfg.get("tasks", [0]))
    states = list(cfg.get("states", [0]))
    pair_time_limit = float(cfg.get("pair_time_limit", 240.0))
    resume = bool(cfg.get("resume", True))

    if max_steps is not None:
        tasks = tasks[:1]
        states = states[:1]
        jit_adapter.CONFIGS = jit_adapter.CONFIGS[: max(1, int(max_steps))]

    # Redirect outputs strictly to out_dir (e.g., Google Drive on Colab)
    jit_adapter.PROFILE_PATH = out_dir / "rho_latency_profiles_jit10hz.json"
    jit_adapter.TRACE_PATH = out_dir / "fastvla_jit10hz_traces.jsonl"

    args = argparse.Namespace(
        mode=mode,
        checkpoint=checkpoint,
        fastvla_repo=fastvla_repo,
        tasks=tasks,
        states=states,
        pair_time_limit=pair_time_limit,
        resume=resume,
    )

    logger.info(
        "FastVLA GPU Bridge | mode=%s | checkpoint=%s | tasks=%s | states=%s | out_dir=%s",
        mode,
        checkpoint,
        tasks,
        states,
        out_dir,
    )

    if mode == "profile_rho":
        jit_adapter.profile_rho(args)
        profile_data = json.loads(jit_adapter.PROFILE_PATH.read_text(encoding="utf-8"))
        metrics = {
            "task": "fastvla_libero_gpu",
            "mode": mode,
            "checkpoint": checkpoint,
            "profile_path": str(jit_adapter.PROFILE_PATH),
            "rho_summary": {
                str(rho): {
                    "mean_infer_ms": rec.get("mean_infer_ms"),
                    "median_infer_ms": rec.get("median_infer_ms"),
                }
                for rho, rec in profile_data.get("profiles", {}).items()
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "status": "completed",
        }
    elif mode == "collect_grid":
        jit_adapter.collect_grid(args)
        rows = [
            json.loads(line)
            for line in jit_adapter.TRACE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        n = max(1, len(rows))
        metrics = {
            "task": "fastvla_libero_gpu",
            "mode": mode,
            "checkpoint": checkpoint,
            "trace_path": str(jit_adapter.TRACE_PATH),
            "episodes_completed": len(rows),
            "raw_success_rate": sum(bool(r.get("success")) for r in rows) / n,
            "mean_wall_seconds": sum(float(r.get("wall_seconds", 0.0)) for r in rows) / n,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "status": "completed",
        }
    else:
        raise ValueError(f"Unsupported fastvla_libero_gpu mode: {mode}")

    save_json(metrics, out_dir / "metrics.json")
    return metrics
