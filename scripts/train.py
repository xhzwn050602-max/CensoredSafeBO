#!/usr/bin/env python3
"""Unified experiment entrypoint for local CPU smoke tests and Colab GPU runs.

Usage:
    python scripts/train.py --config configs/exp_001.yaml --out_dir runs/exp_001
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runners import dispatch_task
from src.utils import (
    build_meta,
    finalize_meta,
    get_device_info,
    load_config,
    save_json,
    save_yaml,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified reproducible experiment runner for Censored Safe VLA-BO."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment YAML/JSON configuration file.",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Output directory for config.yaml, meta.json, train.log, metrics.json, figures, checkpoints.",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Optional cap on seeds/episodes for fast local or CI smoke tests.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="Compute device override (default: config value or 'auto').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional base random seed override.",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Optional task override (synth_bo, libero_replay_bo, unit_tests, smolvla_libero_gpu, fastvla_libero_gpu).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.task is not None:
        cfg["task"] = args.task
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    requested_device = str(cfg.get("device", "auto"))
    device_info = get_device_info(requested_device)

    # 1. Persist resolved config and initial run metadata immediately on startup
    save_yaml(cfg, out_dir / "config.yaml")
    meta = build_meta(
        cfg=cfg,
        out_dir=out_dir,
        device_info=device_info,
        cli_args=vars(args),
    )
    save_json(meta, out_dir / "meta.json")

    logger = setup_logger(out_dir)
    logger.info("Initialized run exp_id=%s | task=%s | out_dir=%s", meta["exp_id"], meta["task"], out_dir)
    logger.info("Git commit=%s (branch=%s, dirty=%s)", meta["git"]["commit"], meta["git"]["branch"], meta["git"]["dirty"])
    logger.info("Device resolved=%s (gpu=%s)", device_info["resolved"], device_info["gpu_name"])

    t0 = time.perf_counter()
    try:
        metrics = dispatch_task(cfg, out_dir, logger, max_steps=args.max_steps)
        elapsed = time.perf_counter() - t0
        finalize_meta(meta, out_dir, status="completed", elapsed_seconds=elapsed)
        logger.info(
            "Run completed in %.2fs | primary_metric=%s | metrics=%s",
            elapsed,
            metrics.get("best_val_metric"),
            out_dir / "metrics.json",
        )
        return 0
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        tb = traceback.format_exc()
        logger.error("Run failed after %.2fs:\n%s", elapsed, tb)
        finalize_meta(meta, out_dir, status="failed", elapsed_seconds=elapsed, error=str(exc))
        save_json(
            {
                "task": cfg.get("task"),
                "status": "failed",
                "error": str(exc),
                "elapsed_seconds": round(elapsed, 3),
            },
            out_dir / "metrics.json",
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
