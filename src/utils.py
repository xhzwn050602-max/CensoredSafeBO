"""Standardized config, metadata, logging, and artifact I/O utilities."""

from __future__ import annotations

import datetime as dt
import json
import logging
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
    return data


def save_yaml(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def get_git_info(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    def _run(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    commit = _run("rev-parse", "HEAD") or "uncommitted"
    branch = _run("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    status = _run("status", "--porcelain")
    dirty = bool(status) if status is not None else None
    return {
        "commit": commit,
        "branch": branch,
        "dirty": dirty,
    }


def get_device_info(requested_device: str = "auto") -> dict[str, Any]:
    info: dict[str, Any] = {
        "requested": requested_device,
        "resolved": "cpu",
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "torch_version": None,
    }
    if requested_device == "cpu":
        return info
    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", None)
        cuda_ok = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_ok
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["resolved"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except ImportError:
        if requested_device == "cuda":
            raise RuntimeError(
                "Requested --device cuda, but PyTorch is not installed in this environment."
            )
    if requested_device == "cuda" and not info["cuda_available"]:
        raise RuntimeError("Requested --device cuda, but no CUDA GPU is available.")
    return info


def build_meta(
    cfg: dict[str, Any],
    out_dir: Path,
    device_info: dict[str, Any],
    cli_args: dict[str, Any],
) -> dict[str, Any]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    now_local = dt.datetime.now().astimezone()
    return {
        "exp_id": cfg.get("exp_id", out_dir.name),
        "task": cfg.get("task", "unknown"),
        "status": "running",
        "start_time_utc": now_utc.isoformat(),
        "start_time_local": now_local.isoformat(),
        "end_time_utc": None,
        "elapsed_seconds": None,
        "git": get_git_info(),
        "device": device_info,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "executable": sys.executable,
        },
        "cli_args": cli_args,
        "out_dir": str(out_dir.resolve()),
    }


def finalize_meta(
    meta: dict[str, Any],
    out_dir: Path,
    status: str,
    elapsed_seconds: float,
    error: str | None = None,
) -> dict[str, Any]:
    meta["status"] = status
    meta["end_time_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    meta["elapsed_seconds"] = round(float(elapsed_seconds), 4)
    if error is not None:
        meta["error"] = error
    save_json(meta, out_dir / "meta.json")
    return meta


def setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    logger = logging.getLogger(f"exp_runner.{out_dir.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def resolve_pilot_data_dir() -> Path:
    vendored = REPO_ROOT / "data" / "libero_pilot"
    if (vendored / "latency_profiles.json").is_file():
        return vendored
    legacy = (
        REPO_ROOT.parent
        / "idea_A_endogenous_dro_mfbo"
        / "experiments"
        / "libero_endodro_pilot"
    )
    if (legacy / "latency_profiles.json").is_file():
        return legacy
    raise FileNotFoundError(
        f"Could not locate latency_profiles.json in {vendored} or {legacy}."
    )
