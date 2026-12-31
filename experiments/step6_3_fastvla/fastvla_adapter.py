"""Step 6.3 FastVLA (OpenVLA-7B-OFT + FastVLA) adapter for CensoredSafeBO.

Provides a standalone, resumable evaluation harness over the 2D deployment knob space
x = (s, rho) -- chunk execution length s in {2, 4, 6, 8} and FastVLA visual token
compression rate rho in {0.15, 0.50, 0.80, 0.92} -- on LIBERO-Spatial with:
  1. The mandatory 2-line `deque` prefix fix (`actions[:s]` instead of `deque(maxlen=s)`).
  2. 8-bit / 4-bit bitsandbytes quantization + TensorFlow CPU-only guard for 16 GB GPUs.
  3. Exact Step 6.2 MuJoCo per-step contact force & 3rd-order EEF jerk guardrails.
  4. Double-buffered delay queue (50 ms step, 15% +200 ms burst, 0.6x friction) and
     fsync-protected resumable JSONL logging matching Step 6.2 schema.

Modes:
  - selftest     : CPU-only verification of prefix queue fix, M1 formula, jerk & delay math.
  - smoke_8bit   : Load 8-bit/4-bit OpenVLA-7B-OFT, run (s=8, rho=0.8) and (s=4, rho=0.5),
                   verify peak CUDA VRAM <= 14.5 GB, latency, and prefix queue execution.
  - profile_rho  : Measure CUDA-synchronized latencies to build M1 timing priors.
  - collect_grid : Resumable paired real-clock rollout collection on the 4x4 (s, rho) grid.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np

try:
    import fcntl
except ImportError:  # Windows syntax-check / CPU selftest fallback
    fcntl = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = "moojink/openvla-7b-oft-finetuned-libero-spatial"
TASK_SUITE = "libero_spatial"
NUM_ACTIONS_CHUNK = 8

# Deployment clock & physical guardrail constants (identical to Step 6.2)
STEP_MS = 50.0
DT = 0.05
BURST_MS = 200.0
BURST_P = 0.15
CAP = 160
FRICTION = 0.6
FORCE_LIMIT = 50.0
JERK_LIMIT = 55.0
UNDERRUN_STEPS_LIMIT = 16
UNDERRUN_RATIO_LIMIT = 0.15
FASTVLA_TAU = 0.05
FASTVLA_WINDOW = 10

# Step 6.3 search & profiling grids
GRID_SS: Tuple[int, ...] = (2, 4, 6, 8)
GRID_RHOS: Tuple[float, ...] = (0.15, 0.50, 0.80, 0.92)
PROFILE_RHOS = GRID_RHOS
CONFIGS: Tuple[Tuple[int, float], ...] = tuple(itertools.product(GRID_SS, GRID_RHOS))
KEY_FIELDS: Tuple[str, ...] = ("task_id", "state_id", "s", "rho")


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    norm = value.strip().lower()
    if norm in ("1", "true", "yes", "y", "on"):
        return True
    if norm in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value!r}")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def episode_seed(task: int, state: int) -> int:
    return 1701 + 100 * task + state


def delay_steps(elapsed_ms: float, burst: bool) -> int:
    return math.ceil((elapsed_ms + (BURST_MS if burst else 0.0)) / STEP_MS)


def compute_eef_jerk(recent_eef: Sequence[Sequence[float]], dt: float = DT) -> float:
    """3rd-order backward finite-difference EEF jerk in m/s^3 (matches sim_worker.py)."""
    if len(recent_eef) < 4:
        return 0.0
    p = np.asarray(recent_eef[-4:], dtype=np.float64)
    return float(np.linalg.norm(p[3] - 3.0 * p[2] + 3.0 * p[1] - p[0]) / (dt ** 3))


def build_prefix_action_queue(
    actions: Sequence[Any], s: int, chunk_size: int = NUM_ACTIONS_CHUNK
) -> deque:
    """Apply the mandatory 2-line prefix fix for FastVLA/OpenVLA-OFT when s < 8.

    Upstream run_libero_eval.py uses `deque(maxlen=s)` + `extend(actions)` which drops
    the first (8 - s) immediate actions and executes the stale suffix! Instead we use
    an unbounded `deque()` and extend with the prefix `actions[:s]`.
    """
    assert 1 <= s <= chunk_size, f"s={s} must be in [1, {chunk_size}]"
    action_queue: deque = deque()
    action_queue.extend(actions[:s])
    return action_queue


def compute_m1_u_hat(
    latencies_ms: Sequence[float],
    s: int,
    step_ms: float = STEP_MS,
    burst_p: float = BURST_P,
    burst_ms: float = BURST_MS,
) -> Dict[str, float]:
    """Compute serial and double-buffered M1 renewal underrun ratios."""
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty")
    lat = np.asarray(latencies_ms, dtype=np.float64)
    d_base = np.ceil(lat / step_ms)
    d_burst = np.ceil((lat + burst_ms) / step_ms)

    num_base = float(np.mean(np.maximum(d_base - s, 0.0)))
    den_base = float(np.mean(d_base + s))
    u_base = num_base / den_base

    # Exact mixture expectation over Bernoulli(burst_p) delay inflation
    num_mix = (1.0 - burst_p) * num_base + burst_p * float(np.mean(np.maximum(d_burst - s, 0.0)))
    den_mix = (1.0 - burst_p) * den_base + burst_p * float(np.mean(d_burst + s))
    u_burst = num_mix / den_mix
    den_db_base = float(np.mean(np.maximum(d_base, s)))
    den_db_mix = (1.0 - burst_p) * den_db_base + burst_p * float(np.mean(np.maximum(d_burst, s)))
    return {
        "u_hat_base": u_base,
        "u_hat_burst": u_burst,
        "u_hat_db_base": num_base / den_db_base,
        "u_hat_db_burst": num_mix / den_db_mix,
        "mean_d_base": float(np.mean(d_base)),
        "mean_d_burst": (1.0 - burst_p) * float(np.mean(d_base)) + burst_p * float(np.mean(d_burst)),
        "mean_ms": float(np.mean(lat)),
        "p95_ms": float(np.quantile(lat, 0.95)),
    }


def timing_limit_exceeded(
    cycle: int, underruns: int, steps: int,
    steps_limit: int = UNDERRUN_STEPS_LIMIT, ratio_limit: float = UNDERRUN_RATIO_LIMIT,
) -> bool:
    return underruns > steps_limit or (cycle >= 3 and underruns / max(1, steps) > ratio_limit)


def resolve_fastvla_repo(explicit_path: Optional[str] = None) -> Path:
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_repo = os.environ.get("FASTVLA_REPO")
    if env_repo:
        candidates.append(Path(env_repo))
    # Relative to E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_3_fastvla\fastvla_adapter.py
    candidates.append(ROOT.parents[3] / "Embodied-ExpDesign-Lib" / "repos" / "FastVLA")
    candidates.append(Path("/mnt/e/shiyansheji/Embodied-ExpDesign-Lib/repos/FastVLA"))
    candidates.append(Path("/home/xh/projects/FastVLA"))
    for cand in candidates:
        if (cand / "fastvla" / "core.py").exists() and (cand / "experiments" / "robot").exists():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate FastVLA repository. Pass --fastvla_repo /path/to/FastVLA."
    )


def _configure_tf_cpu_only() -> None:
    """Prevent TensorFlow (used for OpenVLA center_crop) from reserving GPU VRAM."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        import tensorflow as tf  # type: ignore

        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass


@dataclass
class FastVLAAdapterConfig:
    model_family: str = "openvla"
    pretrained_checkpoint: str = DEFAULT_CHECKPOINT
    use_l1_regression: bool = True
    use_diffusion: bool = False
    num_diffusion_steps_train: int = 50
    num_diffusion_steps_inference: int = 50
    use_film: bool = False
    num_images_in_input: int = 2
    use_proprio: bool = True
    center_crop: bool = True
    num_open_loop_steps: int = 8
    lora_rank: int = 32
    unnorm_key: str = ""
    load_in_8bit: bool = True
    load_in_4bit: bool = False
    task_suite_name: str = TASK_SUITE
    num_steps_wait: int = 10
    fastvla_enable: bool = True
    fastvla_rho: float = 0.8
    fastvla_tau: float = FASTVLA_TAU
    fastvla_window: int = FASTVLA_WINDOW
    seed: int = 7


class FastVLAPolicy:
    """Thin inference & CUDA-timing wrapper around OpenVLA-7B-OFT + FastVLA."""

    def __init__(self, fastvla_repo: Path, cfg: FastVLAAdapterConfig) -> None:
        _configure_tf_cpu_only()
        if str(fastvla_repo) not in sys.path:
            sys.path.insert(0, str(fastvla_repo))

        import torch
        from experiments.robot.libero.libero_utils import (
            get_libero_dummy_action,
            get_libero_image,
            get_libero_wrist_image,
            quat2axisangle,
        )
        from experiments.robot.openvla_utils import (
            get_action_head,
            get_noisy_action_projector,
            get_processor,
            get_proprio_projector,
            resize_image_for_policy,
        )
        from experiments.robot.robot_utils import (
            get_action,
            get_image_resize_size,
            get_model,
            invert_gripper_action,
            normalize_gripper_action,
            set_seed_everywhere,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for FastVLAPolicy inference")
        assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot enable both 8-bit and 4-bit"

        self.torch = torch
        self.cfg = cfg
        self.get_libero_dummy_action = get_libero_dummy_action
        self.get_libero_image = get_libero_image
        self.get_libero_wrist_image = get_libero_wrist_image
        self.quat2axisangle = quat2axisangle
        self.resize_image_for_policy = resize_image_for_policy
        self.get_action_fn = get_action
        self.invert_gripper_action = invert_gripper_action
        self.normalize_gripper_action = normalize_gripper_action
        self.set_seed_everywhere = set_seed_everywhere

        torch.cuda.reset_peak_memory_stats()
        if cfg.load_in_4bit:
            import bitsandbytes as bnb
            from transformers import BitsAndBytesConfig
            from experiments.robot.openvla_utils import OpenVLAForActionPrediction

            # Keep upstream local-checkpoint setup and change only its default FP4 codebook.
            from_pretrained = OpenVLAForActionPrediction.from_pretrained

            def load_nf4(*args: Any, **kwargs: Any) -> Any:
                kwargs.pop("load_in_4bit")
                kwargs.pop("load_in_8bit")
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
                return from_pretrained(*args, **kwargs)

            with patch.object(OpenVLAForActionPrediction, "from_pretrained", new=staticmethod(load_nf4)):
                self.model = get_model(cfg)
            layers = [layer for layer in self.model.modules() if isinstance(layer, bnb.nn.Linear4bit)]
            if not layers or any(layer.weight.quant_state.quant_type != "nf4" for layer in layers):
                raise RuntimeError("Loaded 4-bit weights do not use the NF4 codebook")
            self.quantization_type = "nf4"
        else:
            self.model = get_model(cfg)
            self.quantization_type = "int8" if cfg.load_in_8bit else None
        for bits, requested in ((8, cfg.load_in_8bit), (4, cfg.load_in_4bit)):
            if requested and not getattr(self.model, f"is_loaded_in_{bits}bit", False):
                raise RuntimeError(f"Checkpoint did not load in requested {bits}-bit mode")
        self.proprio_projector = (
            get_proprio_projector(cfg, self.model.llm_dim, proprio_dim=8) if cfg.use_proprio else None
        )
        self.action_head = (
            get_action_head(cfg, self.model.llm_dim) if (cfg.use_l1_regression or cfg.use_diffusion) else None
        )
        self.noisy_action_projector = (
            get_noisy_action_projector(cfg, self.model.llm_dim) if cfg.use_diffusion else None
        )
        self.processor = get_processor(cfg)

        unnorm_key = cfg.task_suite_name
        if unnorm_key not in self.model.norm_stats and f"{unnorm_key}_no_noops" in self.model.norm_stats:
            unnorm_key = f"{unnorm_key}_no_noops"
        if unnorm_key not in self.model.norm_stats:
            raise KeyError(f"Action unnorm key {unnorm_key!r} not in model.norm_stats")
        self.cfg.unnorm_key = unnorm_key
        self.resize_size = get_image_resize_size(cfg)

    def configure(
        self,
        rho: float,
        seed: int,
        enable: bool = True,
        tau: float = FASTVLA_TAU,
        window: int = FASTVLA_WINDOW,
    ) -> None:
        self.set_seed_everywhere(seed)
        self.cfg.fastvla_enable = enable
        self.cfg.fastvla_rho = float(rho)
        self.cfg.fastvla_tau = float(tau)
        self.cfg.fastvla_window = int(window)
        self.model.fastvla.configure(enable=enable, rho=rho, tau=tau, window=window)

    def reset_window(self) -> None:
        self.model.fastvla.reset()

    def peak_vram_gb(self) -> float:
        return float(self.torch.cuda.max_memory_allocated() / (1024 ** 3))

    def cuda_memory_report(self) -> Dict[str, Any]:
        cuda = self.torch.cuda
        allocated = cuda.max_memory_allocated()
        reserved = cuda.max_memory_reserved()
        return {
            "peak_allocated_bytes": allocated,
            "peak_reserved_bytes": reserved,
            "peak_allocated_gb": allocated / 1e9,
            "peak_reserved_gb": reserved / 1e9,
            "num_ooms": cuda.memory_stats()["num_ooms"],
        }

    def prepare_observation(self, obs_dict: Dict[str, Any]) -> Dict[str, Any]:
        img = self.get_libero_image(obs_dict)
        wrist_img = self.get_libero_wrist_image(obs_dict)
        img_resized = self.resize_image_for_policy(img, self.resize_size)
        wrist_resized = self.resize_image_for_policy(wrist_img, self.resize_size)
        return {
            "full_image": img_resized,
            "wrist_image": wrist_resized,
            "state": np.concatenate(
                (
                    obs_dict["robot0_eef_pos"],
                    self.quat2axisangle(obs_dict["robot0_eef_quat"]),
                    obs_dict["robot0_gripper_qpos"],
                )
            ),
        }

    def process_action(self, action: np.ndarray) -> np.ndarray:
        act = self.normalize_gripper_action(action, binarize=True)
        return self.invert_gripper_action(act)

    def act(self, obs_dict: Dict[str, Any], language: str) -> Tuple[np.ndarray, float]:
        torch = self.torch
        observation = self.prepare_observation(obs_dict)
        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            raw_actions = self.get_action_fn(
                self.cfg,
                self.model,
                observation,
                language,
                processor=self.processor,
                action_head=self.action_head,
                proprio_projector=self.proprio_projector,
                noisy_action_projector=self.noisy_action_projector,
                use_film=self.cfg.use_film,
            )
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6

        chunk = np.stack([self.process_action(np.asarray(a, dtype=np.float32)) for a in raw_actions], axis=0)
        if chunk.shape != (NUM_ACTIONS_CHUNK, 7) or not np.isfinite(chunk).all():
            raise RuntimeError(f"Invalid FastVLA chunk shape/values: {chunk.shape}")
        return chunk.astype(np.float32), float(elapsed_ms)


class LiberoGuardedEnv:
    """In-process LIBERO-Spatial environment with Step 6.2 MuJoCo force & jerk guardrails."""

    CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")

    def __init__(self, suite_name: str = TASK_SUITE, resolution: int = 256) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import mujoco
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.mujoco = mujoco
        self.get_libero_path = get_libero_path
        self.OffScreenRenderEnv = OffScreenRenderEnv
        self.suite = benchmark.get_benchmark_dict()[suite_name]()
        self.resolution = resolution
        self.task_id: Optional[int] = None
        self.env: Any = None
        self.states: Any = None
        self.task: Any = None
        self.wrench = np.zeros(6, dtype=np.float64)
        self.model: Any = None
        self.data: Any = None
        self.dt: float = DT
        self.dynamic_geoms: Any = None
        self.friction_before: Any = None
        self.eef_site_id: int = -1
        self.gripper_geoms: set[int] = set()
        self.recent_eef: List[List[float]] = []

    def _set_cameras(self, enabled: bool) -> None:
        for name in self.CAMERAS:
            self.env.env.modify_observable(name, "enabled", enabled)

    def _observe(self) -> Dict[str, Any]:
        self._set_cameras(True)
        obs = self.env.env._get_observations(force_update=True)
        copied = {
            "agentview_image": obs["agentview_image"].copy(),
            "robot0_eye_in_hand_image": obs["robot0_eye_in_hand_image"].copy(),
            "robot0_eef_pos": obs["robot0_eef_pos"].copy(),
            "robot0_eef_quat": obs["robot0_eef_quat"].copy(),
            "robot0_gripper_qpos": obs["robot0_gripper_qpos"].copy(),
        }
        self._set_cameras(False)
        return copied

    def reset(self, task_id: int, state_id: int, friction: float = FRICTION) -> Dict[str, Any]:
        if self.task_id is not None and self.dynamic_geoms is not None:
            self.model.geom_friction[self.dynamic_geoms] = self.friction_before
        if self.task_id != task_id:
            if self.env is not None:
                self.env.close()
            self.task_id = task_id
            self.task = self.suite.get_task(task_id)
            bddl = Path(self.get_libero_path("bddl_files")) / self.task.problem_folder / self.task.bddl_file
            self.env = self.OffScreenRenderEnv(
                bddl_file_name=str(bddl),
                camera_heights=self.resolution,
                camera_widths=self.resolution,
            )
            self.states = self.suite.get_task_init_states(task_id)

        self.env.seed(episode_seed(task_id, state_id))
        self.env.reset()
        self._set_cameras(False)
        self.env.set_init_state(self.states[state_id])

        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        self.dt = float(self.env.env.control_timestep)
        if not np.isclose(self.dt, DT):
            raise RuntimeError(f"Unexpected LIBERO timestep: {self.dt}")

        free_bodies = self.model.jnt_bodyid[self.model.jnt_type == self.mujoco.mjtJoint.mjJNT_FREE]
        movable = np.isin(self.model.body_rootid[self.model.geom_bodyid], free_bodies)
        collision = (self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0)
        self.dynamic_geoms = movable & collision
        if not self.dynamic_geoms.any():
            raise RuntimeError("No dynamic collision geoms found")

        self.eef_site_id = self.env.robots[0].eef_site_id
        self.gripper_geoms = {
            self.env.sim.model.geom_name2id(name)
            for name in self.env.robots[0].gripper.contact_geoms
        }

        dummy = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(10):
            self.env.step(dummy)

        initial = self.env.sim.get_state().flatten()
        self.friction_before = self.model.geom_friction[self.dynamic_geoms].copy()
        self.model.geom_friction[self.dynamic_geoms] *= friction
        if not np.array_equal(initial, self.env.sim.get_state().flatten()):
            raise RuntimeError("Changing geom friction moved the initial state")

        init_eef = self.data.site_xpos[self.eef_site_id].tolist()
        self.recent_eef = [init_eef]
        return {
            "obs": self._observe(),
            "language": self.task.language,
            "hash": hashlib.sha256(initial.tobytes()).hexdigest(),
            "dt": self.dt,
            "initial_eef": init_eef,
        }

    def step_guarded(
        self,
        actions: Sequence[Sequence[float]],
        observe: bool,
        guard: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Tuple[float, float, List[float], int, float, float]], bool, bool, Optional[str], Optional[Dict[str, Any]]]:
        if guard is not None:
            self.recent_eef = list(guard["recent_eef"])
        done = False
        success = False
        aborted_reason: Optional[str] = None
        samples: List[Tuple[float, float, List[float], int, float, float]] = []

        for action in actions:
            t_step = time.perf_counter()
            _, _, done, _ = self.env.step(np.asarray(action, dtype=np.float64))
            success = bool(self.env.check_success())
            effort = 0.0
            grasp_effort = 0.0
            solved_contacts = 0
            for index in range(self.data.ncon):
                contact = self.data.contact[index]
                if contact.efc_address < 0:
                    continue
                self.mujoco.mj_contactForce(self.model, self.data, index, self.wrench)
                force = float(np.linalg.norm(self.wrench[:3]))
                if not math.isfinite(force):
                    raise RuntimeError("Non-finite solved contact force")
                solved_contacts += 1
                effort = max(effort, force)
                g1, g2 = contact.geom1, contact.geom2
                if (self.dynamic_geoms[g1] and g2 in self.gripper_geoms) or (
                    self.dynamic_geoms[g2] and g1 in self.gripper_geoms
                ):
                    grasp_effort = max(grasp_effort, force)

            pos = self.data.site_xpos[self.eef_site_id].tolist()
            self.recent_eef.append(pos)
            jerk = compute_eef_jerk(self.recent_eef, self.dt)
            self.recent_eef = self.recent_eef[-3:]
            samples.append((effort, grasp_effort, pos, solved_contacts, jerk, time.perf_counter() - t_step))

            if guard is not None and not (done or success):
                if effort > guard["force_limit"]:
                    aborted_reason = "force"
                    break
                if jerk > guard["jerk_limit"]:
                    aborted_reason = "jerk"
                    break
            if done or success:
                break

        next_obs = self._observe() if observe and not (done or success or aborted_reason) else None
        return samples, success, bool(done), aborted_reason, next_obs

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None


def run_smoke_episode(
    env: LiberoGuardedEnv,
    policy: FastVLAPolicy,
    task_id: int,
    state_id: int,
    s: int,
    rho: float,
    max_steps: int = CAP,
) -> Dict[str, Any]:
    """Run synchronous prefix-fixed episode verifying VRAM, latency, and deque[:s]."""
    assert 1 <= s <= NUM_ACTIONS_CHUNK
    seed = episode_seed(task_id, state_id)
    policy.configure(
        rho=rho, seed=seed, enable=True, tau=policy.cfg.fastvla_tau, window=policy.cfg.fastvla_window
    )
    policy.cfg.num_open_loop_steps = s
    initial = env.reset(task_id, state_id, friction=FRICTION)
    obs, language = initial["obs"], initial["language"]

    action_queue: deque = deque()
    forces: List[float] = []
    jerks: List[float] = []
    infer_ms: List[float] = []
    prefix_actions_executed = 0
    success = done = False
    abort_reason = None
    t0 = time.perf_counter()

    while not (done or success or abort_reason or len(forces) >= max_steps):
        if len(action_queue) == 0:
            chunk, elapsed_ms = policy.act(obs, language)
            infer_ms.append(elapsed_ms)
            action_queue = build_prefix_action_queue(chunk, s, NUM_ACTIONS_CHUNK)
            if len(action_queue) != s:
                raise RuntimeError("Unexpected action prefix length")

        prefix_index = s - len(action_queue)
        action = action_queue.popleft()
        if not np.array_equal(action, chunk[prefix_index]):
            raise RuntimeError("Executed action differs from the predicted chunk prefix")
        samples, success, done, abort_reason, next_obs = env.step_guarded(
            [action.tolist()],
            observe=(len(action_queue) == 0),
            guard=None,
        )
        effort, _, _, _, jerk, _ = samples[0]
        prefix_actions_executed += len(samples)
        forces.append(effort)
        jerks.append(jerk)
        if next_obs is not None:
            obs = next_obs

    return {
        "task_id": task_id,
        "state_id": state_id,
        "s": s,
        "rho": rho,
        "success": success,
        "terminated": done,
        "aborted": abort_reason is not None,
        "abort_reason": abort_reason,
        "steps": len(forces),
        "vla_calls": len(infer_ms),
        "prefix_actions_executed": prefix_actions_executed,
        "prefix_verified": prefix_actions_executed == len(forces) > 0,
        "mean_infer_ms": float(np.mean(infer_ms)) if infer_ms else 0.0,
        "p95_infer_ms": float(np.quantile(infer_ms, 0.95)) if infer_ms else 0.0,
        "cuda_memory_cumulative": policy.cuda_memory_report(),
        "peak_contact_force": max(forces, default=0.0),
        "max_eef_jerk": max(jerks, default=0.0),
        "infer_ms": infer_ms,
        "step_contact_force_n": forces,
        "step_eef_jerk_m_s3": jerks,
        "wall_seconds": time.perf_counter() - t0,
        "init_state_hash": initial["hash"],
    }


def run_real_clock_episode(
    env: LiberoGuardedEnv,
    policy: FastVLAPolicy,
    task_id: int,
    state_id: int,
    s: int,
    rho: float,
    early_abort: bool = False,
    cap: int = CAP,
    force_limit: float = FORCE_LIMIT,
    jerk_limit: float = JERK_LIMIT,
    underrun_steps_limit: int = UNDERRUN_STEPS_LIMIT,
    underrun_ratio_limit: float = UNDERRUN_RATIO_LIMIT,
) -> Dict[str, Any]:
    """Emulate double-buffered overlap using synchronized, measured inference delays."""
    assert 1 <= s <= NUM_ACTIONS_CHUNK
    begin = time.perf_counter()
    seed = episode_seed(task_id, state_id)
    rng = random.Random(seed + 50000)

    policy.configure(rho=rho, seed=seed, enable=True, tau=policy.cfg.fastvla_tau, window=policy.cfg.fastvla_window)
    policy.cfg.num_open_loop_steps = s
    initial = env.reset(task_id, state_id, friction=FRICTION)
    obs, language = initial["obs"], initial["language"]

    current = np.empty((0, 7), dtype=np.float32)
    last_gripper = -1.0
    forces: List[float] = []
    gripper: List[float] = []
    jerks: List[float] = []
    wall: List[float] = []
    underruns: List[bool] = []
    calls: List[Dict[str, Any]] = []
    cold_delay = 0
    steady = 0
    success = done = False
    abort_reason: Optional[str] = None

    def advance(actions: np.ndarray, is_underrun: bool, cycle: int) -> int:
        nonlocal last_gripper, success, done, abort_reason, steady
        actions = actions[: cap - len(forces)]
        if not len(actions):
            return 0
        # Unguarded collection batches simulator steps. Live guards inspect each step.
        batches = (actions[i:i + 1] for i in range(len(actions))) if early_abort else (actions,)
        executed = 0
        for batch in batches:
            samples, success, done, _, _ = env.step_guarded(batch.tolist(), observe=False)
            if not 1 <= len(samples) <= len(batch):
                raise RuntimeError("Invalid simulator step count")
            step_wall = time.perf_counter() - begin - sum(sample[-1] for sample in samples)
            for force, grasp, pos, _, jerk, elapsed in samples:
                if not all(map(math.isfinite, (force, grasp, jerk, elapsed, *pos))):
                    raise RuntimeError("Non-finite simulator step sample")
                step_wall += elapsed
                forces.append(force)
                gripper.append(grasp)
                jerks.append(jerk)
                wall.append(step_wall)
                underruns.append(is_underrun)
                steady += int(is_underrun)
                if early_abort:
                    if force > force_limit:
                        abort_reason = "force"
                    elif jerk > jerk_limit:
                        abort_reason = "jerk"
                    elif cycle >= 2 and not (done or success or len(forces) == cap) and timing_limit_exceeded(
                        cycle, steady, len(forces) - cold_delay, underrun_steps_limit, underrun_ratio_limit
                    ):
                        abort_reason = "timing"
            last_gripper = float(batch[len(samples) - 1, -1])
            executed += len(samples)
            if done or success or abort_reason:
                break
        return executed

    while not (done or success or abort_reason or len(forces) == cap):
        cycle = len(calls) + 1
        next_chunk, elapsed_ms = policy.act(obs, language)
        burst = rng.random() < BURST_P
        delay = delay_steps(elapsed_ms, burst)
        buffered = advance(current, is_underrun=False, cycle=cycle)
        holds = 0
        if not (done or success or abort_reason):
            hold = np.zeros((1, 7), dtype=np.float32)
            hold[0, -1] = last_gripper
            holds = advance(np.repeat(hold, max(0, delay - len(current)), axis=0), cycle > 1, cycle)
        if cycle == 1:
            cold_delay = holds
        calls.append(
            {
                "infer_ms": elapsed_ms,
                "burst": burst,
                "delay": delay,
                "d_base": delay_steps(elapsed_ms, False),
                "cycle_steps": buffered + holds,
                "buffered_executed": buffered,
                "hold_steps": holds,
                "underrun_steps": holds if cycle > 1 else 0,
            }
        )
        if not (done or success or abort_reason or len(forces) == cap):
            current = next_chunk[:s]
            obs = env._observe()

    steps = len(forces)
    return {
        "task_id": task_id,
        "state_id": state_id,
        "s": s,
        "rho": rho,
        "early_abort": early_abort,
        "seed": seed,
        "success": success,
        "terminated": done,
        "aborted": abort_reason is not None,
        "abort_reason": abort_reason,
        "abort_step": steps if abort_reason else None,
        "steps": steps,
        "vla_calls": len(calls),
        "wall_seconds": time.perf_counter() - begin,
        "cold_delay": cold_delay,
        "steady_underrun_steps": steady,
        "steady_underrun_ratio": steady / max(1, steps - cold_delay),
        "peak_contact_force": max(forces, default=0.0),
        "peak_gripper_object_force": max(gripper, default=0.0),
        "max_eef_jerk": max(jerks, default=0.0),
        "cum_excess_force": sum(max(0.0, f - force_limit) for f in forces),
        "cum_excess_jerk": sum(max(0.0, jerk - jerk_limit) for jerk in jerks),
        "init_state_hash": initial["hash"],
        "peak_vram_gb": round(policy.peak_vram_gb(), 4),
        "calls": calls,
        "step_forces": forces,
        "step_grasp_forces": gripper,
        "step_jerks": jerks,
        "step_cum_wall_s": wall,
        "step_is_underrun": underruns,
    }


def mode_smoke_8bit(args: argparse.Namespace) -> None:
    fastvla_repo = resolve_fastvla_repo(args.fastvla_repo)
    cfg = FastVLAAdapterConfig(
        pretrained_checkpoint=args.checkpoint,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        fastvla_tau=args.tau,
        fastvla_window=args.window,
    )
    policy = FastVLAPolicy(fastvla_repo, cfg)
    env = LiberoGuardedEnv()
    rows = []
    try:
        for s, rho in ((8, 0.8), (4, 0.5)):
            row = run_smoke_episode(env, policy, args.tasks[0], args.states[0], s=s, rho=rho, max_steps=args.cap)
            rows.append(row)
            print(
                f"[smoke] (s={s}, rho={rho:.2f}) success={row['success']} steps={row['steps']} "
                f"mean_ms={row['mean_infer_ms']:.1f} p95_ms={row['p95_infer_ms']:.1f} "
                f"peak_reserved={row['cuda_memory_cumulative']['peak_reserved_gb']:.2f} GB "
                f"peak_force={row['peak_contact_force']:.2f} N",
                flush=True,
            )
    finally:
        env.close()

    memory = policy.cuda_memory_report()
    paired = len({r["init_state_hash"] for r in rows}) == 1
    passed = (
        paired
        and all(r["prefix_verified"] for r in rows)
        and memory["peak_reserved_gb"] <= args.vram_limit_gb
        and memory["num_ooms"] == 0
    )
    out_path = ROOT / "smoke_8bit_report.json"
    write_json(
        out_path,
        {
            "checkpoint": args.checkpoint,
            "gpu": policy.torch.cuda.get_device_name(),
            "load_in_8bit": args.load_in_8bit,
            "load_in_4bit": args.load_in_4bit,
            "vram_limit_gb": args.vram_limit_gb,
            "cuda_memory": memory,
            "paired_initial_state": paired,
            "physical_guard_enabled": False,
            "passed": passed,
            "episodes": rows,
        },
    )
    if not passed:
        raise RuntimeError(f"Smoke validation failed; see {out_path}")
    print(f"[smoke] PASSED (peak reserved {memory['peak_reserved_gb']:.2f} GB) -> {out_path}")


def mode_profile_rho(args: argparse.Namespace) -> None:
    out_path = (ROOT / args.profile_out).resolve()
    if out_path.parent != ROOT or out_path.suffix != ".json":
        raise ValueError("--profile_out must name a .json file inside step6_3_fastvla/")
    fastvla_repo = resolve_fastvla_repo(args.fastvla_repo)
    cfg = FastVLAAdapterConfig(
        pretrained_checkpoint=args.checkpoint,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        fastvla_tau=args.tau,
        fastvla_window=args.window,
    )
    policy = FastVLAPolicy(fastvla_repo, cfg)
    env = LiberoGuardedEnv()
    profiles: Dict[str, Any] = {}
    t_start = time.perf_counter()
    try:
        initial = env.reset(args.tasks[0], args.states[0], friction=FRICTION)
        obs, language = initial["obs"], initial["language"]
        for rho in args.profile_rhos:
            policy.configure(rho=rho, seed=8000 + round(100 * rho), enable=True, tau=args.tau, window=args.window)
            for _ in range(args.warmups):
                policy.act(obs, language)
            latencies: List[float] = []
            kept_patches: List[int] = []
            for _ in range(args.m):
                _, elapsed_ms = policy.act(obs, language)
                latencies.append(elapsed_ms)
                keep_mask = policy.model.fastvla.keep_mask
                if keep_mask is None:
                    raise RuntimeError(f"FastVLA did not prune visual tokens at rho={rho}")
                kept_patches.append(int(keep_mask.count_nonzero().item()))
            delays = [delay_steps(latency, False) for latency in latencies]
            median_ms = float(np.median(latencies))
            m1_by_s = {str(s): compute_m1_u_hat(latencies, s) for s in GRID_SS}
            profiles[f"{rho:.2f}"] = {
                "rho": rho,
                "m": args.m,
                "latencies_ms": latencies,
                "kept_visual_tokens": kept_patches,
                "median_ms": median_ms,
                "mean_ms": float(np.mean(latencies)),
                "p95_ms": float(np.quantile(latencies, 0.95)),
                "std_ms": float(np.std(latencies)),
                "median_latency_delay_steps": delay_steps(median_ms, False),
                "mean_delay_steps": float(np.mean(delays)),
                "delay_steps_histogram": {str(d): delays.count(d) for d in sorted(set(delays))},
                "m1_by_s": m1_by_s,
            }
            print(
                f"[profile_rho] rho={rho:.2f} median={median_ms:.1f} ms "
                f"mean={np.mean(latencies):.1f} ms d={delay_steps(median_ms, False)} "
                f"u_hat_db(s=4)={m1_by_s['4']['u_hat_db_burst']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    write_json(
        out_path,
        {
            "checkpoint": args.checkpoint,
            "gpu": policy.torch.cuda.get_device_name(),
            "task_id": args.tasks[0],
            "state_id": args.states[0],
            "init_state_hash": initial["hash"],
            "load_in_8bit": args.load_in_8bit,
            "load_in_4bit": args.load_in_4bit,
            "quantization_type": policy.quantization_type,
            "fastvla_tau": args.tau,
            "fastvla_window": args.window,
            "m": args.m,
            "warmups": args.warmups,
            "step_ms": STEP_MS,
            "burst_p": BURST_P,
            "burst_ms": BURST_MS,
            "peak_vram_gb": round(policy.peak_vram_gb(), 4),
            "cuda_memory": policy.cuda_memory_report(),
            "profile_wall_seconds": time.perf_counter() - t_start,
            "profiles": profiles,
        },
    )
    print(f"[profile_rho] Saved M1 profiles -> {out_path}")


def _lock_file(handle: Any) -> None:
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def mode_collect_grid(args: argparse.Namespace) -> None:
    path = (ROOT / args.out).resolve()
    if path.parent != ROOT or path.suffix != ".jsonl":
        raise ValueError("--out must name a .jsonl file inside step6_3_fastvla/")
    protocol = path.with_suffix(".protocol.json")
    completion = path.with_suffix(".collection.json")

    plan: List[Tuple[int, int, int, float]] = []
    for task, state in itertools.product(sorted(set(args.tasks)), sorted(set(args.states))):
        cells = list(CONFIGS)
        random.Random(episode_seed(task, state)).shuffle(cells)
        plan.extend((task, state, s, rho) for s, rho in cells)
    expected = set(plan)

    metadata = {
        "out": path.name,
        "plan": [list(item) for item in plan],
        "cap": args.cap,
        "friction": FRICTION,
        "policy": args.checkpoint,
        "load_in_8bit": args.load_in_8bit,
        "load_in_4bit": args.load_in_4bit,
        "step_ms": STEP_MS,
        "burst_ms": BURST_MS,
        "burst_probability": BURST_P,
        "early_abort": args.early_abort,
        "fastvla_tau": args.tau,
        "fastvla_window": args.window,
        "pair_time_limit_s": args.pair_time_limit,
        "queue": "double_buffered",
        "adapter_sha256": sha256_file(Path(__file__)),
    }

    with path.with_suffix(".lock").open("ab") as lock, path.open("a+b", buffering=0) as records:
        _lock_file(lock)
        _lock_file(records)
        if protocol.exists():
            if not args.resume:
                raise FileExistsError(f"Existing {protocol.name}; pass --resume to continue")
            if json.loads(protocol.read_text(encoding="utf-8")) != json.loads(json.dumps(metadata)):
                raise RuntimeError("Run protocol changed; refusing to append mismatched ledger")
        elif path.stat().st_size:
            raise RuntimeError("Existing JSONL ledger has no matching protocol metadata")
        else:
            write_json(protocol, metadata)

        records.seek(0)
        saved = records.read()
        if saved and not saved.endswith(b"\n"):
            offset = saved.rfind(b"\n") + 1
            with path.with_suffix(".partial").open("ab") as partial:
                partial.write(saved[offset:] + b"\n")
                partial.flush()
                os.fsync(partial.fileno())
            records.truncate(offset)
            os.fsync(records.fileno())
            saved = saved[:offset]

        seen: set[Tuple[int, int, int, float]] = set()
        hashes: Dict[Tuple[int, int], str] = {}
        first_pair = plan[0][:2]
        first_pair_walls: List[float] = []
        oom_counts: List[int] = []

        def check_row(row: Dict[str, Any]) -> None:
            item = (int(row["task_id"]), int(row["state_id"]), int(row["s"]), float(row["rho"]))
            if item not in expected or item in seen or row["early_abort"] is not args.early_abort:
                raise RuntimeError(f"Unexpected or duplicate ledger row: {item}")
            pair = item[:2]
            if hashes.setdefault(pair, row["init_state_hash"]) != row["init_state_hash"]:
                raise RuntimeError(f"Paired initial state mismatch for {pair}")
            seen.add(item)
            oom_counts.append(row["cuda_memory_cumulative"]["num_ooms"])
            if pair == first_pair:
                first_pair_walls.append(row["wall_seconds"])

        def selected(item: Tuple[int, int, int, float]) -> bool:
            return (
                args.pair_time_limit is None or len(first_pair_walls) < len(CONFIGS)
                or sum(first_pair_walls) <= args.pair_time_limit or item[1] == first_pair[1]
            )

        def save_completion() -> None:
            selected_keys = {item for item in expected if selected(item)}
            if seen != selected_keys or any(oom_counts):
                raise RuntimeError("Collection coverage or CUDA OOM verification failed")
            write_json(completion, {
                "episodes": len(seen), "first_pair_episode_wall_seconds": sum(first_pair_walls),
                "pair_time_limit_s": args.pair_time_limit,
                "trace_sha256": sha256_file(path), "protocol_sha256": sha256_file(protocol),
                "cuda_ooms": max(oom_counts),
                "init_state_hashes": {f"{task}/{state}": sha for (task, state), sha in sorted(hashes.items())},
            })

        for line in saved.splitlines():
            row = json.loads(line)
            json.dumps(row, allow_nan=False)
            check_row(row)

        pending = [item for item in plan if item not in seen and selected(item)]
        if not pending:
            save_completion()
            print(f"[collect_grid] All {len(seen)} selected episodes already checkpointed")
            return

        fastvla_repo = resolve_fastvla_repo(args.fastvla_repo)
        cfg = FastVLAAdapterConfig(
            pretrained_checkpoint=args.checkpoint,
            load_in_8bit=args.load_in_8bit,
            load_in_4bit=args.load_in_4bit,
            fastvla_tau=args.tau,
            fastvla_window=args.window,
        )
        policy = FastVLAPolicy(fastvla_repo, cfg)
        env = LiberoGuardedEnv()
        try:
            # Warmup across rho values before timed collection
            warm = env.reset(pending[0][0], pending[0][1], friction=FRICTION)
            for rho in GRID_RHOS:
                policy.configure(rho=rho, seed=8000 + round(100 * rho), enable=True, tau=args.tau, window=args.window)
                for _ in range(args.warmups):
                    policy.act(warm["obs"], warm["language"])

            for task_id, state_id, s, rho in pending:
                if not selected((task_id, state_id, s, rho)):
                    continue
                row = run_real_clock_episode(
                    env,
                    policy,
                    task_id,
                    state_id,
                    s=s,
                    rho=rho,
                    early_abort=args.early_abort,
                    cap=args.cap,
                )
                row["cuda_memory_cumulative"] = policy.cuda_memory_report()
                row["quantization_type"] = policy.quantization_type
                check_row(row)
                payload = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
                if records.write(payload) != len(payload):
                    raise OSError("Short ledger write")
                os.fsync(records.fileno())
                print(
                    f"[collect_grid] {len(seen)}/{sum(map(selected, plan))} task={task_id} state={state_id} "
                    f"s={s} rho={rho:.2f} succ={row['success']} steps={row['steps']} "
                    f"wall={row['wall_seconds']:.2f}s force={row['peak_contact_force']:.1f}N "
                    f"underrun={row['steady_underrun_steps']}",
                    flush=True,
                )
                if (task_id, state_id) == first_pair and len(first_pair_walls) == len(CONFIGS):
                    print(f"[collect_grid] first pair took {sum(first_pair_walls):.3f}s; "
                          f"selected {sum(map(selected, plan))} episodes", flush=True)
        finally:
            env.close()
        save_completion()


def mode_selftest() -> None:
    """CPU-only verification of prefix queue fix, M1 calculations, delay, and jerk math."""
    # 1. Verify 2-line deque prefix fix vs stale suffix bug
    chunk = [f"a{i}" for i in range(NUM_ACTIONS_CHUNK)]
    for s in (1, 2, 4, 6, 8):
        fixed_q = list(build_prefix_action_queue(chunk, s, NUM_ACTIONS_CHUNK))
        assert fixed_q == chunk[:s], f"Prefix mismatch for s={s}: {fixed_q}"
        if s < NUM_ACTIONS_CHUNK:
            buggy_q = deque(maxlen=s)
            buggy_q.extend(chunk)
            assert list(buggy_q) == chunk[NUM_ACTIONS_CHUNK - s :], "Expected stale suffix in buggy deque"

    # 2. Verify M1 timing prior calculation
    latencies = [95.0, 102.0, 98.0, 110.0, 105.0]
    m1_s2 = compute_m1_u_hat(latencies, s=2)
    m1_s8 = compute_m1_u_hat(latencies, s=8)
    assert m1_s2["u_hat_burst"] > m1_s2["u_hat_base"] > 0.0
    assert m1_s8["u_hat_base"] == 0.0
    fixed_delay = compute_m1_u_hat([200.0], s=4)
    assert fixed_delay["u_hat_db_base"] == 0.0
    assert math.isclose(fixed_delay["u_hat_db_burst"], (0.15 * 4) / (0.85 * 4 + 0.15 * 8))

    # 3. Verify 3rd-order EEF jerk on constant-acceleration trajectory (jerk must be 0)
    # p(t) = 0.5 * a * t^2 -> 3rd difference is identically 0
    ts = np.arange(4, dtype=np.float64) * DT
    pts = np.column_stack([0.5 * 2.0 * ts ** 2, np.zeros(4), np.zeros(4)])
    assert abs(compute_eef_jerk(pts.tolist(), DT)) < 1e-10
    # Cubic term p(t) = (1/6) * j0 * t^3 -> 3rd difference / dt^3 == j0
    j0 = 42.0
    pts_cubic = np.column_stack([(j0 / 6.0) * ts ** 3, np.zeros(4), np.zeros(4)])
    assert abs(compute_eef_jerk(pts_cubic.tolist(), DT) - j0) < 1e-8

    # 4. Verify FastVLA rate-band constraint rho +/- tau in [0, 1] across all grids
    for rho in set(PROFILE_RHOS) | set(GRID_RHOS) | {0.8, 0.5}:
        assert 0.0 < rho - FASTVLA_TAU and rho + FASTVLA_TAU < 1.0, f"Invalid rho={rho}"

    class StubEnv:
        def reset(self, task_id, state_id, friction):
            self.actions = []
            return {"obs": 0, "language": "test", "hash": "test", "initial_eef": [0.0] * 3}

        def _observe(self):
            return len(self.actions)

        def step_guarded(self, actions, observe):
            self.actions.extend(actions)
            return [(0.0, 0.0, [0.0] * 3, 0, 0.0, 0.0)] * len(actions), False, False, None, None

    class StubPolicy:
        cfg = FastVLAAdapterConfig()

        def configure(self, **kwargs):
            self.observations = []

        def act(self, obs, language):
            self.observations.append(obs)
            call = len(self.observations)
            chunk = np.zeros((NUM_ACTIONS_CHUNK, 7), dtype=np.float32)
            chunk[:, 0] = call * 10 + np.arange(NUM_ACTIONS_CHUNK)
            chunk[:, -1] = 1.0
            return chunk, {1: 50.0, 2: 50.0, 3: 400.0}.get(call, 50.0)

        def peak_vram_gb(self):
            return 0.0

    env, policy = StubEnv(), StubPolicy()
    with patch(__name__ + ".BURST_P", 0.0):
        full = run_real_clock_episode(env, policy, 0, 0, s=4, rho=0.8, cap=15)
        assert full["cold_delay"] == 1 and full["steady_underrun_steps"] == 4
        assert [call["cycle_steps"] for call in full["calls"]] == [1, 4, 8, 2]
        assert policy.observations == [0, 1, 5, 13]
        assert [a[0] for a in env.actions] == [0, 10, 11, 12, 13, 20, 21, 22, 23, 0, 0, 0, 0, 30, 31]
        assert env.actions[0][-1] == -1.0 and all(a[-1] == 1.0 for a in env.actions[1:])
        assert full["step_is_underrun"] == [False] * 9 + [True] * 4 + [False] * 2
        guarded = run_real_clock_episode(env, policy, 0, 0, s=4, rho=0.8, cap=15, early_abort=True)
        assert guarded["abort_reason"] == "timing" and guarded["abort_step"] == 11

    print("[selftest] CPU-ONLY CHECKS PASSED (double buffer, guards, M1, jerk, rate-band).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=("selftest", "smoke_8bit", "profile_rho", "collect_grid"),
    )
    parser.add_argument("--fastvla_repo", default=None, help="Path to FastVLA repository root")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--load_in_8bit", type=str_to_bool, default=None)
    parser.add_argument("--load_in_4bit", type=str_to_bool, default=False)
    parser.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--states", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--cap", type=int, default=CAP)
    parser.add_argument("--tau", type=float, default=FASTVLA_TAU)
    parser.add_argument("--window", type=int, default=FASTVLA_WINDOW)
    parser.add_argument("--vram_limit_gb", type=float, default=14.5)
    parser.add_argument("--m", type=int, default=15, help="Open-loop passes per rho in profile_rho")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--profile_rhos", nargs="+", type=float, default=list(PROFILE_RHOS))
    parser.add_argument("--profile_out", default="rho_latency_profiles.json")
    parser.add_argument("--out", default="fastvla_grid_traces.jsonl")
    parser.add_argument("--early_abort", type=str_to_bool, default=False)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pair_time_limit", type=float, default=None,
                        help="Keep only the lowest requested state if the first pair exceeds this many seconds")
    args = parser.parse_args()
    if args.load_in_8bit is None:
        args.load_in_8bit = not args.load_in_4bit
    if args.load_in_8bit and args.load_in_4bit:
        raise ValueError("Specify at most one of --load_in_8bit True or --load_in_4bit True")
    if args.cap <= 0 or args.m <= 0 or args.warmups < 0 or (args.pair_time_limit is not None and args.pair_time_limit <= 0):
        raise ValueError("Require positive cap, m and pair time limit, and nonnegative warmups")
    return args


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        mode_selftest()
    elif args.mode == "smoke_8bit":
        mode_smoke_8bit(args)
    elif args.mode == "profile_rho":
        mode_profile_rho(args)
    elif args.mode == "collect_grid":
        mode_collect_grid(args)


if __name__ == "__main__":
    main()
