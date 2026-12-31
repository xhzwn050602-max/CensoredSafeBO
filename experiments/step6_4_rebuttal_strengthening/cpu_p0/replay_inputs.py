
"""Read archived replay code without touching its ledgers or bytecode."""
from __future__ import annotations

import hashlib
import json
from itertools import chain
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
SMOL_DIR = EXPERIMENTS / "step6_2_online_libero"
OPEN_DIR = EXPERIMENTS / "step6_3_fastvla"
for path in (SMOL_DIR, OPEN_DIR, EXPERIMENTS.parent / "paper_assets"):
    sys.path.insert(0, str(path))

import numpy as np
from scipy.stats import pearsonr

import eval_step6_2_bo as smol
import eval_step6_3_jit10hz_bo as jit
from eval_step6_3_jit10hz_sensitivity import replay_calibrated_trace
from fastvla_jit10hz_adapter import causal_length, renewal_underrun

SMOL_NAME = "SmolVLA / Guard 3"
TRANSFER = "OpenVLA-OFT / Transferred Guard 3"
CALIBRATED = "OpenVLA-OFT / Calibrated L1-Jerk"


def read_json(path):
    return json.loads(path.read_bytes())


def hash_inputs():
    root = EXPERIMENTS.parent
    frozen = [p for folder in ("step6_1_prototype", SMOL_DIR.name, OPEN_DIR.name)
              for p in (EXPERIMENTS / folder).iterdir() if p.is_file()]
    frozen += [smol.PROFILE, root / "paper_assets" / "run_gap3_cpu_ablations.py"]
    digests = {}
    for path in sorted(frozen):
        relative = (path.relative_to(root).as_posix() if path.is_relative_to(root)
                    else "../" + path.relative_to(root.parent).as_posix())
        with path.open("rb") as stream:
            digests[relative] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


@dataclass
class Architecture:
    configs: tuple
    scenarios: tuple
    traces: dict
    profile: dict
    reference_distribution: dict
    cost: float
    jit_causal: bool

    @property
    def anchor(self):
        return self.configs.index(jit.ANCHOR if self.jit_causal else smol.ANCHOR)

    def timings(self, distribution, seed, limit):
        if self.jit_causal:
            with patch.object(jit, "TIMING_SAFETY_LIMIT", limit):
                p = jit.timing_probabilities(distribution, seed)
            steady = [renewal_underrun(s, *distribution[key]) for s, key in self.configs]
            return np.asarray(steady), p
        timing = smol.timing_profile(self.configs, distribution, np.random.default_rng(seed),
                                     smol.estimate_timing_feasibility)
        return timing[:, 0], timing[:, 1]


@dataclass
class Environment:
    name: str
    architecture: Architecture
    traces: dict
    limit: float

    def __post_init__(self):
        a = self.architecture
        self.replay = {
            early: [[self._episode(self.traces[(*scenario, *config)], early)
                     for scenario in a.scenarios] for config in a.configs]
            for early in (False, True)
        }
        self.safety = np.mean([[row.safe for row in cell] for cell in self.replay[False]], axis=1)
        self.reward = np.mean([[row.reward for row in cell] for cell in self.replay[False]], axis=1)
        self.timing_truth = np.array([
            [self.traces[(*scenario, *config)]["steady_underrun_ratio"] for scenario in a.scenarios]
            for config in a.configs
        ])

    def _episode(self, trace, early):
        if self.name == CALIBRATED:
            return replay_calibrated_trace(trace, early, underrun_ratio_limit=self.limit)
        if self.architecture.jit_causal:
            with patch.object(smol, "timing_abort_step", jit.timing_abort_step):
                return smol.replay_full_trace(trace, 3, early)
        return smol.replay_full_trace(trace, 3, early)


def read_architectures(m):
    smol_traces, _ = smol.load_ledger(SMOL_DIR / "full_traces.jsonl")
    smol_dist, _ = smol.load_profile(smol.PROFILE, m)
    open_traces, open_scenarios, open_profile, _, open_dist, _ = jit.read_inputs()
    if (len(smol_traces), len(open_traces)) != (128, 64):
        raise ValueError("The specified frozen ledgers must contain 128 and 64 traces")
    return (
        Architecture(smol.CONFIGS, smol.SCENARIOS, smol_traces, read_json(smol.PROFILE),
                     smol_dist, smol.PROFILE_COST[m], False),
        Architecture(jit.CONFIGS, open_scenarios, open_traces, open_profile,
                     open_dist, open_profile["profile_wall_seconds"], True),
    )


def profile_base_samples(architecture):
    """Expose only measured base-pass data to the burst-blind profiler."""
    if architecture.jit_causal:
        return {key: np.asarray(architecture.profile["profiles"][f"{key:.2f}"]["latencies_ms"])
                for _, key in architecture.configs}
    return {int(key): np.asarray(row["infer_ms"]) for key, row in architecture.profile["profiles"].items()}


def empirical_distribution(observed_delays):
    """Uniform empirical law. The estimator receives observed delays only."""
    return {key: (sample, np.full(len(sample), 1 / len(sample)))
            for key, sample in observed_delays.items()}


def simulate_profile(base, step_ms, burst_ms, rate, seed, stream, m):
    """Environment side of profiling. A sampled delay has no exposed burst label."""
    delays = {}
    total_ms = 0.0
    for key, samples in base.items():
        # Prefixes align light/nominal and m=10/20 to common random numbers.
        # Each sample gets independent base-latency and burst draws.
        base_rng = np.random.default_rng(np.random.SeedSequence([seed, stream, 0, round(100 * key)]))
        burst_rng = np.random.default_rng(np.random.SeedSequence([seed, stream, 1, round(100 * key)]))
        ms = base_rng.choice(samples, size=m, replace=True) + burst_ms * (burst_rng.random(m) < rate)
        delays[key] = np.ceil(ms / step_ms).astype(int)
        total_ms += float(ms.sum())
    return delays, total_ms / 1000


def correlation(steady, truth):
    flat_estimate = np.repeat(steady, truth.shape[1])
    flat_truth = truth.ravel()
    by_cell = truth.mean(axis=1)

    def pearson(a, b):
        return None if np.ptp(a) == 0 or np.ptp(b) == 0 else float(pearsonr(a, b).statistic)

    return dict(pearson_r=pearson(steady, by_cell),
                mae_pp=float(100 * np.mean(abs(steady - by_cell))),
                trace_pearson_r=pearson(flat_estimate, flat_truth),
                trace_mae_pp=float(100 * np.mean(abs(flat_estimate - flat_truth))))


def reschedule(trace, architecture, step_delays):
    """Replay queue timing over the frozen physical-step horizon."""
    n, s = trace["steps"], trace["s"]
    calls, mask = [], []
    reserve = prev = 0
    chunk = architecture.profile.get("chunk_size", 50)
    length = s
    tail = 0
    for index, delay in enumerate(step_delays):
        left = n - len(mask)
        if not left:
            break
        if architecture.jit_causal:
            pre = max(0, length - prev) if index else 0
            if left <= pre:
                tail = left
                mask.extend([False] * left)
                break
            buffered = min(length, left) if index else 0
            remaining = min(length, prev) if index else 0
            hold = min(left - buffered, max(0, delay - remaining))
            mask.extend([False] * buffered + [bool(index)] * hold)
            calls.append(dict(cycle_steps=buffered + hold))
            prev = delay
            length = int(causal_length(s, delay)) if index else s
        else:
            delayed = min(left, delay)
            buffered = min(reserve, delayed)
            missed = delayed - buffered
            fresh = min(left - delayed, s, max(0, chunk - delay))
            mask.extend([False] * buffered + [True] * missed + [False] * fresh)
            reserve = min(s, max(0, chunk - delay - s)) if delay < chunk else reserve - buffered
            calls.append(dict(delay_executed=delayed, fresh_executed=fresh, underrun_steps=missed))
        if index == 0:
            cold = hold if architecture.jit_causal else delayed
    if len(mask) != n:
        raise ValueError("Timing schedule did not cover the physical trace horizon")
    steady = sum(mask[cold:])
    shifted = dict(trace, calls=calls, step_is_underrun=mask, cold_delay=cold,
                   steady_underrun_steps=steady, steady_underrun_ratio=steady / max(1, n - cold))
    if architecture.jit_causal:
        shifted["terminal_pre_steps"] = tail
    return shifted


def verify_schedule(architecture):
    """Independently reconstruct nominal underrun and call boundaries."""
    for key, trace in architecture.traces.items():
        delays = (c["delay"] for c in trace["calls"])
        # A terminal JIT prefetch prefix can consume the remaining horizon without a call.
        replayed = reschedule(trace, architecture, chain(delays, (1,)))
        fields = ["step_is_underrun", "cold_delay", "steady_underrun_steps", "steady_underrun_ratio"]
        if architecture.jit_causal:
            fields.append("terminal_pre_steps")
        if any(replayed[f] != trace[f] for f in fields):
            raise ValueError(f"Queue parity failed at {key}: {[f for f in fields if replayed[f] != trace[f]]}")
        if any(a != {f: b[f] for f in a} for a, b in zip(replayed["calls"], trace["calls"], strict=True)):
            raise ValueError(f"Call parity failed at {key}")


def heavy_traces(architecture, seed, config):
    profile = config["profile"]
    nominal, heavy = profile["nominal_rate"], profile["heavy_rate"]
    step_ms = architecture.profile["step_ms"]
    increment = profile["burst_ms"] / step_ms
    if not increment.is_integer():
        raise ValueError("Synthetic replay expects burst duration in whole scheduling ticks")
    shifted, extra_calls = {}, 0
    for key, trace in architecture.traces.items():
        task, state, s, knob = key
        rng = np.random.default_rng(np.random.SeedSequence(
            [seed, profile["heavy_rng_stream"], task, state, s, round(100 * knob)]))
        source = trace["calls"]
        # Add conditional Bernoulli bursts to archived nonburst calls. This is
        # common-random-number coupling with the nominal trace, not a new rollout.
        add = (heavy - nominal) / (1 - nominal)
        extra_burst_rate = rng.random(len(source))
        delays = [c["d_base"] + int(increment) * (c["burst"] or u < add)
                  for c, u in zip(source, extra_burst_rate, strict=True)]
        extension = rng.choice([c["d_base"] for c in source], size=trace["steps"], replace=True)
        extension += int(increment) * (rng.random(len(extension)) < heavy)
        shifted[key] = reschedule(trace, architecture, np.concatenate((delays, extension)))
        extra_calls += max(0, len(shifted[key]["calls"]) - len(source))
    return shifted, extra_calls
