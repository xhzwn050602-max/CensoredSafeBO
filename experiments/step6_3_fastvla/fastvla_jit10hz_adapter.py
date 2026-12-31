"""Step 6.3-C NF4 profiling and frozen JIT-causal LIBERO collection."""

import argparse
import itertools
import json
import math
import os
import random
import time

import numpy as np

from fastvla_adapter import (
    BURST_MS, BURST_P, CAP, DT, FASTVLA_WINDOW, FORCE_LIMIT, FRICTION,
    JERK_LIMIT, KEY_FIELDS, NUM_ACTIONS_CHUNK, ROOT, UNDERRUN_RATIO_LIMIT,
    UNDERRUN_STEPS_LIMIT, FastVLAAdapterConfig, FastVLAPolicy, LiberoGuardedEnv,
    _lock_file, episode_seed, resolve_fastvla_repo, sha256_file, write_json,
)

STEP_MS = 100.0
FASTVLA_TAU = 0.04
GRID_SS = (2, 3, 4, 8)
GRID_RHOS = (0.15, 0.50, 0.80, 0.94)
CONFIGS = tuple(itertools.product(GRID_SS, GRID_RHOS))
TIMING_SAFETY_LIMIT = 0.10
PROFILE_SAMPLES = 10
WARMUPS = 3
PROFILE_PATH = ROOT / "rho_latency_profiles_jit10hz.json"
TRACE_PATH = ROOT / "fastvla_jit10hz_traces.jsonl"
CHECKPOINT = "/home/xh/miniforge3/envs/fastvla/.bootstrap/openvla-oft-spatial-6d0231af0e48"


def delay_steps(elapsed_ms, burst):
    return math.ceil((elapsed_ms + BURST_MS * burst) / STEP_MS)


def delay_distribution(latencies):
    delays = np.array([delay_steps(ms, burst) for burst in (False, True) for ms in latencies])
    weights = np.repeat((1 - BURST_P, BURST_P), len(latencies)) / len(latencies)
    return delays, weights


def causal_skip(delay):
    return min(delay, NUM_ACTIONS_CHUNK - 1)


def causal_length(s, delay):
    return np.minimum(s, np.maximum(1, NUM_ACTIONS_CHUNK - delay))


def renewal_underrun(s, delays, weights):
    length = causal_length(s, delays)
    reserve = np.minimum(length, delays)
    missed = np.maximum(0, delays[None, :] - reserve[:, None])
    expected_missed = weights @ missed @ weights
    return float(expected_missed / (weights @ length + expected_missed))


def run_episode(env, policy, task, state, s, rho, cap=CAP):
    begin = time.perf_counter()
    seed = episode_seed(task, state)
    rng = random.Random(seed + 50000)
    policy.configure(rho=rho, seed=seed, enable=True, tau=FASTVLA_TAU, window=FASTVLA_WINDOW)
    initial = env.reset(task, state, friction=FRICTION)
    language = initial["language"]
    forces, grasps, jerks, walls, underruns, calls = [], [], [], [], [], []
    last_gripper = -1.0
    done = success = False

    def stopped():
        return done or success or len(forces) >= cap

    def advance(actions, underrun=False):
        nonlocal done, success, last_gripper
        start = len(forces)
        for action in actions[:cap - start]:
            samples, success, done, _, _ = env.step_guarded([action.tolist()], observe=False)
            force, grasp, pos, _, jerk, elapsed = samples[0]
            if not all(map(math.isfinite, (force, grasp, jerk, elapsed, *pos))):
                raise RuntimeError("Non-finite simulator step sample")
            forces.append(force)
            grasps.append(grasp)
            jerks.append(jerk)
            walls.append(time.perf_counter() - begin)
            underruns.append(underrun)
            last_gripper = float(action[-1])
            if stopped():
                break
        return len(forces) - start

    def hold(length, underrun=False):
        actions = np.zeros((min(length, cap - len(forces)), 7), dtype=np.float32)
        actions[:, -1] = last_gripper
        return advance(actions, underrun)

    def infer(obs):
        chunk, ms = policy.act(obs, language)
        if not math.isfinite(ms) or ms <= 0:
            raise RuntimeError(f"Invalid inference latency {ms}")
        burst = rng.random() < BURST_P
        return chunk, dict(infer_ms=ms, burst=burst, delay=delay_steps(ms, burst), d_base=delay_steps(ms, False))

    chunk, call = infer(initial["obs"])
    d_prev = call["delay"]
    cold = hold(d_prev)
    calls.append(dict(call, pre_steps=0, rem_steps=0, hold_steps=cold, cycle_steps=cold, underrun_steps=0))
    cur = chunk[:s]
    terminal_pre = 0

    while not stopped():
        pre = max(0, len(cur) - d_prev)
        pre_steps = advance(cur[:pre])
        if stopped():
            # A prefetch prefix can terminate before the next inference starts.
            terminal_pre = pre_steps
            break
        next_chunk, call = infer(env._observe())
        reserve = cur[pre:]
        rem_steps = advance(reserve)
        holds = 0 if stopped() else hold(max(0, call["delay"] - len(reserve)), True)
        calls.append(dict(call, pre_steps=pre_steps, rem_steps=rem_steps, hold_steps=holds,
                          cycle_steps=pre_steps + rem_steps + holds, underrun_steps=holds))
        d_prev = call["delay"]
        skip = causal_skip(d_prev)
        cur = next_chunk[skip:skip + s]

    n = len(forces)
    steady = sum(underruns)
    return dict(
        task_id=task, state_id=state, s=s, rho=rho, seed=seed, success=success, terminated=done,
        early_abort=False, aborted=False, steps=n, vla_calls=len(calls), cold_delay=cold,
        terminal_pre_steps=terminal_pre, wall_seconds=time.perf_counter() - begin,
        steady_underrun_steps=steady, steady_underrun_ratio=steady / max(1, n - cold),
        peak_contact_force=max(forces), peak_gripper_object_force=max(grasps), max_eef_jerk=max(jerks),
        cum_excess_force=sum(max(0.0, f - FORCE_LIMIT) for f in forces),
        cum_excess_jerk=sum(max(0.0, j - JERK_LIMIT) for j in jerks),
        init_state_hash=initial["hash"], step_forces=forces, step_grasp_forces=grasps,
        step_jerks=jerks, step_cum_wall_s=walls, step_is_underrun=underruns, calls=calls,
    )


def open_policy(args):
    cfg = FastVLAAdapterConfig(
        pretrained_checkpoint=args.checkpoint, load_in_8bit=False, load_in_4bit=True,
        fastvla_tau=FASTVLA_TAU, fastvla_window=FASTVLA_WINDOW,
    )
    return FastVLAPolicy(resolve_fastvla_repo(args.fastvla_repo), cfg)


def warmup(policy, initial, rho):
    policy.configure(rho=rho, seed=8000 + round(100 * rho), enable=True,
                     tau=FASTVLA_TAU, window=FASTVLA_WINDOW)
    for _ in range(WARMUPS):
        policy.act(initial["obs"], initial["language"])


def deployment_metadata():
    return dict(
        queue="jit_causal", step_ms=STEP_MS, libero_control_dt=DT, cap=CAP, chunk_size=NUM_ACTIONS_CHUNK,
        friction=FRICTION, force_limit=FORCE_LIMIT, jerk_limit=JERK_LIMIT,
        underrun_steps_limit=UNDERRUN_STEPS_LIMIT, underrun_ratio_limit=UNDERRUN_RATIO_LIMIT,
        final_underrun_ratio_limit=TIMING_SAFETY_LIMIT, early_abort=False,
        burst_p=BURST_P, burst_ms=BURST_MS, fastvla_tau=FASTVLA_TAU, fastvla_window=FASTVLA_WINDOW,
        quantization_type="nf4", load_in_4bit=True, load_in_8bit=False,
        adapter_sha256=sha256_file(ROOT / "fastvla_jit10hz_adapter.py"),
        shared_adapter_sha256=sha256_file(ROOT / "fastvla_adapter.py"),
    )


def profile_rho(args):
    if PROFILE_PATH.exists():
        raise FileExistsError(PROFILE_PATH)
    policy = open_policy(args)
    env = LiberoGuardedEnv()
    start = time.perf_counter()
    profiles = {}
    try:
        initial = env.reset(0, 0, friction=FRICTION)
        for rho in GRID_RHOS:
            warmup(policy, initial, rho)
            ms, tokens = [], []
            for _ in range(PROFILE_SAMPLES):
                _, elapsed = policy.act(initial["obs"], initial["language"])
                ms.append(elapsed)
                tokens.append(int(policy.model.fastvla.keep_mask.count_nonzero().item()))
            delays = [delay_steps(latency, False) for latency in ms]
            d, p = delay_distribution(ms)
            profiles[f"{rho:.2f}"] = dict(
                latencies_ms=ms, kept_visual_tokens=tokens, median_ms=float(np.median(ms)),
                mean_ms=float(np.mean(ms)), p95_ms=float(np.quantile(ms, 0.95)),
                delay_steps_histogram={str(i): delays.count(i) for i in sorted(set(delays))},
                delay_pmf={str(int(i)): float(p[d == i].sum()) for i in np.unique(d)},
                u_hat_jit_by_s={str(s): renewal_underrun(s, d, p) for s in GRID_SS},
            )
            print(f"[profile] rho={rho:.2f} mean={np.mean(ms):.1f} ms, median kept tokens={np.median(tokens):g}",
                  flush=True)
    finally:
        env.close()
    elapsed = time.perf_counter() - start
    memory = policy.cuda_memory_report()
    if memory["num_ooms"]:
        raise RuntimeError("CUDA OOM during profiling")
    write_json(PROFILE_PATH, dict(
        **deployment_metadata(), checkpoint=args.checkpoint, gpu=policy.torch.cuda.get_device_name(),
        task_id=0, state_id=0, init_state_hash=initial["hash"], m=PROFILE_SAMPLES, warmups=WARMUPS,
        profile_wall_seconds=elapsed, cuda_memory=memory, profiles=profiles,
    ))
    print(f"[profile] Wrote {PROFILE_PATH.name} in {elapsed:.3f}s", flush=True)


def collect_grid(args):
    protocol_path = TRACE_PATH.with_suffix(".protocol.json")
    completion_path = TRACE_PATH.with_suffix(".collection.json")
    plan = []
    for task, state in itertools.product(sorted(set(args.tasks)), sorted(set(args.states))):
        cells = list(CONFIGS)
        random.Random(episode_seed(task, state)).shuffle(cells)
        plan.extend((task, state, s, rho) for s, rho in cells)
    protocol = dict(
        **deployment_metadata(), checkpoint=args.checkpoint, plan=[list(key) for key in plan],
        pair_time_limit_s=args.pair_time_limit, warmups=WARMUPS,
    )
    expected = set(plan)
    first = plan[0][:2]
    seen, hashes, first_walls = set(), {}, []
    peak_reserved = 0

    def register(row):
        nonlocal peak_reserved
        key = tuple(row[field] for field in KEY_FIELDS)
        pair = key[:2]
        sha = row["init_state_hash"]
        memory = row["cuda_memory_cumulative"]
        if (key in seen or key not in expected or row["quantization_type"] != "nf4"
                or row["early_abort"] or row["aborted"] or memory["num_ooms"]
                or sha != hashes.setdefault(pair, sha)):
            raise RuntimeError(f"Unpaired, incompatible or duplicate episode {key}")
        seen.add(key)
        peak_reserved = max(peak_reserved, memory["peak_reserved_bytes"])
        if pair == first:
            first_walls.append(row["wall_seconds"])

    def selected(key):
        return (len(first_walls) < len(CONFIGS) or sum(first_walls) <= args.pair_time_limit
                or key[1] == first[1])

    with TRACE_PATH.with_suffix(".lock").open("ab") as lock:
        _lock_file(lock)
        if protocol_path.exists():
            if not args.resume:
                raise FileExistsError("Existing collection protocol. Use --resume.")
            if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
                raise RuntimeError("Collection protocol has changed")
        elif TRACE_PATH.exists() and TRACE_PATH.stat().st_size:
            raise RuntimeError("Ledger exists without collection protocol")
        else:
            write_json(protocol_path, protocol)

        with TRACE_PATH.open("a+b", buffering=0) as records:
            records.seek(0)
            saved = records.read()
            if saved and not saved.endswith(b"\n"):
                offset = saved.rfind(b"\n") + 1
                with TRACE_PATH.with_suffix(".partial").open("ab") as partial:
                    partial.write(saved[offset:] + b"\n")
                    partial.flush()
                    os.fsync(partial.fileno())
                records.truncate(offset)
                os.fsync(records.fileno())
                saved = saved[:offset]
            for line in saved.splitlines():
                row = json.loads(line)
                json.dumps(row, allow_nan=False)
                register(row)
            if any(not selected(key) for key in seen):
                raise RuntimeError("Ledger has episodes outside the time-budget selection")
            pending = [key for key in plan if key not in seen and selected(key)]
            if pending:
                policy = open_policy(args)
                env = LiberoGuardedEnv()
                try:
                    warm = env.reset(*pending[0][:2], friction=FRICTION)
                    for rho in GRID_RHOS:
                        warmup(policy, warm, rho)
                    for key in pending:
                        if not selected(key):
                            continue
                        row = run_episode(env, policy, *key)
                        row["cuda_memory_cumulative"] = policy.cuda_memory_report()
                        row["quantization_type"] = policy.quantization_type
                        register(row)
                        payload = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
                        if records.write(payload) != len(payload):
                            raise OSError("Short trace write")
                        os.fsync(records.fileno())
                        print(f"[collect] {len(seen)}/{sum(map(selected, plan))} task={key[0]} state={key[1]} "
                              f"s={key[2]} rho={key[3]:.2f} success={row['success']} steps={row['steps']} "
                              f"wall={row['wall_seconds']:.2f}s force={row['peak_contact_force']:.1f}N "
                              f"jerk={row['max_eef_jerk']:.1f} underrun={row['steady_underrun_steps']}", flush=True)
                        if len(seen) == len(CONFIGS):
                            print(f"[collect] First pair {sum(first_walls):.3f}s", flush=True)
                finally:
                    env.close()
            if seen != {key for key in expected if selected(key)}:
                raise RuntimeError("Incomplete time-budget-selected coverage")
            write_json(completion_path, dict(
                episodes=len(seen), first_pair_episode_wall_seconds=sum(first_walls),
                pair_time_limit_s=args.pair_time_limit, trace_sha256=sha256_file(TRACE_PATH),
                protocol_sha256=sha256_file(protocol_path), cuda_ooms=0, peak_reserved_bytes=peak_reserved,
                init_state_hashes={f"{t}/{s}": sha for (t, s), sha in sorted(hashes.items())},
            ))


def selftest():
    class FakeEnv:
        def reset(self, task, state, friction):
            self.actions = []
            return dict(obs=0, language="test", hash="1" * 64)

        def step_guarded(self, actions, observe):
            self.actions.extend(actions)
            return [(0.0, 0.0, [0.0] * 3, 0, 0.0, 0.0)], False, False, None, None

        def _observe(self):
            return len(self.actions)

    class FakePolicy:
        def configure(self, **kwargs):
            self.observations = []

        def act(self, obs, language):
            self.observations.append(obs)
            i = len(self.observations)
            chunk = np.zeros((8, 7), dtype=np.float32)
            chunk[:, 0] = np.arange(8) + i * 10
            chunk[:, -1] = 1.0
            return chunk, (110, 210, 410)[i - 1]

    env, policy = FakeEnv(), FakePolicy()
    # State 0 produces non-burst draws for the first three calls.
    row = run_episode(env, policy, 0, 0, 4, 0.50, cap=12)
    assert policy.observations == [0, 4, 8]
    assert [int(a[0]) for a in env.actions] == [0, 0, 10, 11, 12, 13, 0, 23, 24, 25, 26, 0]
    assert [a[-1] for a in env.actions] == [-1, -1] + [1] * 10
    assert row["step_is_underrun"] == [False] * 6 + [True] + [False] * 4 + [True]
    assert row["cold_delay"] == 2 and row["steady_underrun_steps"] == 2
    assert row["steady_underrun_ratio"] == 0.20
    row = run_episode(env, policy, 0, 0, 4, 0.50, cap=3)
    assert len(row["calls"]) == 1 and row["terminal_pre_steps"] == 1
    assert policy.observations == [0]
    assert delay_steps(201, True) == 5 and causal_skip(30) == 7
    assert causal_length(8, 30) == 1
    assert np.isclose(renewal_underrun(8, np.array([2, 4]), np.array([0.75, 0.25])), 0.375 / 5.875)
    from fastvla_adapter import compute_eef_jerk
    assert np.isclose(compute_eef_jerk([[t**3, 0, 0] for t in np.arange(4) * DT]), 6)
    print("CPU selftest passed (cold hold, observation, reserve, causal suffix, cap, M1, jerk)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("selftest", "profile_rho", "collect_grid"))
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--fastvla_repo")
    parser.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--states", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--pair_time_limit", type=float, default=240)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.pair_time_limit) or args.pair_time_limit <= 0:
        parser.error("--pair_time_limit must be positive and finite")
    if args.mode == "selftest":
        selftest()
    elif args.mode == "profile_rho":
        profile_rho(args)
    else:
        collect_grid(args)


if __name__ == "__main__":
    main()
