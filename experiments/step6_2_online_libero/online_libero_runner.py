"""Run guarded SmolVLA LIBERO rollouts on the measured inference clock."""

import argparse
import fcntl
import hashlib
import itertools
import json
import math
import os
import pickle
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT / "sim_worker.py"
SIM = "/home/xh/miniforge3/envs/libero/bin/python"
MODEL = "HuggingFaceVLA/smolvla_libero"
REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
GPU = "NVIDIA GeForce RTX 4080 SUPER"
KS = (2, 4, 7, 10)
STEP_MS = 50
BURST_MS = 200
BURST_P = 0.15
WARMUPS_PER_K = 3
DT = 0.05
CAP = 160
FRICTION = 0.6
CONFIGS = tuple(itertools.product((4, 8, 14, 22), KS))
KEY_FIELDS = ("task_id", "state_id", "s", "K")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def delay_steps(elapsed_ms, burst):
    return math.ceil((elapsed_ms + BURST_MS * burst) / STEP_MS)


def episode_seed(task, state):
    return 1701 + 100 * task + state


@contextmanager
def simulator(log_path):
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    with log_path.open("ab", buffering=0) as log:
        with subprocess.Popen([SIM, str(HARNESS)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=log, env=env) as child:
            def rpc(message):
                try:
                    pickle.dump(message, child.stdin, protocol=4)
                    child.stdin.flush()
                    return pickle.load(child.stdout)
                except (OSError, EOFError) as error:
                    raise RuntimeError(f"Simulator IPC failed. See {log_path}") from error

            try:
                yield rpc
            finally:
                if child.poll() is None:
                    try:
                        pickle.dump({"op": "quit"}, child.stdin, protocol=4)
                        child.stdin.flush()
                        child.wait(timeout=5)
                    except (OSError, subprocess.TimeoutExpired):
                        child.kill()
                        child.wait()


class Policy:
    def __init__(self):
        import numpy as np
        import torch
        from huggingface_hub import snapshot_download
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.processor.env_processor import LiberoProcessorStep

        if torch.cuda.get_device_name() != GPU:
            raise RuntimeError(f"Expected {GPU}, found {torch.cuda.get_device_name()}")
        checkpoint = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
        self.model = SmolVLAPolicy.from_pretrained(checkpoint, local_files_only=True).to("cuda").eval()
        if self.model.model.config is not self.model.config:
            raise RuntimeError("Denoising step config is not shared with the sampler")
        self.prepare, self.unnormalize = make_pre_post_processors(self.model.config, pretrained_path=checkpoint)
        self.processor = LiberoProcessorStep()
        self.torch, self.np = torch, np
        self.chunk_size = self.model.config.chunk_size
        torch.set_float32_matmul_precision("high")

    def configure(self, k, seed):
        self.model.reset()
        self.model.config.num_steps = k
        self.torch.manual_seed(seed)

    def act(self, obs, language):
        torch = self.torch

        def image(array):
            return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div(255).flip((1, 2))

        with torch.inference_mode():
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            external, wrist, pos, quat, grip = obs
            axis = self.processor._quat2axisangle(torch.from_numpy(quat).reshape(1, 4))[0]
            batch = self.prepare({
                "observation.images.image": image(external),
                "observation.images.image2": image(wrist),
                "observation.state": torch.cat((torch.as_tensor(pos).float(), axis,
                                                torch.as_tensor(grip).float())),
                "task": language,
            })
            predictions = self.model.predict_action_chunk(batch)
            chunk = self.unnormalize(predictions[0]).detach().cpu().numpy()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
        if chunk.shape != (self.chunk_size, 7) or not self.np.isfinite(chunk).all():
            raise RuntimeError(f"Invalid policy chunk: {chunk.shape}")
        return chunk, elapsed


def reset(rpc, task, state, friction):
    return rpc({"op": "reset", "task": task, "state": state,
                "seed": episode_seed(task, state), "friction": friction})


def run_episode(rpc, policy, task, state, s, k, early_abort=True, force_limit=50.0,
                jerk_limit=55.0, underrun_steps_limit=16, underrun_ratio_limit=0.15,
                deadline=None, full_precision=False):
    begin = time.perf_counter()
    seed = episode_seed(task, state)
    rng = random.Random(seed + 50000)
    policy.configure(k, seed)
    initial = reset(rpc, task, state, FRICTION)
    obs, language = initial["obs"], initial["language"]
    positions = [initial["initial_eef"]]
    if not np.isclose(initial["dt"], DT):
        raise RuntimeError(f"Unexpected LIBERO timestep: {initial['dt']}")
    reserve = np.empty((0, 7), dtype=np.float32)
    last = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
    forces, gripper, jerks, wall, underruns, calls = [], [], [], [], [], []
    cold_delay = steady = 0
    success = done = False
    abort_reason = None

    def advance(actions, observe, reserve_count=None):
        nonlocal last, obs, success, done, abort_reason
        actions = actions[:CAP - len(forces)]
        if not len(actions):
            return 0
        guard = (dict(force_limit=force_limit, jerk_limit=jerk_limit,
                      recent_eef=positions[-3:]) if early_abort else None)
        samples, success, done, abort_reason, next_obs = rpc({
            "op": "step_guarded", "actions": actions.tolist(), "observe": observe,
            "guard": guard,
        })
        if not 1 <= len(samples) <= len(actions):
            raise RuntimeError("Invalid simulator step count")
        if next_obs is not None:
            obs = next_obs
        step_wall = time.perf_counter() - begin - sum(sample[-1] for sample in samples)
        for i, (force, grasp, pos, _, jerk, elapsed) in enumerate(samples):
            if not all(map(math.isfinite, (force, grasp, jerk, elapsed, *pos))):
                raise RuntimeError("Non-finite simulator step sample")
            step_wall += elapsed
            forces.append(force)
            gripper.append(grasp)
            positions.append(pos)
            jerks.append(jerk)
            wall.append(step_wall)
            underruns.append(reserve_count is not None and i >= reserve_count)
        last = actions[len(samples) - 1]
        return len(samples)

    while not (done or success or abort_reason or len(forces) == CAP):
        if deadline is not None and time.perf_counter() >= deadline:
            abort_reason = "budget"
            break
        chunk, elapsed = policy.act(obs, language)
        if deadline is not None and time.perf_counter() >= deadline:
            abort_reason = "budget"
            break
        burst = rng.random() < BURST_P
        delay = delay_steps(elapsed, burst)
        reserve_count = min(delay, len(reserve))
        hold = np.zeros_like(last)
        hold[-1] = reserve[reserve_count - 1, -1] if reserve_count else last[-1]
        delayed = np.concatenate((reserve[:reserve_count],
                                  np.repeat(hold[None], delay - reserve_count, axis=0)))
        drop_chunk = delay >= len(chunk)
        executed = advance(delayed, observe=drop_chunk, reserve_count=reserve_count)
        missed = max(0, executed - reserve_count)
        calls.append(dict(infer_ms=elapsed, burst=burst, delay=delay,
                          d_base=delay_steps(elapsed, False), delay_executed=executed,
                          reserve_executed=executed - missed, underrun_steps=missed,
                          chunk_expired=drop_chunk, fresh_executed=0))
        j = len(calls)
        if j == 1:
            cold_delay = executed
        else:
            steady += missed
        if done or success or abort_reason:
            break
        if early_abort and j >= 2 and (steady > underrun_steps_limit or (
                j >= 3 and steady / max(1, len(forces) - cold_delay) > underrun_ratio_limit)):
            abort_reason = "timing"
            break
        if len(forces) == CAP:
            break
        if drop_chunk:
            reserve = reserve[reserve_count:]
            continue
        end = min(delay + s, len(chunk))
        reserve = chunk[end:end + s]
        if deadline is not None and time.perf_counter() >= deadline:
            abort_reason = "budget"
            break
        calls[-1]["fresh_executed"] = advance(chunk[delay:end], observe=True)

    steps = len(forces)
    def trace(values):
        return values if full_precision else [round(value, 4) for value in values]

    return dict(task_id=task, state_id=state, s=s, K=k, early_abort=early_abort,
                seed=seed, success=success, terminated=done, aborted=abort_reason is not None,
                abort_reason=abort_reason, abort_step=steps if abort_reason else None,
                steps=steps, vla_calls=len(calls), wall_seconds=time.perf_counter() - begin,
                cold_delay=cold_delay, steady_underrun_steps=steady,
                steady_underrun_ratio=steady / max(1, steps - cold_delay),
                peak_contact_force=max(forces, default=0.0),
                peak_gripper_object_force=max(gripper, default=0.0),
                max_eef_jerk=max(jerks, default=0.0),
                cum_excess_force=sum(max(0.0, f - force_limit) for f in forces),
                cum_excess_jerk=sum(max(0.0, jerk - jerk_limit) for jerk in jerks),
                init_state_hash=initial["hash"], calls=calls,
                step_forces=trace(forces),
                step_grasp_forces=trace(gripper),
                step_jerks=trace(jerks),
                step_cum_wall_s=trace(wall), step_is_underrun=underruns)


def warmups(rpc, policy, task, state):
    initial = reset(rpc, task, state, FRICTION)
    for k in KS:
        policy.configure(k, 8000 + k)
        for _ in range(WARMUPS_PER_K):
            policy.act(initial["obs"], initial["language"])


def print_row(row):
    print(f"{row['s']:2}/{row['K']:<2} {str(row['early_abort']):>7} "
          f"{str(row['success']):>7} {str(row['aborted']):>7} "
          f"{row['abort_reason'] or '-':>6} {row['steps']:5} {row['wall_seconds']:8.3f} "
          f"{row['peak_contact_force']:10.3f} {row['cum_excess_force']:12.3f} "
          f"{row['max_eef_jerk']:10.3f} {row['steady_underrun_steps']:8}", flush=True)


def smoke():
    plan = ((4, 10, False), (4, 10, True), (14, 7, False), (14, 7, True), (14, 2, True))
    policy = Policy()
    rows = []
    with simulator(ROOT / "smoke_sim.log") as rpc:
        warmups(rpc, policy, 0, 0)
        print(" s/K    guard success aborted reason steps   wall_s peak_force excess_force   max_jerk underruns", flush=True)
        for s, k, guard in plan:
            row = run_episode(rpc, policy, 0, 0, s, k, guard)
            rows.append(row)
            print_row(row)
    failures = []
    for full, guarded in zip(rows[:4:2], rows[1:4:2]):
        label = f"s={guarded['s']}, K={guarded['K']}"
        if not (guarded["aborted"] and guarded["steps"] < CAP):
            failures.append(f"{label}: guarded episode did not abort before cap")
        if not guarded["wall_seconds"] < full["wall_seconds"]:
            failures.append(f"{label}: guarded wall time was not strictly lower")
        if not guarded["cum_excess_force"] < full["cum_excess_force"]:
            failures.append(f"{label}: guarded excess force was not strictly lower")
    if not rows[-1]["success"] or rows[-1]["aborted"]:
        failures.append("s=14, K=2: guarded episode did not succeed without aborting")
    if len({row["init_state_hash"] for row in rows}) != 1:
        failures.append("Initial hashes do not match")
    write_json(ROOT / "smoke_results.json", dict(episodes=rows, failures=failures))
    if failures:
        raise RuntimeError("Smoke checks failed: " + "; ".join(failures))


def collect(tasks, states, out, resume):
    path = (ROOT / out).resolve()
    if path.parent != ROOT or path.suffix != ".jsonl":
        raise ValueError("--out must name a .jsonl file in the harness directory")
    protocol = ROOT / "protocol.json"
    plan = []
    for task, state in itertools.product(sorted(set(tasks)), sorted(set(states))):
        cells = list(CONFIGS)
        random.Random(episode_seed(task, state)).shuffle(cells)
        plan.extend((task, state, s, k) for s, k in cells)
    expected = set(plan)
    metadata = dict(out=path.name, plan=plan, cap=CAP, friction=FRICTION, policy=MODEL,
                    revision=REVISION, gpu=GPU, step_ms=STEP_MS, burst_ms=BURST_MS,
                    burst_probability=BURST_P, early_abort=False,
                    worker_sha256=sha256(HARNESS), runner_sha256=sha256(Path(__file__)))
    # The protocol lock protects the shared sidecar even across different --out names.
    with (ROOT / "protocol.lock").open("ab") as lock, path.open("a+b", buffering=0) as records:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(records, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if protocol.exists():
            if not resume:
                raise FileExistsError("Existing protocol; use --resume")
            if json.loads(protocol.read_text(encoding="utf-8")) != json.loads(json.dumps(metadata)):
                raise RuntimeError("Run protocol changed")
        elif path.stat().st_size:
            raise RuntimeError("Existing ledger has no matching protocol")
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
        seen, hashes = set(), {}

        def check(row):
            item = tuple(row[field] for field in KEY_FIELDS)
            if item not in expected or item in seen or row["early_abort"] is not False:
                raise RuntimeError(f"Unexpected or duplicate ledger row: {item}")
            pair = item[:2]
            if hashes.setdefault(pair, row["init_state_hash"]) != row["init_state_hash"]:
                raise RuntimeError(f"Paired initial state mismatch for {pair}")
            seen.add(item)

        for line in saved.splitlines():
            row = json.loads(line)
            json.dumps(row, allow_nan=False)
            check(row)
        pending = [item for item in plan if item not in seen]
        if not pending:
            print(f"{len(seen)}/{len(plan)} already checkpointed", flush=True)
            return
        policy = Policy()
        with simulator(ROOT / "collect_sim.log") as rpc:
            warmups(rpc, policy, *pending[0][:2])
            for task, state, s, k in pending:
                row = run_episode(rpc, policy, task, state, s, k, early_abort=False)
                check(row)
                data = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
                if records.write(data) != len(data):
                    raise OSError("Short ledger write")
                os.fsync(records.fileno())
                print(f"{len(seen)}/{len(plan)} task={task} state={state}", end=" ")
                print_row(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("smoke", "collect"))
    parser.add_argument("--tasks", nargs="+", type=int, default=(0, 1, 2, 3))
    parser.add_argument("--states", nargs="+", type=int, default=(0, 1))
    parser.add_argument("--out", default="full_traces.jsonl")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "smoke":
        smoke()
    else:
        collect(args.tasks, args.states, args.out, args.resume)


if __name__ == "__main__":
    main()
