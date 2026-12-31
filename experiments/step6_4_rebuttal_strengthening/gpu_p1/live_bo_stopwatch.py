"""Deadline-aware adapter for the read-only Step 6.2 policy and simulator."""

import math
import os
import pickle
import random
import signal
import subprocess
import time
from contextlib import contextmanager

import numpy as np

from online_libero_runner import CAP, DT, FRICTION, HARNESS, BURST_P, delay_steps, episode_seed, reset


class BudgetExpired(Exception):
    """A blocking policy or simulator call reached the stopwatch deadline."""


@contextmanager
def deadline_alarm(deadline):
    def alarm(signum, frame):
        raise BudgetExpired()

    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise BudgetExpired()
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class Simulator:
    def __init__(self, python, log):
        self.python = python
        self.log = log
        self.child = None
        self.inflight = None
        self.last_reset = None

    def rpc(self, message):
        if self.child is None:
            env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", PYTHONDONTWRITEBYTECODE="1")
            self.child = subprocess.Popen([self.python, "-B", str(HARNESS)], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=self.log, env=env)
        self.inflight = message
        try:
            pickle.dump(message, self.child.stdin, protocol=4)
            self.child.stdin.flush()
            response = pickle.load(self.child.stdout)
        except (OSError, EOFError) as error:
            raise RuntimeError("Simulator IPC failed. See the simulator log.") from error
        finally:
            # If a deadline interrupts a reset, restart with the intended task.
            if message["op"] == "reset":
                self.last_reset = message
        self.inflight = None
        return response

    def close(self, cancel=False):
        child = self.child
        if child is None:
            return
        if child.poll() is None:
            if cancel:
                child.kill()
            else:
                try:
                    pickle.dump({"op": "quit"}, child.stdin, protocol=4)
                    child.stdin.flush()
                    child.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    child.kill()
        child.wait()
        child.stdin.close()
        child.stdout.close()
        self.child = self.inflight = None

    def restore(self):
        if self.child is None and self.last_reset is not None:
            self.rpc(self.last_reset)



def run_episode(sim, policy, task, state, s, k, *, early_abort, deadline, initial_hash,
                force_limit=50.0, jerk_limit=55.0, underrun_steps_limit=16, underrun_ratio_limit=0.15):
    # Step 6.2 episode logic, with budget cancellation at blocking calls.
    def rpc(message):
        with deadline_alarm(deadline):
            return sim.rpc(message)

    begin = time.perf_counter()
    seed = episode_seed(task, state)
    rng = random.Random(seed + 50000)
    policy.configure(k, seed)
    budget_phase = None
    try:
        initial = reset(rpc, task, state, FRICTION)
    except BudgetExpired:
        initial = None
        budget_phase = "reset"
    if initial is not None:
        obs, language = initial["obs"], initial["language"]
        if not np.isclose(initial["dt"], DT):
            raise RuntimeError(f"Unexpected LIBERO timestep: {initial['dt']}")
        if initial["hash"] != initial_hash:
            raise ValueError(f"Initial-state SHA-256 mismatch for {(task, state)}")
    positions = [] if initial is None else [initial["initial_eef"]]
    reserve = np.empty((0, 7), dtype=np.float32)
    last = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
    forces, gripper, jerks, wall, underruns, calls = [], [], [], [], [], []
    cold_delay = steady = 0
    success = done = False
    abort_reason = "budget" if budget_phase else None

    def advance(actions, observe, reserve_count=None):
        nonlocal last, obs, success, done, abort_reason, budget_phase
        actions = actions[:CAP - len(forces)]
        if not len(actions):
            return 0
        guard = (dict(force_limit=force_limit, jerk_limit=jerk_limit,
                      recent_eef=positions[-3:]) if early_abort else None)
        try:
            samples, success, done, abort_reason, next_obs = rpc({
                "op": "step_guarded", "actions": actions.tolist(), "observe": observe,
                "guard": guard,
            })
        except BudgetExpired:
            budget_phase = "simulator_step"
            abort_reason = "budget"
            return 0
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
        try:
            with deadline_alarm(deadline):
                chunk, elapsed = policy.act(obs, language)
        except BudgetExpired:
            budget_phase = "policy"
            abort_reason = "budget"
            break
        if time.perf_counter() >= deadline:
            budget_phase = "policy"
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
        if time.perf_counter() >= deadline:
            budget_phase = "before_fresh_steps"
            abort_reason = "budget"
            break
        calls[-1]["fresh_executed"] = advance(chunk[delay:end], observe=True)

    steps = len(forces)
    if time.perf_counter() >= deadline and not abort_reason:
        budget_phase = "episode_end"
        abort_reason = "budget"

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
                init_state_hash=None if initial is None else initial["hash"],
                budget_phase=budget_phase,
                step_trace_complete=budget_phase != "simulator_step", calls=calls,
                step_forces=forces, step_grasp_forces=gripper, step_jerks=jerks,
                step_cum_wall_s=wall, step_is_underrun=underruns)
