"""LIBERO simulator subprocess with per-step physical guardrails."""

import hashlib
import math
import os
import pickle
import sys
import time
from pathlib import Path

CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")


def simulator():
    # LIBERO and native libraries can print to stdout when initializing EGL.
    with os.fdopen(os.dup(1), "wb") as wire:
        os.dup2(2, 1)
        import mujoco
        import numpy as np
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        task_id = None
        env = None
        wrench = np.zeros(6)

        def cameras(enabled):
            for name in CAMERAS:
                env.env.modify_observable(name, "enabled", enabled)

        def observe():
            cameras(True)
            obs = env.env._get_observations(force_update=True)
            values = tuple(obs[key].copy() for key in (*CAMERAS, "robot0_eef_pos",
                           "robot0_eef_quat", "robot0_gripper_qpos"))
            cameras(False)
            return values

        try:
            while True:
                message = pickle.load(sys.stdin.buffer)
                if message["op"] == "quit":
                    return
                if message["op"] == "reset":
                    if task_id is not None:
                        model.geom_friction[dynamic_geoms] = friction_before
                    if task_id != message["task"]:
                        if env is not None:
                            env.close()
                        task_id = message["task"]
                        task = suite.get_task(task_id)
                        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
                        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256,
                                                 camera_widths=256)
                        states = suite.get_task_init_states(task_id)
                    env.seed(message["seed"])
                    env.reset()
                    cameras(False)
                    env.set_init_state(states[message["state"]])
                    model = env.sim.model._model
                    data = env.sim.data._data
                    dt = env.env.control_timestep
                    free_bodies = model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
                    movable = np.isin(model.body_rootid[model.geom_bodyid], free_bodies)
                    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
                    dynamic_geoms = movable & collision
                    if not dynamic_geoms.any():
                        raise RuntimeError("No dynamic collision geoms found")
                    eef = env.robots[0].eef_site_id
                    gripper_geoms = {env.sim.model.geom_name2id(name)
                                     for name in env.robots[0].gripper.contact_geoms}
                    for _ in range(10):
                        env.step(np.array([0, 0, 0, 0, 0, 0, -1]))
                    initial = env.sim.get_state().flatten()
                    friction_before = model.geom_friction[dynamic_geoms].copy()
                    model.geom_friction[dynamic_geoms] *= message["friction"]
                    if not np.array_equal(initial, env.sim.get_state().flatten()):
                        raise RuntimeError("Changing geom friction moved the initial state")
                    recent_eef = [data.site_xpos[eef].tolist()]
                    response = {
                        "obs": observe(), "language": task.language,
                        "hash": hashlib.sha256(initial.tobytes()).hexdigest(),
                        "dt": dt, "initial_eef": data.site_xpos[eef].tolist(),
                        "mujoco_version": mujoco.__version__,
                        "dynamic_geom_ids": np.flatnonzero(dynamic_geoms).tolist(),
                        "nominal_sliding_friction": friction_before[:, 0].tolist(),
                        "sliding_friction": model.geom_friction[dynamic_geoms, 0].tolist(),
                        "explicit_pair_count": model.npair,
                    }
                elif message["op"] == "step_guarded":
                    guard = message["guard"]
                    if guard is not None:
                        recent_eef = list(guard["recent_eef"])
                    done = success = False
                    aborted_reason = None
                    samples = []
                    for action in message["actions"]:
                        t_step = time.perf_counter()
                        _, _, done, _ = env.step(np.asarray(action))
                        success = bool(env.check_success())
                        effort = 0.0
                        grasp_effort = 0.0
                        solved_contacts = 0
                        for index in range(data.ncon):
                            contact = data.contact[index]
                            if contact.efc_address < 0:
                                continue
                            mujoco.mj_contactForce(model, data, index, wrench)
                            force = float(np.linalg.norm(wrench[:3]))
                            if not math.isfinite(force):
                                raise RuntimeError("Non-finite solved contact force")
                            solved_contacts += 1
                            effort = max(effort, force)
                            g1, g2 = contact.geom1, contact.geom2
                            if ((dynamic_geoms[g1] and g2 in gripper_geoms)
                                    or (dynamic_geoms[g2] and g1 in gripper_geoms)):
                                grasp_effort = max(grasp_effort, force)
                        pos = data.site_xpos[eef].tolist()
                        recent_eef.append(pos)
                        j = 0.0
                        if len(recent_eef) >= 4:
                            p = np.asarray(recent_eef[-4:])
                            j = float(np.linalg.norm(p[3] - 3*p[2] + 3*p[1] - p[0]) / (dt**3))
                        recent_eef = recent_eef[-3:]
                        samples.append((effort, grasp_effort, pos, solved_contacts, j,
                                        time.perf_counter() - t_step))
                        if guard is not None and not (done or success):
                            if effort > guard["force_limit"]:
                                aborted_reason = "force"
                                break
                            if j > guard["jerk_limit"]:
                                aborted_reason = "jerk"
                                break
                        if done or success:
                            break
                    next_obs = observe() if message["observe"] and not (done or success or aborted_reason) else None
                    response = (samples, success, bool(done), aborted_reason, next_obs)
                else:
                    raise ValueError(message["op"])
                pickle.dump(response, wire, protocol=4)
                wire.flush()
        except EOFError:
            return
        finally:
            if env is not None:
                env.close()


if __name__ == "__main__":
    simulator()
