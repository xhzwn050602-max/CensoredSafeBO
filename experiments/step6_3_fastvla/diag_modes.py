import math
import random
import sys
import numpy as np

sys.path.insert(0, "/mnt/e/shiyansheji/ideas/mainline_censored_safe_vla_bo/experiments/step6_3_fastvla")
import fastvla_adapter as fa

repo = fa.resolve_fastvla_repo()
cfg = fa.FastVLAAdapterConfig(
    pretrained_checkpoint="/home/xh/miniforge3/envs/fastvla/.bootstrap/openvla-oft-spatial-6d0231af0e48",
    load_in_8bit=False,
    load_in_4bit=True,
    fastvla_tau=0.05,
    fastvla_window=10,
)
policy = fa.FastVLAPolicy(repo, cfg)
env = fa.LiberoGuardedEnv()


def test_mode(mode_name, task_id, state_id, s, rho, step_ms=50.0, burst_p=0.15, burst_ms=200.0, cap=160):
    seed = fa.episode_seed(task_id, state_id)
    rng = random.Random(seed + 50000)
    policy.configure(rho=rho, seed=seed, enable=True, tau=0.05, window=10)
    init = env.reset(task_id, state_id, friction=0.6)
    obs, lang = init["obs"], init["language"]
    forces, jerks = [], []
    last_grip = -1.0
    success = done = False
    underrun_steps = 0
    if mode_name == "sync_hold":
        # Synchronous real-clock chunking: hold d steps while inferring, then execute fresh chunk[:s]
        while not (done or success or len(forces) >= cap):
            chunk, ms = policy.act(obs, lang)
            burst = rng.random() < burst_p
            d = math.ceil((ms + (burst_ms if burst else 0.0)) / step_ms)
            h_act = np.zeros((min(d, cap - len(forces)), 7), dtype=np.float32)
            h_act[:, -1] = last_grip
            if len(h_act):
                samps, success, done, _, _ = env.step_guarded(h_act.tolist(), observe=False)
                forces.extend(x[0] for x in samps)
                jerks.extend(x[4] for x in samps)
                underrun_steps += len(samps)
            if done or success or len(forces) >= cap:
                break
            acts = chunk[: min(s, cap - len(forces))]
            samps, success, done, _, next_obs = env.step_guarded(acts.tolist(), observe=True)
            forces.extend(x[0] for x in samps)
            jerks.extend(x[4] for x in samps)
            last_grip = float(acts[len(samps) - 1, -1])
            if next_obs is not None:
                obs = next_obs
    elif mode_name in ("jit_causal", "jit_nocausal"):
        chunk, ms = policy.act(obs, lang)
        d_prev = math.ceil(ms / step_ms)
        cur = chunk[:s]
        while not (done or success or len(forces) >= cap):
            pre = max(0, len(cur) - d_prev)
            if pre > 0:
                acts = cur[: min(pre, cap - len(forces))]
                samps, success, done, _, next_obs = env.step_guarded(acts.tolist(), observe=True)
                forces.extend(x[0] for x in samps)
                jerks.extend(x[4] for x in samps)
                last_grip = float(acts[len(samps) - 1, -1])
                if next_obs is not None:
                    obs = next_obs
            if done or success or len(forces) >= cap:
                break
            next_chunk, ms = policy.act(obs, lang)
            burst = rng.random() < burst_p
            d = math.ceil((ms + (burst_ms if burst else 0.0)) / step_ms)
            rem = cur[pre:]
            if len(rem):
                acts = rem[: min(len(rem), cap - len(forces))]
                samps, success, done, _, _ = env.step_guarded(acts.tolist(), observe=False)
                forces.extend(x[0] for x in samps)
                jerks.extend(x[4] for x in samps)
                last_grip = float(acts[len(samps) - 1, -1])
            extra = max(0, d - len(rem))
            if extra > 0 and not (done or success or len(forces) >= cap):
                h_act = np.zeros((min(extra, cap - len(forces)), 7), dtype=np.float32)
                h_act[:, -1] = last_grip
                samps, success, done, _, _ = env.step_guarded(h_act.tolist(), observe=False)
                forces.extend(x[0] for x in samps)
                jerks.extend(x[4] for x in samps)
                underrun_steps += len(samps)
            if mode_name == "jit_causal":
                skip = min(d, len(next_chunk) - 1)
                cur = next_chunk[skip : min(skip + s, len(next_chunk))]
            else:
                cur = next_chunk[:s]
            d_prev = d
    print(
        f"{mode_name:12s} step={step_ms:4.0f}ms (s={s},rho={rho:.2f}) succ={str(success):5s} "
        f"steps={len(forces):3d} und={underrun_steps:3d} Fmax={max(forces):6.1f} Jmax={max(jerks):5.1f}",
        flush=True,
    )


for mode, sms in [
    ("sync_hold", 50.0),
    ("sync_hold", 100.0),
    ("jit_causal", 50.0),
    ("jit_causal", 100.0),
    ("jit_nocausal", 100.0),
]:
    for s, rho in [(8, 0.80), (6, 0.50), (4, 0.80)]:
        test_mode(mode, 0, 0, s, rho, step_ms=sms)
env.close()
