# Step 6.3: `FastVLA` (`OpenVLA-7B-OFT`) Second-Backbone Execution Guide

> **Hardware Target**: RTX 4080 SUPER (16 GB VRAM) inside WSL2 (`/home/xh/`).
> **Adapter**: [`fastvla_adapter.py`](file:///E:/shiyansheji/ideas/mainline_censored_safe_vla_bo/experiments/step6_3_fastvla/fastvla_adapter.py)
> **Design Space**: $x = (s, \rho)$ where $s \in \{2, 4, 6, 8\}$ is chunk execution horizon and $\rho \in \{0.15, 0.40, 0.65, 0.85\}$ is FastVLA visual token compression rate ($\tau = 0.1$, window $= 10$).

---

## 1. Create the Isolated `fastvla` Conda Environment (WSL)

Run all GPU/LIBERO commands in WSL after Step 6.2-D finishes using the GPU:

```bash
conda create -n fastvla python=3.10 -y
conda activate fastvla

# 1. Core PyTorch 2.2.0 + CUDA 12.1 stack required by FastVLA / OpenVLA-OFT
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

# 2. Install FastVLA + OpenVLA-OFT fork of transformers (editable)
cd /mnt/e/shiyansheji/Embodied-ExpDesign-Lib/repos/FastVLA
pip install -e .

# 3. Quantization (mandatory for 16 GB RTX 4080 SUPER) + LIBERO simulator pins
pip install bitsandbytes==0.43.1 accelerate>=0.25.0
pip install bddl==1.0.1 mujoco==2.3.2 gym==0.25.2 robosuite==1.4.1 imageio[ffmpeg]

# 4. Link existing local LIBERO installation in editable mode
pip install -e /home/xh/projects/LIBERO --no-deps
```

> **Note on VRAM**: `fastvla_adapter.py` automatically disables TensorFlow GPU pre-allocation (`tf.config.set_visible_devices([], "GPU")`) so OpenVLA's `center_crop_image` runs on CPU and leaves full 16 GB VRAM for 8-bit `OpenVLA-7B-OFT`.

---

## 2. Pull the Single-Suite Checkpoint (`libero-spatial`)

Disk headroom on `/home/xh` is ~919 GB; the checkpoint is ~15 GB:

```bash
conda activate fastvla
python -c "
from huggingface_hub import snapshot_download
path = snapshot_download('moojink/openvla-7b-oft-finetuned-libero-spatial')
print('Downloaded to:', path)
"
```

---

## 3. CPU-Only Self-Test (Safe Anytime, Zero GPU)

Verify the 2-line `deque` prefix fix (`actions[:s]` instead of `deque(maxlen=s)`), M1 underflow math, and 3rd-order EEF jerk calculation:

```bash
python /mnt/e/shiyansheji/ideas/mainline_censored_safe_vla_bo/experiments/step6_3_fastvla/fastvla_adapter.py --mode selftest
```

---

## 4. 1-Episode 8-Bit VRAM Smoke Test (No BO Yet)

Runs 1 episode at `(s=8, rho=0.8)` and 1 episode at `(s=4, rho=0.5)` on LIBERO-Spatial Task 0 State 0, verifying peak CUDA VRAM $\le 14.5$ GB, per-call latency, and `actions[:s]` prefix execution:

```bash
conda activate fastvla
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
cd /mnt/e/shiyansheji/ideas/mainline_censored_safe_vla_bo/experiments/step6_3_fastvla

python fastvla_adapter.py \
  --mode smoke_8bit \
  --checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --load_in_8bit True \
  --vram_limit_gb 14.5
```

If 8-bit encounters any `bitsandbytes` / `transformers-openvla-oft` incompatibility, immediately test 4-bit fallback:

```bash
python fastvla_adapter.py \
  --mode smoke_8bit \
  --checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --load_in_4bit True \
  --vram_limit_gb 14.5
```

---

## 5. M1 Latency Profiling (`profile_rho`)

Measures $m=15$ CUDA-synchronized forward passes across $\rho \in \{0.15, 0.35, 0.55, 0.75, 0.85\}$ (after 3 warmups each) and writes `fastvla_m1_profile.json` with $\widehat{P}_m(d \mid \rho)$ and $\hat{u}_{\mathrm{emp}}(s, \rho)$:

```bash
python fastvla_adapter.py \
  --mode profile_rho \
  --checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --load_in_8bit True \
  --m 15 \
  --profile_out fastvla_m1_profile.json
```

---

## 6. Paired 2D Grid Collection (`collect_grid`) & `CensoredSafeBO` Evaluation

Collects resumable, `fsync`-protected paired real-clock rollouts across the $4 \times 4$ grid $s \in \{2, 4, 6, 8\} \times \rho \in \{0.15, 0.40, 0.65, 0.85\}$ (Tasks 0–3, States 0–1 = 128 traces) under `0.6x` friction and `15%` `+200 ms` latency bursts:

```bash
python fastvla_adapter.py \
  --mode collect_grid \
  --checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --load_in_8bit True \
  --tasks 0 1 2 3 \
  --states 0 1 \
  --out fastvla_grid_traces.jsonl \
  --resume
```

Once `fastvla_m1_profile.json` and `fastvla_grid_traces.jsonl` are saved, evaluate `CensoredSafeBO (Ours-Tobit, b_i=0)` vs `MeanDelay-CBO`, `EA-Probit-01`, `Unsafe-EI-BO`, and `FastVLA Default (s=8, rho=0.80)` under matched wall-clock budgets by normalizing $(s, \rho) \in [2, 8] \times [0.15, 0.85] \to [0, 1]^2$ with zero changes to the BO algorithm.
