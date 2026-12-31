# CensoredSafeBO

Official implementation, SHA-256-verified LIBERO-Spatial full-trace ledgers, live RTX 4080 SUPER stopwatch logs, and reproduction scripts for:

> **Learning from Safety Halts: Threshold-Censored Safe Bayesian Optimization for Real-Time Vision-Language-Action Control**  
> Han Xiao, Binglin Wang\*, Bo Huang, Jianguo Sun\*

## Overview

Deploying a frozen Vision-Language-Action (VLA) model in real time on edge hardware couples neural inference latency with closed-loop robot motion: runtime choices (such as action-chunk length, denoising steps, or visual-token pruning ratio) simultaneously alter compute delay and trajectory dynamics. **CensoredSafeBO** decouples timing feasibility from physical safety:

1. **Module M1 (Open-Loop Queueing-Renewal Timing Screening):** Brief stationary GPU forward passes construct a parameter-free queueing-renewal timing prior with $O(1/\sqrt{m})$ finite-sample concentration, softly screening buffer-underflow regimes without the brittle cliffs of worst-case distributionally robust masks while adapting online to GPU load shifts.
2. **Module M2 (Fixed-Threshold Laplace Tobit GP + Cost-Free CEI):** An online safety guardrail (Guard-3) halts unsafe rollouts mid-episode and feeds continuous safe-side margins plus fixed-threshold right-censored observations ($b_i = 0$) into a globally strongly convex Tobit GP. This eliminates discrete post-impact overshoot bias, strictly dominates binary crash classifiers in Fisher information everywhere, and pairs with cost-free Constrained Expected Improvement (CEI) to avoid the short-abort ranking inversion of duration-normalized BO ($\mathrm{EI}_{\mathrm{pu}}$).

## Repository Layout

```text
CensoredSafeBO/
├── src/                                  # Core runners, utilities, and VLA bridge
├── configs/                              # Benchmark configuration YAMLs
├── scripts/                              # Entry-point training and smoke-test scripts
├── theory/
│   └── verify_fisher_theorem.py          # Numerical verification of Theorem 1 & Proposition 3
├── data/
│   └── libero_pilot/                     # Pilot LIBERO-Spatial traces & latency profiles
├── experiments/
│   ├── step6_1_prototype/                # Core Tobit GP, BO loop, & 2D synthetic benchmark
│   ├── step6_2_online_libero/            # SmolVLA 128-trace ledger, 30-seed BO, & 300s live BO
│   ├── step6_3_fastvla/                  # 4-bit OpenVLA-7B-OFT + FastVLA 64-trace ledger & BO
│   ├── step6_4_rebuttal_strengthening/
│   │   ├── cpu_p0/                       # Matched-data calibration, DRO sweeps, & ablations
│   │   ├── gpu_p1/                       # 10-seed 420s live RTX 4080 SUPER stopwatch BO & unseen tasks
│   │   └── synth_4d/                     # 256-cell 4D scaling synthetic benchmark (v1 & v2)
│   └── step6_5_r1_verification/          # Expanded 36-ep held-out eval & independent post-BO scoring
├── paper_assets/
│   ├── tables/build_latex_tables.py      # Reproduces all manuscript LaTeX tables
│   ├── plot_data_figs_v3.py              # Reproduces data figures (Figs. 3–7)
│   ├── plot_fig6_sim_evidence.py         # Reproduces trajectory & contact-force evidence (Fig. 8)
│   └── run_gap3_cpu_ablations.py         # Component, M1 sample-size, & overshoot ablations
├── SHA256SUMS.txt                        # SHA-256 checksums for all included JSONL/JSON artifacts
├── requirements.txt                      # Core CPU/BO/plotting dependencies
└── requirements-colab-vla.txt            # GPU VLA inference dependencies
```

## Installation

For CPU-based BO replay, theoretical verification, ablations, and table/figure reproduction:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For live GPU rollouts with SmolVLA or 4-bit OpenVLA-7B-OFT + FastVLA on LIBERO-Spatial (MuJoCo), install `requirements-colab-vla.txt` alongside `LIBERO` and the official pretrained checkpoints (`lerobot/smolvla_base` / `moojink/openvla-7b-oft-finetuned-libero-spatial`).

## Verifying Ledger Integrity

All released trace ledgers (`.jsonl`) and result files (`.json`) are indexed in `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt
```

## Reproducing Key Results

1. **Theoretical Verification (Theorem 1 Fisher Information & Proposition 3 Overshoot Bias):**
   ```bash
   python theory/verify_fisher_theorem.py
   ```
2. **SmolVLA 30-Seed Coupled BO Benchmark (regenerates `step6_2_bo_results_v2.json` from `full_traces.jsonl`):**
   ```bash
   python experiments/step6_2_online_libero/eval_step6_2_bo_v2.py
   ```
3. **4-bit OpenVLA-7B-OFT + FastVLA 30-Seed Cross-Architecture Benchmark:**
   ```bash
   python experiments/step6_3_fastvla/eval_step6_3_jit10hz_bo.py
   ```
4. **4D 256-Cell Scaling Synthetic Benchmark:**
   ```bash
   python experiments/step6_4_rebuttal_strengthening/synth_4d/v2/run_benchmark_v2.py
   ```
5. **Component, Overshoot, $W_1$-DRO, and Load-Shift Ablations:**
   ```bash
   python experiments/step6_4_rebuttal_strengthening/cpu_p0/run_p0.py
   python paper_assets/run_gap3_cpu_ablations.py
   ```
6. **Reproducing Manuscript Tables & Figures (after step 2 above):**
   ```bash
   python paper_assets/tables/build_latex_tables.py
   python paper_assets/plot_data_figs_v3.py
   ```

> **Note on large regenerable dumps:** Two multi-megabyte intermediate replay dumps (`step6_2_bo_results_v2.json` and `libero_step6_1_results.json`) are excluded from version control to keep repository cloning lightweight; both are deterministically regenerated from the included verified ledgers (`full_traces.jsonl` and `data/libero_pilot/grid_episodes.jsonl`) via the commands above.

## License

This project is released under the [MIT License](LICENSE).
