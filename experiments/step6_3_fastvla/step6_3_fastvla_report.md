# Step 6.3-B · OpenVLA-7B-OFT + FastVLA

The RTX 4080 SUPER collection completed **64 unguarded NF4 episodes** across 16 configurations and 4 paired LIBERO-Spatial task/state pairs. All initial-state hashes agreed within pair. CUDA OOMs were zero in collection and profiling. The first 16 episodes took 311.410 s in summed episode wall time against the 270 s cutoff. Included state IDs are 0.
Peak CUDA reservation was 5.519704 GB during collection.

- Trace SHA-256 `00128f8989192cddb82e4d862011d326d75689a6048c1064ecaa8bb3f03f1594`
- NF4 profile SHA-256 `6dc91fb7ec61c9852ebbfde78598e2dd688e780552d0329768d01be0970130fd`
- Collection protocol SHA-256 `8894496d44d790ec21437d15edbca16fe4e566ac931b50d4f7ab59a6f7482de9`
- Adapter SHA-256 `10745587c34594051315858e0822ea74cc2bdb528ebbee668c095136646911c1`
- Evaluation source SHA-256 `d2980e9daec81237bc142ab0afc0b546fa0d4b63592de4a68efb577fba38b862`

## Latency and Guard-3 replay

The open-loop profile cost **26.055256802 s** after model instantiation. It includes environment reset, three warmups, and ten measured calls per pruning ratio, plus environment close. The profile used a fixed task 0/state 0 input. In collection, CUDA-synchronized inference time drives the overlap model in 50 ms steps. The simulator and policy calls run serially on the host. Reported wall time is measured host time, and the overlap and injected burst holds are represented in simulator steps.

| ρ | Median inference (ms) | Mean inference (ms) | Base delay steps (histogram) |
|---:|---:|---:|:---|
| 0.15 | 246.420 | 248.745 | 5 (7), 6 (3) |
| 0.50 | 211.291 | 211.083 | 4 (3), 5 (7) |
| 0.80 | 188.217 | 188.455 | 4 (8), 5 (2) |
| 0.92 | 182.071 | 191.473 | 4 (7), 5 (3) |

Across all 64 traces, the burst-aware double-buffered prediction gives Pearson **r = 0.991260** and **MAE = 3.357 percentage points**. Pearson r over the 16 cell means is 0.996642. Cold-start holds are excluded from the steady ratio.

| Replay quantity | Full | Guard-3 | Reduction |
|:---|---:|---:|---:|
| Wall time (s) | 1,241.074 | 724.824 | 41.60% |
| Excess force (N·steps) | 3,662.520 | 442.193 | 87.93% |
| Excess jerk ((m/s³)·steps) | 5,721.564 | 104.840 | 98.17% |
| Jerk violation steps | 467.000 | 9.000 | 98.07% |
| Episodes crossing the jerk limit | 48.000 | 9.000 | 81.25% |
| Episodes crossing the force limit | 27.000 | 9.000 | 66.67% |

First triggers were force in 9 episodes, jerk in 8, and timing in 43. The full runs recorded 0 safe successes, with 0 lost in replay. Wall time includes 1.5 s recovery per abort, which made 3 episodes longer. These are frozen-trace counterfactuals under the recorded policy and simulator conditions.

## 4 × 4 configuration landscape

Success, safety, and safe success are counts per cell. Force and jerk columns average episode maxima. Guard-3 evaluation requires peak force ≤ 50 N, max jerk ≤ 55 m/s³, and steady underrun ≤ 10%. Early abort checks force and jerk at every step, more than 16 steady underrun steps from cycle 2, and a steady ratio above 15% from cycle 3. Timing checks apply before the final step. The cap is 160 steps.

| s | ρ | Raw success | Safe | Safe success | Mean underrun | M1 underrun | Peak force (N) | Max jerk (m/s³) | Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.15 | 0/4 | 0/4 | 0/4 | 67.26% | 66.10% | 3.01 | 78.36 | 19.90 |
| 2 | 0.50 | 0/4 | 0/4 | 0/4 | 65.81% | 62.26% | 23.28 | 79.04 | 19.85 |
| 2 | 0.80 | 0/4 | 0/4 | 0/4 | 62.06% | 58.33% | 33.48 | 78.64 | 20.16 |
| 2 | 0.92 | 0/4 | 0/4 | 0/4 | 60.71% | 59.18% | 7.13 | 74.95 | 20.49 |
| 4 | 0.15 | 0/4 | 0/4 | 0/4 | 36.58% | 32.20% | 29.88 | 71.44 | 20.31 |
| 4 | 0.50 | 0/4 | 0/4 | 0/4 | 32.42% | 24.53% | 41.50 | 67.66 | 20.02 |
| 4 | 0.80 | 0/4 | 0/4 | 0/4 | 21.26% | 16.67% | 80.10 | 66.53 | 20.37 |
| 4 | 0.92 | 0/4 | 0/4 | 0/4 | 22.32% | 18.37% | 49.25 | 49.28 | 20.21 |
| 6 | 0.15 | 0/4 | 1/4 | 0/4 | 12.76% | 7.62% | 61.05 | 54.74 | 19.24 |
| 6 | 0.50 | 0/4 | 1/4 | 0/4 | 11.45% | 6.32% | 69.78 | 54.08 | 18.80 |
| 6 | 0.80 | 0/4 | 0/4 | 0/4 | 8.85% | 5.21% | 90.40 | 68.72 | 18.27 |
| 6 | 0.92 | 0/4 | 0/4 | 0/4 | 7.89% | 5.44% | 67.82 | 64.84 | 19.80 |
| 8 | 0.15 | 0/4 | 1/4 | 0/4 | 4.20% | 2.38% | 71.77 | 74.24 | 17.94 |
| 8 | 0.50 | 0/4 | 2/4 | 0/4 | 3.39% | 1.30% | 45.76 | 71.73 | 17.58 |
| 8 | 0.80 | 0/4 | 0/4 | 0/4 | 0.32% | 0.37% | 136.06 | 93.80 | 17.04 |
| 8 | 0.92 | 0/4 | 1/4 | 0/4 | 1.12% | 0.56% | 97.29 | 67.32 | 20.29 |

The grid recorded 0 raw successes and 0 safe successes. 64/64 full episodes reached the 160-step cap.

Empirical safety peaked at 50.0%. 0/16 configurations met the 75% safety requirement, and 0/16 both met it and recorded a safe success. The shortest mean episode took 17.04 s at (8, 0.80). The static FastVLA baseline uses the published Spatial `(8, 0.80)` knob pair from its first trial. It shares this experiment's τ = 0.05, NF4 weights, altered friction, and burst process with the grid.
The upstream Spatial example uses τ = 0.10. [FastVLA Spatial example](../../../../Embodied-ExpDesign-Lib/repos/FastVLA/README.md) · [LIBERO runner default](../../../../Embodied-ExpDesign-Lib/repos/FastVLA/experiments/robot/libero/run_libero_eval.py)

## Thirty-seed paired BO

Each seed reuses the same task/state permutation by per-configuration repeat index. Adaptive methods start at `(8, 0.5)`, a shared setting with the largest buffer and moderate pruning. The reference Matérn-5/2 ARD GP uses min–max normalized `(s, ρ)`, safety noise 0.35, and reward prior 0.20. Cost-free constrained expected improvement and the reference observed-only 0.70 recommendation rule are used where applicable. When no observed cell passes 0.70, recommendation falls back to the highest observed posterior safety. Only M1 methods pay the profile wall time. M1 timing feasibility keeps the reference Monte Carlo procedure with double-buffer renewal duration `max(d, s)`. Physical aborts enter Tobit as right-censored at zero on the log-margin scale. Timing aborts provide no physical margin. MeanDelay-CBO uses the Step 6.2 v2 exact GP over realized full-horizon combined safety margins.

Checkpoints are 120, 180, 240, 300 s end-to-end. The 300 s primary budget was chosen using duration alone. The pooled median episode time was 17.524 s. Feas75 is the recommended cell's safe-success rate multiplied by an indicator that its empirical safety is at least 75%. Damage and underrun are cumulative over completed queries. Brier scores are trial-level scores of the final safety posterior across the grid. An em dash denotes an unavailable probability score. Each entry is mean ± standard error across seed permutations of this fixed ledger.

### 120 s checkpoint

| Method | Episodes | Feas75 | Safe success | True safety | Damage (N·steps) | Underrun | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ours-Tobit | 6.43 ± 0.18 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.367 ± 0.023 | 29.59 ± 9.31 | 26.10 ± 0.94 | 0.0939 ± 0.0035 |
| Ours-DualCensored | 6.33 ± 0.19 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.383 ± 0.023 | 54.39 ± 19.49 | 21.87 ± 0.91 | 0.0956 ± 0.0033 |
| Ablation-No-M1 | 9.10 ± 0.28 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.375 ± 0.023 | 56.50 ± 19.32 | 33.10 ± 1.51 | 0.1021 ± 0.0048 |
| EA-Probit-01 | 6.43 ± 0.18 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.292 ± 0.017 | 29.59 ± 9.31 | 26.10 ± 0.94 | 0.1039 ± 0.0058 |
| EA-Clipped-Naive | 6.13 ± 0.16 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.392 ± 0.029 | 68.92 ± 16.56 | 20.33 ± 1.67 | 0.1294 ± 0.0022 |
| EA-Drop-Aborted | 6.13 ± 0.16 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.392 ± 0.029 | 68.92 ± 16.56 | 20.33 ± 1.67 | 0.1352 ± 0.0024 |
| MeanDelay-CBO | 6.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.408 ± 0.022 | 262.44 ± 59.87 | 188.63 ± 5.70 | 0.1280 ± 0.0054 |
| Unsafe-EI-BO | 5.63 ± 0.09 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 86.40 ± 17.37 | 265.60 ± 6.54 | — |
| FastVLA-Default (8, 0.80) | 7.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1242.27 ± 25.32 | 3.60 ± 0.15 | — |
| Random | 5.83 ± 0.07 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.117 ± 0.033 | 278.90 ± 48.42 | 202.47 ± 12.30 | — |

| Ours-Tobit vs. baseline | Feas75 p | Damage p | Underrun p | Brier p |
|:---|---:|---:|---:|---:|
| Ours-DualCensored | 1 | 0.0625 | 1.431e-05 | 0.05769 |
| Ablation-No-M1 | 1 | 7.629e-06 | 0.01332 | 0.003744 |
| EA-Probit-01 | 1 | 1 | 1 | 0.0001221 |
| EA-Clipped-Naive | 1 | 0.003906 | 0.0002441 | 1.863e-09 |
| EA-Drop-Aborted | 1 | 0.003906 | 0.0002441 | 1.863e-09 |
| MeanDelay-CBO | 1 | 1.863e-09 | 1.863e-09 | 1.863e-09 |
| Unsafe-EI-BO | 1 | 1.863e-09 | 1.863e-09 | — |
| FastVLA-Default (8, 0.80) | 1 | 1.863e-09 | 1.863e-09 | — |
| Random | 1 | 1.863e-09 | 1.863e-09 | — |

### 180 s checkpoint

| Method | Episodes | Feas75 | Safe success | True safety | Damage (N·steps) | Underrun | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ours-Tobit | 11.07 ± 0.31 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.283 ± 0.016 | 43.16 ± 8.77 | 53.67 ± 1.70 | 0.0841 ± 0.0012 |
| Ours-DualCensored | 10.53 ± 0.25 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.425 ± 0.021 | 107.20 ± 23.42 | 38.60 ± 1.75 | 0.0848 ± 0.0012 |
| Ablation-No-M1 | 14.03 ± 0.30 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.383 ± 0.023 | 85.48 ± 18.34 | 51.33 ± 1.90 | 0.0867 ± 0.0010 |
| EA-Probit-01 | 11.07 ± 0.31 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.317 ± 0.021 | 41.07 ± 8.76 | 54.40 ± 1.64 | 0.0857 ± 0.0016 |
| EA-Clipped-Naive | 10.63 ± 0.21 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.375 ± 0.023 | 124.29 ± 20.42 | 35.97 ± 2.16 | 0.1255 ± 0.0012 |
| EA-Drop-Aborted | 10.67 ± 0.22 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.425 ± 0.021 | 125.43 ± 20.20 | 35.27 ± 2.05 | 0.1367 ± 0.0022 |
| MeanDelay-CBO | 9.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.358 ± 0.031 | 339.84 ± 56.96 | 272.57 ± 9.46 | 0.1010 ± 0.0026 |
| Unsafe-EI-BO | 8.63 ± 0.09 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 275.58 ± 57.88 | 353.07 ± 12.20 | — |
| FastVLA-Default (8, 0.80) | 10.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1764.03 ± 28.81 | 5.07 ± 0.19 | — |
| Random | 8.87 ± 0.06 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.108 ± 0.031 | 412.63 ± 66.14 | 328.73 ± 11.33 | — |

| Ours-Tobit vs. baseline | Feas75 p | Damage p | Underrun p | Brier p |
|:---|---:|---:|---:|---:|
| Ours-DualCensored | 1 | 0.05712 | 0.0001144 | 0.4898 |
| Ablation-No-M1 | 1 | 0.007732 | 0.7567 | 0.04971 |
| EA-Probit-01 | 1 | 0.03125 | 0.003906 | 0.005249 |
| EA-Clipped-Naive | 1 | 1.907e-06 | 5.722e-06 | 1.863e-09 |
| EA-Drop-Aborted | 1 | 4.768e-07 | 5.722e-06 | 1.863e-09 |
| MeanDelay-CBO | 1 | 1.863e-09 | 1.863e-09 | 1.684e-06 |
| Unsafe-EI-BO | 1 | 1.863e-09 | 1.863e-09 | — |
| FastVLA-Default (8, 0.80) | 1 | 1.863e-09 | 1.863e-09 | — |
| Random | 1 | 1.863e-09 | 1.863e-09 | — |

### 240 s checkpoint

| Method | Episodes | Feas75 | Safe success | True safety | Damage (N·steps) | Underrun | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ours-Tobit | 15.63 ± 0.27 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.358 ± 0.023 | 86.34 ± 18.65 | 71.13 ± 1.33 | 0.0757 ± 0.0006 |
| Ours-DualCensored | 15.13 ± 0.22 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.492 ± 0.008 | 196.92 ± 26.79 | 50.87 ± 1.87 | 0.0769 ± 0.0006 |
| Ablation-No-M1 | 18.43 ± 0.23 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.475 ± 0.014 | 174.16 ± 24.67 | 65.37 ± 1.58 | 0.0780 ± 0.0004 |
| EA-Probit-01 | 15.60 ± 0.27 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.375 ± 0.023 | 81.25 ± 17.27 | 71.40 ± 1.29 | 0.0759 ± 0.0007 |
| EA-Clipped-Naive | 15.40 ± 0.27 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.433 ± 0.021 | 211.74 ± 23.75 | 49.70 ± 1.99 | 0.1239 ± 0.0007 |
| EA-Drop-Aborted | 15.37 ± 0.28 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.433 ± 0.021 | 218.37 ± 23.63 | 48.50 ± 1.91 | 0.1388 ± 0.0021 |
| MeanDelay-CBO | 12.13 ± 0.06 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.308 ± 0.029 | 532.56 ± 88.01 | 379.87 ± 5.78 | 0.0918 ± 0.0018 |
| Unsafe-EI-BO | 11.63 ± 0.09 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 368.54 ± 69.78 | 491.23 ± 6.82 | — |
| FastVLA-Default (8, 0.80) | 14.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 2464.91 ± 28.81 | 7.07 ± 0.19 | — |
| Random | 11.97 ± 0.08 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.142 ± 0.026 | 583.66 ± 76.89 | 459.80 ± 14.99 | — |

| Ours-Tobit vs. baseline | Feas75 p | Damage p | Underrun p | Brier p |
|:---|---:|---:|---:|---:|
| Ours-DualCensored | 1 | 4.426e-06 | 4.843e-08 | 0.06666 |
| Ablation-No-M1 | 1 | 0.007221 | 0.02875 | 0.004032 |
| EA-Probit-01 | 1 | 0.5 | 0.125 | 0.5879 |
| EA-Clipped-Naive | 1 | 2.384e-07 | 1.49e-08 | 1.863e-09 |
| EA-Drop-Aborted | 1 | 1.49e-08 | 1.863e-09 | 1.863e-09 |
| MeanDelay-CBO | 1 | 1.863e-09 | 1.863e-09 | 6.91e-07 |
| Unsafe-EI-BO | 1 | 1.863e-09 | 1.863e-09 | — |
| FastVLA-Default (8, 0.80) | 1 | 1.863e-09 | 1.863e-09 | — |
| Random | 1 | 1.863e-09 | 1.863e-09 | — |

### 300 s primary checkpoint

| Method | Episodes | Feas75 | Safe success | True safety | Damage (N·steps) | Underrun | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ours-Tobit | 19.97 ± 0.24 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.433 ± 0.021 | 130.17 ± 18.75 | 89.63 ± 1.31 | 0.0730 ± 0.0004 |
| Ours-DualCensored | 19.27 ± 0.16 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.483 ± 0.012 | 269.00 ± 21.10 | 59.77 ± 2.07 | 0.0763 ± 0.0004 |
| Ablation-No-M1 | 22.57 ± 0.19 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.467 ± 0.016 | 249.88 ± 21.44 | 72.13 ± 2.04 | 0.0771 ± 0.0004 |
| EA-Probit-01 | 20.10 ± 0.25 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.417 ± 0.022 | 126.96 ± 19.36 | 89.97 ± 1.31 | 0.0732 ± 0.0004 |
| EA-Clipped-Naive | 19.83 ± 0.28 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.450 ± 0.019 | 260.13 ± 19.65 | 63.67 ± 1.50 | 0.1237 ± 0.0005 |
| EA-Drop-Aborted | 19.77 ± 0.27 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.450 ± 0.019 | 262.67 ± 20.02 | 61.97 ± 1.54 | 0.1424 ± 0.0016 |
| MeanDelay-CBO | 15.17 ± 0.07 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.308 ± 0.037 | 776.17 ± 92.83 | 458.67 ± 8.71 | 0.0856 ± 0.0011 |
| Unsafe-EI-BO | 15.17 ± 0.07 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.225 ± 0.014 | 631.27 ± 107.76 | 613.10 ± 9.25 | — |
| FastVLA-Default (8, 0.80) | 17.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 2939.39 ± 22.88 | 8.73 ± 0.18 | — |
| Random | 15.07 ± 0.10 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.125 ± 0.023 | 725.29 ± 94.97 | 595.40 ± 12.84 | — |

| Ours-Tobit vs. baseline | Feas75 p | Damage p | Underrun p | Brier p |
|:---|---:|---:|---:|---:|
| Ours-DualCensored | 1 | 6.333e-08 | 3.725e-09 | 1.024e-07 |
| Ablation-No-M1 | 1 | 6.035e-07 | 1.842e-06 | 3.725e-09 |
| EA-Probit-01 | 1 | 0.0625 | 0.1875 | 0.2872 |
| EA-Clipped-Naive | 1 | 7.451e-09 | 1.863e-09 | 1.863e-09 |
| EA-Drop-Aborted | 1 | 7.451e-09 | 1.863e-09 | 1.863e-09 |
| MeanDelay-CBO | 1 | 1.863e-09 | 1.863e-09 | 9.313e-09 |
| Unsafe-EI-BO | 1 | 1.863e-09 | 1.863e-09 | — |
| FastVLA-Default (8, 0.80) | 1 | 1.863e-09 | 1.863e-09 | — |
| Random | 1 | 1.863e-09 | 1.863e-09 | — |

Two-sided Wilcoxon signed-rank p-values use the exact sign distribution with average ranks, dropping paired zero differences. The tables report raw p-values without a multiplicity adjustment. Unsafe-EI-BO, the static baseline, and Random have no safety posterior.

## Proposition 3 · Censor threshold sensitivity

The static fit used 21 physical observations, of which 17 were right-censored. Physical calibration MSE was 0.103247 for `bᵢ = 0` and 0.099283 for `bᵢ = log r_trig`. After multiplication by M1 timing feasibility the MSEs were 0.004090 and 0.005967. These are in-ledger calibration comparisons.

| Budget (s) | Feas75 (`bᵢ = 0`) | Feas75 (overshoot) | Feas75 p | Brier (`bᵢ = 0`) | Brier (overshoot) | Brier p |
|---:|---:|---:|---:|---:|---:|---:|
| 120 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1 | 0.0939 ± 0.0035 | 0.0914 ± 0.0030 | 0.0106 |
| 180 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1 | 0.0841 ± 0.0012 | 0.0805 ± 0.0007 | 0.1094 |
| 240 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1 | 0.0757 ± 0.0006 | 0.0746 ± 0.0008 | 0.7 |
| 300 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1 | 0.0730 ± 0.0004 | 0.0719 ± 0.0008 | 0.04265 |

## Cross-architecture comparison

The shared 300 s checkpoint compares FastVLA with the archived Step 6.2-D SmolVLA Guard-3, m = 10, noise = 0.35 replay. The SmolVLA ledger (`2182419808493de41d30deba5514248f68150fec6aebc20d74a5ed8dfd32604b`) has 8 pairs per cell and a different queue and configuration grid. These are descriptive comparisons across protocols and safety base rates. The Wilcoxon tests above pair seeds within FastVLA.

| Method | SmolVLA Feas75 | FastVLA Feas75 | SmolVLA Brier | FastVLA Brier |
|:---|---:|---:|---:|---:|
| Ours-Tobit | 0.438 ± 0.041 | 0.000 ± 0.000 | 0.1774 ± 0.0041 | 0.0730 ± 0.0004 |
| Ours-DualCensored | 0.417 ± 0.040 | 0.000 ± 0.000 | 0.2030 ± 0.0041 | 0.0763 ± 0.0004 |
| MeanDelay-CBO | 0.362 ± 0.045 | 0.000 ± 0.000 | 0.2043 ± 0.0040 | 0.0856 ± 0.0011 |
| EA-Clipped-Naive | 0.312 ± 0.058 | 0.000 ± 0.000 | 0.1643 ± 0.0016 | 0.1237 ± 0.0005 |

## Scope

Each cell uses 4 paired scenarios. BO estimates reuse recorded full traces and guarded prefixes. The 30 repetitions vary BO and replay ordering. Cross-architecture transfer is to this specific FastVLA protocol and ledger. The frozen scenarios and replay clocks limit generalization.

The evaluator runs CPU-only from this directory with `OPENBLAS_NUM_THREADS=1 python -B eval_step6_3_fastvla_bo.py`. The trace, collection metadata, profile, and per-seed JSON carry the run provenance.
