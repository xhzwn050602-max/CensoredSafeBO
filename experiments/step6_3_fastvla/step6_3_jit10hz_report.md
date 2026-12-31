# Step 6.3-C · OpenVLA-7B-OFT + FastVLA at 10 Hz

The NVIDIA GeForce RTX 4080 SUPER ran 64 unguarded NF4 episodes on LIBERO-Spatial in WSL Ubuntu-22.04. Each of the 16 cells used the same 4 task/state pairs. Every within-pair initial-state SHA-256 matched. The first 16 episodes took 283.027 s in summed episode wall time against the 240 s cutoff. The selected state IDs were 0. Profiling and collection each recorded zero CUDA OOMs. Peak collection reservation was 5.141 GiB.

The scheduler converts CUDA-synchronized inference latency plus a 200 ms injected burst (probability 0.15) into 100 ms delay steps. LIBERO uses its native 50 ms control timestep for jerk. The host executes model calls and simulator steps serially, and the simulated clock accounts for their overlap. The burst contributes hold steps through this model. Episode wall time measures elapsed host time from before reset. Cold-start holds are excluded from steady underrun. Friction was scaled by 0.6 and the step cap was 160.

The grid follows the specified cold-start holds, fresh prefetch observations even when the prefix is empty, and τ = 0.04. The diagnostic used τ = 0.05 and started its JIT loop without cold-start holds. The static baseline uses FastVLA's Spatial knob pair (8, 0.80) with the same NF4, JIT and τ = 0.04 conditions as every grid cell. The upstream example uses τ = 0.10. [FastVLA README](../../../../Embodied-ExpDesign-Lib/repos/FastVLA/README.md) · [LIBERO runner](../../../../Embodied-ExpDesign-Lib/repos/FastVLA/experiments/robot/libero/run_libero_eval.py)

## SHA-256

- `fastvla_jit10hz_traces.jsonl` · `8185a13acdb1d346f9989de3dc3843409b8b1f19d01d2dd3f5af5a573edb02e5`
- `fastvla_jit10hz_traces.protocol.json` · `69d27f3216cf2d0bc7aa8192cee64d3d937720e0853e0cf9ce6783f1bff80ad3`
- `fastvla_jit10hz_traces.collection.json` · `acffab40cad917620c91587fdad39e06f0d4e1ea11b7637630cfeb9ed394216e`
- `rho_latency_profiles_jit10hz.json` · `ae47a376f2115bdc18230bfc231fcf9dc0c0f93742c863638fc41da52299931f`
- `fastvla_jit10hz_adapter.py` · `f981aae1e9160c4e46027a480919692875f449b0e10a905fb990ecabfa1c1a9e`
- `eval_step6_3_jit10hz_bo.py` · `bab82126cdf86ffade3214ff85c500e36475adf96a1faade6fff9c501fae0585`

## M1 timing prior

The open-loop profile cost 31.931127548 s after policy and environment instantiation, including the reset, three warmups and ten measured calls per pruning rate, and environment close. The input was task 0/state 0. Only M1 methods paid the profile cost.

| ρ | Mean inference (ms) | Median (ms) | Median visual tokens | Base delay histogram |
|---:|---:|---:|---:|:---|
| 0.15 | 269.53 | 264.19 | 435 | 3 steps × 9, 4 steps × 1 |
| 0.50 | 237.60 | 239.83 | 256 | 3 steps × 10 |
| 0.80 | 232.68 | 227.66 | 102 | 2 steps × 1, 3 steps × 9 |
| 0.94 | 184.92 | 181.64 | 31 | 2 steps × 8, 3 steps × 2 |

The burst-augmented empirical delay PMF gives the exact two-cycle renewal mean `E[underrun steps] / E[executed steps]`. Timing feasibility is estimated with 2,000 renewal episodes per cell and seed, including the cold-start transition and truncating the final transition at 160 steps. The reference probability floor is 0.001.

Across 64 empirical traces, Pearson **r = 0.931540** and MAE = **3.830 percentage points**. Across the 16 cell means, r = 0.975134 and MAE = 2.487 percentage points.

## Counterfactual Guard-3

Physical crossings use the first step with force >50 N or jerk >55 m/s³. Timing abort checks use more than 16 steady holds from cycle 2 or a steady ratio above 15% from cycle 3, before the terminal step. Guard-3 safety scoring requires force ≤50 N, jerk ≤55 m/s³, and steady underrun ≤10%. The replay charges 1.5 s recovery per abort.

| Quantity | Full | Guard-3 | Reduction |
|:---|---:|---:|---:|
| Wall time (s) | 1,243.265 | 674.055 | 45.78% |
| Excess force (N·steps) | 0.000 | 0.000 | — |
| Excess jerk ((m/s³)·steps) | 4,675.043 | 288.503 | 93.83% |
| Force violation episodes | 0.000 | 0.000 | — |
| Jerk violation episodes | 57.000 | 27.000 | 52.63% |
| Jerk violation steps | 416.000 | 27.000 | 93.51% |

First abort triggers were force in 0 episodes, jerk in 27, and timing in 32. Guard-3 retained 5/5 full-trace safe successes and lost 0. Following recovery, wall time exceeded the full rollout in 1 of 64 replays.

## Configuration landscape

The full grid recorded 54 raw successes and 5 safe successes. No cell reached 75% empirical safety.
Raw success peaked at 4/4 at (3, 0.50), (3, 0.80), (4, 0.15), (4, 0.50), (4, 0.80), (8, 0.15), (8, 0.50), (8, 0.80), (8, 0.94). Safe success peaked at 1/4 at (3, 0.94), (4, 0.94), (8, 0.15), (8, 0.50), (8, 0.94). Across all episodes, the highest contact force was 38.26 N and the highest jerk was 91.39 m/s³. The table gives the mean and maximum of episode peaks within each cell.

| s | ρ | Raw success | Safe | Safe success | Underrun | M1 underrun | Force mean / max (N) | Jerk mean / max (m/s³) | Mean wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.15 | 3/4 | 0/4 | 0/4 | 41.58% | 41.18% | 2.87 / 3.81 | 77.90 / 85.12 | 24.95 |
| 2 | 0.50 | 3/4 | 0/4 | 0/4 | 39.56% | 39.39% | 3.30 / 6.65 | 78.38 / 85.92 | 22.04 |
| 2 | 0.80 | 3/4 | 0/4 | 0/4 | 30.21% | 37.50% | 6.70 / 12.94 | 72.47 / 82.56 | 24.33 |
| 2 | 0.94 | 1/4 | 0/4 | 0/4 | 23.99% | 20.00% | 17.38 / 38.26 | 68.10 / 76.69 | 26.10 |
| 3 | 0.15 | 3/4 | 0/4 | 0/4 | 13.97% | 12.21% | 10.79 / 25.28 | 79.17 / 85.99 | 21.51 |
| 3 | 0.50 | 4/4 | 0/4 | 0/4 | 14.32% | 9.09% | 14.40 / 24.81 | 80.09 / 87.59 | 18.77 |
| 3 | 0.80 | 4/4 | 0/4 | 0/4 | 13.26% | 10.79% | 7.94 / 15.80 | 68.18 / 88.41 | 17.83 |
| 3 | 0.94 | 2/4 | 1/4 | 1/4 | 13.90% | 11.70% | 9.40 / 14.60 | 61.93 / 81.45 | 20.30 |
| 4 | 0.15 | 4/4 | 0/4 | 0/4 | 11.82% | 9.34% | 11.11 / 19.45 | 79.10 / 85.59 | 17.45 |
| 4 | 0.50 | 4/4 | 0/4 | 0/4 | 11.04% | 7.23% | 16.86 / 36.35 | 77.64 / 83.63 | 16.83 |
| 4 | 0.80 | 4/4 | 0/4 | 0/4 | 13.81% | 8.53% | 5.53 / 8.89 | 74.45 / 83.25 | 16.50 |
| 4 | 0.94 | 3/4 | 1/4 | 1/4 | 8.57% | 8.73% | 12.58 / 23.73 | 68.19 / 77.18 | 19.37 |
| 8 | 0.15 | 4/4 | 1/4 | 1/4 | 8.23% | 7.91% | 14.25 / 29.48 | 61.80 / 90.33 | 16.19 |
| 8 | 0.50 | 4/4 | 1/4 | 1/4 | 8.60% | 6.00% | 16.33 / 23.04 | 69.90 / 91.39 | 15.68 |
| 8 | 0.80 | 4/4 | 0/4 | 0/4 | 6.88% | 6.99% | 14.13 / 23.49 | 68.37 / 90.95 | 14.47 |
| 8 | 0.94 | 4/4 | 1/4 | 1/4 | 8.01% | 6.46% | 13.32 / 29.13 | 65.28 / 85.28 | 18.48 |

## Paired BO across 30 seeds

All adaptive methods start at (4, 0.50). Static FastVLA starts at (8, 0.80). Each seed shares a task/state permutation across methods by configuration repeat index. The Step 6.2 v2 GP uses normalized (s, ρ), safety and reward noise 0.35, reward prior 0.20, and its observed-only safety threshold 0.70 with the highest-posterior-safety fallback. Tobit uses physical right-censoring at log margin zero. Timing aborts provide no physical margin.

Feas75 multiplies the recommended cell's safe-success rate by its indicator for at least 75% empirical safety. Damage and underrun count excess force in N·steps and steady hold steps, respectively, over completed queries. Brier scores assess the final trial-level safety posterior over the full grid. Estimates are mean ± standard error over seed permutations of the same ledger. Exact two-sided Wilcoxon signed-rank tests use the sign distribution of the nonzero paired differences with average ranks for ties. P-values are unadjusted. A dash denotes an unavailable score.

Feas75 is zero for every seed and method at every budget. The grid contains no cell with both at least 75% empirical safety and a safe success.

### 120 s end-to-end

| Method | Episodes | Feas75 | Safe success | True safety | Damage | Underrun | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ours-Tobit | 6.83 ± 0.10 | 0.000 ± 0.000 | 0.242 ± 0.008 | 0.242 ± 0.008 | 0.00 ± 0.00 | 16.67 ± 0.79 | 0.0829 ± 0.0026 |
| Ours-DualCensored | 6.93 ± 0.12 | 0.000 ± 0.000 | 0.217 ± 0.016 | 0.217 ± 0.016 | 0.00 ± 0.00 | 16.87 ± 0.79 | 0.0759 ± 0.0005 |
| Ablation-No-M1 | 10.60 ± 0.16 | 0.000 ± 0.000 | 0.125 ± 0.023 | 0.125 ± 0.023 | 0.00 ± 0.00 | 23.50 ± 0.95 | 0.0761 ± 0.0005 |
| EA-Probit-01 | 6.83 ± 0.10 | 0.000 ± 0.000 | 0.242 ± 0.008 | 0.242 ± 0.008 | 0.00 ± 0.00 | 16.67 ± 0.79 | 0.0797 ± 0.0018 |
| EA-Clipped-Naive | 6.33 ± 0.10 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 19.03 ± 0.90 | 0.1237 ± 0.0017 |
| EA-Drop-Aborted | 6.33 ± 0.10 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 19.03 ± 0.90 | 0.1307 ± 0.0024 |
| MeanDelay-CBO | 5.67 ± 0.09 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 106.00 ± 6.62 | 0.1252 ± 0.0084 |
| Unsafe-EI-BO | 5.67 ± 0.09 | 0.000 ± 0.000 | 0.158 ± 0.022 | 0.158 ± 0.022 | 0.00 ± 0.00 | 118.87 ± 3.94 | — |
| FastVLA-Default (8, 0.80) | 8.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 56.00 ± 0.00 | — |
| Random | 6.10 ± 0.12 | 0.000 ± 0.000 | 0.175 ± 0.021 | 0.175 ± 0.021 | 0.00 ± 0.00 | 100.17 ± 5.62 | — |
| Ours-Tobit-Overshoot | 7.00 ± 0.13 | 0.000 ± 0.000 | 0.158 ± 0.022 | 0.158 ± 0.022 | 0.00 ± 0.00 | 17.33 ± 0.81 | 0.0816 ± 0.0023 |

| Ours-Tobit vs. | Feas75 p | Safe success p | Damage p | Underrun p | Brier p |
|:---|---:|---:|---:|---:|---:|
| Ours-DualCensored | 1 | 0.375 | 1 | 0.0625 | 0.3931 |
| Ablation-No-M1 | 1 | 0.0005188 | 1 | 1.863e-09 | 0.3931 |
| EA-Probit-01 | 1 | 1 | 1 | 1 | 0.004883 |
| EA-Clipped-Naive | 1 | 1 | 1 | 0.004484 | 1.863e-09 |
| EA-Drop-Aborted | 1 | 1 | 1 | 0.004484 | 1.863e-09 |
| MeanDelay-CBO | 1 | 1 | 1 | 1.863e-09 | 1.863e-09 |
| Unsafe-EI-BO | 1 | 0.006348 | 1 | 1.863e-09 | — |
| FastVLA-Default (8, 0.80) | 1 | 3.725e-09 | 1 | 1.863e-09 | — |
| Random | 1 | 0.02148 | 1 | 1.863e-09 | — |
| Ours-Tobit-Overshoot | 1 | 0.001953 | 1 | 0.003906 | 0.02933 |

### 180 s end-to-end

| Method | Episodes | Feas75 | Safe success | True safety | Damage | Underrun | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ours-Tobit | 12.07 ± 0.19 | 0.000 ± 0.000 | 0.192 ± 0.020 | 0.192 ± 0.020 | 0.00 ± 0.00 | 30.23 ± 1.05 | 0.0793 ± 0.0024 |
| Ours-DualCensored | 12.20 ± 0.23 | 0.000 ± 0.000 | 0.217 ± 0.016 | 0.217 ± 0.016 | 0.00 ± 0.00 | 29.53 ± 1.10 | 0.0758 ± 0.0005 |
| Ablation-No-M1 | 15.70 ± 0.20 | 0.000 ± 0.000 | 0.217 ± 0.016 | 0.217 ± 0.016 | 0.00 ± 0.00 | 34.73 ± 1.30 | 0.0758 ± 0.0004 |
| EA-Probit-01 | 11.90 ± 0.22 | 0.000 ± 0.000 | 0.192 ± 0.020 | 0.192 ± 0.020 | 0.00 ± 0.00 | 29.70 ± 1.15 | 0.0790 ± 0.0024 |
| EA-Clipped-Naive | 11.73 ± 0.17 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 32.30 ± 1.16 | 0.1236 ± 0.0019 |
| EA-Drop-Aborted | 11.67 ± 0.18 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 32.27 ± 1.17 | 0.1323 ± 0.0029 |
| MeanDelay-CBO | 9.40 ± 0.14 | 0.000 ± 0.000 | 0.200 ± 0.019 | 0.200 ± 0.019 | 0.00 ± 0.00 | 155.43 ± 4.71 | 0.1015 ± 0.0049 |
| Unsafe-EI-BO | 8.73 ± 0.11 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 165.10 ± 4.84 | — |
| FastVLA-Default (8, 0.80) | 12.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 84.00 ± 0.00 | — |
| Random | 9.17 ± 0.15 | 0.000 ± 0.000 | 0.192 ± 0.020 | 0.192 ± 0.020 | 0.00 ± 0.00 | 167.60 ± 6.91 | — |
| Ours-Tobit-Overshoot | 12.67 ± 0.20 | 0.000 ± 0.000 | 0.167 ± 0.022 | 0.167 ± 0.022 | 0.00 ± 0.00 | 28.97 ± 0.92 | 0.0778 ± 0.0018 |

| Ours-Tobit vs. | Feas75 p | Safe success p | Damage p | Underrun p | Brier p |
|:---|---:|---:|---:|---:|---:|
| Ours-DualCensored | 1 | 0.5488 | 1 | 0.2701 | 0.9677 |
| Ablation-No-M1 | 1 | 0.5488 | 1 | 6.322e-06 | 0.9677 |
| EA-Probit-01 | 1 | 1 | 1 | 0.007812 | 0.7119 |
| EA-Clipped-Naive | 1 | 0.01562 | 1 | 0.001221 | 1.863e-09 |
| EA-Drop-Aborted | 1 | 0.01562 | 1 | 0.001465 | 1.863e-09 |
| MeanDelay-CBO | 1 | 1 | 1 | 1.863e-09 | 1.863e-09 |
| Unsafe-EI-BO | 1 | 0.01562 | 1 | 1.863e-09 | — |
| FastVLA-Default (8, 0.80) | 1 | 2.384e-07 | 1 | 1.863e-09 | — |
| Random | 1 | 1 | 1 | 1.863e-09 | — |
| Ours-Tobit-Overshoot | 1 | 0.5488 | 1 | 0.009216 | 0.2801 |

### 240 s end-to-end

| Method | Episodes | Feas75 | Safe success | True safety | Damage | Underrun | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ours-Tobit | 17.53 ± 0.27 | 0.000 ± 0.000 | 0.192 ± 0.020 | 0.192 ± 0.020 | 0.00 ± 0.00 | 42.90 ± 1.03 | 0.0774 ± 0.0014 |
| Ours-DualCensored | 17.63 ± 0.32 | 0.000 ± 0.000 | 0.150 ± 0.023 | 0.150 ± 0.023 | 0.00 ± 0.00 | 43.27 ± 1.04 | 0.0768 ± 0.0003 |
| Ablation-No-M1 | 21.00 ± 0.22 | 0.000 ± 0.000 | 0.208 ± 0.017 | 0.208 ± 0.017 | 0.00 ± 0.00 | 48.00 ± 1.30 | 0.0769 ± 0.0002 |
| EA-Probit-01 | 17.60 ± 0.27 | 0.000 ± 0.000 | 0.192 ± 0.020 | 0.192 ± 0.020 | 0.00 ± 0.00 | 42.97 ± 1.00 | 0.0731 ± 0.0007 |
| EA-Clipped-Naive | 17.23 ± 0.21 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 44.93 ± 1.13 | 0.1231 ± 0.0015 |
| EA-Drop-Aborted | 17.23 ± 0.21 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 45.03 ± 1.12 | 0.1333 ± 0.0028 |
| MeanDelay-CBO | 12.83 ± 0.11 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 203.57 ± 4.53 | 0.0939 ± 0.0047 |
| Unsafe-EI-BO | 12.40 ± 0.19 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 229.17 ± 8.95 | — |
| FastVLA-Default (8, 0.80) | 16.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 112.00 ± 0.00 | — |
| Random | 12.23 ± 0.17 | 0.000 ± 0.000 | 0.225 ± 0.014 | 0.225 ± 0.014 | 0.00 ± 0.00 | 227.13 ± 8.86 | — |
| Ours-Tobit-Overshoot | 18.17 ± 0.26 | 0.000 ± 0.000 | 0.192 ± 0.020 | 0.192 ± 0.020 | 0.00 ± 0.00 | 41.23 ± 0.91 | 0.0745 ± 0.0009 |

| Ours-Tobit vs. | Feas75 p | Safe success p | Damage p | Underrun p | Brier p |
|:---|---:|---:|---:|---:|---:|
| Ours-DualCensored | 1 | 0.3323 | 1 | 0.6263 | 0.4771 |
| Ablation-No-M1 | 1 | 0.7744 | 1 | 3.478e-06 | 0.4522 |
| EA-Probit-01 | 1 | 1 | 1 | 0.5 | 0.000267 |
| EA-Clipped-Naive | 1 | 0.01562 | 1 | 1.526e-05 | 1.863e-09 |
| EA-Drop-Aborted | 1 | 0.01562 | 1 | 7.629e-06 | 1.863e-09 |
| MeanDelay-CBO | 1 | 0.01562 | 1 | 1.863e-09 | 8.857e-05 |
| Unsafe-EI-BO | 1 | 0.01562 | 1 | 1.863e-09 | — |
| FastVLA-Default (8, 0.80) | 1 | 2.384e-07 | 1 | 1.863e-09 | — |
| Random | 1 | 0.2188 | 1 | 1.863e-09 | — |
| Ours-Tobit-Overshoot | 1 | 1 | 1 | 0.003906 | 0.004338 |

### 300 s end-to-end

| Method | Episodes | Feas75 | Safe success | True safety | Damage | Underrun | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ours-Tobit | 23.03 ± 0.29 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 55.13 ± 1.41 | 0.0732 ± 0.0007 |
| Ours-DualCensored | 23.27 ± 0.32 | 0.000 ± 0.000 | 0.183 ± 0.021 | 0.183 ± 0.021 | 0.00 ± 0.00 | 56.47 ± 1.04 | 0.0773 ± 0.0000 |
| Ablation-No-M1 | 26.60 ± 0.28 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 62.20 ± 1.28 | 0.0767 ± 0.0002 |
| EA-Probit-01 | 23.03 ± 0.29 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 55.07 ± 1.42 | 0.0708 ± 0.0003 |
| EA-Clipped-Naive | 22.87 ± 0.27 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 56.53 ± 1.21 | 0.1229 ± 0.0012 |
| EA-Drop-Aborted | 22.87 ± 0.27 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 56.67 ± 1.16 | 0.1372 ± 0.0029 |
| MeanDelay-CBO | 16.20 ± 0.10 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 248.87 ± 6.31 | 0.0878 ± 0.0037 |
| Unsafe-EI-BO | 15.50 ± 0.21 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 287.47 ± 11.13 | — |
| FastVLA-Default (8, 0.80) | 20.00 ± 0.00 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 140.00 ± 0.00 | — |
| Random | 15.37 ± 0.18 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.00 ± 0.00 | 290.77 ± 10.41 | — |
| Ours-Tobit-Overshoot | 23.47 ± 0.32 | 0.000 ± 0.000 | 0.217 ± 0.016 | 0.217 ± 0.016 | 0.00 ± 0.00 | 53.33 ± 1.28 | 0.0710 ± 0.0002 |

| Ours-Tobit vs. | Feas75 p | Safe success p | Damage p | Underrun p | Brier p |
|:---|---:|---:|---:|---:|---:|
| Ours-DualCensored | 1 | 0.007812 | 1 | 0.1173 | 4.968e-05 |
| Ablation-No-M1 | 1 | 1 | 1 | 3.466e-06 | 0.0004184 |
| EA-Probit-01 | 1 | 1 | 1 | 0.5 | 0.04049 |
| EA-Clipped-Naive | 1 | 1 | 1 | 0.03036 | 1.863e-09 |
| EA-Drop-Aborted | 1 | 1 | 1 | 0.005898 | 1.863e-09 |
| MeanDelay-CBO | 1 | 1 | 1 | 1.863e-09 | 6.918e-06 |
| Unsafe-EI-BO | 1 | 1 | 1 | 1.863e-09 | — |
| FastVLA-Default (8, 0.80) | 1 | 1.863e-09 | 1 | 1.863e-09 | — |
| Random | 1 | 1 | 1 | 1.863e-09 | — |
| Ours-Tobit-Overshoot | 1 | 0.125 | 1 | 0.001493 | 0.04726 |

## Proposition 3 censor-threshold comparison

The static in-ledger calibration fit used 32 physical observations, with 27 right-censored. Physical calibration MSE was 0.047989 at the boundary bᵢ = 0 and 0.034170 at the observed overshoot. After applying M1 timing feasibility, MSE was 0.012319 and 0.007157, respectively. The BO tables above include paired overshoot comparisons at each budget.

The experimental unit in the BO comparison is a seed permutation of a fixed trace grid. The reported p-values describe replay variation on these task/state pairs. Physical outcomes and safety thresholds refer to the LIBERO simulator.

Reproduce with `OPENBLAS_NUM_THREADS=1 python -B eval_step6_3_jit10hz_bo.py`.
