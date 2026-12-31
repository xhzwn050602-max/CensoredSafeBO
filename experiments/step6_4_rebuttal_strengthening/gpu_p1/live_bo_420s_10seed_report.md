# Live 420 s LIBERO Stopwatch BO

30 completed runs across 10 paired seeds on NVIDIA GeForce RTX 4080 SUPER. 766 live episodes were recorded.

## Protocol

- The locally cached `HuggingFaceVLA/smolvla_libero` model at revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` ran fresh CUDA inference in every rollout. The simulator used LIBERO-Spatial tasks 0–3, states 0–1, friction 0.6 and a cap of 160 steps.
- Guard-3 final safety required force ≤ 50 N, jerk ≤ 55 m/s³ and steady-state underrun ≤ 10%. Ours-Tobit and EA-Probit-01 used the reference early abort rules and shared one initial open-loop profile per seed. MeanDelay-CBO ran full-horizon episodes with its entire budget available for BO.
- Each profile comprised 10 live forward passes at each K ∈ {2, 4, 7, 10}. The environment sampled independent bursts and applied them to the realized step delay using the reference delay conversion. M1 bootstrapped those realized counts with uniform weights. The measured profile wall time was charged to both M1 runs (15.119 ± 0.081 s across seeds).
- Method order rotated by seed modulo 3. Recommendations used the reference 0.70 threshold. Frozen Guard-3 recommendation scores used all eight scenarios per configuration.
- Checkpoints replayed the deterministic BO state from episodes completed by the stated end-to-end cutoff. The full-run summaries also include the available telemetry of budget-interrupted episodes. When a deadline interrupts blocking simulator IPC, the worker is stopped and restored between budgets.
- Frozen 128-trace SHA-256 `2182419808493de41d30deba5514248f68150fec6aebc20d74a5ed8dfd32604b`. Episode ledger SHA-256 `91afb383d549ac21849d7136915646b7332a6d888c9e77eb4ba5f12aac3d0c95`.
- Protected directory verified against the initial file manifest (2393 files, including hashes and modification times).

## Mean ± SE across paired seeds

Feas75 is safe success set to zero when the recommended configuration's frozen true safety is below 75%.

| E2E cutoff | Method | Feas75 | Safe success | True safety | Feasible rate | Train eps. | Excess force (N·steps) | Severe eps. | Underrun steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 180 s | Ours-Tobit | 0.287 ± 0.095 | 0.475 ± 0.079 | 0.675 ± 0.053 | 0.600 ± 0.163 | 9.9 ± 0.2 | 168.2 ± 53.3 | 1.7 ± 0.5 | 12.6 ± 2.8 |
| 180 s | EA-Probit-01 | 0.250 ± 0.102 | 0.500 ± 0.065 | 0.613 ± 0.054 | 0.400 ± 0.163 | 9.8 ± 0.2 | 147.3 ± 41.6 | 1.1 ± 0.3 | 10.9 ± 3.4 |
| 180 s | MeanDelay-CBO | 0.362 ± 0.090 | 0.388 ± 0.080 | 0.738 ± 0.022 | 0.800 ± 0.133 | 9.4 ± 0.2 | 1781.9 ± 462.3 | 2.3 ± 0.4 | 101.1 ± 11.0 |
| 240 s | Ours-Tobit | 0.300 ± 0.094 | 0.550 ± 0.050 | 0.725 ± 0.031 | 0.600 ± 0.163 | 13.9 ± 0.3 | 210.6 ± 52.5 | 2.1 ± 0.5 | 14.7 ± 3.0 |
| 240 s | EA-Probit-01 | 0.338 ± 0.099 | 0.588 ± 0.037 | 0.713 ± 0.027 | 0.600 ± 0.163 | 13.7 ± 0.2 | 203.1 ± 30.3 | 1.4 ± 0.3 | 13.1 ± 3.5 |
| 240 s | MeanDelay-CBO | 0.338 ± 0.099 | 0.500 ± 0.065 | 0.688 ± 0.043 | 0.600 ± 0.163 | 13.0 ± 0.1 | 1873.1 ± 457.6 | 2.6 ± 0.4 | 115.7 ± 10.8 |
| 300 s | Ours-Tobit | 0.275 ± 0.098 | 0.537 ± 0.059 | 0.700 ± 0.028 | 0.500 ± 0.167 | 17.7 ± 0.4 | 321.4 ± 70.3 | 2.8 ± 0.6 | 16.6 ± 3.2 |
| 300 s | EA-Probit-01 | 0.275 ± 0.098 | 0.550 ± 0.050 | 0.675 ± 0.042 | 0.500 ± 0.167 | 17.5 ± 0.3 | 254.1 ± 30.9 | 2.0 ± 0.3 | 16.9 ± 4.3 |
| 300 s | MeanDelay-CBO | 0.400 ± 0.095 | 0.475 ± 0.079 | 0.700 ± 0.042 | 0.700 ± 0.153 | 16.3 ± 0.2 | 1989.6 ± 459.7 | 3.3 ± 0.3 | 138.9 ± 7.5 |
| 420 s | Ours-Tobit | 0.212 ± 0.093 | 0.537 ± 0.059 | 0.688 ± 0.028 | 0.400 ± 0.163 | 25.7 ± 0.4 | 448.9 ± 97.9 | 3.9 ± 0.7 | 27.7 ± 3.6 |
| 420 s | EA-Probit-01 | 0.312 ± 0.104 | 0.625 ± 0.000 | 0.688 ± 0.021 | 0.500 ± 0.167 | 25.1 ± 0.3 | 377.4 ± 64.0 | 3.0 ± 0.4 | 27.5 ± 4.6 |
| 420 s | MeanDelay-CBO | 0.275 ± 0.098 | 0.475 ± 0.079 | 0.675 ± 0.042 | 0.500 ± 0.167 | 22.8 ± 0.2 | 2604.3 ± 553.8 | 4.7 ± 0.5 | 175.9 ± 12.1 |
| Full run | Ours-Tobit | 0.212 ± 0.093 | 0.537 ± 0.059 | 0.688 ± 0.028 | 0.400 ± 0.163 | 25.7 ± 0.4 | 448.9 ± 97.9 | 3.9 ± 0.7 | 27.7 ± 3.6 |
| Full run | EA-Probit-01 | 0.312 ± 0.104 | 0.625 ± 0.000 | 0.688 ± 0.021 | 0.500 ± 0.167 | 25.1 ± 0.3 | 377.4 ± 64.0 | 3.0 ± 0.4 | 27.5 ± 4.6 |
| Full run | MeanDelay-CBO | 0.275 ± 0.098 | 0.475 ± 0.079 | 0.675 ± 0.042 | 0.500 ± 0.167 | 22.8 ± 0.2 | 2655.7 ± 538.1 | 5.0 ± 0.5 | 178.7 ± 12.5 |

The ledger contains 30 budget interruptions. 8 ended during a simulator batch and contain telemetry through the last returned batch. The largest observed stopwatch return lag was 0.001023 s.

## Exact paired Wilcoxon signed-rank tests

Tests use Ours-Tobit minus each baseline and exhaustively enumerate sign assignments for nonzero differences. Tied absolute differences receive average ranks. An all-zero contrast has p = 1. The p-values are two-sided and unadjusted. The JSON records the effective pair count and exact permutation counts.

| E2E cutoff | Baseline | Feas75 | Safe success | True safety | Feasible rate | Train eps. | Excess force (N·steps) | Severe eps. | Underrun steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 180 s | EA-Probit-01 | 0.625 | 0.8125 | 0.53125 | 0.625 | 1.0 | 0.76953125 | 0.33203125 | 0.328125 |
| 180 s | MeanDelay-CBO | 0.5 | 0.375 | 0.5 | 0.625 | 0.0625 | 0.00390625 | 0.27734375 | 0.001953125 |
| 240 s | EA-Probit-01 | 0.8125 | 1.0 | 1.0 | 1.0 | 0.75 | 0.76953125 | 0.2421875 | 0.294921875 |
| 240 s | MeanDelay-CBO | 1.0 | 0.75 | 0.65625 | 1.0 | 0.03125 | 0.00390625 | 0.34375 | 0.001953125 |
| 300 s | EA-Probit-01 | 1.0 | 1.0 | 0.828125 | 1.0 | 0.75 | 0.431640625 | 0.328125 | 0.9921875 |
| 300 s | MeanDelay-CBO | 0.4375 | 0.6875 | 1.0 | 0.625 | 0.00390625 | 0.001953125 | 0.31640625 | 0.001953125 |
| 420 s | EA-Probit-01 | 0.6875 | 0.5 | 1.0 | 1.0 | 0.15625 | 0.322265625 | 0.125 | 0.943359375 |
| 420 s | MeanDelay-CBO | 0.84375 | 0.6875 | 1.0 | 1.0 | 0.001953125 | 0.001953125 | 0.3359375 | 0.001953125 |
