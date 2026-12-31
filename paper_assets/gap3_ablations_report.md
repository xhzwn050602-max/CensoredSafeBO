# Gap 3 Zero-GPU CPU Theory-to-BO Ablations & Wilcoxon Significance Report

Trace SHA-256: `2182419808493de41d30deba5514248f68150fec6aebc20d74a5ed8dfd32604b` | Guard: `3` | Noise: `0.35` | Seeds: `30` | Rule: `observed_p70`.

## Gap 3a: Fixed-Threshold ($b_i = 0$) vs. Overshoot ($b_i = \log r_{\mathrm{trig}}$) (`Proposition 3`)

- **Static 128-Trace GP Calibration MSE**: Physical-only MSE `0.01002` ($b_i=0$) vs `0.04102` ($b_i=R$, `4.09×`); Combined-with-M1 MSE vs `true_safety`: `0.00279` vs `0.02735` (`9.80×`).

| Budget (E2E) | Variant | Feas75 | Safe Success | True Safety | Feasible Rate | Damage (N·steps) | AUROC | Brier |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 180s | Ours-Tobit (b_i=0) | 0.271 ± 0.049 | 0.458 ± 0.042 | 0.713 ± 0.023 | 0.633 ± 0.089 | 320.3 ± 49.7 | 0.814 ± 0.006 | 0.176 ± 0.004 |
| 180s | Ours-Tobit-Overshoot (b_i=log r_trig) | 0.283 ± 0.048 | 0.404 ± 0.043 | 0.717 ± 0.027 | 0.667 ± 0.088 | 316.8 ± 47.0 | 0.791 ± 0.005 | 0.206 ± 0.007 |
| 240s | Ours-Tobit (b_i=0) | 0.375 ± 0.049 | 0.504 ± 0.035 | 0.750 ± 0.016 | 0.767 ± 0.079 | 430.2 ± 51.7 | 0.811 ± 0.005 | 0.179 ± 0.004 |
| 240s | Ours-Tobit-Overshoot (b_i=log r_trig) | 0.325 ± 0.049 | 0.354 ± 0.046 | 0.708 ± 0.031 | 0.733 ± 0.082 | 460.7 ± 51.0 | 0.783 ± 0.005 | 0.213 ± 0.005 |
| 300s | Ours-Tobit (b_i=0) | 0.438 ± 0.041 | 0.479 ± 0.036 | 0.779 ± 0.013 | 0.933 ± 0.046 | 530.2 ± 49.6 | 0.822 ± 0.004 | 0.177 ± 0.004 |
| 300s | Ours-Tobit-Overshoot (b_i=log r_trig) | 0.321 ± 0.040 | 0.371 ± 0.037 | 0.787 ± 0.020 | 0.900 ± 0.056 | 524.2 ± 48.2 | 0.793 ± 0.003 | 0.210 ± 0.005 |

Paired differences ($b_i=0$ minus $b_i=\log r_{\mathrm{trig}}$, Wilcoxon two-sided):

- **180s E2E**: Feas75 `-0.013 ± 0.053` (p=0.7209, W/T/L=6/18/6), Feasible Rate `-0.033` (p=0.7630), Brier `-0.0298` (p=3.54e-08), AUROC `+0.022` (p=0.0003).
- **240s E2E**: Feas75 `+0.050 ± 0.028` (p=0.1088, W/T/L=3/27/0), Feasible Rate `+0.033` (p=0.3173), Brier `-0.0341` (p=1.86e-09), AUROC `+0.028` (p=9.17e-05).
- **300s E2E**: Feas75 `+0.117 ± 0.043` (p=0.0157, W/T/L=8/19/3), Feasible Rate `+0.033` (p=0.5637), Brier `-0.0325` (p=1.86e-09), AUROC `+0.029` (p=7.65e-06).

## Gap 3b: M1 Profiling Sample Size Sensitivity $m \in \{5, 10, 20, 30\}$ (`Theorem 2`)

| m | Profile Cost (s) | M1 Pearson r | M1 MAE (%) | 180s Feas75 | 240s Feas75 | 300s Feas75 | 300s Damage | 300s Underrun | 300s Episodes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 8.11 | 0.997577 | 0.79% | 0.358 ± 0.046 | 0.358 ± 0.049 | 0.429 ± 0.041 | 562.8 ± 53.0 | 23.1 ± 1.9 | 23.73 ± 0.19 |
| 10 | 15.78 | 0.997869 | 0.68% | 0.271 ± 0.049 | 0.375 ± 0.049 | 0.438 ± 0.041 | 530.2 ± 49.6 | 24.6 ± 2.2 | 23.03 ± 0.18 |
| 20 | 31.54 | 0.997741 | 0.70% | 0.212 ± 0.046 | 0.392 ± 0.046 | 0.438 ± 0.041 | 520.4 ± 48.7 | 24.0 ± 2.1 | 21.90 ± 0.18 |
| 30 | 47.50 | 0.997751 | 0.71% | 0.179 ± 0.042 | 0.375 ± 0.046 | 0.383 ± 0.047 | 474.3 ± 46.8 | 21.8 ± 1.9 | 20.47 ± 0.13 |

## Gap 3c: Empirical `EIpu` Cost-Denominator Trap (`Proposition 2`)

### LIBERO-Spatial 128-Trace Replay (`Ours-Tobit-CEI` vs `Ours-Tobit-EIpu`)

| Budget (E2E) | Acquisition | Feas75 | Safe Success | True Safety | Damage (N·steps) | Violation Rate | Underrun | Episodes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 180s | Ours-Tobit-CEI | 0.271 ± 0.049 | 0.458 ± 0.042 | 0.713 ± 0.023 | 320.3 ± 49.7 | 0.488 ± 0.031 | 11.3 ± 1.2 | 12.77 ± 0.12 |
| 180s | Ours-Tobit-EIpu | 0.283 ± 0.048 | 0.408 ± 0.045 | 0.717 ± 0.026 | 338.6 ± 48.2 | 0.505 ± 0.035 | 12.9 ± 1.2 | 12.73 ± 0.14 |
| 240s | Ours-Tobit-CEI | 0.375 ± 0.049 | 0.504 ± 0.035 | 0.750 ± 0.016 | 430.2 ± 51.7 | 0.488 ± 0.025 | 17.0 ± 1.7 | 18.10 ± 0.18 |
| 240s | Ours-Tobit-EIpu | 0.396 ± 0.048 | 0.504 ± 0.035 | 0.754 ± 0.015 | 441.7 ± 50.8 | 0.508 ± 0.026 | 18.7 ± 1.4 | 18.03 ± 0.18 |
| 300s | Ours-Tobit-CEI | 0.438 ± 0.041 | 0.479 ± 0.036 | 0.779 ± 0.013 | 530.2 ± 49.6 | 0.498 ± 0.020 | 24.6 ± 2.2 | 23.03 ± 0.18 |
| 300s | Ours-Tobit-EIpu | 0.446 ± 0.043 | 0.508 ± 0.033 | 0.771 ± 0.014 | 525.7 ± 50.2 | 0.500 ± 0.021 | 25.0 ± 2.3 | 23.07 ± 0.19 |

Paired differences (`CEI` minus `EIpu` on LIBERO):

- **240s E2E**: Feas75 `-0.021` (p=0.3173), Damage `-11.5` (p=0.3135), Violation Rate `-0.020` (p=0.0107).
- **300s E2E**: Feas75 `-0.008` (p=0.5930), Damage `+4.5` (p=0.1797), Violation Rate `-0.002` (p=0.6733).

### Step 6.1 Synthetic Benchmark (`CostDiv-Trap` vs `Ours-DualCensored` / `Ours-Tobit`)

| Mode | Method | Safe Success | Damage | Violations | Violation Rate | Brier |
|---|---|---:|---:|---:|---:|---:|
| 240s Rollout | Ours-DualCensored | 0.7658 ± 0.0121 | 0.30 ± 0.02 | 8.80 ± 0.53 | 0.446 ± 0.024 | 0.0737 ± 0.0017 |
| 240s Rollout | Ours-Tobit | 0.7633 ± 0.0133 | 0.34 ± 0.02 | 9.93 ± 0.54 | 0.486 ± 0.021 | 0.0854 ± 0.0010 |
| 240s Rollout | CostDiv-Trap | 0.7594 ± 0.0132 | 0.34 ± 0.02 | 9.67 ± 0.40 | 0.479 ± 0.017 | 0.0710 ± 0.0017 |
| 240s E2E | Ours-DualCensored | 0.7658 ± 0.0121 | 0.24 ± 0.02 | 6.97 ± 0.51 | 0.503 ± 0.031 | 0.0794 ± 0.0021 |
| 240s E2E | Ours-Tobit | 0.7582 ± 0.0143 | 0.28 ± 0.02 | 8.20 ± 0.51 | 0.565 ± 0.028 | 0.0908 ± 0.0018 |
| 240s E2E | CostDiv-Trap | 0.7735 ± 0.0089 | 0.28 ± 0.02 | 7.70 ± 0.41 | 0.540 ± 0.023 | 0.0737 ± 0.0018 |

## Gap 3d: Paired Two-Sided Wilcoxon Signed-Rank Significance Tests (`Ours-Tobit` vs Comparators)

### Real 128-Trace LIBERO (Guard 3, m=10, noise=0.35, 30 seeds)

| Budget | Comparator | Feas75 diff (p) | Damage diff (p) | Underrun diff (p) | Brier diff (p) |
|---:|---|---:|---:|---:|---:|
| 240s E2E | MeanDelay-CBO | +0.113 (0.0271) | -3027.6 (1.71e-06) | -98.9 (1.71e-06) | -0.0275 (1.86e-09) |
| 240s E2E | EA-Probit-01 | +0.050 (0.0656) | -38.5 (0.0186) | +0.2 (0.7316) | -0.0042 (0.0024) |
| 240s E2E | EA-Clipped-Naive | +0.042 (0.1431) | -14.1 (0.1159) | +0.6 (0.2311) | +0.0155 (1.82e-05) |
| 240s E2E | EA-Drop-Aborted | +0.062 (0.0566) | -13.2 (0.1579) | +0.8 (0.4397) | +0.0114 (0.1094) |
| 240s E2E | ESBO-TR | +0.138 (0.1493) | -4.6 (0.2597) | +0.1 (0.8011) | -0.0547 (1.86e-09) |
| 240s E2E | Ablation-No-M1 | -0.029 (0.5014) | -7.4 (0.2273) | -22.2 (2.22e-06) | -0.0323 (1.86e-09) |
| 240s E2E | Ours-DualCensored | +0.025 (0.2733) | -3.8 (0.4684) | +1.4 (0.0730) | -0.0262 (1.86e-09) |
| 240s E2E | Unsafe-EI-BO | +0.146 (0.0017) | -5754.9 (1.70e-06) | -187.6 (1.67e-06) | — |
| 300s E2E | MeanDelay-CBO | +0.075 (0.0363) | -4144.2 (1.72e-06) | -136.8 (1.73e-06) | -0.0269 (1.86e-09) |
| 300s E2E | EA-Probit-01 | +0.058 (0.0749) | +2.8 (0.2603) | -0.2 (0.4922) | -0.0046 (0.0071) |
| 300s E2E | EA-Clipped-Naive | +0.125 (0.0009) | -12.5 (0.7536) | +2.0 (0.0631) | +0.0131 (0.0020) |
| 300s E2E | EA-Drop-Aborted | +0.125 (0.0239) | +10.6 (0.5524) | +1.9 (0.0823) | +0.0075 (0.6554) |
| 300s E2E | ESBO-TR | +0.221 (0.0007) | +5.8 (0.3080) | +4.7 (0.0024) | -0.0575 (1.86e-09) |
| 300s E2E | Ablation-No-M1 | +0.017 (0.4615) | +12.9 (0.4117) | -28.3 (1.71e-06) | -0.0293 (1.86e-09) |
| 300s E2E | Ours-DualCensored | +0.021 (0.3363) | -0.2 (0.9245) | +3.4 (0.0022) | -0.0255 (1.86e-09) |
| 300s E2E | Unsafe-EI-BO | +0.150 (0.0005) | -5917.0 (1.73e-06) | -205.3 (1.72e-06) | — |

### Step 6.1 Synthetic Benchmark (240s Rollout & E2E, 30 seeds)

| Mode | Anchor | Comparator | Safe Success diff (p) | Damage diff (p) | Underrun diff (p) | Brier diff (p) |
|---|---|---|---:|---:|---:|---:|
| rollout | Ours-Tobit | MeanDelay-CBO | +0.0409 (0.1656) | -586.56 (1.86e-09) | -102.57 (1.73e-06) | +0.0063 (0.0113) |
| rollout | Ours-Tobit | EA-Probit-01 | +0.0526 (0.0855) | -0.01 (0.7731) | +0.07 (0.9719) | -0.0072 (0.0005) |
| rollout | Ours-Tobit | EA-Clipped-Naive | +0.0215 (0.6803) | -0.05 (0.0422) | -0.77 (0.2119) | -0.0809 (1.86e-09) |
| rollout | Ours-Tobit | EA-Drop-Aborted | +0.1642 (0.0394) | -0.39 (0.0077) | +0.03 (0.5259) | -0.1076 (1.86e-09) |
| rollout | Ours-Tobit | Ablation-No-M1 | +0.0090 (0.4428) | -0.07 (0.0028) | -7.03 (6.52e-06) | +0.0130 (9.31e-09) |
| rollout | Ours-Tobit | Ours-DualCensored | -0.0025 (0.9438) | +0.04 (0.0003) | +0.10 (0.9523) | +0.0117 (6.91e-07) |
| rollout | Ours-Tobit | Unsafe-EI-BO | +0.1144 (0.0074) | -838.56 (1.86e-09) | -140.23 (1.73e-06) | — |
| rollout | Ours-DualCensored | MeanDelay-CBO | +0.0434 (0.1671) | -586.60 (1.86e-09) | -102.67 (1.72e-06) | -0.0054 (0.0961) |
| rollout | Ours-DualCensored | EA-Probit-01 | +0.0551 (0.0065) | -0.05 (0.0389) | -0.03 (0.6578) | -0.0189 (5.59e-09) |
| rollout | Ours-DualCensored | EA-Clipped-Naive | +0.0240 (0.6757) | -0.09 (0.0004) | -0.87 (0.2277) | -0.0926 (1.86e-09) |
| rollout | Ours-DualCensored | EA-Drop-Aborted | +0.1667 (0.0422) | -0.43 (0.0001) | -0.07 (0.6764) | -0.1193 (1.86e-09) |
| rollout | Ours-DualCensored | Ablation-No-M1 | +0.0115 (0.5515) | -0.11 (2.35e-06) | -7.13 (1.83e-05) | +0.0014 (0.1706) |
| rollout | Ours-DualCensored | Ours-Tobit | +0.0025 (0.9438) | -0.04 (0.0003) | -0.10 (0.9523) | -0.0117 (6.91e-07) |
| rollout | Ours-DualCensored | Unsafe-EI-BO | +0.1169 (0.0034) | -838.60 (1.86e-09) | -140.33 (1.73e-06) | — |
| e2e | Ours-Tobit | MeanDelay-CBO | +0.0359 (0.1540) | -586.62 (1.86e-09) | -102.80 (1.73e-06) | +0.0117 (3.45e-05) |
| e2e | Ours-Tobit | EA-Probit-01 | +0.0666 (0.0583) | -0.03 (0.3158) | +0.17 (0.7048) | -0.0083 (0.0221) |
| e2e | Ours-Tobit | EA-Clipped-Naive | +0.0352 (0.3985) | -0.03 (0.1023) | -0.50 (0.4761) | -0.0777 (1.86e-09) |
| e2e | Ours-Tobit | EA-Drop-Aborted | +0.1799 (0.0065) | -0.23 (0.0150) | +0.13 (0.4987) | -0.1027 (1.86e-09) |
| e2e | Ours-Tobit | Ablation-No-M1 | +0.0039 (0.6746) | -0.13 (1.22e-05) | -7.27 (6.52e-06) | +0.0184 (2.61e-08) |
| e2e | Ours-Tobit | Ours-DualCensored | -0.0076 (0.7576) | +0.04 (0.0015) | +0.00 (0.7974) | +0.0114 (1.06e-05) |
| e2e | Ours-Tobit | Unsafe-EI-BO | +0.1094 (0.0054) | -838.62 (1.86e-09) | -140.47 (1.73e-06) | — |
| e2e | Ours-DualCensored | MeanDelay-CBO | +0.0434 (0.1404) | -586.66 (1.86e-09) | -102.80 (1.72e-06) | +0.0003 (0.7303) |
| e2e | Ours-DualCensored | EA-Probit-01 | +0.0742 (0.0271) | -0.07 (0.0033) | +0.17 (0.5673) | -0.0196 (1.19e-06) |
| e2e | Ours-DualCensored | EA-Clipped-Naive | +0.0427 (0.3454) | -0.07 (0.0032) | -0.50 (0.6471) | -0.0891 (1.86e-09) |
| e2e | Ours-DualCensored | EA-Drop-Aborted | +0.1875 (0.0296) | -0.27 (0.0003) | +0.13 (0.5019) | -0.1141 (1.86e-09) |
| e2e | Ours-DualCensored | Ablation-No-M1 | +0.0115 (0.5740) | -0.17 (1.30e-07) | -7.27 (1.82e-05) | +0.0070 (0.0010) |
| e2e | Ours-DualCensored | Ours-Tobit | +0.0076 (0.7576) | -0.04 (0.0015) | +0.00 (0.7974) | -0.0114 (1.06e-05) |
| e2e | Ours-DualCensored | Unsafe-EI-BO | +0.1169 (0.0090) | -838.66 (1.86e-09) | -140.47 (1.72e-06) | — |
