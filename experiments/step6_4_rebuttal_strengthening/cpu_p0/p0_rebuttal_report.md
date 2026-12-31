# P0 zero-GPU rebuttal results

Each table uses 30 paired seeds (0–29), with the same seeded scenario permutation per cell. Each seed visits a frozen scenario at most once per cell. E2E budgets debit profiling and replayed episode wall time, including 1.5 s recovery after early abort. BO compute is measured separately to preserve the archived E2E convention.

Feas75 is safe success gated by full-trace cell safety ≥ 0.75. True Safety and Safe Succ. are full-trace frequencies for the recommended cell. Damage is cumulative excess-force N·steps. Underrun counts steady missed steps. Brier scores full-trace binary safety labels. All policy metrics are means ± standard error. Pearson r and MAE use mean underrun per cell. The JSON also includes trace-level correlations and errors.

SmolVLA Guard 3 and OpenVLA-OFT transferred Guard 3 use force 50 N, jerk 55 m/s³, and final underrun 10%. The calibrated L1-Jerk variant uses jerk 80 m/s³ and final underrun 15%. OpenVLA uses the 64-trace JIT-causal ledger and its archived renewal predictor.

All 93 frozen input SHA-256 values matched before and after. All nine guard/budget checkpoints matched archived Ours-Tobit. SmolVLA and transferred OpenVLA also matched the available per-seed checkpoints.

| Guard setting | E2E (s) | Feas75 | Damage | Underrun |
| --- | --- | --- | --- | --- |
| SmolVLA / Guard 3 | 180 | 0.270833 | 320.324 | 11.333333 |
| SmolVLA / Guard 3 | 240 | 0.375 | 430.19153 | 16.966667 |
| SmolVLA / Guard 3 | 300 | 0.4375 | 530.19858 | 24.6 |
| OpenVLA-OFT / Transferred Guard 3 | 180 | 0 | 0 | 30.233333 |
| OpenVLA-OFT / Transferred Guard 3 | 240 | 0 | 0 | 42.9 |
| OpenVLA-OFT / Transferred Guard 3 | 300 | 0 | 0 | 55.133333 |
| OpenVLA-OFT / Calibrated L1-Jerk | 180 | 0.75 | 0 | 61.433333 |
| OpenVLA-OFT / Calibrated L1-Jerk | 240 | 0.75 | 0 | 79.133333 |
| OpenVLA-OFT / Calibrated L1-Jerk | 300 | 0.75 | 0 | 106.6 |

## Findings

- **SmolVLA / Guard 3** had cell underrun MAE 0.684 pp with the known burst profile and 2.122 pp from idle samples. Feas75 (burst-aware, blind, pure M2, adaptive idle) was 0.438, 0.421, 0.400, 0.438 at 15% and 0.471, 0.421, 0.392, 0.421 at 30%. The corresponding 30% underrun totals were 28.3, 29.0, 61.5, 27.3. Adaptive idle switched at least one cell in 8/30 heavy-shift runs.
- **OpenVLA-OFT / Transferred Guard 3** had cell underrun MAE 2.487 pp with the known burst profile and 8.423 pp from idle samples. Feas75 (burst-aware, blind, pure M2, adaptive idle) was 0.000, 0.000, 0.000, 0.000 at 15% and 0.000, 0.000, 0.000, 0.000 at 30%. The corresponding 30% underrun totals were 64.7, 62.7, 71.2, 62.9. Adaptive idle switched at least one cell in 30/30 heavy-shift runs.
- **OpenVLA-OFT / Calibrated L1-Jerk** had cell underrun MAE 2.487 pp with the known burst profile and 8.423 pp from idle samples. Feas75 (burst-aware, blind, pure M2, adaptive idle) was 0.750, 0.750, 0.750, 0.750 at 15% and 0.333, 0.242, 0.308, 0.300 at 30%. The corresponding 30% underrun totals were 124.2, 119.5, 138.8, 124.5. Adaptive idle switched at least one cell in 30/30 heavy-shift runs.
- **SmolVLA / Guard 3** certified 8, 6, 4, 4 of 16 cells at the four increasing DRO radii. M1-Wasserstein-DRO eps=0.15 reached Feas75 0.583, among the added baselines with the highest score.
- **OpenVLA-OFT / Transferred Guard 3** certified 4, 4, 4, 4 of 16 cells at the four increasing DRO radii. M1-Wasserstein-DRO eps=0.15 reached Feas75 0.000, among the added baselines with the highest score.
- **OpenVLA-OFT / Calibrated L1-Jerk** certified 4, 4, 4, 4 of 16 cells at the four increasing DRO radii. M1-Wasserstein-DRO eps=0.15 reached Feas75 0.750, among the added baselines with the highest score.
- **No-M1 CEI** reduced underrun by 3.07 steps at 180 s (p = 0.0355987548828125). CEI minus EIpu at 300 s gave Damage -1.571 (p = 1.0), Underrun -0.5 (p = 0.2109375), Viol. Rate -0.001101 (p = 0.9921875), Feas75 -0.01667 (p = 1.0).
- **Fixed ARD** gave Feas75 0.438–0.479 across the four scales.

## 1. M1 leakage audit and shift

Archived SmolVLA load_profile reads the 0.15 burst probability and reweights measured base delays and their precomputed +200 ms counterparts by 0.85 and 0.15. JIT-causal OpenVLA constructs the same mixture from its measured pass times. This is the known-SLA reference.

B and the idle D profile are the same run. The estimator receives the first 10 unburst delays per knob. For C and light D, the environment samples base latencies with replacement and adds independent Bernoulli stalls for each seed and knob. The predictor receives only the resulting delay values with equal weight. OpenVLA has 10 measured base latencies per knob, so the m=20 profile simulates additional observations from that finite pool. The budget charges sampled pass time and stalls, plus the archived OpenVLA session overhead where applicable.

Adaptive M1+M2 updates cell timing probabilities with a beta prior and observed timing outcomes. It omits physical aborts from that update, then switches cells to the combined physical/timing Tobit posterior after a prespecified one-sided binomial contradiction check. Pure M2 fits combined risk.

The synthetic 30% shift adds conditional Bernoulli bursts to archived nonburst calls and reconstructs queue timing. All methods share a shifted ledger within each seed. Extra calls needed to reach the frozen horizon resample base latencies from their trace. Scoring uses shifted timing labels and recorded physical trajectories, success events, and elapsed step clocks.

### SmolVLA / Guard 3 · Frozen 15% deployment · 300 s

| Regime | Pearson r | MAE (pp) | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Timing aborts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.997869 ± 0.000000 | 0.6835 ± 0.0000 | 0.438 ± 0.041 | 0.479 ± 0.036 | 0.779 ± 0.013 | 530.2 ± 49.6 | 24.6 ± 2.2 | 0.1774 ± 0.0041 | 1.467 ± 0.234 |
| B Burst-blind m=10 | 0.989397 ± 0.000000 | 2.1220 ± 0.0000 | 0.421 ± 0.042 | 0.463 ± 0.037 | 0.779 ± 0.013 | 532.5 ± 51.2 | 24.5 ± 2.1 | 0.1815 ± 0.0037 | 1.433 ± 0.233 |
| C Empirical bootstrap m=10 | 0.992684 ± 0.000792 | 1.3519 ± 0.0654 | 0.471 ± 0.039 | 0.492 ± 0.035 | 0.779 ± 0.012 | 527.1 ± 49.2 | 22.2 ± 1.8 | 0.1768 ± 0.0042 | 1.200 ± 0.188 |
| C Empirical bootstrap m=20 | 0.995051 ± 0.000484 | 1.1424 ± 0.0509 | 0.463 ± 0.038 | 0.483 ± 0.035 | 0.787 ± 0.012 | 519.5 ± 49.4 | 21.9 ± 1.8 | 0.1792 ± 0.0040 | 1.167 ± 0.186 |
| D Light-load m=10 | 0.990582 ± 0.000662 | 1.7885 ± 0.0553 | 0.450 ± 0.041 | 0.492 ± 0.035 | 0.775 ± 0.013 | 529.3 ± 50.9 | 24.4 ± 2.1 | 0.1794 ± 0.0039 | 1.433 ± 0.238 |
| D Pure M2 (combined Tobit) | — | — | 0.400 ± 0.050 | 0.525 ± 0.034 | 0.742 ± 0.013 | 518.1 ± 59.3 | 53.5 ± 3.1 | 0.1915 ± 0.0037 | 3.367 ± 0.212 |
| D Adaptive M1+M2 (idle) | 0.989397 ± 0.000000 | 2.1220 ± 0.0000 | 0.438 ± 0.041 | 0.479 ± 0.036 | 0.779 ± 0.013 | 535.7 ± 50.9 | 23.7 ± 2.1 | 0.1786 ± 0.0039 | 1.333 ± 0.216 |
| D Adaptive M1+M2 (light) | 0.990582 ± 0.000662 | 1.7885 ± 0.0553 | 0.450 ± 0.041 | 0.492 ± 0.035 | 0.775 ± 0.013 | 532.5 ± 50.6 | 23.7 ± 2.1 | 0.1778 ± 0.0041 | 1.367 ± 0.222 |

### OpenVLA-OFT / Transferred Guard 3 · Frozen 15% deployment · 300 s

| Regime | Pearson r | MAE (pp) | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Timing aborts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.975134 ± 0.000000 | 2.4874 ± 0.0000 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.0 ± 0.0 | 55.1 ± 1.4 | 0.0732 ± 0.0007 | 6.133 ± 0.600 |
| B Burst-blind m=10 | 0.950733 ± 0.000000 | 8.4230 ± 0.0000 | 0.000 ± 0.000 | 0.142 ± 0.023 | 0.142 ± 0.023 | 0.0 ± 0.0 | 57.6 ± 0.9 | 0.0906 ± 0.0035 | 7.667 ± 0.656 |
| C Empirical bootstrap m=10 | 0.925594 ± 0.006563 | 4.5230 ± 0.2750 | 0.000 ± 0.000 | 0.217 ± 0.016 | 0.217 ± 0.016 | 0.0 ± 0.0 | 57.6 ± 0.8 | 0.0779 ± 0.0018 | 6.367 ± 0.568 |
| C Empirical bootstrap m=20 | 0.949286 ± 0.003176 | 3.6218 ± 0.1772 | 0.000 ± 0.000 | 0.242 ± 0.008 | 0.242 ± 0.008 | 0.0 ± 0.0 | 54.3 ± 0.8 | 0.0762 ± 0.0018 | 5.933 ± 0.525 |
| D Light-load m=10 | 0.938040 ± 0.004144 | 6.8325 ± 0.2703 | 0.000 ± 0.000 | 0.167 ± 0.022 | 0.167 ± 0.022 | 0.0 ± 0.0 | 58.0 ± 0.9 | 0.0874 ± 0.0033 | 7.067 ± 0.569 |
| D Pure M2 (combined Tobit) | — | — | 0.000 ± 0.000 | 0.217 ± 0.016 | 0.217 ± 0.016 | 0.0 ± 0.0 | 63.7 ± 1.3 | 0.0853 ± 0.0019 | 10.667 ± 0.702 |
| D Adaptive M1+M2 (idle) | 0.950733 ± 0.000000 | 8.4230 ± 0.0000 | 0.000 ± 0.000 | 0.200 ± 0.019 | 0.200 ± 0.019 | 0.0 ± 0.0 | 58.5 ± 1.0 | 0.0870 ± 0.0030 | 7.633 ± 0.810 |
| D Adaptive M1+M2 (light) | 0.938040 ± 0.004144 | 6.8325 ± 0.2703 | 0.000 ± 0.000 | 0.225 ± 0.014 | 0.225 ± 0.014 | 0.0 ± 0.0 | 57.5 ± 1.1 | 0.0831 ± 0.0026 | 6.800 ± 0.669 |

### OpenVLA-OFT / Calibrated L1-Jerk · Frozen 15% deployment · 300 s

| Regime | Pearson r | MAE (pp) | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Timing aborts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.975134 ± 0.000000 | 2.4874 ± 0.0000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.792 ± 0.017 | 0.0 ± 0.0 | 106.6 ± 2.9 | 0.1907 ± 0.0051 | 5.700 ± 0.629 |
| B Burst-blind m=10 | 0.950733 ± 0.000000 | 8.4230 ± 0.0000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.858 ± 0.023 | 0.0 ± 0.0 | 102.3 ± 3.1 | 0.2205 ± 0.0067 | 7.500 ± 0.904 |
| C Empirical bootstrap m=10 | 0.925594 ± 0.006563 | 4.5230 ± 0.2750 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.825 ± 0.021 | 0.0 ± 0.0 | 106.4 ± 2.8 | 0.2089 ± 0.0066 | 5.867 ± 0.722 |
| C Empirical bootstrap m=20 | 0.949286 ± 0.003176 | 3.6218 ± 0.1772 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.808 ± 0.020 | 0.0 ± 0.0 | 100.8 ± 2.4 | 0.2035 ± 0.0064 | 5.633 ± 0.646 |
| D Light-load m=10 | 0.938040 ± 0.004144 | 6.8325 ± 0.2703 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.850 ± 0.023 | 0.0 ± 0.0 | 105.4 ± 3.1 | 0.2091 ± 0.0067 | 6.967 ± 0.787 |
| D Pure M2 (combined Tobit) | — | — | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.0 ± 0.0 | 117.5 ± 2.8 | 0.2255 ± 0.0052 | 7.133 ± 0.639 |
| D Adaptive M1+M2 (idle) | 0.950733 ± 0.000000 | 8.4230 ± 0.0000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.775 ± 0.014 | 0.0 ± 0.0 | 104.1 ± 2.7 | 0.2154 ± 0.0064 | 6.267 ± 0.612 |
| D Adaptive M1+M2 (light) | 0.938040 ± 0.004144 | 6.8325 ± 0.2703 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.767 ± 0.012 | 0.0 ± 0.0 | 105.5 ± 2.7 | 0.2098 ± 0.0064 | 6.167 ± 0.599 |

### SmolVLA / Guard 3 · Synthetic 30% deployment · 300 s

| Regime | Pearson r | MAE (pp) | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Timing aborts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.991091 ± 0.000432 | 1.9284 ± 0.0290 | 0.471 ± 0.039 | 0.492 ± 0.035 | 0.779 ± 0.012 | 525.8 ± 50.5 | 28.3 ± 2.0 | 0.1700 ± 0.0034 | 1.367 ± 0.182 |
| B Burst-blind m=10 | 0.975384 ± 0.000770 | 3.4383 ± 0.0291 | 0.421 ± 0.045 | 0.483 ± 0.038 | 0.762 ± 0.012 | 493.9 ± 50.2 | 29.0 ± 1.9 | 0.1769 ± 0.0031 | 1.500 ± 0.184 |
| C Empirical bootstrap m=10 | 0.985375 ± 0.001176 | 2.2566 ± 0.0783 | 0.479 ± 0.039 | 0.500 ± 0.036 | 0.771 ± 0.011 | 512.1 ± 49.3 | 27.0 ± 1.8 | 0.1707 ± 0.0039 | 1.333 ± 0.161 |
| C Empirical bootstrap m=20 | 0.987464 ± 0.001027 | 2.1308 ± 0.0754 | 0.463 ± 0.037 | 0.463 ± 0.037 | 0.787 ± 0.011 | 502.6 ± 49.2 | 25.5 ± 1.8 | 0.1738 ± 0.0038 | 1.167 ± 0.136 |
| D Light-load m=10 | 0.979709 ± 0.001399 | 2.9816 ± 0.0845 | 0.450 ± 0.041 | 0.471 ± 0.038 | 0.775 ± 0.011 | 498.4 ± 49.7 | 28.9 ± 1.9 | 0.1739 ± 0.0033 | 1.467 ± 0.190 |
| D Adaptive M1+M2 (idle) | 0.975384 ± 0.000770 | 3.4383 ± 0.0291 | 0.421 ± 0.045 | 0.483 ± 0.038 | 0.762 ± 0.012 | 507.4 ± 53.7 | 27.3 ± 1.8 | 0.1722 ± 0.0032 | 1.300 ± 0.174 |
| D Adaptive M1+M2 (light) | 0.979709 ± 0.001399 | 2.9816 ± 0.0845 | 0.450 ± 0.041 | 0.471 ± 0.038 | 0.775 ± 0.011 | 513.0 ± 53.6 | 27.2 ± 1.8 | 0.1705 ± 0.0034 | 1.267 ± 0.179 |
| D Pure M2 (combined Tobit) | — | — | 0.392 ± 0.051 | 0.537 ± 0.033 | 0.733 ± 0.013 | 501.7 ± 58.5 | 61.5 ± 2.8 | 0.1864 ± 0.0036 | 3.300 ± 0.226 |

### OpenVLA-OFT / Transferred Guard 3 · Synthetic 30% deployment · 300 s

| Regime | Pearson r | MAE (pp) | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Timing aborts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.961868 ± 0.000917 | 6.3680 ± 0.0347 | 0.000 ± 0.000 | 0.183 ± 0.021 | 0.183 ± 0.021 | 0.0 ± 0.0 | 64.7 ± 1.5 | 0.0548 ± 0.0023 | 10.367 ± 0.360 |
| B Burst-blind m=10 | 0.924142 ± 0.001355 | 12.9915 ± 0.0408 | 0.000 ± 0.000 | 0.117 ± 0.023 | 0.117 ± 0.023 | 0.0 ± 0.0 | 62.7 ± 1.6 | 0.0824 ± 0.0054 | 13.067 ± 0.518 |
| C Empirical bootstrap m=10 | 0.911569 ± 0.007345 | 6.9973 ± 0.3606 | 0.000 ± 0.000 | 0.167 ± 0.022 | 0.167 ± 0.022 | 0.0 ± 0.0 | 64.5 ± 1.4 | 0.0594 ± 0.0031 | 11.133 ± 0.417 |
| C Empirical bootstrap m=20 | 0.935845 ± 0.004085 | 6.4582 ± 0.3187 | 0.000 ± 0.000 | 0.158 ± 0.022 | 0.158 ± 0.022 | 0.0 ± 0.0 | 60.7 ± 1.4 | 0.0576 ± 0.0028 | 10.433 ± 0.373 |
| D Light-load m=10 | 0.914706 ± 0.005060 | 11.0802 ± 0.3113 | 0.000 ± 0.000 | 0.125 ± 0.023 | 0.125 ± 0.023 | 0.0 ± 0.0 | 63.4 ± 1.6 | 0.0731 ± 0.0047 | 12.300 ± 0.494 |
| D Adaptive M1+M2 (idle) | 0.924142 ± 0.001355 | 12.9915 ± 0.0408 | 0.000 ± 0.000 | 0.117 ± 0.023 | 0.117 ± 0.023 | 0.0 ± 0.0 | 62.9 ± 1.7 | 0.0606 ± 0.0030 | 12.567 ± 0.561 |
| D Adaptive M1+M2 (light) | 0.914706 ± 0.005060 | 11.0802 ± 0.3113 | 0.000 ± 0.000 | 0.158 ± 0.022 | 0.158 ± 0.022 | 0.0 ± 0.0 | 63.4 ± 1.7 | 0.0557 ± 0.0024 | 11.600 ± 0.464 |
| D Pure M2 (combined Tobit) | — | — | 0.000 ± 0.000 | 0.158 ± 0.022 | 0.158 ± 0.022 | 0.0 ± 0.0 | 71.2 ± 1.3 | 0.0566 ± 0.0020 | 14.667 ± 0.432 |

### OpenVLA-OFT / Calibrated L1-Jerk · Synthetic 30% deployment · 300 s

| Regime | Pearson r | MAE (pp) | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Timing aborts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.961868 ± 0.000917 | 6.3680 ± 0.0347 | 0.333 ± 0.064 | 0.550 ± 0.030 | 0.600 ± 0.035 | 0.0 ± 0.0 | 124.2 ± 3.7 | 0.1936 ± 0.0045 | 9.767 ± 0.719 |
| B Burst-blind m=10 | 0.924142 ± 0.001355 | 12.9915 ± 0.0408 | 0.242 ± 0.061 | 0.500 ± 0.036 | 0.542 ± 0.042 | 0.0 ± 0.0 | 119.5 ± 4.1 | 0.2256 ± 0.0056 | 10.800 ± 0.810 |
| C Empirical bootstrap m=10 | 0.911569 ± 0.007345 | 6.9973 ± 0.3606 | 0.250 ± 0.062 | 0.525 ± 0.032 | 0.550 ± 0.035 | 0.0 ± 0.0 | 124.8 ± 4.1 | 0.1849 ± 0.0055 | 9.667 ± 0.697 |
| C Empirical bootstrap m=20 | 0.935845 ± 0.004085 | 6.4582 ± 0.3187 | 0.250 ± 0.062 | 0.517 ± 0.034 | 0.542 ± 0.036 | 0.0 ± 0.0 | 119.9 ± 4.0 | 0.1860 ± 0.0056 | 8.967 ± 0.726 |
| D Light-load m=10 | 0.914706 ± 0.005060 | 11.0802 ± 0.3113 | 0.250 ± 0.059 | 0.508 ± 0.033 | 0.558 ± 0.037 | 0.0 ± 0.0 | 122.1 ± 4.3 | 0.2142 ± 0.0051 | 10.733 ± 0.812 |
| D Adaptive M1+M2 (idle) | 0.924142 ± 0.001355 | 12.9915 ± 0.0408 | 0.300 ± 0.065 | 0.550 ± 0.030 | 0.575 ± 0.032 | 0.0 ± 0.0 | 124.5 ± 3.9 | 0.1754 ± 0.0037 | 10.100 ± 0.739 |
| D Adaptive M1+M2 (light) | 0.914706 ± 0.005060 | 11.0802 ± 0.3113 | 0.292 ± 0.067 | 0.567 ± 0.029 | 0.575 ± 0.030 | 0.0 ± 0.0 | 125.2 ± 4.0 | 0.1691 ± 0.0034 | 9.867 ± 0.753 |
| D Pure M2 (combined Tobit) | — | — | 0.308 ± 0.066 | 0.575 ± 0.027 | 0.592 ± 0.028 | 0.0 ± 0.0 | 138.8 ± 3.8 | 0.1463 ± 0.0035 | 11.933 ± 0.705 |

## 2. Missing baselines

DRO uses the burst-aware profile and common observed delay support across the knobs of each backbone. The exact optimizer transports an α-mass submeasure under the W₁ budget using the loss max(d − s, 0)/s and tail mass α = 0.10. We also report Theorem 2(2)'s capped Lipschitz expression. It is an upper bound, with strict inequality possible when transport must cross the zero-loss region. Each BO variant is restricted to cells whose selected CVaR criterion meets the final underrun threshold. Rows marked (bound) use the theorem's expression. An empty feasible set triggers a least-risk singleton fallback.

RoundRobin cycles through arms in seeded order, starting at the replay anchor. The independent-arm bandit uses Beta(1,1) priors and 95th-percentile safety and reward indices for optimistic exploration. Both recommend by empirical safe success among visited arms with empirical safety ≥ 0.70, with a safest-observed fallback. Their Brier scores use beta posterior means.

SafeOpt uses the supplied seeds (22,2) and (8,0.50) and the GP-based expander formulation of Berkenkamp, Krause & Schoellig (2023), following Sui et al. (2015). Separate Matérn-5/2 GPs model safe success and safety outcomes with Gaussian observation noise. The supplied seed is trusted. Other cells enter the safe set at safety LCB ≥ 0.70. Maximizers can improve on the best safe objective LCB. Expanders can certify a new cell after an optimistic hypothetical observation. The largest confidence width across both outputs determines selection within their union. SafeOpt uses full archived episodes. Guarded-SafeOpt uses the named replay guard.

| Guard | Support (steps) | ε (steps) | Empirical feasible / 16 | Exact DRO feasible / 16 | Theorem bound feasible / 16 |
| --- | --- | --- | --- | --- | --- |
| SmolVLA / Guard 3 | [4, 20] | 0.05 | 8 | 8 | 8 |
| SmolVLA / Guard 3 | [4, 20] | 0.15 | 8 | 6 | 4 |
| SmolVLA / Guard 3 | [4, 20] | 0.30 | 8 | 4 | 4 |
| SmolVLA / Guard 3 | [4, 20] | 0.50 | 8 | 4 | 4 |
| OpenVLA-OFT / Transferred Guard 3 | [2, 6] | 0.05 | 5 | 4 | 4 |
| OpenVLA-OFT / Transferred Guard 3 | [2, 6] | 0.15 | 5 | 4 | 4 |
| OpenVLA-OFT / Transferred Guard 3 | [2, 6] | 0.30 | 5 | 4 | 4 |
| OpenVLA-OFT / Transferred Guard 3 | [2, 6] | 0.50 | 5 | 4 | 4 |
| OpenVLA-OFT / Calibrated L1-Jerk | [2, 6] | 0.05 | 5 | 4 | 4 |
| OpenVLA-OFT / Calibrated L1-Jerk | [2, 6] | 0.15 | 5 | 4 | 4 |
| OpenVLA-OFT / Calibrated L1-Jerk | [2, 6] | 0.30 | 5 | 4 | 4 |
| OpenVLA-OFT / Calibrated L1-Jerk | [2, 6] | 0.50 | 5 | 4 | 4 |

| SafeOpt supplied seed | Guard | Frozen full-trace safety |
| --- | --- | --- |
| [22, 2] | SmolVLA / Guard 3 | 0.875 |
| [8, 0.5] | OpenVLA-OFT / Transferred Guard 3 | 0.250 |
| [8, 0.5] | OpenVLA-OFT / Calibrated L1-Jerk | 0.750 |

The supplied OpenVLA seed has frozen safety 0.25 under the transferred guard, below the SafeOpt admission threshold. The SafeOpt run for this guard therefore measures the supplied-seed protocol with a violated known-safe assumption.

### SmolVLA / Guard 3 · 300 s

| Policy | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.438 ± 0.041 | 0.479 ± 0.036 | 0.779 ± 0.013 | 530.2 ± 49.6 | 24.6 ± 2.2 | 0.1774 ± 0.0041 | 23.03 ± 0.18 |
| M1-Wasserstein-DRO eps=0.15 | 0.583 ± 0.023 | 0.583 ± 0.023 | 0.758 ± 0.006 | 426.3 ± 47.7 | 6.2 ± 1.0 | 0.2461 ± 0.0021 | 21.90 ± 0.15 |
| M1-Wasserstein-DRO eps=0.15 (bound) | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.875 ± 0.000 | 674.4 ± 55.2 | 19.5 ± 1.6 | 0.2401 ± 0.0007 | 21.87 ± 0.12 |
| M1-Wasserstein-DRO eps=0.30 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.875 ± 0.000 | 674.4 ± 55.2 | 19.5 ± 1.6 | 0.2401 ± 0.0007 | 21.87 ± 0.12 |
| M1-Wasserstein-DRO eps=0.30 (bound) | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.875 ± 0.000 | 674.4 ± 55.2 | 19.5 ± 1.6 | 0.2401 ± 0.0007 | 21.87 ± 0.12 |
| Guarded-RoundRobin | 0.250 ± 0.054 | 0.533 ± 0.035 | 0.675 ± 0.020 | 784.1 ± 86.3 | 94.2 ± 4.5 | 0.1942 ± 0.0020 | 25.03 ± 0.15 |
| Safe-UCB-Bandit | 0.346 ± 0.048 | 0.367 ± 0.047 | 0.713 ± 0.030 | 591.2 ± 74.6 | 72.3 ± 3.9 | 0.2035 ± 0.0022 | 25.03 ± 0.16 |
| SafeOpt | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.875 ± 0.000 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.2402 ± 0.0000 | 8.00 ± 0.00 |
| Guarded-SafeOpt | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.875 ± 0.000 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.2402 ± 0.0000 | 8.00 ± 0.00 |

### OpenVLA-OFT / Transferred Guard 3 · 300 s

| Policy | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.0 ± 0.0 | 55.1 ± 1.4 | 0.0732 ± 0.0007 | 23.03 ± 0.29 |
| M1-Wasserstein-DRO eps=0.15 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.0 ± 0.0 | 41.0 ± 0.0 | 0.2330 ± 0.0000 | 16.00 ± 0.00 |
| M1-Wasserstein-DRO eps=0.15 (bound) | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.0 ± 0.0 | 41.0 ± 0.0 | 0.2330 ± 0.0000 | 16.00 ± 0.00 |
| M1-Wasserstein-DRO eps=0.30 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.0 ± 0.0 | 41.0 ± 0.0 | 0.2330 ± 0.0000 | 16.00 ± 0.00 |
| M1-Wasserstein-DRO eps=0.30 (bound) | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.0 ± 0.0 | 41.0 ± 0.0 | 0.2330 ± 0.0000 | 16.00 ± 0.00 |
| Guarded-RoundRobin | 0.000 ± 0.000 | 0.158 ± 0.022 | 0.158 ± 0.022 | 0.0 ± 0.0 | 64.3 ± 1.6 | 0.1228 ± 0.0032 | 28.07 ± 0.31 |
| Safe-UCB-Bandit | 0.000 ± 0.000 | 0.158 ± 0.022 | 0.158 ± 0.022 | 0.0 ± 0.0 | 64.3 ± 1.6 | 0.1219 ± 0.0031 | 27.67 ± 0.41 |
| SafeOpt | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.0 ± 0.0 | 35.0 ± 0.0 | 0.2316 ± 0.0000 | 4.00 ± 0.00 |
| Guarded-SafeOpt | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.0 ± 0.0 | 8.0 ± 0.0 | 0.2316 ± 0.0000 | 4.00 ± 0.00 |

### OpenVLA-OFT / Calibrated L1-Jerk · 300 s

| Policy | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A Burst-aware m=10 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.792 ± 0.017 | 0.0 ± 0.0 | 106.6 ± 2.9 | 0.1907 ± 0.0051 | 19.60 ± 0.33 |
| M1-Wasserstein-DRO eps=0.15 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.0 ± 0.0 | 112.0 ± 0.0 | 0.2372 ± 0.0000 | 16.00 ± 0.00 |
| M1-Wasserstein-DRO eps=0.15 (bound) | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.0 ± 0.0 | 112.0 ± 0.0 | 0.2372 ± 0.0000 | 16.00 ± 0.00 |
| M1-Wasserstein-DRO eps=0.30 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.0 ± 0.0 | 112.0 ± 0.0 | 0.2372 ± 0.0000 | 16.00 ± 0.00 |
| M1-Wasserstein-DRO eps=0.30 (bound) | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.0 ± 0.0 | 112.0 ± 0.0 | 0.2372 ± 0.0000 | 16.00 ± 0.00 |
| Guarded-RoundRobin | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.833 ± 0.022 | 0.0 ± 0.0 | 111.3 ± 2.2 | 0.2048 ± 0.0036 | 24.83 ± 0.34 |
| Safe-UCB-Bandit | 0.725 ± 0.025 | 0.733 ± 0.017 | 0.758 ± 0.015 | 0.0 ± 0.0 | 113.5 ± 2.8 | 0.2235 ± 0.0019 | 23.73 ± 0.28 |
| SafeOpt | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.0 ± 0.0 | 35.0 ± 0.0 | 0.2396 ± 0.0000 | 4.00 ± 0.00 |
| Guarded-SafeOpt | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.0 ± 0.0 | 27.0 ± 0.0 | 0.2396 ± 0.0000 | 4.00 ± 0.00 |

## 3. No-M1 CEI versus EIpu

Both variants reuse the archived Ablation-No-M1 combined-risk and survival posterior and pay no M1 profiling cost. EIpu divides the same CEI by the archived GP duration prediction with a 1.5 s floor. Before the first safe observation, both use the archived safety-only acquisition.

| E2E (s) | Acquisition | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Viol. Rate | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | No-M1 CEI | 0.333 ± 0.044 | 0.333 ± 0.044 | 0.742 ± 0.029 | 369.9 ± 51.5 | 31.7 ± 2.3 | 0.568 ± 0.023 | 14.20 ± 0.14 |
| 180 | No-M1 EIpu | 0.346 ± 0.042 | 0.346 ± 0.042 | 0.762 ± 0.026 | 374.8 ± 56.8 | 34.8 ± 2.4 | 0.563 ± 0.028 | 14.23 ± 0.14 |
| 240 | No-M1 CEI | 0.404 ± 0.042 | 0.425 ± 0.040 | 0.779 ± 0.012 | 437.5 ± 53.2 | 39.2 ± 2.1 | 0.534 ± 0.016 | 19.40 ± 0.11 |
| 240 | No-M1 EIpu | 0.383 ± 0.044 | 0.408 ± 0.041 | 0.775 ± 0.013 | 429.7 ± 56.7 | 40.3 ± 1.8 | 0.529 ± 0.016 | 19.43 ± 0.10 |
| 300 | No-M1 CEI | 0.421 ± 0.042 | 0.442 ± 0.040 | 0.779 ± 0.012 | 517.3 ± 57.7 | 52.9 ± 3.2 | 0.541 ± 0.020 | 24.43 ± 0.16 |
| 300 | No-M1 EIpu | 0.438 ± 0.041 | 0.438 ± 0.041 | 0.779 ± 0.010 | 518.8 ± 57.5 | 53.4 ± 3.0 | 0.542 ± 0.020 | 24.43 ± 0.16 |

| E2E (s) | Metric | Mean CEI − EIpu | Positive / ties / negative | Exact p |
| --- | --- | --- | --- | --- |
| 180 | Damage | -4.8702567 | 9 / 18 / 3 | 0.67236328125 |
| 180 | Underrun | -3.0666667 | 4 / 11 / 15 | 0.0355987548828125 |
| 180 | Viol. Rate | +0.0053968254 | 7 / 17 / 6 | 0.60205078125 |
| 180 | Feas75 | -0.0125 | 1 / 26 / 3 | 0.5 |
| 240 | Damage | +7.8067733 | 5 / 24 / 1 | 0.40625 |
| 240 | Underrun | -1.1666667 | 8 / 12 / 10 | 0.8222579956054688 |
| 240 | Viol. Rate | +0.004834308 | 6 / 20 / 4 | 0.22265625 |
| 240 | Feas75 | +0.020833333 | 1 / 29 / 0 | 1.0 |
| 300 | Damage | -1.5711267 | 0 / 29 / 1 | 1.0 |
| 300 | Underrun | -0.5 | 2 / 22 / 6 | 0.2109375 |
| 300 | Viol. Rate | -0.0011014493 | 3 / 22 / 5 | 0.9921875 |
| 300 | Feas75 | -0.016666667 | 1 / 28 / 1 | 1.0 |

## 4. CPU overhead and ARD

Measured 691 model-and-acquisition decisions over 30 SmolVLA runs with one BLAS thread. Wall time uses a monotonic high-resolution timer. The final decision at the budget boundary is included. The initial fixed-anchor decision bypasses the GPs. The total includes posterior prediction and acquisition.

| Component | Mean (ms) | Median (ms) | p95 (ms) |
| --- | --- | --- | --- |
| reward fit | 0.143011 | 0.137700 | 0.238250 |
| tobit fit | 1.365345 | 1.345100 | 2.169350 |
| posterior | 1.793255 | 1.750000 | 2.768950 |
| acquisition | 0.056827 | 0.053800 | 0.088650 |
| fit plus cei | 1.565183 | 1.529900 | 2.450050 |
| total | 1.850082 | 1.799400 | 2.850200 |

| 300 s run metric | Mean | Median | p95 |
| --- | --- | --- | --- |
| Fits + CEI (ms) | 36.051383 | 36.302650 | 45.319325 |
| Total BO compute (ms) | 42.613547 | 43.196900 | 53.221035 |
| % of budget | 0.014205 | 0.014399 | 0.017740 |

ARD scales multiply both normalized default lengthscales (0.28, 0.35).

| Scale | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ARD 0.5x | 0.454 ± 0.040 | 0.454 ± 0.040 | 0.771 ± 0.017 | 534.6 ± 51.4 | 21.8 ± 1.5 | 0.1810 ± 0.0035 | 22.90 ± 0.17 |
| ARD 1.0x | 0.438 ± 0.041 | 0.479 ± 0.036 | 0.779 ± 0.013 | 530.2 ± 49.6 | 24.6 ± 2.2 | 0.1774 ± 0.0041 | 23.03 ± 0.18 |
| ARD 1.5x | 0.479 ± 0.043 | 0.562 ± 0.026 | 0.754 ± 0.013 | 534.5 ± 50.3 | 24.4 ± 2.0 | 0.1721 ± 0.0038 | 23.00 ± 0.20 |
| ARD 2.0x | 0.475 ± 0.047 | 0.554 ± 0.030 | 0.708 ± 0.023 | 582.0 ± 62.3 | 30.0 ± 2.2 | 0.1693 ± 0.0048 | 23.03 ± 0.22 |

## Exact paired tests versus Ours-Tobit

The two-sided signed-rank test enumerates the conditional sign distribution of nonzero differences with average ranks for ties. Differences are rounded to 12 decimal places for ranking, matching the archived FastVLA evaluator. Differences are Ours-Tobit (bᵢ = 0) minus the comparator. Under 30% deployment the reference is replayed under that same shift, using its frozen 15% profile. The JSON includes test statistics, differences, and tie counts. P-values are unadjusted.

### SmolVLA / Guard 3 · frozen 15%

| E2E (s) | Method | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Viol. Rate | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | B Burst-blind m=10 | 0.0859375 | 0.4921875 | 0.4453125 | 0.5557737350463867 | 0.021457672119140625 | 0.8990850448608398 | 0.015460003167390823 | 1.0 |
| 180 | C Empirical bootstrap m=10 | 0.8125 | 0.8125 | 0.8125 | 0.333984375 | 0.08935546875 | 0.2626953125 | 0.15188691951334476 | 0.25 |
| 180 | C Empirical bootstrap m=20 | 0.2109375 | 0.125 | 0.390625 | 0.000732421875 | 0.060333251953125 | 0.566255085170269 | 0.017453668639063835 | 1.862645149230957e-09 |
| 180 | D Light-load m=10 | 0.8125 | 1.0 | 1.0 | 0.904052734375 | 0.671875 | 0.777099609375 | 0.008142979815602303 | 1.0 |
| 180 | D Pure M2 (combined Tobit) | 0.00421142578125 | 0.5548095703125 | 0.023101806640625 | 0.008581042289733887 | 1.862645149230957e-09 | 1.5962868928909302e-06 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | D Adaptive M1+M2 (idle) | 0.15234375 | 0.75 | 0.4453125 | 0.5557737350463867 | 0.021457672119140625 | 0.8990850448608398 | 0.12935307621955872 | 1.0 |
| 180 | D Adaptive M1+M2 (light) | 0.90625 | 0.875 | 1.0 | 0.904052734375 | 0.671875 | 0.777099609375 | 0.016431212425231934 | 1.0 |
| 180 | M1-Wasserstein-DRO eps=0.15 | 0.01911163330078125 | 0.56488037109375 | 0.02472686767578125 | 0.011112960055470467 | 4.248321056365967e-05 | 8.231401443481445e-05 | 1.862645149230957e-09 | 0.567352294921875 |
| 180 | M1-Wasserstein-DRO eps=0.15 (bound) | 0.11551713943481445 | 3.814697265625e-06 | 0.20518970489501953 | 0.7418009862303734 | 0.5900566093623638 | 0.00033605098724365234 | 1.862645149230957e-09 | 0.012939453125 |
| 180 | M1-Wasserstein-DRO eps=0.30 | 0.11551713943481445 | 3.814697265625e-06 | 0.20518970489501953 | 0.7418009862303734 | 0.5900566093623638 | 0.00033605098724365234 | 1.862645149230957e-09 | 0.012939453125 |
| 180 | M1-Wasserstein-DRO eps=0.30 (bound) | 0.11551713943481445 | 3.814697265625e-06 | 0.20518970489501953 | 0.7418009862303734 | 0.5900566093623638 | 0.00033605098724365234 | 1.862645149230957e-09 | 0.012939453125 |
| 180 | Guarded-RoundRobin | 0.239990234375 | 0.662841796875 | 0.01904296875 | 0.00679422914981842 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | Safe-UCB-Bandit | 0.14971923828125 | 0.00555419921875 | 0.004180908203125 | 0.02446785569190979 | 1.862645149230957e-09 | 5.587935447692871e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | SafeOpt | 0.18087148666381836 | 6.079673767089844e-06 | 1.1920928955078125e-07 | 3.725290298461914e-09 | 3.725290298461914e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | Guarded-SafeOpt | 0.18087148666381836 | 6.079673767089844e-06 | 1.1920928955078125e-07 | 3.725290298461914e-09 | 3.725290298461914e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | No-M1 CEI | 0.1771697998046875 | 0.0526275634765625 | 0.40826416015625 | 0.026342153549194336 | 5.587935447692871e-09 | 3.7729740142822266e-05 | 1.862645149230957e-09 | 7.450580596923828e-09 |
| 180 | No-M1 EIpu | 0.143524169921875 | 0.089111328125 | 0.13677978515625 | 0.015575408935546875 | 1.862645149230957e-09 | 0.0012527219951152802 | 9.98377799987793e-07 | 1.862645149230957e-09 |
| 180 | ARD 0.5x | 0.2734375 | 1.0 | 0.84375 | 0.01903557777404785 | 0.03814697265625 | 0.01214599609375 | 4.7124922275543213e-07 | 0.375 |
| 180 | ARD 1.0x | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 180 | ARD 1.5x | 0.30517578125 | 0.06689453125 | 0.235107421875 | 0.23149442672729492 | 0.000732421875 | 0.87890625 | 0.9515264742076397 | 1.0 |
| 180 | ARD 2.0x | 0.40277099609375 | 0.0501708984375 | 0.3232421875 | 0.5983542203903198 | 0.0005147457122802734 | 0.7905845642089844 | 0.12413446232676506 | 0.78125 |
| 240 | B Burst-blind m=10 | 0.03125 | 0.25 | 0.03125 | 0.21087646484375 | 0.6348876953125 | 0.771087646484375 | 9.90256667137146e-05 | 0.234375 |
| 240 | C Empirical bootstrap m=10 | 0.5 | 1.0 | 0.5 | 0.546875 | 0.060791015625 | 0.56591796875 | 0.01283373311161995 | 0.3125 |
| 240 | C Empirical bootstrap m=20 | 0.640625 | 0.09375 | 1.0 | 0.0029296875 | 0.0006024837493896484 | 0.6370443999767303 | 0.6408254038542509 | 1.862645149230957e-09 |
| 240 | D Light-load m=10 | 0.125 | 1.0 | 0.0625 | 0.23828125 | 0.7481689453125 | 0.41015625 | 7.994472980499268e-06 | 0.125 |
| 240 | D Pure M2 (combined Tobit) | 0.771484375 | 0.015625 | 0.65234375 | 1.0 | 1.862645149230957e-09 | 4.369020462036133e-05 | 1.862645149230957e-09 | 1.9073486328125e-06 |
| 240 | D Adaptive M1+M2 (idle) | 0.03125 | 0.25 | 0.03125 | 0.21087646484375 | 0.6348876953125 | 0.771087646484375 | 0.004031794145703316 | 0.234375 |
| 240 | D Adaptive M1+M2 (light) | 0.125 | 0.5 | 0.125 | 0.23828125 | 0.8662109375 | 0.39453125 | 4.968419671058655e-05 | 0.125 |
| 240 | M1-Wasserstein-DRO eps=0.15 | 0.0035400390625 | 0.85546875 | 0.343994140625 | 0.0005400311201810837 | 1.1920928955078125e-06 | 2.682209014892578e-07 | 1.862645149230957e-09 | 0.00389862060546875 |
| 240 | M1-Wasserstein-DRO eps=0.15 (bound) | 0.0008141994476318359 | 9.5367431640625e-07 | 3.075599670410156e-05 | 0.9151350930333138 | 0.13850280083715916 | 0.0006428360939025879 | 1.862645149230957e-09 | 0.00011539459228515625 |
| 240 | M1-Wasserstein-DRO eps=0.30 | 0.0008141994476318359 | 9.5367431640625e-07 | 3.075599670410156e-05 | 0.9151350930333138 | 0.13850280083715916 | 0.0006428360939025879 | 1.862645149230957e-09 | 0.00011539459228515625 |
| 240 | M1-Wasserstein-DRO eps=0.30 (bound) | 0.0008141994476318359 | 9.5367431640625e-07 | 3.075599670410156e-05 | 0.9151350930333138 | 0.13850280083715916 | 0.0006428360939025879 | 1.862645149230957e-09 | 0.00011539459228515625 |
| 240 | Guarded-RoundRobin | 0.00048828125 | 0.37841796875 | 0.001220703125 | 0.002560090273618698 | 1.862645149230957e-09 | 1.862645149230957e-09 | 5.587935447692871e-09 | 3.725290298461914e-09 |
| 240 | Safe-UCB-Bandit | 0.34375 | 0.28125 | 0.375 | 0.19946237839758396 | 3.725290298461914e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | SafeOpt | 0.0006940364837646484 | 9.5367431640625e-07 | 2.384185791015625e-07 | 1.862645149230957e-09 | 3.725290298461914e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | Guarded-SafeOpt | 0.0006940364837646484 | 9.5367431640625e-07 | 2.384185791015625e-07 | 1.862645149230957e-09 | 3.725290298461914e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | No-M1 CEI | 0.541015625 | 0.09765625 | 0.2099609375 | 0.33974409103393555 | 9.313225746154785e-09 | 0.00018221139907836914 | 1.862645149230957e-09 | 1.9073486328125e-06 |
| 240 | No-M1 EIpu | 0.8544921875 | 0.017578125 | 0.283203125 | 0.8988327980041504 | 1.862645149230957e-09 | 0.008356072008609772 | 1.862645149230957e-09 | 4.76837158203125e-07 |
| 240 | ARD 0.5x | 0.28125 | 0.0625 | 0.109375 | 0.1676025390625 | 0.2421875 | 0.1015625 | 1.1920928955078125e-06 | 0.625 |
| 240 | ARD 1.0x | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 240 | ARD 1.5x | 0.125 | 0.0625 | 0.125 | 0.032470703125 | 0.5888385772705078 | 0.010250091552734375 | 5.144625902175903e-06 | 0.6875 |
| 240 | ARD 2.0x | 0.876953125 | 0.0546875 | 0.1689453125 | 0.9617802053689957 | 0.002424001693725586 | 0.24910277128219604 | 0.08406547829508781 | 0.548828125 |
| 300 | B Burst-blind m=10 | 1.0 | 1.0 | 1.0 | 1.0 | 0.3515625 | 0.296875 | 4.4075772166252136e-05 | 1.0 |
| 300 | C Empirical bootstrap m=10 | 0.25 | 1.0 | 1.0 | 0.5 | 0.0703125 | 0.0703125 | 0.9192965272814035 | 0.0625 |
| 300 | C Empirical bootstrap m=20 | 0.5 | 1.0 | 0.75 | 0.03125 | 0.0009765625 | 0.8433057069778442 | 0.044907208532094955 | 1.862645149230957e-09 |
| 300 | D Light-load m=10 | 1.0 | 1.0 | 1.0 | 0.625 | 0.34814453125 | 0.56640625 | 0.0012321043759584427 | 0.625 |
| 300 | D Pure M2 (combined Tobit) | 0.0625 | 0.125 | 0.0625 | 0.6269817352294922 | 1.862645149230957e-09 | 0.0020837709307670593 | 5.587935447692871e-09 | 2.9802322387695312e-08 |
| 300 | D Adaptive M1+M2 (idle) | 1.0 | 1.0 | 1.0 | 0.875 | 1.0 | 0.625 | 0.0027663204818964005 | 1.0 |
| 300 | D Adaptive M1+M2 (light) | 1.0 | 1.0 | 1.0 | 0.875 | 1.0 | 0.9375 | 0.13473508320748806 | 0.625 |
| 300 | M1-Wasserstein-DRO eps=0.15 | 0.001953125 | 0.0078125 | 0.1796875 | 0.020534904673695564 | 2.7939677238464355e-08 | 7.450580596923828e-09 | 1.862645149230957e-09 | 3.5762786865234375e-06 |
| 300 | M1-Wasserstein-DRO eps=0.15 (bound) | 1.52587890625e-05 | 3.814697265625e-06 | 9.5367431640625e-07 | 0.018529480323195457 | 0.25051383674144745 | 0.00014790892601013184 | 1.862645149230957e-09 | 9.5367431640625e-07 |
| 300 | M1-Wasserstein-DRO eps=0.30 | 1.52587890625e-05 | 3.814697265625e-06 | 9.5367431640625e-07 | 0.018529480323195457 | 0.25051383674144745 | 0.00014790892601013184 | 1.862645149230957e-09 | 9.5367431640625e-07 |
| 300 | M1-Wasserstein-DRO eps=0.30 (bound) | 1.52587890625e-05 | 3.814697265625e-06 | 9.5367431640625e-07 | 0.018529480323195457 | 0.25051383674144745 | 0.00014790892601013184 | 1.862645149230957e-09 | 9.5367431640625e-07 |
| 300 | Guarded-RoundRobin | 6.103515625e-05 | 0.53076171875 | 0.000213623046875 | 0.0004090685397386551 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.218356192111969e-05 | 1.862645149230957e-09 |
| 300 | Safe-UCB-Bandit | 0.0390625 | 0.0078125 | 0.046875 | 0.13538676500320435 | 1.862645149230957e-09 | 1.862645149230957e-09 | 3.5390257835388184e-08 | 1.862645149230957e-09 |
| 300 | SafeOpt | 1.52587890625e-05 | 3.814697265625e-06 | 9.5367431640625e-07 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | Guarded-SafeOpt | 1.52587890625e-05 | 3.814697265625e-06 | 9.5367431640625e-07 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | No-M1 CEI | 0.625 | 0.125 | 1.0 | 0.43790626525878906 | 1.862645149230957e-09 | 7.659196853637695e-06 | 1.862645149230957e-09 | 4.76837158203125e-07 |
| 300 | No-M1 EIpu | 1.0 | 0.0625 | 1.0 | 0.5104694366455078 | 1.862645149230957e-09 | 5.751848220825195e-06 | 3.725290298461914e-09 | 4.76837158203125e-07 |
| 300 | ARD 0.5x | 0.75 | 0.25 | 1.0 | 0.921875 | 0.03125 | 0.14453125 | 0.007612137123942375 | 0.21875 |
| 300 | ARD 1.0x | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 300 | ARD 1.5x | 0.47265625 | 0.015625 | 0.1484375 | 1.0 | 0.6761693954467773 | 0.387115478515625 | 1.0609626770019531e-05 | 1.0 |
| 300 | ARD 2.0x | 0.81689453125 | 0.19287109375 | 0.00244140625 | 0.9670390635728836 | 0.10307496786117554 | 0.4860857129096985 | 1.218356192111969e-05 | 1.0 |

### OpenVLA-OFT / Transferred Guard 3 · frozen 15%

| E2E (s) | Method | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Viol. Rate | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | B Burst-blind m=10 | 1.0 | 0.0009765625 | 0.0009765625 | 1.0 | 0.43271154165267944 | 0.5048828125 | 1.862645149230957e-09 | 0.0057964324951171875 |
| 180 | C Empirical bootstrap m=10 | 1.0 | 1.0 | 1.0 | 1.0 | 0.6364462375640869 | 0.425018310546875 | 0.10483990423381329 | 0.6473388671875 |
| 180 | C Empirical bootstrap m=20 | 1.0 | 1.0 | 1.0 | 1.0 | 0.004006028175354004 | 0.05511474609375 | 0.8078304156661034 | 0.002410888671875 |
| 180 | D Light-load m=10 | 1.0 | 0.09228515625 | 0.09228515625 | 1.0 | 0.26343926042318344 | 0.03662109375 | 2.60770320892334e-08 | 0.0159454345703125 |
| 180 | D Pure M2 (combined Tobit) | 1.0 | 0.125 | 0.125 | 1.0 | 3.427267074584961e-07 | 1.52587890625e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | D Adaptive M1+M2 (idle) | 1.0 | 0.2890625 | 0.2890625 | 1.0 | 0.24700957536697388 | 0.77294921875 | 1.862645149230957e-09 | 0.0058078765869140625 |
| 180 | D Adaptive M1+M2 (light) | 1.0 | 0.7265625 | 0.7265625 | 1.0 | 0.7227993011474609 | 0.130859375 | 2.0489096641540527e-07 | 0.00994873046875 |
| 180 | M1-Wasserstein-DRO eps=0.15 | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.5023303180932999 | 0.09000484459102154 | 1.862645149230957e-09 | 0.05238819122314453 |
| 180 | M1-Wasserstein-DRO eps=0.15 (bound) | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.5023303180932999 | 0.09000484459102154 | 1.862645149230957e-09 | 0.05238819122314453 |
| 180 | M1-Wasserstein-DRO eps=0.30 | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.5023303180932999 | 0.09000484459102154 | 1.862645149230957e-09 | 0.05238819122314453 |
| 180 | M1-Wasserstein-DRO eps=0.30 (bound) | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.5023303180932999 | 0.09000484459102154 | 1.862645149230957e-09 | 0.05238819122314453 |
| 180 | Guarded-RoundRobin | 1.0 | 0.09228515625 | 0.09228515625 | 1.0 | 1.7136335372924805e-05 | 1.52587890625e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | Safe-UCB-Bandit | 1.0 | 0.09228515625 | 0.09228515625 | 1.0 | 2.678483724594116e-06 | 1.52587890625e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | SafeOpt | 1.0 | 0.015625 | 0.015625 | 1.0 | 7.906556129455566e-05 | 2.715364098548889e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | Guarded-SafeOpt | 1.0 | 0.015625 | 0.015625 | 1.0 | 1.862645149230957e-09 | 2.715364098548889e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | B Burst-blind m=10 | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.1833510398864746 | 0.366912841796875 | 1.862645149230957e-09 | 1.52587890625e-05 |
| 240 | C Empirical bootstrap m=10 | 1.0 | 1.0 | 1.0 | 1.0 | 0.12666165828704834 | 0.972198486328125 | 0.40449450351297855 | 0.8571319580078125 |
| 240 | C Empirical bootstrap m=20 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0022263415157794952 | 0.3165760040283203 | 0.7921590935438871 | 0.00106048583984375 |
| 240 | D Light-load m=10 | 1.0 | 0.125 | 0.125 | 1.0 | 0.3472859859466553 | 0.6826171875 | 1.6391277313232422e-07 | 0.002044677734375 |
| 240 | D Pure M2 (combined Tobit) | 1.0 | 0.125 | 0.125 | 1.0 | 1.862645149230957e-08 | 3.814697265625e-06 | 3.725290298461914e-09 | 1.862645149230957e-09 |
| 240 | D Adaptive M1+M2 (idle) | 1.0 | 0.7744140625 | 0.7744140625 | 1.0 | 0.06642171740531921 | 0.34686279296875 | 1.862645149230957e-09 | 7.62939453125e-06 |
| 240 | D Adaptive M1+M2 (light) | 1.0 | 0.75390625 | 0.75390625 | 1.0 | 0.3982470631599426 | 0.45361328125 | 0.0015832837671041489 | 0.000701904296875 |
| 240 | M1-Wasserstein-DRO eps=0.15 | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.049701251089572906 | 0.00012091919779777527 | 1.862645149230957e-09 | 7.62939453125e-06 |
| 240 | M1-Wasserstein-DRO eps=0.15 (bound) | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.049701251089572906 | 0.00012091919779777527 | 1.862645149230957e-09 | 7.62939453125e-06 |
| 240 | M1-Wasserstein-DRO eps=0.30 | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.049701251089572906 | 0.00012091919779777527 | 1.862645149230957e-09 | 7.62939453125e-06 |
| 240 | M1-Wasserstein-DRO eps=0.30 (bound) | 1.0 | 0.015625 | 0.015625 | 1.0 | 0.049701251089572906 | 0.00012091919779777527 | 1.862645149230957e-09 | 7.62939453125e-06 |
| 240 | Guarded-RoundRobin | 1.0 | 0.21875 | 0.21875 | 1.0 | 1.2218952178955078e-06 | 0.00244140625 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | Safe-UCB-Bandit | 1.0 | 0.21875 | 0.21875 | 1.0 | 2.816319465637207e-06 | 0.001220703125 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | SafeOpt | 1.0 | 0.015625 | 0.015625 | 1.0 | 7.674098014831543e-07 | 9.5367431640625e-07 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | Guarded-SafeOpt | 1.0 | 0.015625 | 0.015625 | 1.0 | 1.862645149230957e-09 | 9.5367431640625e-07 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | B Burst-blind m=10 | 1.0 | 0.000244140625 | 0.000244140625 | 1.0 | 0.08094033598899841 | 0.6730411797761917 | 1.862645149230957e-09 | 0.001953125 |
| 300 | C Empirical bootstrap m=10 | 1.0 | 0.125 | 0.125 | 1.0 | 0.26063089817762375 | 0.8768081665039062 | 0.007612137123942375 | 0.5850830078125 |
| 300 | C Empirical bootstrap m=20 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2711026221513748 | 0.04181286692619324 | 0.09194962680339813 | 0.00021636486053466797 |
| 300 | D Light-load m=10 | 1.0 | 0.001953125 | 0.001953125 | 1.0 | 0.025376439094543457 | 0.816383957862854 | 1.0244548320770264e-07 | 0.0068359375 |
| 300 | D Pure M2 (combined Tobit) | 1.0 | 0.125 | 0.125 | 1.0 | 1.2852251529693604e-07 | 0.0010656286031007767 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | D Adaptive M1+M2 (idle) | 1.0 | 0.03125 | 0.03125 | 1.0 | 0.0138319730758667 | 0.54152512550354 | 1.6391277313232422e-07 | 6.103515625e-05 |
| 300 | D Adaptive M1+M2 (light) | 1.0 | 0.25 | 0.25 | 1.0 | 0.0658627450466156 | 0.7865073680877686 | 5.5925920605659485e-05 | 0.00048828125 |
| 300 | M1-Wasserstein-DRO eps=0.15 | 1.0 | 1.0 | 1.0 | 1.0 | 7.450580596923828e-09 | 2.5464221835136414e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | M1-Wasserstein-DRO eps=0.15 (bound) | 1.0 | 1.0 | 1.0 | 1.0 | 7.450580596923828e-09 | 2.5464221835136414e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | M1-Wasserstein-DRO eps=0.30 | 1.0 | 1.0 | 1.0 | 1.0 | 7.450580596923828e-09 | 2.5464221835136414e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | M1-Wasserstein-DRO eps=0.30 (bound) | 1.0 | 1.0 | 1.0 | 1.0 | 7.450580596923828e-09 | 2.5464221835136414e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | Guarded-RoundRobin | 1.0 | 0.0009765625 | 0.0009765625 | 1.0 | 2.6300549507141113e-06 | 4.641711711883545e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | Safe-UCB-Bandit | 1.0 | 0.0009765625 | 0.0009765625 | 1.0 | 6.705522537231445e-07 | 3.602169454097748e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | SafeOpt | 1.0 | 1.0 | 1.0 | 1.0 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | Guarded-SafeOpt | 1.0 | 1.0 | 1.0 | 1.0 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 | 1.862645149230957e-09 |

### OpenVLA-OFT / Calibrated L1-Jerk · frozen 15%

| E2E (s) | Method | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Viol. Rate | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | B Burst-blind m=10 | 0.00390625 | 0.00390625 | 0.0009765625 | 1.0 | 0.05047827959060669 | 0.21796607971191406 | 1.862645149230957e-09 | 0.01953125 |
| 180 | C Empirical bootstrap m=10 | 0.125 | 0.125 | 0.03125 | 1.0 | 0.017038434743881226 | 0.658519983291626 | 3.7904828786849976e-06 | 0.3876953125 |
| 180 | C Empirical bootstrap m=20 | 0.0078125 | 0.0078125 | 0.001953125 | 1.0 | 4.589557647705078e-06 | 0.9872475638985634 | 5.973502993583679e-06 | 6.258487701416016e-07 |
| 180 | D Light-load m=10 | 0.015625 | 0.015625 | 0.001953125 | 1.0 | 0.3893415629863739 | 0.5777602195739746 | 2.348795533180237e-06 | 0.794921875 |
| 180 | D Pure M2 (combined Tobit) | 1.0 | 1.0 | 0.25 | 1.0 | 5.792826414108276e-07 | 0.0030821040272712708 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 180 | D Adaptive M1+M2 (idle) | 0.0009765625 | 0.0009765625 | 0.0001220703125 | 1.0 | 0.01308441162109375 | 0.000244140625 | 1.862645149230957e-09 | 0.25 |
| 180 | D Adaptive M1+M2 (light) | 0.015625 | 0.015625 | 0.0009765625 | 1.0 | 0.019593238830566406 | 0.00830078125 | 1.6391277313232422e-07 | 0.4375 |
| 180 | M1-Wasserstein-DRO eps=0.15 | 1.0 | 1.0 | 3.0517578125e-05 | 1.0 | 0.10167628526687622 | 1.4901161193847656e-07 | 1.862645149230957e-09 | 8.821487426757812e-06 |
| 180 | M1-Wasserstein-DRO eps=0.15 (bound) | 1.0 | 1.0 | 3.0517578125e-05 | 1.0 | 0.10167628526687622 | 1.4901161193847656e-07 | 1.862645149230957e-09 | 8.821487426757812e-06 |
| 180 | M1-Wasserstein-DRO eps=0.30 | 1.0 | 1.0 | 3.0517578125e-05 | 1.0 | 0.10167628526687622 | 1.4901161193847656e-07 | 1.862645149230957e-09 | 8.821487426757812e-06 |
| 180 | M1-Wasserstein-DRO eps=0.30 (bound) | 1.0 | 1.0 | 3.0517578125e-05 | 1.0 | 0.10167628526687622 | 1.4901161193847656e-07 | 1.862645149230957e-09 | 8.821487426757812e-06 |
| 180 | Guarded-RoundRobin | 0.125 | 0.125 | 0.015625 | 1.0 | 0.0015845820307731628 | 1.862645149230957e-09 | 1.218356192111969e-05 | 1.862645149230957e-09 |
| 180 | Safe-UCB-Bandit | 1.0 | 1.0 | 0.125 | 1.0 | 0.3602682054042816 | 1.862645149230957e-09 | 6.146728992462158e-08 | 1.862645149230957e-09 |
| 180 | SafeOpt | 1.0 | 1.0 | 3.0517578125e-05 | 1.0 | 1.862645149230957e-09 | 0.0026713665574789047 | 8.009374141693115e-08 | 1.862645149230957e-09 |
| 180 | Guarded-SafeOpt | 1.0 | 1.0 | 3.0517578125e-05 | 1.0 | 1.862645149230957e-09 | 0.0026713665574789047 | 8.009374141693115e-08 | 1.862645149230957e-09 |
| 240 | B Burst-blind m=10 | 0.125 | 0.125 | 0.03125 | 1.0 | 0.2509689927101135 | 0.04461336135864258 | 1.862645149230957e-09 | 1.9073486328125e-06 |
| 240 | C Empirical bootstrap m=10 | 0.5 | 0.5 | 0.125 | 1.0 | 0.04302072525024414 | 0.703033447265625 | 1.597777009010315e-05 | 0.353515625 |
| 240 | C Empirical bootstrap m=20 | 0.25 | 0.25 | 0.1875 | 1.0 | 0.0556638240814209 | 0.5435329675674438 | 0.0023674946278333664 | 1.9073486328125e-06 |
| 240 | D Light-load m=10 | 0.5 | 0.5 | 0.5 | 1.0 | 0.012361764907836914 | 0.03939998149871826 | 3.453157842159271e-05 | 0.01171875 |
| 240 | D Pure M2 (combined Tobit) | 1.0 | 1.0 | 0.5 | 1.0 | 9.12696123123169e-08 | 0.0140151958912611 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | D Adaptive M1+M2 (idle) | 1.0 | 1.0 | 0.5 | 1.0 | 0.10464835166931152 | 1.9073486328125e-06 | 1.862645149230957e-09 | 3.814697265625e-06 |
| 240 | D Adaptive M1+M2 (light) | 1.0 | 1.0 | 1.0 | 1.0 | 0.02872467041015625 | 0.0002593994140625 | 4.6566128730773926e-08 | 0.001708984375 |
| 240 | M1-Wasserstein-DRO eps=0.15 | 1.0 | 1.0 | 0.000244140625 | 1.0 | 1.2759119272232056e-06 | 7.677823305130005e-06 | 0.00011058151721954346 | 9.98377799987793e-07 |
| 240 | M1-Wasserstein-DRO eps=0.15 (bound) | 1.0 | 1.0 | 0.000244140625 | 1.0 | 1.2759119272232056e-06 | 7.677823305130005e-06 | 0.00011058151721954346 | 9.98377799987793e-07 |
| 240 | M1-Wasserstein-DRO eps=0.30 | 1.0 | 1.0 | 0.000244140625 | 1.0 | 1.2759119272232056e-06 | 7.677823305130005e-06 | 0.00011058151721954346 | 9.98377799987793e-07 |
| 240 | M1-Wasserstein-DRO eps=0.30 (bound) | 1.0 | 1.0 | 0.000244140625 | 1.0 | 1.2759119272232056e-06 | 7.677823305130005e-06 | 0.00011058151721954346 | 9.98377799987793e-07 |
| 240 | Guarded-RoundRobin | 0.125 | 0.125 | 0.0625 | 1.0 | 9.716302156448364e-05 | 1.955777406692505e-07 | 0.04048972204327583 | 1.862645149230957e-09 |
| 240 | Safe-UCB-Bandit | 0.5 | 0.5 | 0.125 | 1.0 | 0.003034934401512146 | 1.862645149230957e-09 | 2.0798295736312866e-05 | 1.862645149230957e-09 |
| 240 | SafeOpt | 1.0 | 1.0 | 0.000244140625 | 1.0 | 1.862645149230957e-09 | 2.8757378458976746e-05 | 0.00031275488436222076 | 1.862645149230957e-09 |
| 240 | Guarded-SafeOpt | 1.0 | 1.0 | 0.000244140625 | 1.0 | 1.862645149230957e-09 | 2.8757378458976746e-05 | 0.00031275488436222076 | 1.862645149230957e-09 |
| 300 | B Burst-blind m=10 | 1.0 | 1.0 | 0.0078125 | 1.0 | 0.00011911988258361816 | 1.9073486328125e-06 | 1.862645149230957e-09 | 0.000244140625 |
| 300 | C Empirical bootstrap m=10 | 1.0 | 1.0 | 0.2890625 | 1.0 | 0.8847837448120117 | 0.1779937744140625 | 1.991167664527893e-06 | 0.515625 |
| 300 | C Empirical bootstrap m=20 | 1.0 | 1.0 | 0.7265625 | 1.0 | 8.642673492431641e-07 | 0.14204909652471542 | 3.2391399145126343e-06 | 9.334087371826172e-05 |
| 300 | D Light-load m=10 | 1.0 | 1.0 | 0.015625 | 1.0 | 0.23652780055999756 | 1.52587890625e-05 | 4.6566128730773926e-08 | 0.0078125 |
| 300 | D Pure M2 (combined Tobit) | 1.0 | 1.0 | 0.0625 | 1.0 | 7.450580596923828e-09 | 0.6508622970432043 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | D Adaptive M1+M2 (idle) | 1.0 | 1.0 | 0.5 | 1.0 | 0.00286102294921875 | 6.103515625e-05 | 1.862645149230957e-09 | 0.125 |
| 300 | D Adaptive M1+M2 (light) | 1.0 | 1.0 | 0.25 | 1.0 | 0.1830291748046875 | 0.00244140625 | 3.725290298461914e-09 | 0.25 |
| 300 | M1-Wasserstein-DRO eps=0.15 | 1.0 | 1.0 | 0.0625 | 1.0 | 0.057646434754133224 | 1.773238182067871e-06 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | M1-Wasserstein-DRO eps=0.15 (bound) | 1.0 | 1.0 | 0.0625 | 1.0 | 0.057646434754133224 | 1.773238182067871e-06 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | M1-Wasserstein-DRO eps=0.30 | 1.0 | 1.0 | 0.0625 | 1.0 | 0.057646434754133224 | 1.773238182067871e-06 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | M1-Wasserstein-DRO eps=0.30 (bound) | 1.0 | 1.0 | 0.0625 | 1.0 | 0.057646434754133224 | 1.773238182067871e-06 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | Guarded-RoundRobin | 1.0 | 1.0 | 0.0625 | 1.0 | 0.026533158496022224 | 5.774199962615967e-08 | 0.0012321043759584427 | 1.862645149230957e-09 |
| 300 | Safe-UCB-Bandit | 1.0 | 1.0 | 0.25 | 1.0 | 7.224828004837036e-05 | 1.30385160446167e-08 | 3.725290298461914e-09 | 1.862645149230957e-09 |
| 300 | SafeOpt | 1.0 | 1.0 | 0.0625 | 1.0 | 1.862645149230957e-09 | 1.773238182067871e-06 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 300 | Guarded-SafeOpt | 1.0 | 1.0 | 0.0625 | 1.0 | 1.862645149230957e-09 | 1.773238182067871e-06 | 1.862645149230957e-09 | 1.862645149230957e-09 |

### SmolVLA / Guard 3 · synthetic 30%

| E2E (s) | Method | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Viol. Rate | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | B Burst-blind m=10 | 0.6142578125 | 0.234375 | 0.37890625 | 0.8313703536987305 | 0.3076796531677246 | 0.3019055128097534 | 0.001038169488310814 | 1.0 |
| 180 | C Empirical bootstrap m=10 | 0.5 | 0.5 | 0.5 | 0.6533203125 | 0.5087890625 | 0.587890625 | 0.8235769439488649 | 0.375 |
| 180 | C Empirical bootstrap m=20 | 0.1484375 | 0.01953125 | 0.265625 | 0.001953125 | 0.010141372680664062 | 0.3108297362923622 | 0.017453668639063835 | 1.862645149230957e-09 |
| 180 | D Light-load m=10 | 0.37109375 | 0.15625 | 0.83203125 | 0.74969482421875 | 0.8062820434570312 | 0.6667938232421875 | 0.0029870010912418365 | 1.0 |
| 180 | D Adaptive M1+M2 (idle) | 1.0 | 0.216796875 | 0.728515625 | 0.884918212890625 | 0.8799638748168945 | 0.7899754047393799 | 0.013663241639733315 | 1.0 |
| 180 | D Adaptive M1+M2 (light) | 0.197265625 | 0.140625 | 0.482421875 | 0.74969482421875 | 0.41881561279296875 | 0.58056640625 | 0.027741437777876854 | 1.0 |
| 180 | D Pure M2 (combined Tobit) | 0.156158447265625 | 0.029052734375 | 0.156982421875 | 0.017199009656906128 | 3.725290298461914e-09 | 3.335811197757721e-05 | 1.862645149230957e-09 | 1.862645149230957e-09 |
| 240 | B Burst-blind m=10 | 0.02734375 | 0.375 | 0.17578125 | 0.010345458984375 | 0.83074951171875 | 0.2533454895019531 | 5.973502993583679e-06 | 0.22119140625 |
| 240 | C Empirical bootstrap m=10 | 0.5 | 0.75 | 0.25 | 0.0859375 | 0.3824462890625 | 0.171875 | 0.6701805889606476 | 0.53125 |
| 240 | C Empirical bootstrap m=20 | 0.71875 | 1.0 | 1.0 | 0.0009765625 | 0.0011167526245117188 | 0.04898538812994957 | 0.9515264742076397 | 1.862645149230957e-09 |
| 240 | D Light-load m=10 | 0.09375 | 0.90625 | 0.171875 | 0.00146484375 | 0.41229248046875 | 0.08062744140625 | 0.0007978975772857666 | 0.201171875 |
| 240 | D Adaptive M1+M2 (idle) | 0.0546875 | 0.125 | 0.125 | 0.010345458984375 | 0.2197265625 | 0.04315185546875 | 0.0005054883658885956 | 0.07421875 |
| 240 | D Adaptive M1+M2 (light) | 0.1875 | 0.375 | 0.25 | 0.00146484375 | 0.0283203125 | 0.0037841796875 | 0.029325857758522034 | 0.0546875 |
| 240 | D Pure M2 (combined Tobit) | 0.47265625 | 0.20703125 | 0.97265625 | 0.4690372943878174 | 1.862645149230957e-09 | 0.005415976047515869 | 1.862645149230957e-09 | 4.76837158203125e-07 |
| 300 | B Burst-blind m=10 | 0.0625 | 0.8125 | 0.375 | 0.03125 | 0.527099609375 | 0.66943359375 | 1.6391277313232422e-07 | 0.765625 |
| 300 | C Empirical bootstrap m=10 | 1.0 | 1.0 | 0.625 | 0.5 | 0.353515625 | 0.348876953125 | 0.19807579927146435 | 0.125 |
| 300 | C Empirical bootstrap m=20 | 0.875 | 0.25 | 0.625 | 0.015625 | 0.0078125 | 0.9152616336941719 | 0.011303061619400978 | 1.862645149230957e-09 |
| 300 | D Light-load m=10 | 0.5 | 0.5 | 1.0 | 0.03125 | 0.518463134765625 | 0.6361083984375 | 2.6885420083999634e-05 | 1.0 |
| 300 | D Adaptive M1+M2 (idle) | 0.0625 | 0.8125 | 0.375 | 0.359375 | 1.0 | 0.833984375 | 0.012047622352838516 | 1.0 |
| 300 | D Adaptive M1+M2 (light) | 0.5 | 0.5 | 1.0 | 0.5625 | 0.94183349609375 | 0.69189453125 | 0.685047073289752 | 1.0 |
| 300 | D Pure M2 (combined Tobit) | 0.00390625 | 0.359375 | 0.03125 | 0.4466056823730469 | 1.862645149230957e-09 | 0.00012737512588500977 | 1.862645149230957e-09 | 3.725290298461914e-09 |

### OpenVLA-OFT / Transferred Guard 3 · synthetic 30%

| E2E (s) | Method | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Viol. Rate | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | B Burst-blind m=10 | 1.0 | 0.03125 | 0.03125 | 1.0 | 0.48036255687475204 | 0.01171875 | 1.862645149230957e-09 | 0.00018310546875 |
| 180 | C Empirical bootstrap m=10 | 1.0 | 1.0 | 1.0 | 1.0 | 0.4932924509048462 | 0.11328125 | 0.03841841779649258 | 0.021484375 |
| 180 | C Empirical bootstrap m=20 | 1.0 | 0.2890625 | 0.2890625 | 1.0 | 3.7923455238342285e-05 | 0.23046875 | 0.3817984350025654 | 0.0049304962158203125 |
| 180 | D Light-load m=10 | 1.0 | 0.21875 | 0.21875 | 1.0 | 0.40030091255903244 | 0.017578125 | 3.725290298461914e-09 | 0.0001678466796875 |
| 180 | D Adaptive M1+M2 (idle) | 1.0 | 0.34375 | 0.34375 | 1.0 | 0.6654906794428825 | 0.015625 | 5.718320608139038e-07 | 3.0517578125e-05 |
| 180 | D Adaptive M1+M2 (light) | 1.0 | 0.6875 | 0.6875 | 1.0 | 0.5878212302923203 | 0.015625 | 6.917864084243774e-06 | 0.0006103515625 |
| 180 | D Pure M2 (combined Tobit) | 1.0 | 1.0 | 1.0 | 1.0 | 1.862645149230957e-08 | 0.0001220703125 | 0.00013739429414272308 | 1.862645149230957e-09 |
| 240 | B Burst-blind m=10 | 1.0 | 1.0 | 1.0 | 1.0 | 0.4049084447324276 | 0.0732421875 | 1.862645149230957e-09 | 0.00017547607421875 |
| 240 | C Empirical bootstrap m=10 | 1.0 | 0.6875 | 0.6875 | 1.0 | 0.1565413475036621 | 0.46804046630859375 | 0.010598260909318924 | 0.40056610107421875 |
| 240 | C Empirical bootstrap m=20 | 1.0 | 0.2890625 | 0.2890625 | 1.0 | 0.0006733275949954987 | 0.1348419189453125 | 0.07324407435953617 | 0.0023203492164611816 |
| 240 | D Light-load m=10 | 1.0 | 1.0 | 1.0 | 1.0 | 0.3170839250087738 | 0.05078125 | 1.862645149230957e-09 | 0.0008544921875 |
| 240 | D Adaptive M1+M2 (idle) | 1.0 | 1.0 | 1.0 | 1.0 | 0.885690301656723 | 0.001953125 | 8.009374141693115e-08 | 4.76837158203125e-07 |
| 240 | D Adaptive M1+M2 (light) | 1.0 | 1.0 | 1.0 | 1.0 | 0.5397344827651978 | 0.125 | 0.00018860027194023132 | 0.000461578369140625 |
| 240 | D Pure M2 (combined Tobit) | 1.0 | 1.0 | 1.0 | 1.0 | 3.725290298461914e-09 | 0.035030364990234375 | 0.0027663204818964005 | 1.862645149230957e-09 |
| 300 | B Burst-blind m=10 | 1.0 | 0.0078125 | 0.0078125 | 1.0 | 0.023226536810398102 | 0.0006103515625 | 1.862645149230957e-09 | 9.5367431640625e-06 |
| 300 | C Empirical bootstrap m=10 | 1.0 | 0.625 | 0.625 | 1.0 | 0.7258005142211914 | 0.9501953125 | 0.03098480962216854 | 0.11796188354492188 |
| 300 | C Empirical bootstrap m=20 | 1.0 | 0.453125 | 0.453125 | 1.0 | 6.43804669380188e-05 | 0.4264249801635742 | 0.17059839516878128 | 0.0004954338073730469 |
| 300 | D Light-load m=10 | 1.0 | 0.0390625 | 0.0390625 | 1.0 | 0.05852353572845459 | 0.0029296875 | 1.30385160446167e-07 | 3.0517578125e-05 |
| 300 | D Adaptive M1+M2 (idle) | 1.0 | 0.0078125 | 0.0078125 | 1.0 | 0.02754688262939453 | 0.000274658203125 | 0.001718590036034584 | 2.8848648071289062e-05 |
| 300 | D Adaptive M1+M2 (light) | 1.0 | 0.453125 | 0.453125 | 1.0 | 0.07470321655273438 | 0.02215576171875 | 0.46454504504799843 | 0.00011444091796875 |
| 300 | D Pure M2 (combined Tobit) | 1.0 | 0.548828125 | 0.548828125 | 1.0 | 1.6763806343078613e-08 | 0.0006132125854492188 | 0.140283040702343 | 1.862645149230957e-09 |

### OpenVLA-OFT / Calibrated L1-Jerk · synthetic 30%

| E2E (s) | Method | Feas75 | Safe Succ. | True Safety | Damage | Underrun | Viol. Rate | Brier | Eps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | B Burst-blind m=10 | 1.0 | 0.5576171875 | 0.284912109375 | 1.0 | 0.3105738162994385 | 0.004449129104614258 | 1.6838312149047852e-06 | 0.0008640289306640625 |
| 180 | C Empirical bootstrap m=10 | 0.9658203125 | 0.773681640625 | 0.615966796875 | 1.0 | 0.7365739345550537 | 0.26941680908203125 | 0.308520769700408 | 0.5098876953125 |
| 180 | C Empirical bootstrap m=20 | 0.828125 | 0.779296875 | 0.57421875 | 1.0 | 0.0013335943222045898 | 0.45332491397857666 | 0.0803273618221283 | 9.5367431640625e-06 |
| 180 | D Light-load m=10 | 0.9658203125 | 0.56494140625 | 0.4560546875 | 1.0 | 0.8496800661087036 | 0.009270668029785156 | 7.910653948783875e-05 | 0.0333099365234375 |
| 180 | D Adaptive M1+M2 (idle) | 0.8828125 | 0.2099609375 | 0.06463623046875 | 1.0 | 0.9843507409095764 | 0.006342053413391113 | 0.20540969260036945 | 0.02082347869873047 |
| 180 | D Adaptive M1+M2 (light) | 0.39453125 | 0.63525390625 | 0.432861328125 | 1.0 | 0.4178449511528015 | 0.042333126068115234 | 0.39305018074810505 | 0.08072662353515625 |
| 180 | D Pure M2 (combined Tobit) | 0.39501953125 | 0.102294921875 | 0.072265625 | 1.0 | 1.055002212524414e-05 | 0.012147605419158936 | 0.00577649287879467 | 1.862645149230957e-09 |
| 240 | B Burst-blind m=10 | 0.453125 | 0.25390625 | 0.171875 | 1.0 | 0.09608936309814453 | 0.00234222412109375 | 5.973502993583679e-06 | 0.056640625 |
| 240 | C Empirical bootstrap m=10 | 0.453125 | 0.5625 | 0.28515625 | 1.0 | 0.43739748001098633 | 0.2201080322265625 | 0.1641840822994709 | 0.95635986328125 |
| 240 | C Empirical bootstrap m=20 | 0.5625 | 0.5 | 0.25 | 1.0 | 0.015963584184646606 | 0.25077156722545624 | 0.2710056286305189 | 1.621246337890625e-05 |
| 240 | D Light-load m=10 | 0.1796875 | 0.197265625 | 0.1484375 | 1.0 | 0.7080068588256836 | 0.0006322860717773438 | 3.453157842159271e-05 | 0.056640625 |
| 240 | D Adaptive M1+M2 (idle) | 0.6875 | 0.765625 | 0.671875 | 1.0 | 0.17450761795043945 | 0.06497049331665039 | 0.5158484429121017 | 0.429901123046875 |
| 240 | D Adaptive M1+M2 (light) | 0.453125 | 0.6171875 | 0.546875 | 1.0 | 0.40065133571624756 | 0.13933467864990234 | 0.01453801617026329 | 0.832763671875 |
| 240 | D Pure M2 (combined Tobit) | 0.140625 | 0.765625 | 0.34375 | 1.0 | 1.33514404296875e-05 | 0.005671121180057526 | 4.421919584274292e-06 | 1.862645149230957e-09 |
| 300 | B Burst-blind m=10 | 0.125 | 0.265625 | 0.171875 | 1.0 | 0.0044786930084228516 | 0.00383758544921875 | 1.991167664527893e-06 | 0.001953125 |
| 300 | C Empirical bootstrap m=10 | 0.25 | 0.59375 | 0.3046875 | 1.0 | 0.7156627178192139 | 0.8917322158813477 | 0.0803273618221283 | 0.270751953125 |
| 300 | C Empirical bootstrap m=20 | 0.125 | 0.34375 | 0.171875 | 1.0 | 0.008995965123176575 | 0.6988291293382645 | 0.12413446232676506 | 1.1920928955078125e-07 |
| 300 | D Light-load m=10 | 0.125 | 0.390625 | 0.421875 | 1.0 | 0.4857611656188965 | 0.001068115234375 | 4.968419671058655e-05 | 0.033203125 |
| 300 | D Adaptive M1+M2 (idle) | 0.6875 | 1.0 | 0.44921875 | 1.0 | 0.8796305656433105 | 0.33026123046875 | 2.0798295736312866e-05 | 0.80859375 |
| 300 | D Adaptive M1+M2 (light) | 0.53125 | 0.794921875 | 0.4638671875 | 1.0 | 0.47670841217041016 | 0.49761962890625 | 2.60770320892334e-08 | 0.69921875 |
| 300 | D Pure M2 (combined Tobit) | 0.6875 | 0.548828125 | 0.96484375 | 1.0 | 9.313225746154785e-09 | 0.22653860598802567 | 3.725290298461914e-09 | 3.725290298461914e-09 |

## Frozen ledger SHA-256

- experiments/step6_2_online_libero/full_traces.jsonl · 2182419808493de41d30deba5514248f68150fec6aebc20d74a5ed8dfd32604b
- experiments/step6_3_fastvla/fastvla_4bit_full_traces.jsonl · 00128f8989192cddb82e4d862011d326d75689a6048c1064ecaa8bb3f03f1594
- experiments/step6_3_fastvla/fastvla_jit10hz_traces.jsonl · 8185a13acdb1d346f9989de3dc3843409b8b1f19d01d2dd3f5af5a573edb02e5

Run python -B run_p0.py from this directory. Add --parity-only for the reference sanity checks.
