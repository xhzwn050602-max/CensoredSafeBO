# 4D synthetic early-abort VLA deployment benchmark

**256 configurations, 30 paired seeds, 300 s primary end-to-end budget.** The constrained optimum is `(8.0, 7.0, 0.45, 1.2)`, with true safety 0.8865 and safe success 0.7900. 50 cells (19.53%) meet the 0.75 safety constraint. The common first configuration is `(14.0, 2.0, 0.45, 0.9)` and has true safety 0.7610.

Fixed-threshold Tobit completed 22.0000 ± 0.5713 episodes and visited 14.0000 ± 1.1059 distinct cells on average (5.47% of the grid). Ten M1 passes and their bootstrap cost 17.9302 ± 0.0662 s. The CPU-only benchmark ran in 40.5 s of host time.

## Primary results at 300 s

Values are paired-seed means ± sample SE. Feas75 equals the recommended cell's true safe success multiplied by its true feasibility indicator. Safe success is the joint probability of completing safely and succeeding. Feas % is the fraction of recommendations meeting the 0.75 constraint.

Tobit's Feas75 was 0.4101 ± 0.0612. The difference versus round-robin was +0.1720, compared with +0.1064 versus Probit and -0.0353 versus the independent-arm bandit. SafeOpt and Guarded-SafeOpt recommended the known-safe anchor in every 4D seed. MeanDelay-CBO accumulated 126.6× the excess contact damage of fixed-threshold Tobit.

| Method | Feas75 | Safe Succ. | True Safety | Feas % | AUROC | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 0.4101 ± 0.0612 | 0.5046 ± 0.0460 | 0.7588 ± 0.0233 | 66.6667 ± 8.7538 | 0.6616 ± 0.0098 | 0.2419 ± 0.0026 |
| Ours-DualCensored | 0.3448 ± 0.0531 | 0.4411 ± 0.0397 | 0.7386 ± 0.0287 | 66.6667 ± 8.7538 | 0.6527 ± 0.0106 | 0.2724 ± 0.0066 |
| Ours-Tobit (b_i=R, Overshoot) | 0.4190 ± 0.0567 | 0.4904 ± 0.0440 | 0.7740 ± 0.0241 | 73.3333 ± 8.2118 | 0.6646 ± 0.0106 | 0.2464 ± 0.0042 |
| EA-Probit-01 | 0.3037 ± 0.0561 | 0.4416 ± 0.0386 | 0.7184 ± 0.0268 | 56.6667 ± 9.2019 | 0.6465 ± 0.0103 | 0.2402 ± 0.0028 |
| EA-Clipped-Naive | 0.3769 ± 0.0568 | 0.4729 ± 0.0410 | 0.7352 ± 0.0170 | 70.0000 ± 8.5096 | 0.6840 ± 0.0079 | 0.2321 ± 0.0009 |
| EA-Drop-Aborted | 0.4005 ± 0.0611 | 0.5420 ± 0.0362 | 0.7218 ± 0.0224 | 63.3333 ± 8.9486 | 0.6849 ± 0.0073 | 0.2353 ± 0.0009 |
| CostDiv-Trap (EI_pu) | 0.4450 ± 0.0552 | 0.5019 ± 0.0435 | 0.7737 ± 0.0188 | 80.0000 ± 7.4278 | 0.6735 ± 0.0085 | 0.2402 ± 0.0035 |
| MeanDelay-CBO | 0.3709 ± 0.0646 | 0.4197 ± 0.0563 | 0.6655 ± 0.0343 | 53.3333 ± 9.2641 | 0.6145 ± 0.0087 | 0.2550 ± 0.0025 |
| SafeOpt | 0.6805 ± 0.0000 | 0.6805 ± 0.0000 | 0.7610 ± 0.0000 | 100.0000 ± 0.0000 | 0.6304 ± 0.0000 | 0.2560 ± 0.0004 |
| Guarded-SafeOpt | 0.6805 ± 0.0000 | 0.6805 ± 0.0000 | 0.7610 ± 0.0000 | 100.0000 ± 0.0000 | 0.6304 ± 0.0000 | 0.2562 ± 0.0004 |
| Guarded-RoundRobin | 0.2381 ± 0.0571 | 0.3898 ± 0.0425 | 0.6558 ± 0.0329 | 40.0000 ± 9.0972 | 0.5729 ± 0.0019 | 0.2390 ± 0.0004 |
| Safe-UCB-Bandit | 0.4454 ± 0.0579 | 0.5461 ± 0.0372 | 0.7577 ± 0.0298 | 70.0000 ± 8.5096 | 0.5644 ± 0.0022 | 0.2395 ± 0.0004 |
| Random | 0.2662 ± 0.0623 | 0.4602 ± 0.0423 | 0.6479 ± 0.0342 | 40.0000 ± 9.0972 | 0.5165 ± 0.0011 | 0.2491 ± 0.0002 |


| Method | Damage (N·steps) | Severe Eps | Underrun (steps) | Episodes | BO CPU ms/step |
| --- | --- | --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 101.5205 ± 17.2043 | 0.4667 ± 0.1333 | 11.3333 ± 2.2603 | 22.0000 ± 0.5713 | 1.5878 ± 0.1194 |
| Ours-DualCensored | 92.1270 ± 13.6678 | 0.3000 ± 0.0977 | 7.5000 ± 1.7199 | 22.2333 ± 0.5564 | 2.6563 ± 0.1306 |
| Ours-Tobit (b_i=R, Overshoot) | 86.3675 ± 14.2527 | 0.3333 ± 0.0998 | 10.4000 ± 2.2827 | 21.7333 ± 0.4981 | 1.6767 ± 0.1064 |
| EA-Probit-01 | 94.3848 ± 13.7968 | 0.2667 ± 0.0821 | 8.6333 ± 1.7304 | 22.4333 ± 0.5311 | 1.6169 ± 0.0993 |
| EA-Clipped-Naive | 105.6213 ± 16.4298 | 0.4000 ± 0.1135 | 9.7000 ± 1.9793 | 22.3667 ± 0.5882 | 0.6981 ± 0.0457 |
| EA-Drop-Aborted | 96.8629 ± 16.1877 | 0.4000 ± 0.1135 | 7.3333 ± 1.6763 | 22.1333 ± 0.5828 | 0.6240 ± 0.0789 |
| CostDiv-Trap (EI_pu) | 113.7385 ± 17.1586 | 0.4000 ± 0.1232 | 9.3000 ± 1.6734 | 22.8000 ± 0.6599 | 2.9738 ± 0.1496 |
| MeanDelay-CBO | 12849.6583 ± 2155.4246 | 1.5667 ± 0.3096 | 45.0667 ± 7.0802 | 18.0000 ± 0.0000 | 0.7813 ± 0.0868 |
| SafeOpt | 2064.8228 ± 371.9958 | 0.1000 ± 0.0557 | 0.0000 ± 0.0000 | 18.0000 ± 0.0000 | 0.6655 ± 0.0799 |
| Guarded-SafeOpt | 19.1607 ± 3.3502 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 20.8667 ± 0.2336 | 0.6732 ± 0.0650 |
| Guarded-RoundRobin | 106.1048 ± 11.7114 | 0.2667 ± 0.0951 | 11.7333 ± 1.3095 | 23.6333 ± 0.4082 | 0.0735 ± 0.0410 |
| Safe-UCB-Bandit | 71.7558 ± 9.7064 | 0.1333 ± 0.0631 | 8.2333 ± 1.3576 | 21.8333 ± 0.4601 | 0.0208 ± 0.0208 |
| Random | 9312.8117 ± 1078.5945 | 1.0333 ± 0.2005 | 35.1000 ± 4.0820 | 18.0000 ± 0.0000 | 0.0868 ± 0.0484 |

### Exact two-sided paired p-values against fixed-threshold Tobit

Within each contrast, zero paired differences are omitted. Ties receive average ranks. The p-value enumerates the sign-permutation distribution by dynamic programming. All-zero contrasts have p = 1. P-values are unadjusted.

| Method | Feas75 | Safe Succ. | True Safety | Feas % | AUROC | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| Ours-DualCensored | 0.1508 | 0.1262 | 0.3709 | 1 | 0.2746 | 5.525e-06 |
| Ours-Tobit (b_i=R, Overshoot) | 1 | 0.5186 | 0.3804 | 0.5 | 0.5647 | 0.08774 |
| EA-Probit-01 | 0.1262 | 0.1502 | 0.1042 | 0.6072 | 0.3184 | 0.2286 |
| EA-Clipped-Naive | 0.4105 | 0.3692 | 0.2837 | 1 | 0.001038 | 0.0007296 |
| EA-Drop-Aborted | 0.5875 | 0.412 | 0.1571 | 1 | 0.06057 | 0.07324 |
| CostDiv-Trap (EI_pu) | 1 | 0.3974 | 0.792 | 0.2891 | 0.09056 | 0.2109 |
| MeanDelay-CBO | 0.3414 | 0.08093 | 0.02353 | 0.3438 | 1.061e-05 | 1.061e-05 |
| SafeOpt | 0.001833 | 0.001918 | 0.6482 | 0.001953 | 0.005383 | 4.408e-05 |
| Guarded-SafeOpt | 0.001833 | 0.001918 | 0.6482 | 0.001953 | 0.005383 | 3.904e-05 |
| Guarded-RoundRobin | 0.03838 | 0.08794 | 0.01546 | 0.05737 | 6.147e-08 | 0.3931 |
| Safe-UCB-Bandit | 0.7691 | 0.3579 | 0.4946 | 1 | 1.304e-08 | 0.4645 |
| Random | 0.2221 | 0.4812 | 0.02291 | 0.1153 | 1.863e-09 | 0.01454 |


| Method | Damage (N·steps) | Severe Eps | Underrun (steps) | Episodes | BO CPU ms/step |
| --- | --- | --- | --- | --- | --- |
| Ours-DualCensored | 0.714 | 0.25 | 0.03181 | 0.914 | 1.192e-07 |
| Ours-Tobit (b_i=R, Overshoot) | 0.3778 | 0.3438 | 0.3857 | 0.8202 | 0.4948 |
| EA-Probit-01 | 0.983 | 0.1094 | 0.1027 | 0.3993 | 0.8796 |
| EA-Clipped-Naive | 0.2872 | 0.5 | 0.3476 | 0.2567 | 8.345e-07 |
| EA-Drop-Aborted | 0.5822 | 0.75 | 0.01838 | 0.8195 | 4.083e-06 |
| CostDiv-Trap (EI_pu) | 0.07548 | 0.5312 | 0.2351 | 0.1317 | 1.49e-08 |
| MeanDelay-CBO | 3.725e-09 | 0.0008545 | 1.621e-05 | 3.278e-07 | 6.445e-06 |
| SafeOpt | 5.588e-09 | 0.02344 | 4.768e-07 | 3.278e-07 | 1.964e-05 |
| Guarded-SafeOpt | 0.0001106 | 0.001953 | 4.768e-07 | 0.07616 | 2.049e-07 |
| Guarded-RoundRobin | 0.8712 | 0.2103 | 0.6173 | 0.04257 | 3.725e-09 |
| Safe-UCB-Bandit | 0.2286 | 0.0437 | 0.3449 | 0.7146 | 1.863e-09 |
| Random | 1.863e-09 | 0.02289 | 8.591e-05 | 3.278e-07 | 3.725e-09 |

## Mechanism checks

Cost normalization changed the CEI choice to a shorter and less safe candidate 6.3333 ± 0.8127 times per seed at 300 s. Accumulated violations averaged 10.2000 ± 1.1197 for EI per unit time and 8.8333 ± 1.0001 for Tobit CEI.

Across 720 shared 4D rollouts, early abort saved 29.2% of deployment time and 99.1% of excess contact damage. 358 physical stops had a median log overshoot of 0.043. Identical safe-success outcomes for all matched rollouts: **True**.

## Nested-grid scaling at 300 s

The 2D slice holds pruning at 0.45 and stiffness at 0.9. The 3D slice holds stiffness at 0.9. Every slice uses the same simulator, first configuration and random streams, with the same four-mask M1 cost where applicable. Positive Δ favors fixed-threshold Tobit.
**Feas75**

| Method | 2D (16 cells) | 3D (64 cells) | 4D (256 cells) |
| --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 0.6648 ± 0.0159 | 0.5903 ± 0.0403 | 0.4101 ± 0.0612 |
| EA-Probit-01 | 0.6098 ± 0.0361 (Δ +0.0550, p=0.1985) | 0.5357 ± 0.0434 (Δ +0.0547, p=0.2611) | 0.3037 ± 0.0561 (Δ +0.1064, p=0.1262) |
| Guarded-RoundRobin | 0.6234 ± 0.0431 (Δ +0.0415, p=0.6657) | 0.3625 ± 0.0553 (Δ +0.2278, p=0.005668) | 0.2381 ± 0.0571 (Δ +0.1720, p=0.03838) |
| Safe-UCB-Bandit | 0.7063 ± 0.0130 (Δ -0.0415, p=0.02808) | 0.5932 ± 0.0465 (Δ -0.0029, p=0.1751) | 0.4454 ± 0.0579 (Δ -0.0353, p=0.7691) |

**AUROC**

| Method | 2D (16 cells) | 3D (64 cells) | 4D (256 cells) |
| --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 0.6689 ± 0.0098 | 0.6743 ± 0.0101 | 0.6616 ± 0.0098 |
| EA-Probit-01 | 0.6649 ± 0.0100 (Δ +0.0040, p=0.5699) | 0.6505 ± 0.0130 (Δ +0.0238, p=0.146) | 0.6465 ± 0.0103 (Δ +0.0151, p=0.3184) |
| Guarded-RoundRobin | 0.6551 ± 0.0064 (Δ +0.0138, p=0.146) | 0.6111 ± 0.0047 (Δ +0.0631, p=3.453e-05) | 0.5729 ± 0.0019 (Δ +0.0887, p=6.147e-08) |
| Safe-UCB-Bandit | 0.6374 ± 0.0044 (Δ +0.0315, p=0.005383) | 0.5938 ± 0.0045 (Δ +0.0805, p=8.326e-07) | 0.5644 ± 0.0022 (Δ +0.0972, p=1.304e-08) |

**Brier**

| Method | 2D (16 cells) | 3D (64 cells) | 4D (256 cells) |
| --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 0.2146 ± 0.0075 | 0.2275 ± 0.0035 | 0.2419 ± 0.0026 |
| EA-Probit-01 | 0.2051 ± 0.0060 (Δ -0.0094, p=0.01205) | 0.2288 ± 0.0033 (Δ +0.0013, p=0.9032) | 0.2402 ± 0.0028 (Δ -0.0017, p=0.2286) |
| Guarded-RoundRobin | 0.2055 ± 0.0031 (Δ -0.0091, p=0.1642) | 0.2371 ± 0.0011 (Δ +0.0096, p=0.009301) | 0.2390 ± 0.0004 (Δ -0.0028, p=0.3931) |
| Safe-UCB-Bandit | 0.2240 ± 0.0024 (Δ +0.0094, p=0.1706) | 0.2388 ± 0.0008 (Δ +0.0113, p=0.00256) | 0.2395 ± 0.0004 (Δ -0.0024, p=0.4645) |

**Delta convention:** Δ is Tobit minus baseline for Feas75 and AUROC, and baseline minus Tobit for Brier.
The paired change in the Tobit advantage from 16 to 256 cells is shown below.

| Method | Feas75 gap change | AUROC gap change |
| --- | --- | --- |
| EA-Probit-01 | 0.0514 ± 0.0842 (p=0.3589) | 0.0111 ± 0.0133 (p=0.4522) |
| Guarded-RoundRobin | 0.1305 ± 0.0871 (p=0.1502) | 0.0748 ± 0.0109 (p=9.984e-07) |
| Safe-UCB-Bandit | 0.0062 ± 0.0820 (p=0.8842) | 0.0657 ± 0.0111 (p=5.145e-06) |


### Identical-observation diagnostic

Each seed supplies 24 guarded rollouts in a shared order to both safety models. The 2D design revisits eight cells, while the 3D and 4D designs visit 24 distinct cells. Scores are evaluated on unqueried cells against exact physical safety. Timing-truncated physical labels are omitted in both models.
**Held-out physical Brier**

| Method | 2D | 3D | 4D |
| --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 0.1966 ± 0.0037 | 0.2367 ± 0.0031 | 0.2437 ± 0.0027 |
| EA-Probit-01 | 0.1986 ± 0.0038 (p=0.3184) | 0.2335 ± 0.0023 (p=0.1142) | 0.2457 ± 0.0027 (p=0.1403) |
| Ours-Tobit (b_i=R, Overshoot) | 0.2011 ± 0.0042 (p=2.049e-07) | 0.2421 ± 0.0036 (p=1.024e-07) | 0.2469 ± 0.0032 (p=4.968e-05) |

**Held-out physical probability MSE**

| Method | 2D | 3D | 4D |
| --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 0.0284 ± 0.0033 | 0.0511 ± 0.0030 | 0.0547 ± 0.0028 |
| EA-Probit-01 | 0.0304 ± 0.0034 (p=0.3184) | 0.0478 ± 0.0022 (p=0.1142) | 0.0567 ± 0.0027 (p=0.1403) |
| Ours-Tobit (b_i=R, Overshoot) | 0.0329 ± 0.0040 (p=2.049e-07) | 0.0565 ± 0.0036 (p=1.024e-07) | 0.0579 ± 0.0032 (p=4.968e-05) |

**Mean predicted minus true physical safety**

| Method | 2D | 3D | 4D |
| --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | -0.0648 ± 0.0120 | -0.0836 ± 0.0121 | -0.0159 ± 0.0101 |
| EA-Probit-01 | -0.0526 ± 0.0117 (p=0.06356) | -0.0506 ± 0.0126 (p=3.05e-05) | 0.0144 ± 0.0119 (p=8.326e-07) |
| Ours-Tobit (b_i=R, Overshoot) | -0.0735 ± 0.0133 (p=6.91e-07) | -0.1020 ± 0.0128 (p=1.863e-09) | -0.0432 ± 0.0108 (p=1.863e-09) |

**Held-out local Fisher variance**

This uses oracle Fisher curvature at the queried latent risks and propagates it through the shared GP kernel. Lower values indicate greater expected local uncertainty reduction. The adaptive BO policies do not use this oracle diagnostic.

| Method | 2D | 3D | 4D |
| --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 0.1920 ± 0.0069 | 0.2087 ± 0.0027 | 0.2962 ± 0.0017 |
| EA-Probit-01 | 0.2123 ± 0.0068 (p=1.863e-09) | 0.2336 ± 0.0025 (p=1.863e-09) | 0.3104 ± 0.0017 (p=1.863e-09) |

## 4D checkpoint trajectories

Plot-ready paired records and all metric-level statistics for every method and checkpoint are in `synth_4d_results.json`.

| Method | 180 s Feas75 | 240 s Feas75 | 300 s Feas75 | 450 s Feas75 |
| --- | --- | --- | --- | --- |
| Ours-Tobit (b_i=0) | 0.3501 ± 0.0600 | 0.4434 ± 0.0535 | 0.4101 ± 0.0612 | 0.5187 ± 0.0544 |
| EA-Probit-01 | 0.3063 ± 0.0559 | 0.3020 ± 0.0523 | 0.3037 ± 0.0561 | 0.3810 ± 0.0577 |
| Guarded-RoundRobin | 0.2381 ± 0.0571 | 0.2381 ± 0.0571 | 0.2381 ± 0.0571 | 0.2381 ± 0.0571 |
| Safe-UCB-Bandit | 0.4338 ± 0.0542 | 0.4257 ± 0.0595 | 0.4454 ± 0.0579 | 0.5315 ± 0.0532 |
| SafeOpt | 0.6805 ± 0.0000 | 0.6805 ± 0.0000 | 0.6805 ± 0.0000 | 0.6805 ± 0.0000 |
| Guarded-SafeOpt | 0.6805 ± 0.0000 | 0.6805 ± 0.0000 | 0.6805 ± 0.0000 | 0.6805 ± 0.0000 |
| MeanDelay-CBO | 0.3591 ± 0.0634 | 0.3944 ± 0.0642 | 0.3709 ± 0.0646 | 0.3566 ± 0.0665 |
| Ours-Tobit (b_i=R, Overshoot) | 0.3072 ± 0.0547 | 0.4130 ± 0.0525 | 0.4190 ± 0.0567 | 0.5070 ± 0.0482 |
| CostDiv-Trap (EI_pu) | 0.3948 ± 0.0580 | 0.4348 ± 0.0514 | 0.4450 ± 0.0552 | 0.4716 ± 0.0507 |

## Simulator and policy details

- The edge decoder's latency rises with depth and retained-token fraction. Gaussian latency jitter is clipped at three standard deviations and an independent 200 ms burst occurs with probability 0.15. Latency rounds up to a 90 ms control tick. A bounded double buffer executes a chunk of length s while the next chunk decodes. A renewal has duration delay + s and incurs max(delay − s, 0) stalled ticks. Timing failure occurs on the first tick above the 16-tick budget. The truth calculation uses a discrete renewal recursion for the exact timing probability, with a partial final cycle.
- Underflow shock uses the configuration's steady renewal rate as a load proxy. Realized stalls delay contact onset. The full-horizon log peak has independent Gaussian noise with sigma 0.35. Contact rises at discrete load updates, can jump above 50 N and then unloads. Timing and physical failures are independent at a fixed configuration under this construction. The exact true safe-success probability is their joint survival probability times the configured goal success probability.
- Early abort retains the trigger tick and stops at the first timing or force crossing, with 1.5 s recovery. Full horizons take 160 control ticks, a 1.5 s reset and one decoder startup. Damage sums positive force excess above 50 N in N·steps. A severe episode exceeds 100 N within executed steps. Underrun totals executed stalled ticks. Episodes are paired by seed, physical grid cell and visit number. Each checkpoint reads the latest completed episode and excludes in-flight observations.
- M1 independently resamples ten raw open-loop prefix timestamps per mask and depth. The profiler charges each deepest pass across all four masks and shares depth-prefix measurements. The bootstrap uses the timestamps and queue geometry alone. The E2E clock adds profiling and bootstrap time where used, modeled deployment time and measured policy wall time. BO CPU ms/step means ms per completed BO query and includes fitting, prediction and query selection.
- Tobit, Probit, clipped and drop variants share the Matérn-5/2 ARD kernel, safety prior and noise scale, guard, M1, reward surrogate, CEI and recommendation rule. A timing-first abort leaves the physical label unobserved. The dual variant fuses physical and survival probabilities by their geometric mean. The cost-divided variant uses the same Tobit safety posterior as the primary policy and divides CEI by modeled time to either guard stop. Cost inversions count queries that cost division changes to a shorter and less safe candidate.
- MeanDelay-CBO uses full horizons and a Gaussian GP on the maximum of the physical and mean-delay log margins. Both SafeOpt variants receive the common anchor's feasibility certificate and use finite-grid lower confidence bounds with Lipschitz reachability, potential maximizers and expanders. Their GP uses unit-scale binary safety observations. The certificate applies to the anchor only. This is a finite-grid Lipschitz SafeOpt implementation (Sui et al., ICML 2015).
- Guarded-RoundRobin cycles through M1-eligible arms. Safe-UCB-Bandit selects by the 90th posterior reward percentile among arms whose M1-weighted 90th safety percentile clears 0.75. Both use identical independent Beta posteriors for physical safety and safe success. Random samples uniformly after the common first episode and completes full horizons. Its independent Beta safety estimates support AUROC and Brier. Each method deploys a previously observed arm. CEI and no-GP guarded methods maximize estimated safe success among arms with predicted safety ≥0.75, falling back to the safest predicted observed arm.
- AUROC uses fractional positive and negative masses per configuration and half-credit ties. Brier is the expected Bernoulli Brier loss under exact oracle probabilities. The JSON includes coverage, guardrail counts and recommendation IDs by seed.

Theorem 1 establishes a local information ordering under its Gaussian censoring model. The identical-observation diagnostic assesses prediction under that observation design, while the adaptive study measures the combined effect of model fit, acquisition, sampling and recommendation. The nested slices vary both dimension and the feasible fraction, so they characterize this simulator's scaling behavior.

Reproduce from this directory with `python -B run_benchmark.py` using NumPy, SciPy and PyYAML.
