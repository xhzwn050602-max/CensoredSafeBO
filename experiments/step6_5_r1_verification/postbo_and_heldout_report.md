# Independent Post-BO Live Evaluation & Expanded Held-Out Generalization (RTX 4080 SUPER)

Collected **108** fresh, un-cached full-horizon SmolVLA episodes under the exact fresh-worker reference protocol.

## Split A: Independent Post-BO Evaluation (Tasks 0–3, Unseen States 2–4; 12 episodes/config)

| (s, K) | n | Raw Succ. | Guard-3 Safe (95% CI) | Guard-3 Safe Succ. | Guard-4 Safe | Raw/G3 Damage | Raw/G3 Underrun |
|---|---:|---:|---:|---:|---:|---:|---:|
| (8,2) | 12 | 33.3% | 8/12 = 66.7% [34.9%, 90.1%] | 33.3% | 50.0% | 225.1 / 66.9 | 16 / 13 |
| (8,4) | 12 | 41.7% | 9/12 = 75.0% [42.8%, 94.5%] | 41.7% | 50.0% | 917.1 / 169.7 | 42 / 31 |
| (14,2) | 12 | 50.0% | 9/12 = 75.0% [42.8%, 94.5%] | 41.7% | 75.0% | 472.9 / 190.0 | 0 / 0 |
| (14,7) | 12 | 0.0% | 2/12 = 16.7% [2.1%, 48.4%] | 0.0% | 0.0% | 3521.8 / 1221.0 | 12 / 1 |
| (22,2) | 12 | 25.0% | 9/12 = 75.0% [42.8%, 94.5%] | 25.0% | 58.3% | 69.3 / 69.3 | 0 / 0 |
| (22,4) | 12 | 0.0% | 7/12 = 58.3% [27.7%, 84.8%] | 0.0% | 50.0% | 217.7 / 94.7 | 4 / 4 |

## Independent Post-BO Rescoring of 10-Seed Live Stopwatch BO Recommendations (12 Unseen States/Config)

| Cutoff | Method | Post-BO Feas75 | Post-BO Safe Succ. | Post-BO True Safety | Post-BO Feas. % |
|---|---|---:|---:|---:|---:|
| 240 s | Ours-Tobit | 0.217 ± 0.062 | 0.350 ± 0.021 | 0.717 ± 0.014 | 60.0% |
| 240 s | EA-Probit-01 | 0.233 ± 0.065 | 0.367 ± 0.018 | 0.717 ± 0.014 | 60.0% |
| 240 s | MeanDelay-CBO | 0.275 ± 0.062 | 0.342 ± 0.042 | 0.717 ± 0.018 | 70.0% |
| 300 s | Ours-Tobit | 0.192 ± 0.066 | 0.325 ± 0.040 | 0.700 ± 0.018 | 50.0% |
| 300 s | EA-Probit-01 | 0.233 ± 0.065 | 0.367 ± 0.018 | 0.717 ± 0.014 | 60.0% |
| 300 s | MeanDelay-CBO | 0.275 ± 0.062 | 0.308 ± 0.054 | 0.667 ± 0.058 | 70.0% |
| 420 s | Ours-Tobit | 0.150 ± 0.063 | 0.317 ± 0.039 | 0.692 ± 0.018 | 40.0% |
| 420 s | EA-Probit-01 | 0.208 ± 0.069 | 0.375 ± 0.014 | 0.708 ± 0.014 | 50.0% |
| 420 s | MeanDelay-CBO | 0.192 ± 0.066 | 0.292 ± 0.052 | 0.650 ± 0.057 | 50.0% |

## Expanded Unseen Tasks (Tasks 4–7, States 0–5; 24 episodes/config) & Pooled Held-Out (36 episodes/config)

| Split | (s, K) | n | Raw Succ. | Guard-3 Safe (95% CI) | Guard-3 Safe Succ. | Raw/G3 Damage | Raw/G3 Underrun |
|---|---|---:|---:|---:|---:|---:|---:|
| Unseen Tasks (24 ep) | (14,2) | 24 | 66.7% | 18/24 = 75.0% [53.3%, 90.2%] | 50.0% | 317.1 / 150.2 | 0 / 0 |
| Unseen Tasks (24 ep) | (8,2) | 24 | 62.5% | 17/24 = 70.8% [48.9%, 87.4%] | 45.8% | 477.1 / 172.7 | 11 / 8 |
| Unseen Tasks (24 ep) | (22,2) | 24 | 50.0% | 18/24 = 75.0% [53.3%, 90.2%] | 37.5% | 430.3 / 226.4 | 0 / 0 |
| Pooled Held-Out (36 ep) | (14,2) | 36 | 61.1% | 27/36 = 75.0% [57.8%, 87.9%] | 47.2% | 790.0 / 340.2 | 0 / 0 |
| Pooled Held-Out (36 ep) | (8,2) | 36 | 52.8% | 25/36 = 69.4% [51.9%, 83.7%] | 41.7% | 702.1 / 239.6 | 27 / 21 |
| Pooled Held-Out (36 ep) | (22,2) | 36 | 41.7% | 27/36 = 75.0% [57.8%, 87.9%] | 33.3% | 499.5 / 295.7 | 0 / 0 |
