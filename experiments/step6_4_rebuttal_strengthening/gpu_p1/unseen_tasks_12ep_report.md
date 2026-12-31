# P1 GPU Part 1 — Expanded unseen-task generalization

SmolVLA ran live on the RTX 4080 SUPER for 48 full-horizon LIBERO-Spatial episodes across Tasks 4–7 and States 0–2. Each configuration covered all 12 scenarios. All four configurations matched the settled-state SHA-256 on every scenario. The four scenarios shared with the earlier unseen-task split also matched the archived hashes.

Total collection wall time was **1210.60 s** including model loading, warmup, and simulator startup and teardown. Timed rollouts summed to **1102.92 s**. On resume, the collection stopwatch continues from the last saved episode.

Safe and safe success use the full-horizon definitions from the reference evaluator. Success requires task completion. Damage sums per-step contact force in excess of 50 N. Underrun counts steady steps after cold start. G3 and G4 damage and underrun use the exact early-abort prefixes of the live traces.

## Expanded unseen tasks

| (s, K) | Episodes | Raw success | Guard-3 safe | Guard-3 safe success | Guard-4 safe | Guard-4 safe success | Damage raw / G3 / G4 | Underrun raw / G3 / G4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (14, 2) | 12 | 83.3% | 75.0% | 58.3% | 50.0% | 50.0% | 229.77 / 111.05 / 111.05 | 0 / 0 / 0 |
| (22, 2) | 12 | 50.0% | 75.0% | 41.7% | 33.3% | 25.0% | 343.03 / 173.07 / 173.07 | 0 / 0 / 0 |
| (8, 2) | 12 | 75.0% | 66.7% | 41.7% | 41.7% | 41.7% | 428.84 / 145.66 / 145.66 | 3 / 3 / 3 |
| (4, 10) | 12 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 6,423.49 / 0.00 / 0.00 | 918 / 223 / 223 |

## Archived unseen initial states

The read-only archive contains 20 episodes across five configurations. Configuration (14, 4) was evaluated only in the archive.

| (s, K) | Episodes | Raw success | Guard-3 safe | Guard-3 safe success | Guard-4 safe | Guard-4 safe success | Damage raw / G3 / G4 | Underrun raw / G3 / G4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (14, 2) | 4 | 50.0% | 75.0% | 50.0% | 50.0% | 50.0% | 227.27 / 0.00 / 0.00 | 0 / 0 / 0 |
| (22, 2) | 4 | 25.0% | 100.0% | 25.0% | 50.0% | 25.0% | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| (8, 2) | 4 | 50.0% | 75.0% | 50.0% | 75.0% | 50.0% | 323.44 / 139.49 / 0.00 | 4 / 4 / 3 |
| (4, 10) | 4 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 71.12 / 0.00 / 0.00 | 319 / 86 / 86 |
| (14, 4) | 4 | 25.0% | 50.0% | 25.0% | 25.0% | 25.0% | 35.94 / 35.94 / 32.69 | 0 / 0 / 0 |

## Pooled results for matched configurations

Each matched configuration contributes 12 expanded unseen-task episodes and four archived unseen-initial-state episodes. The pooled rates weight each episode equally. The two splits have different sources of held-out variation.

| (s, K) | Episodes | Raw success | Guard-3 safe | Guard-3 safe success | Guard-4 safe | Guard-4 safe success | Damage raw / G3 / G4 | Underrun raw / G3 / G4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (14, 2) | 16 | 75.0% | 75.0% | 56.2% | 50.0% | 50.0% | 457.04 / 111.05 / 111.05 | 0 / 0 / 0 |
| (22, 2) | 16 | 43.8% | 81.2% | 37.5% | 37.5% | 25.0% | 343.03 / 173.07 / 173.07 | 0 / 0 / 0 |
| (8, 2) | 16 | 68.8% | 68.8% | 43.8% | 50.0% | 43.8% | 752.27 / 285.14 / 145.66 | 7 / 7 / 6 |
| (4, 10) | 16 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 6,494.60 / 0.00 / 0.00 | 1237 / 309 / 309 |
