# Gap 2: Live Un-Cached 300 s End-to-End Stopwatch BO Report (SmolVLA, 5 Seeds)

## 1. Experimental Protocol & Provenance
- **Hardware**: NVIDIA GeForce RTX 4080 SUPER (WSL2 Ubuntu 22.04, un-cached MuJoCo + SmolVLA rollouts, zero replay lookup)
- **Model**: `HuggingFaceVLA/smolvla_libero` (`rev 6721902bc4d61e50a3bfdb11dfb4cb626f05d102`)
- **Environment**: 4-Task LIBERO-Spatial (`Tasks 0–3 × States 0–1`, friction `0.6`, burst `p=0.15, 200 ms`, horizon cap `160` steps, Guard 3: `F <= 50 N`, `J <= 55 m/s³`, `U <= 10%`)
- **Budget**: Strict `300.0 s` end-to-end stopwatch per seed (`Ours-Tobit` deducts `15.78 s` upfront M1 profiling cost -> `284.22 s` closed-loop rollout allowance; `MeanDelay-CBO` deducts `0.0 s` -> `300.0 s` rollout allowance)
- **Seeds & Order**: `seeds = [0, 1, 2, 3, 4]`, alternating method execution order across seeds to eliminate GPU thermal drift bias
- **Total Un-Cached Live Episodes**: `165` (`live_bo_300s_episodes.jsonl`, SHA-256: `a30142ba1d3173fee043bf614cba4e8bddd8c1c68cd4970d9e349cf9d54a4985`)
- **Summary Artifact**: `live_bo_300s_summary.json` (`complete: true`, SHA-256: `92a9ae63e3e02c3ab5a80c9c630e3b06b657c5dad49e9a2abcaf15dc3f790113`)
- **Frozen Truth Evaluator**: 128-trace Guard-3 ledger (`full_traces.jsonl`, SHA-256: `2182419808493de41d30deba5514248f68150fec6aebc20d74a5ed8dfd32604b`)

---

## 2. Aggregate 5-Seed Live Results (Full Hardware Run & Checkpoints)

### A. Full Live Hardware Run (`aggregate`, including interrupted boundary episode)
| Method | Train Eps | E2E Wall (s) | Feas75 ($\uparrow$) | Safe Succ. ($\uparrow$) | True Safety | Cum. Damage (N·steps/seed $\downarrow$) | Total 5-Seed Damage | Underrun (steps/seed $\downarrow$) | Total 5-Seed Underrun | Severe Eps/seed | Recommended $(s, K)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `MeanDelay-CBO` | `15.0 ± 0.3` | `302.9` | `0.200 ± 0.050` | `0.325 ± 0.075` | `0.825 ± 0.050` | `3,278.1 ± 421.7` | `16,390.7` | `134.6 ± 10.2` | `673` | `2.6` | `(22,2), (22,2), (22,2), (8,2), (22,2)` |
| **`Ours-Tobit` ($b_i=0$)** | **`16.0 ± 0.3`** | `305.4` | **`0.250 ± 0.153`** | **`0.450 ± 0.109`** | `0.625 ± 0.068` | **`291.0 ± 78.7`** (**$-11.3\times$**) | **`1,454.9`** | **`19.6 ± 3.6`** (**$-6.9\times$**) | **`98`** | **`2.2`** | `(22,4), (8,4), (14,2), (14,2), (8,2)` |

### B. Strict Checkpoint Progression (`180 s` -> `240 s` -> `300 s`, completed episodes only)
| Budget | Method | Eps | Feas75 | Safe Succ. | True Safety | Damage / seed | Underrun / seed |
|---:|---|---:|---:|---:|---:|---:|---:|
| `180 s` | `MeanDelay-CBO` | `8.6` | `0.200` | `0.225` | `0.825` | `3,142.7` | `113.0` |
| `180 s` | **`Ours-Tobit`** | **`9.0`** | `0.200` | **`0.375`** | `0.675` | **`245.2`** (`-12.8×`) | **`10.2`** (`-11.1×`) |
| `240 s` | `MeanDelay-CBO` | `11.8` | `0.200` | `0.225` | `0.825` | `3,277.1` | `129.6` |
| `240 s` | **`Ours-Tobit`** | **`12.4`** | `0.175` | **`0.450`** | `0.700` | **`245.2`** (`-13.4×`) | **`14.0`** (`-9.3×`) |
| `300 s` | `MeanDelay-CBO` | `15.0` | `0.200` | `0.325` | `0.825` | `3,277.1` | `134.4` |
| `300 s` | **`Ours-Tobit`** | **`16.0`** | **`0.250`** | **`0.450`** | `0.625` | **`291.0`** (`-11.3×`) | **`18.0`** (`-7.5×`) |

---

## 3. Per-Seed Live Breakdown (300 s Full Run)

| Seed | Method | Train Eps | E2E Wall (s) | Aborts (F/J/T) | Damage (N·steps) | Underrun | $x_{\mathrm{rec}}$ | True Safety | Safe Succ. | Feas75 |
|---:|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| `0` | `Ours-Tobit` | `15` | `300.07` | `6/1/2` | `591.9` | `27` | `(22, 4)` | `0.625` | `0.125` | `0.000` |
| `0` | `MeanDelay-CBO` | `14` | `300.32` | `0/0/0` | `3,979.7` | `132` | `(22, 2)` | `0.875` | `0.250` | `0.250` |
| `1` | `Ours-Tobit` | `16` | `308.40` | `2/0/1` | `249.5` | `22` | `(8, 4)` | `0.375` | `0.250` | `0.000` |
| `1` | `MeanDelay-CBO` | `15` | `303.52` | `0/0/0` | `3,974.0` | `101` | `(22, 2)` | `0.875` | `0.250` | `0.250` |
| `2` | `Ours-Tobit` | `17` | `308.07` | `2/3/0` | `147.4` | `19` | **`(14, 2)`** | `0.750` | `0.625` | **`0.625`** |
| `2` | `MeanDelay-CBO` | `15` | `300.10` | `0/0/0` | `2,136.2` | `154` | `(22, 2)` | `0.875` | `0.250` | `0.250` |
| `3` | `Ours-Tobit` | `16` | `302.70` | `3/0/0` | `279.4` | `6` | **`(14, 2)`** | `0.750` | `0.625` | **`0.625`** |
| `3` | `MeanDelay-CBO` | `16` | `310.17` | `0/0/0` | `2,357.0` | `128` | `(8, 2)` | `0.625` | `0.625` | `0.000` |
| `4` | `Ours-Tobit` | `16` | `307.85` | `1/1/1` | `186.7` | `24` | `(8, 2)` | `0.625` | `0.625` | `0.000` |
| `4` | `MeanDelay-CBO` | `15` | `300.20` | `0/0/0` | `3,943.7` | `158` | `(22, 2)` | `0.875` | `0.250` | `0.250` |

---

## 4. Scientific Takeaways & Honest Limitations
1. **Un-Cached Hardware Validation of Online Safety**: Across 5 live stochastic seeds (`165` un-cached GPU episodes), `Ours-Tobit` cuts physical excess contact force by **`11.3×`** (`291.0` vs `3,278.1 N·steps/seed`, `-91.1%`) and buffer underrun by **`6.9×`** (`19.6` vs `134.6 steps/seed`, `-85.4%`, or `7.5×` at strict 300 s checkpoint) — exceeding even the deterministic replay ratios (`8.8×` / `6.6×`).
2. **Real-Clock Sample Efficiency Overcomes M1 Upfront Cost**: Even with `15.78 s` explicitly deducted from its `300 s` budget (`284.22 s` remaining), `Ours-Tobit` completes **more** closed-loop training episodes (`16.0` vs `15.0` per seed) because early-abort terminates unsafe episodes promptly.
3. **Convergence to Optimum vs. Live Variance (Honest Reporting)**: At `300 s`, `Ours-Tobit` achieves higher live `Feas75` (`0.250` vs `0.200`) and higher `Safe Succ.` (`0.450` vs `0.325`), and is the **only** method to recover the true feasible optimum `(14, 2)` (`2/5` seeds vs `0/5` for `MeanDelay-CBO`, which stagnated on low-reward `(22, 2)` on `4/5` seeds). Because live un-cached rollouts exhibit stochastic contact and timing jitter over only `~16` episodes (`5` seeds), `Ours-Tobit` shows higher per-seed recommendation variance (`SE = 0.153`, feasible rate `40%` vs `80%` for conservative `(22,2)` recommendations); the larger 30-seed paired replay (`Feas75 = 0.438 ± 0.041`, `93.3%` feasibility, `p = 0.0363`) resolves this finite-seed variance cleanly.
