# CensoredSafeBO LaTeX Tables Verification Report

- **Generator**: `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\paper_assets\tables\build_latex_tables.py`
- **All Automated Assertions**: **PASSED** (balanced braces, balanced environments, consistent `&` column counts across all `tabular` blocks, 100% BibTeX key verification, zero `NaN`/`None` leaks, Wilcoxon `per_seed` cross-check vs `gap3d` `< 1e-12`).

## Generated `.tex` Files

| File | Tabulars & Cols | Cited Keys Verified | SHA-256 |
|---|---|---|---|
| `table2_smolvla_main.tex` | #1: `lccccccccc` (10 cols, 26 rows) | -- | `203bd4dffb0df19505c78e1a7195aa1979459480962a478ad531002f7d9be543` |
| `table3_ablations.tex` | #1: `lcccccccc` (9 cols, 11 rows); #2: `lccccccc` (8 cols, 4 rows); #3: `lccccccc` (8 cols, 15 rows); #4: `llcccccc` (8 cols, 17 rows) | -- | `dc2bc55d670095c27ff888f268aaa3dce52c8a4a1ba045c20261db97e2b15bd1` |
| `table4_cross_arch_and_gen.tex` | #1: `lccccccc` (8 cols, 16 rows); #2: `lcccccc` (7 cols, 12 rows); #3: `clccccccc` (9 cols, 7 rows) | -- | `bac8cf4a79a9866bc099a97d936dd1a9475af55e9198b2a94dd9f1a0ff0d9be2` |
| `table5_synth_4d.tex` | #1: `lccccccccc` (10 cols, 16 rows) | -- | `d5058b0e603fd9cfcb7792f0c69e8cd59ac22e9455724fc1c69074df6528fde8` |

## Source Artifact SHA-256 Checksums

| Source Artifact | Exists | SHA-256 |
|---|---|---|
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_2_online_libero\step6_2_bo_results_v2.json` | Yes | `c485e78aed4466f0bfa5066cb15b8d7471cb53535e76a07b3c9cd533a86dd552` |
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\paper_assets\gap3_ablations_results.json` | Yes | `fe4b268b647fa64011fae1214993cd284d502bd442933d7bc4b6950464c0edba` |
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_2_online_libero\generalization_summary.json` | Yes | `8f9fa29c6dfa81a46723f0bdf085c4ed1022f57c35bc76f255c4eeec48128202` |
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_3_fastvla\step6_3_jit10hz_bo_results.json` | Yes | `45a44b175967565e9d3df2d376a220ec1da81d4abadc543837e401c41762676f` |
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_3_fastvla\step6_3_jit10hz_sensitivity_j80.json` | Yes | `ecfeb3d7867fee59ab446ca84fab1cd61cb194cf067816e2a10601898da2b995` |
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_4_rebuttal_strengthening\cpu_p0\p0_rebuttal_results.json` | Yes | `8a74c7c8f803ee2c5f5452fc35a55b3fb1b654d864e2fdc4d4a588f14c55a06d` |
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_4_rebuttal_strengthening\synth_4d\v2\synth_4d_v2_results.json` | Yes | `90dccba853fc38470783fcbf5d3c3f6313c314cd1afbc5003130838b9e4ed9d0` |
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_4_rebuttal_strengthening\gpu_p1\unseen_tasks_12ep_summary.json` | Yes | `a064858e6c9c71007cca88792e49120f8226b05fb6883197f02713a1426dcec0` |
| `E:\shiyansheji\ideas\mainline_censored_safe_vla_bo\experiments\step6_4_rebuttal_strengthening\gpu_p1\live_bo_420s_10seed_summary.json` | Yes | `b7c48b6983443ebf5e68f01aa1f04c3bc37ca0657ea858650c966c2bd73e8f2e` |

## Elsevier compile and measured widths

The full verification build used the manuscript's bundled elsarticle class with final, 5p, twocolumn, and authoryear options. The 23-page PDF compiled with **0 Overfull \hbox warnings** and **0 oversized floats**. The build included Table 5 via a temporary experiment-section input. The text width was **522.0 pt** and the single-column width was **252.0 pt**. Table 2 used scriptsize and a tabcolsep of **3.4 pt**.

Values below are TeX-point widths measured from the typeset alignment boxes. Individual columns run left to right and include spacing. The last displayed digit can differ when summing independently rounded widths.

| Table and panel | Tabular width (pt) | Column widths (pt) |
|---|---:|---|
| 2 | 487.58159 | 160.81650, 29.99560, 42.14003, 47.20270, 33.55157, 45.55273, 40.17506, 35.82835, 31.29704, 21.02199 |
| 3A | 476.45767 | 146.63454, 34.89986, 28.99397, 43.05023, 49.51006, 49.14500, 49.14500, 34.90395, 40.17506 |
| 3B | 481.58390 | 111.89297, 77.00851, 73.48903, 32.82733, 42.14003, 47.20270, 48.51166, 48.51166 |
| 3C | 433.66278 | 94.24788, 79.76718, 29.99560, 42.14003, 34.90395, 42.64740, 52.67500, 57.28574 |
| 3D | 394.35641 | 71.49373, 77.71516, 65.89726, 29.99560, 42.14003, 47.20270, 34.90395, 25.00798 |
| 4A | 448.85938 | 133.87393, 42.14003, 40.17506, 65.45938, 29.99560, 47.20270, 40.17506, 49.83760 |
| 4B | 384.75577 | 53.09444, 19.75964, 59.36244, 36.75120, 58.51506, 76.00093, 81.27205 |
| 4C | 382.85602 | 28.77911, 65.89726, 41.30838, 52.26653, 29.99560, 42.14003, 47.20270, 35.09134, 40.17506 |
| 5 | 409.92921 | 83.52864, 29.99560, 29.99560, 47.20270, 33.55157, 35.82835, 29.18857, 39.42456, 40.17506, 41.03854 |

The Table 5 scaling and Fisher note fits on one line. Both sets of four tables are byte-identical. The checked source-artifact and Table 1 hashes matched their pre-edit hashes.

## Numeric and figure checks

- Recomputed 24 paired P0 tests for new Table 2 rows, 40 paired P0 tests for Table 4A, 24 displayed live comparisons, and the 117 Table 5 metric/marker cells from paired seed records. Checked the new Table 3C tests and all nine Table 4B rows. The archived Ours-DualCensored underrun marker follows the recorded p = 0.0021830447.
- The empirical M1 Table 2 row uses **22.9 episodes**, from the verified mean of 22.8666667. The SLA M1 row displays 23.0.
- Visually checked both 300-DPI PNGs for clipping and overlap among titles, labels, legends, bars, and whiskers. The renderer also passed text/legend bounds and separation checks. Both PDFs measure 7.16 inches across and contain exactly three labeled panels.
- Fig. 6 (2148 by 804 px) reproduces the 300 s and 420 s checkpoint means and SEs relative to the corresponding MeanDelay-CBO mean. The 300 s damage and underrun reductions are 6.2 and 8.4 times, respectively, with p = 0.001953125 each.
- Fig. 7 (2148 by 846 px) uses the four configurations shared across splits. Configuration (14,2) achieves 75.0% safety and zero underrun on both splits. Its safe success ties (8,2) at 50.0% on held-out states and leads at 58.3% on held-out tasks. Table 4B includes the archived-only (14,4) row.
- Both manuscript figure PDFs matched the generated PDFs byte for byte.
