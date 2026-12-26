# Evaluation, Differential Verification & Scale Benchmarks

All measurements below were collected on `2026-12-10` using pinned toolchain `moonc v0.10.14+7d59c7ec9` (`moon 0.1.20260920`), Node.js `v26.14.0`, Python `scikit-learn 1.6.1`, `scipy 1.15.3`, and `numpy 2.1.3` on Windows x64.

## 1. Differential Verification vs `scikit-learn 1.6.1` (`scripts/verify_sklearn.py`)

Compiled MoonBit JS output (`Dou292/moon_hdbscan/io`) is compared directly against `sklearn.cluster.HDBSCAN` and an independent MST verifier:

| Test Case | Shape | Clusters | Core Dist Max Err | MST Weight Err | ARI vs `sklearn` | Prob Max Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `iris_eom_mcs5` (UCI Iris) | 150 × 4 | 2 | `4.44e-14` | `3.27e-13` | `1.000000` | `1.36e-13` |
| `iris_leaf_mcs5_notie` (UCI Iris, tie-broken) | 150 × 4 | 6 | `4.81e-14` | `4.26e-13` | `1.000000` | `2.97e-13` |
| `iris_precomputed_eom_notie` | 150 × 150 | 2 | `0.00e+00` | `1.42e-14` | `1.000000` | `0.00e+00` |
| `iris_eps_0.4` (`cluster_selection_epsilon`) | 150 × 4 | 2 | `4.44e-14` | `3.27e-13` | `1.000000` | `1.36e-13` |
| `wine_std_eom_mcs8_ms4` (UCI Wine std) | 178 × 13 | 2 | `2.22e-15` | `1.14e-13` | `1.000000` | `9.99e-16` |
| `wine_std_manhattan_leaf` (L1 + Leaf) | 178 × 13 | 5 | `0.00e+00` | `2.27e-13` | `1.000000` | `0.00e+00` |
| `multidensity_eom_mcs10_ms5` | 240 × 2 | 4 | `8.54e-14` | `1.71e-13` | `1.000000` | `1.51e-12` |
| `multidensity_alpha_1.5` (`alpha=1.5`) | 240 × 2 | 4 | `8.54e-14` | `2.42e-13` | `1.000000` | `0.00e+00` |
| `single_blob_allow_false` | 30 × 2 | 0 | `1.11e-16` | `8.88e-16` | `1.000000` | `0.00e+00` |
| `single_blob_allow_true` | 30 × 2 | 1 | `1.11e-16` | `8.88e-16` | `1.000000` | `0.00e+00` |
| `single_blob_allow_true_eps0.35` | 30 × 2 | 1 | `1.11e-16` | `8.88e-16` | `1.000000` | `4.44e-16` |
| `penguins_cc0_eom_mcs10_ms5` (Palmer Penguins `CC0`) | 342 × 4 | 2 | `3.77e-15` | `2.84e-14` | `1.000000` | `7.99e-15` |

> **Quantized Tie-Breaking Note**: Raw UCI Iris (`150 × 4`, rounded to 0.1 cm) contains **131 tied MST edges out of 149** across 25 distinct edge weights. In `Leaf` mode on raw quantized Iris (`iris_leaf_mcs5_raw_ties`), both implementations find 6 clusters with identical MST total weight (`err = 3.27e-13`), while two tied boundary points shift between leaf/noise (`ARI = 0.923491`). Breaking ties by `1e-7` (`iris_leaf_mcs5_notie`) restores `ARI = 1.000000` and `prob_err = 2.97e-13`.

### Multi-Density Non-Convex Baseline Comparison (`240 × 2`, 4 True Clusters + 20 Noise Points)

On the seeded multi-density benchmark (two crescent moons + one tight Gaussian cluster + one wide Gaussian cluster + uniform background noise), evaluated on the 220 signal points:

| Algorithm | Signal ARI |
| --- | ---: |
| **`Dou292/moon_hdbscan` (`min_cluster_size=10, min_samples=5`)** | **`1.0000`** |
| `KMeans (k=4)` | `0.6872` |
| `DBSCAN (eps=0.35, min_samples=5)` | `0.4692` |
| `DBSCAN (eps=1.20, min_samples=5)` | `0.6670` |

## 2. Dual-Path MST Equivalence & Scale Benchmarks (`scripts/verify_stage2.py`, `scripts/benchmark_scale.py`)

Across **50 randomized, collinear, and exact-duplicate datasets** spanning dimensions $D \in \{1, 2, 3, 5, 8\}$ and four metrics (`Euclidean`, `Manhattan`, `Chebyshev`, `Minkowski(3.0)`), `KdTreeBoruvka` matched exact `Prim` with:
- `max_core_err = 0.00e+00`
- `max_mst_rel_err = 6.72e-16`

End-to-end scale comparison on `js --release` (median of 3 runs, wall time includes Node process startup and JSON serialization):

| N | D | Prim Evals | KdTreeBoruvka Evals | Pruned (%) | Prim Median (s) | KdTreeBoruvka Median (s) | MST Weight Diff |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | 2 | 239,400 | 68,844 | 71.2% | 0.098 | 0.098 | `8.53e-14` |
| 1,000 | 2 | 1,498,500 | 193,893 | 87.1% | 0.148 | 0.121 | `1.14e-13` |
| 2,500 | 2 | 9,371,250 | 727,764 | 92.2% | 0.399 | 0.186 | `7.39e-13` |
| 1,000 | 4 | 1,498,500 | 324,533 | 78.3% | 0.170 | 0.135 | `5.68e-13` |
| 1,000 | 8 | 1,498,500 | 564,458 | 62.3% | 0.210 | 0.185 | `4.55e-13` |
| 600 | 16 | 539,100 | 380,245 | 29.5% | 0.172 | 0.169 | `0.00e+00` |

As dimensionality increases to $D = 16$, bounding-box pruning naturally declines from `92.2%` to `29.5%`, empirically supporting `MstAlgorithm::Auto`'s threshold (`d <= 16 && n >= 64`) before falling back to `Prim`.

## 3. GLOSH, DBCV, Out-of-Sample Predict & Tamper Detection

| Dataset | Algorithm Used | GLOSH Max Err vs Independent Ref | DBCV Score | DBCV Err vs Independent Ref |
| --- | --- | ---: | ---: | ---: |
| Palmer Penguins (`CC0`, 342 × 4) | `kdtree_boruvka` | `0.00e+00` | `+0.3854` | `5.00e-16` |
| UCI Wine std (`178 × 13`) | `kdtree_boruvka` | `0.00e+00` | `+0.0929` | `2.78e-17` |
| Non-Convex Moons (`160 × 2`) | `kdtree_boruvka` | `0.00e+00` | `+0.1589` | `1.78e-15` |

- **Out-of-Sample Prediction on Palmer Penguins (`CC0`)**: Fitting on 280 training penguins and predicting 62 held-out penguins yielded **`ARI = 0.9777`** relative to full-dataset clustering; all 3 injected far-drift outliers were rejected as `-1` (`probability = 0.0`).
- **Defects Caught by Verification Harness**:
  1. Differential testing caught two subtle HDBSCAN extraction edge cases: selected internal clusters require `max_lambda` over all direct condensed-tree children (both point fallouts and child cluster splits), and `allow_single_cluster = true` requires applying the root cutoff (`1 / epsilon` or `max_direct_entry_lambda[0]`) to separate root noise.
  2. Independent DBCV testing exposed mutual-reachability tie sensitivity in internal MST nodes, motivating canonical `(mutual_reachability, raw_distance)` tie-breaking.
- **Negative Tamper Checks**: Both `verify_sklearn.py` (corrupting an MST edge weight by `+0.25`) and `verify_stage2.py` (perturbing a GLOSH score by `+0.25`) assert that validators reject tampered results.

## 4. Post-Initial-Review Hardening Verification (`2026-12-15`)

- **Extreme-Magnitude Numerical Stability**: Added `moon_hdbscan_test.mbt` coverage verifying `Cosine`, `Euclidean`, and `Minkowski(10.0)` at `1e200`, `1e-200`, and `1e40`, plus multi-leaf (`N = 28 > leaf_size = 24`) `Prim` vs `KdTreeBoruvka` equivalence at `1e200` (relative MST weight diff `< 1e-12`).
- **Precomputed Transpose Invariance & DBCV Reuse**: Verified `fit_precomputed(M)` and `fit_precomputed(M^T)` return identical labels, core distances, and MST total weights under tolerance-level (`4e-13`) asymmetry; re-running `verify_sklearn.py` preserved `ARI = 1.000000` on all 11 tie-free cases (`prob_err <= 1.51e-12`, with `iris_precomputed_eom_notie` `core_err = 4.33e-15` and `prob_err = 2.00e-15` due to symmetrizing `pairwise_distances` rounding asymmetry). Reused intra-cluster pairwise distances between `compute_all_points_core_distances` and internal MST Prim construction (DBCV oracle error unchanged at `<= 1.78e-15`).
- **IO, CLI & CI Automation**: Expanded MoonBit unit tests to **20/20** across `native`, `js`, and `wasm-gc` (`--deny-warn`, zero `.mbti` diff), expanded `scripts/verify_cli.py` to **11/11** end-to-end checks (including `--force`, UTF-8 BOM + RFC 4180 quotes, `--strict-missing`, `--max-points` budget enforcement, and malformed CLI flags), and added live `verify-integration` and `verify-differential` jobs to `.github/workflows/ci.yml`.

## 5. Final-Acceptance Strengthening, Before/After Optimization & Coverage Audit (`2026-12-26`, `0.1.1` Candidate)

Two bit-for-bit exact optimizations were introduced without changing any public `.mbti` signature:
1. **Leaf-Point Exact Lower-Bound Pruning in `boruvka_dual_tree`**: Before scanning points inside a reference leaf `r_node`, each query point `p` in `q_node` checks component equality (`node_comp[r_id] == cp`), minimum reference core distance (`node_core_min[r_id] > comp_best_w[cp]`), and `point_to_box_dist(p, r_node) / alpha > comp_best_w[cp]`.
2. **Zero-Build-Overhead KD-Tree Branch-and-Bound `predict_point` / `predict_batch`**: `ClusterModel` retains the KD-Tree already constructed during `KdTreeBoruvka` fitting and precomputes per-node clustered minimum core distances (`-1.0` sentinel for pure-noise subtrees) in one $O(\text{nodes})$ bottom-up pass, pruning irrelevant subtrees during prediction with exact tie preservation.

### Before (`0.1.0`, `d3c8f6b`) vs After (`0.1.1` Candidate) — Same Machine, Pinned Toolchain (`js --release`)

| Benchmark Case | `0.1.0` KdTree Evals | `0.1.1` KdTree Evals | Eval Reduction vs `0.1.0` | Pruning vs `Prim` | `0.1.0` Subprocess Median (s) | `0.1.1` Subprocess Median (s) | MST / Predict Equivalence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Fit `N=1,000, D=2` | 193,893 | **80,478** | **-58.5%** | **94.6%** | 0.129 | 0.111 | Exact (`1.14e-13`) |
| Fit `N=2,500, D=2` | 727,764 | **253,118** | **-65.2%** | **97.3%** | 0.201 | 0.170 | Exact (`7.39e-13`) |
| Fit `N=5,000, D=2` | 1,649,651 | **602,822** | **-63.5%** | — | 0.315 | 0.266 | Exact (`517.266727`) |
| Fit `N=1,000, D=4` | 324,533 | **172,549** | **-46.8%** | **88.3%** | 0.146 | 0.158 | Exact (`5.68e-13`) |
| Fit `N=1,000, D=8` | 564,458 | **337,886** | **-40.1%** | **76.8%** | 0.181 | 0.185 | Exact (`4.55e-13`) |
| Fit `N=600, D=16` | 380,245 | **231,809** | **-39.0%** | **55.7%** | 0.183 | 0.167 | Exact (`0.00e+00`) |
| Fit+Predict `N=2,500, Q=1,000, D=2` | — | — | — | — | 0.278 | **0.194** (-30.2%) | Exact (`pred_sum=2364`) |
| Fit+Predict `N=5,000, Q=1,000, D=2` | — | — | — | — | 0.403 | **0.246** (-39.0%) | Exact (`pred_sum=1307`) |
| Fit+Predict `N=2,500, Q=1,000, D=4` | — | — | — | — | 0.373 | **0.317** (-15.0%) | Exact (`pred_sum=2002`) |

> Note: Subprocess wall time includes Node.js startup (~65–90 ms) and JSON encoding/decoding, so small high-dimensional cases (`N=1,000, D=4/8`) show modest or flat wall-time change despite 40%–47% fewer distance evaluations.

### In-Process V8 Compute & Peak RSS (`scripts/benchmark_scale.py`, peak RSS = `198.7 MiB`)

| Case | `Prim` Fit (ms) | `Prim` Fit+Predict (ms) | `KdTree` Fit (ms) | `KdTree` Fit+Predict (ms) | Fit Speedup | Predict Checksum |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `N=2,500, Q=1,000, D=2` | 379.2 | 423.9 | **64.4** | **59.1** | **5.88x** | Exact (`2210204`) |
| `N=5,000, Q=1,000, D=2` | — | — | **101.7** | **94.7** | — | — |
| `N=2,500, Q=1,000, D=4` | 421.8 | 476.4 | **117.5** | **103.3** | **3.59x** | Exact (`2019940`) |

> Note: `KdTree` `Fit+Predict` can measure a few milliseconds below `Fit`-only due to V8 GC variance across separate 5-run medians, reflecting that 1,000 KD-Tree queries add only single-digit milliseconds (compared to `+44.7 ms` to `+54.6 ms` for linear `Prim` scan).

### Expanded Differential Oracle & Coverage Summary

- **`scripts/verify_sklearn.py` expanded from 12 to 17 cases** (all 16 tie-free cases achieve `ARI = 1.000000`, `prob_err <= 1.51e-12`):
  - `iris_minkowski_p3` (`Minkowski(3.0)`, `KdTreeBoruvka`): `core_err = 0.00e+00`, `ARI = 1.000000`, `prob_err = 0.00e+00`
  - `iris_chebyshev_eom` (`Chebyshev`, `KdTreeBoruvka`): `core_err = 0.00e+00`, `ARI = 1.000000`, `prob_err = 0.00e+00`
  - `wine_std_cosine_eom` (`Cosine`, `Auto -> Prim`): `core_err = 5.55e-16`, `ARI = 1.000000`, `prob_err = 2.89e-15`
  - `wine_std_max_cluster_size_60` (`max_cluster_size=60`, `k=3`): `core_err = 2.22e-15`, `ARI = 1.000000`, `prob_err = 1.22e-15`
  - `breast_cancer_30d_eom` (UCI Breast Cancer Wisconsin `569 × 30`, `Auto -> Prim` verified for `D = 30 > 16`): `core_err = 8.88e-15`, `ARI = 1.000000`, `prob_err = 2.33e-15`
- **`scripts/verify_stage2.py` Section 5 (Predict Equivalence)**: Across **10 multi-metric configs** (`Euclidean`, `SquaredEuclidean`, `Manhattan`, `Chebyshev`, `Minkowski(1.5/3.0)`, `alpha = 0.7/1.0/1.2/1.5`, **1,000 unseen queries total**), KD-Tree branch-and-bound prediction matched linear `Prim` prediction with `max_prob_err = 0.00e+00` and `max_attach_err = 0.00e+00`.
- **Branch Coverage (`moon test --target native --enable-coverage`)**: Expanded MoonBit tests from `20` to **24/24** across `native`, `js`, and `wasm-gc` (`--deny-warn`), raising core library coverage (excluding the 4 executable `main` wrappers) from `1469/1820` (`80.7%`) to **`1641/1882` (`87.2%`)**.
