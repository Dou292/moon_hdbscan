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
