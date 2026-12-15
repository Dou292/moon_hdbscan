# `Dou292/moon_hdbscan` API, Numerical, and Resource Contract

This document specifies the exact semantics, numerical conventions, error behavior, and resource limits guaranteed by `Dou292/moon_hdbscan`.

## 1. Ownership & Immutability

- **Caller inputs are never mutated**: `fit`, `fit_precomputed`, `pairwise_distance`, `dbcv`, `predict_point`, and `predict_batch` only read caller arrays; `fit` stores an internal deep copy of training points so subsequent caller mutations cannot affect a fitted `ClusterModel`.
- **Returned arrays are defensive copies**: `ClusterModel::labels()`, `probabilities()`, `outlier_scores()`, `core_distances()`, `cluster_persistence()`, `mst_edges()`, `single_linkage()`, `condensed_tree()`, `selected_cluster_ids()`, `centroids()`, and `medoids()` all return freshly copied arrays.
- **Immutable model queries**: `predict_point`, `predict_batch`, and `ClusterModel::dbcv` never modify the model.

## 2. Error Atomicity & Error Types

All fallible public APIs raise structured `HdbscanError` variants and never call `abort`/`panic` on user input:

| Error Variant | Trigger Condition |
| --- | --- |
| `EmptyInput(String)` | Zero points, zero feature dimensions, or empty distance matrix. |
| `DimensionMismatch(String)` | Jagged feature rows, `labels.length() != points.length()`, or query vector dimension mismatch in `predict_point`/`predict_batch`. |
| `NonFiniteValue(String)` | Any `NaN`, `+Inf`, or `-Inf` in features, distance matrix, or query vectors. |
| `InvalidParameter(String)` | `min_cluster_size < 2`, `min_samples < 1`, `min_samples > n`, non-positive/non-finite `alpha`, negative/non-finite `cluster_selection_epsilon`, `max_cluster_size < min_cluster_size`, `Minkowski(p)` with `p < 1.0`, non-positive budget fields, or requesting `KdTreeBoruvka` with `Cosine` or `fit_precomputed`. |
| `InvalidDistanceMatrix(String)` | Non-square matrix, non-zero diagonal entry, negative distance, or asymmetry exceeding `1e-12 * (1 + |a| + |b|)`. |
| `BudgetExceeded(String)` | `n > budget.max_points`, `d > budget.max_dim`, or estimated pairwise work `n * (n - 1) / 2 > budget.max_distance_evals` (checked before allocating solver buffers). |
| `ModelMismatch(String)` | Calling `predict_point`, `predict_batch`, or `ClusterModel::dbcv` on a model constructed with `fit_precomputed`. |

`predict_batch` validates every query vector before running predictions so malformed batches fail atomically.

## 3. Mathematical & Edge-Case Semantics

1. **Core Distance ($k$-NN Convention)**:
   For effective $k = \text{min\_samples}$ ($k \ge 1$), $\text{core}_k(p)$ is the distance to the $k$-th nearest neighbor **including $p$ itself** at distance `0.0` (0-indexed position `k - 1` in sorted distances), matching Campello et al. (2013) and `scikit-learn`'s `HDBSCAN`. Thus $k = 1 \implies \text{core}_1(p) = 0$.
2. **Mutual Reachability Distance**:
   $$d_{\text{mreach},\alpha}(a, b) = \max\left(\text{core}_k(a),\; \text{core}_k(b),\; \frac{d(a, b)}{\alpha}\right)$$
   Note: `alpha` is honored consistently across both `Prim` and `KdTreeBoruvka` (unlike `scikit-learn 1.6.1`'s `algorithm="brute"`, which ignores `alpha`).
3. **Exact Zero-Distance Duplicates**:
   - In the condensed tree, an edge with distance `0.0` maps to $\lambda = +\infty$.
   - Stability differences safely treat $+\infty - +\infty = 0.0$ (never `NaN`), and finite-birth infinite-lambda entries use a deterministic finite cap so EOM comparisons never produce `NaN`.
   - Membership probability for $\lambda_p = +\infty$ is `1.0`; GLOSH outlier score for $\lambda_p = +\infty$ is `0.0`.
4. **Membership Probabilities & `allow_single_cluster`**:
   - For any selected cluster $C$, $\lambda_{\max}(C)$ is the maximum $\lambda$ over all direct condensed-tree children of $C$ (both point fallouts and child cluster splits), matching `scikit-learn`'s `_do_labelling`.
   - When `allow_single_cluster = true` selects the root cluster `0`, points falling out below the root cutoff (`1 / cluster_selection_epsilon` when `epsilon > 0`, else $\lambda_{\max}(0)$) are assigned noise `-1` with probability `0.0`.
5. **Cosine Distance Zero-Vector Handling & Overflow/Underflow Safety**:
   Two zero vectors have distance `0.0`; one zero vector and one non-zero vector have distance `1.0`. Floating-point rounding is clamped to `[0.0, 2.0]`. `Euclidean`, `Minkowski(p)`, and `Cosine` distances—together with KD-Tree `point_to_box` and `box_to_box` lower bounds—use a fast single pass for normal magnitudes and automatically rescale by the $L_\infty$ norm near IEEE-754 overflow or underflow boundaries (e.g., `1e200`, `1e-200`, or `1e40` with `p = 10`) so finite inputs never produce spurious `NaN` or premature `+Inf`.
6. **Precomputed Matrix Symmetrization**:
   Matrices passing the `1e-12 * (1 + |a| + |b|)` asymmetry tolerance are accessed as `0.5 * (M[i][j] + M[j][i])` during core-distance and MST construction (bit-for-bit identical for exactly symmetric matrices, and strictly invariant under matrix transpose).
7. **DBCV Overflow Safety & Canonical Tie-Breaking**:
   - All-points core distance factors out $d_{\min} = \min_{x \ne o} d(o, x)$ so every $(d_{\min}/d)^D \in (0, 1]$, preventing overflow/underflow in high dimensions.
   - Internal cluster MST construction breaks equal mutual-reachability weights by smaller raw metric distance `d(u, v)`, eliminating arbitrary index-order inflation of `DSC` when fringe points tie at their all-points core distance.
   - When fewer than two clusters contain at least two points, `DbcvReport.defined` is `false` and `score` is `-1.0`.

## 4. Resource Budgets & File I/O Limits

- Default `ResourceBudget`: `max_points = 50_000`, `max_dim = 4_096`, `max_distance_evals = 2_500_000_000`.
- `Dou292/moon_hdbscan/io` enforces a 32 MiB size guard on JSON and CSV text inputs (and a 1 MiB guard on CSV options JSON) prior to parsing, returning `BudgetExceeded` on violation.
- `run_json_job` and `run_csv_job` enforce strict integer decoding (rejecting fractional values such as `3.5` and out-of-range integers rather than truncating), reject JSON jobs specifying both `points` and `distance_matrix`, accept optional `budget` overrides (`max_points`, `max_dim`, `max_distance_evals`) and `include_centroids`, and emit `null` for non-finite output floats (`+Inf`/`NaN`) so serialized output is always valid RFC 8259 JSON.
- `parse_csv_features` strips a leading UTF-8 BOM (`\u{FEFF}`), supports RFC 4180 escaped quotes (`""`) inside quoted fields, rejects unterminated quoted fields, and inspects each column at its first non-missing cell when auto-detecting numeric columns.
- Exact intra-cluster medoid search runs in $O(|C|^2)$ for clusters with $|C| \le 2\,000$ and falls back cleanly to the highest-probability exemplar for larger clusters.
- The thin file CLI (`scripts/hdbscan_cli.mjs`) checks that `--json`/`--csv` points to a regular file not exceeding 32 MiB **before** reading it into memory, rejects missing option values, conflicting `--json`/`--csv`, and non-integer/non-finite numeric flags (exit code `2`), refuses to overwrite an existing `--out` path unless `--force` is explicitly provided (exit code `3`), and writes no output file when validation, budget, or execution fails (exit code `1` or `2`).
