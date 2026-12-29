# Changelog

All notable changes to `Dou292/moon_hdbscan` are documented in this file.

## [0.2.0] - 2026-12-29

### Toolchain & CI (`moonc >= 1.0.0-rc3`)
- Migrated all source files, generated `.mbti` interfaces, and manifests cleanly to **`moonc v1.0.0-rc3+59b6157b9`** (`Int32`, `param~` default-labeled syntax, `#derive(Eq, Debug)`, abstract `ClusterModel`, `pkgtype(kind: "foreign_library")` + `#export_name` ESM exports in `Dou292/moon_hdbscan/io`), passing `--target all` in both debug and `--release` modes across `native`, `js`, `wasm`, and `wasm-gc` with zero warnings (`--deny-warn`).
- Added inline `mbt check` doctests on `fit` and `dbcv` (26 total MoonBit checks × 4 targets), added `.moonignore` to keep published `mooncakes.io` archives free of template boilerplate, and upgraded `.github/workflows/ci.yml` to run `moonc >= 1.0.0-rc3` across Linux and Windows (`--target all` debug & `--release`) alongside Integration and Differential Oracles.

## [0.1.1] - 2026-12-26

### Performance & Verification
- Added exact per-point leaf pruning (`node_comp`, `node_core_min`, and `point_to_box_dist`) inside `KdTreeBoruvka`, reducing distance evaluations by an additional 39%–65% across `D = 2..16` (reaching `97.3%` pruning vs `Prim` on 2D `N = 2,500` with identical MST weights).
- Reused the fitted KD-Tree inside `ClusterModel` (zero extra `fit` tree-build cost, zero `.mbti` API change) for exact branch-and-bound `predict_point` / `predict_batch`, cutting `N = 5,000, Q = 1,000` end-to-end wall time by `39.0%` while matching linear prediction bit-for-bit (`0.00e+00` max error across 10 multi-metric configs / 1,000 queries).
- Expanded `scripts/verify_sklearn.py` from 12 to 17 differential cases (adding `Minkowski(3.0)`, `Chebyshev`, `Cosine`, `max_cluster_size=60`, and 30D UCI Breast Cancer Wisconsin verifying `Auto -> Prim`), expanded MoonBit tests to 24/24 across all three targets (`87.2%` core branch coverage), added `docs/RELATED_WORK.md`, and upgraded `scripts/benchmark_scale.py` with in-process V8 timings and peak RSS reporting.

## [0.1.0] - 2026-12-15

### Added
- Initial project setup for `Dou292/moon_hdbscan` with Apache-2.0 license and pinned cross-backend CI (`native`, `js`, `wasm-gc`, Linux + Windows).
- Core input validation, resource budgets, and six distance metrics (`Euclidean`, `SquaredEuclidean`, `Manhattan`, `Chebyshev`, `Cosine`, `Minkowski`) plus symmetric precomputed distance matrix support.
- Dual-path exact mutual reachability MST: $O(n)$-memory implicit `Prim` and flat KD-Tree + Dual-Tree `KdTreeBoruvka` with `Auto` routing and exact lower-bound pruning.
- Deterministic single-linkage dendrogram, condensed cluster tree, `Eom`/`Leaf` extraction (`cluster_selection_epsilon`, `max_cluster_size`, `allow_single_cluster`), membership probabilities, cluster persistence, centroids, and exact medoids.
- GLOSH hierarchical outlier scoring (`outlier_scores`), out-of-sample approximate prediction (`predict_point` / `predict_batch`), and overflow-safe DBCV density-based clustering validation (`dbcv`).
- Portable JSON & CSV exchange package (`Dou292/moon_hdbscan/io`), CC0 Palmer Penguins evaluation dataset (`datasets/penguins.csv`), three runnable examples (`examples/multidensity_basic`, `examples/precomputed_leaf`, `examples/online_predict`), and thin file CLI (`scripts/hdbscan_cli.mjs`).
- API/numerical/resource contract (`docs/CONTRACT.md`), evaluation & scale benchmark report (`docs/EVALUATION.md`), proposal-to-acceptance traceability matrix (`docs/ACCEPTANCE_MATRIX.md`), and independent differential, CLI, README snippet, and standalone package consumer verifiers (`scripts/verify_*.py`).

### Hardened
- Overflow/underflow-safe `L_inf`-rescaled fallback for `Euclidean`, `Minkowski(p)`, and `Cosine` distances and matching KD-Tree bounding-box lower bounds (`point_to_box_dist` / `box_to_box_dist`), preserving single-pass speed on normal scales while preventing spurious `NaN`/`+Inf` at `1e200` / `1e-200` / `p = 10`.
- Transpose-invariant `0.5 * (M[i][j] + M[j][i])` symmetrization for tolerance-level asymmetric precomputed distance matrices, exact-tie core-distance pruning in implicit `Prim`, and intra-cluster distance matrix reuse in `DBCV`.
- Strict integer validation, mutual exclusion of `points` and `distance_matrix`, optional `budget` overrides, `include_centroids`, and finite-JSON serialization in `Dou292/moon_hdbscan/io`.
- UTF-8 BOM stripping, RFC 4180 escaped-quote (`""`) handling, unterminated-quote rejection, and first-non-missing column auto-detection in `parse_csv_features` / `run_csv_job`, plus pre-read 32 MiB file-size and strict flag checks in `scripts/hdbscan_cli.mjs`.
- Expanded GitHub Actions CI with automated `.mbti` drift check, Linux & Windows CLI suites, README snippet verification, standalone `git archive` / `moon package` consumer verification (with archive cleanliness checks), and live `scikit-learn 1.6.1` differential oracle verification.
