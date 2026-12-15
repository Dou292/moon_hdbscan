# Changelog

All notable changes to `Dou292/moon_hdbscan` are documented in this file.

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
