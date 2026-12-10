# Changelog

All notable changes to `Dou292/moon_hdbscan` are documented in this file.

## [0.1.0] - Unreleased

### Added
- Initial project setup for `Dou292/moon_hdbscan` with Apache-2.0 license and pinned cross-backend CI (`native`, `js`, `wasm-gc`, Linux + Windows).
- Core input validation, resource budgets, and six distance metrics (`Euclidean`, `SquaredEuclidean`, `Manhattan`, `Chebyshev`, `Cosine`, `Minkowski`) plus symmetric precomputed distance matrix support.
- Dual-path exact mutual reachability MST: $O(n)$-memory implicit `Prim` and flat KD-Tree + Dual-Tree `KdTreeBoruvka` with `Auto` routing and exact lower-bound pruning.
- Deterministic single-linkage dendrogram, condensed cluster tree, `Eom`/`Leaf` extraction (`cluster_selection_epsilon`, `max_cluster_size`, `allow_single_cluster`), membership probabilities, cluster persistence, centroids, and exact medoids.
- GLOSH hierarchical outlier scoring (`outlier_scores`), out-of-sample approximate prediction (`predict_point` / `predict_batch`), and overflow-safe DBCV density-based clustering validation (`dbcv`).
- Portable JSON & CSV exchange package (`Dou292/moon_hdbscan/io`), CC0 Palmer Penguins evaluation dataset (`datasets/penguins.csv`), three runnable examples (`examples/multidensity_basic`, `examples/precomputed_leaf`, `examples/online_predict`), and thin file CLI (`scripts/hdbscan_cli.mjs`).
- API/numerical/resource contract (`docs/CONTRACT.md`), evaluation & scale benchmark report (`docs/EVALUATION.md`), and independent differential, CLI, README snippet, and standalone package consumer verifiers (`scripts/verify_*.py`).
