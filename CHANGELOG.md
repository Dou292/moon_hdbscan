# Changelog

All notable changes to `Dou292/moon_hdbscan` are documented in this file.

## [0.1.0] - Unreleased

### Added
- Initial project setup for `Dou292/moon_hdbscan` with Apache-2.0 license and pinned cross-backend CI (`native`, `js`, `wasm-gc`, Linux + Windows).
- Core input validation, resource budgets, and six distance metrics (`Euclidean`, `SquaredEuclidean`, `Manhattan`, `Chebyshev`, `Cosine`, `Minkowski`) plus symmetric precomputed distance matrix support.
- Dual-path exact mutual reachability MST: $O(n)$-memory implicit `Prim` and flat KD-Tree + Dual-Tree `KdTreeBoruvka` with `Auto` routing and exact lower-bound pruning.
- Deterministic single-linkage dendrogram, condensed cluster tree, `Eom`/`Leaf` extraction (`cluster_selection_epsilon`, `max_cluster_size`, `allow_single_cluster`), membership probabilities, cluster persistence, centroids, and exact medoids.
- GLOSH hierarchical outlier scoring (`outlier_scores`), out-of-sample approximate prediction (`predict_point` / `predict_batch`), and overflow-safe DBCV density-based clustering validation (`dbcv`).
- Portable JSON exchange package (`Dou292/moon_hdbscan/io`), CC0 Palmer Penguins evaluation dataset (`datasets/penguins.csv`), and independent differential verification suites (`scripts/verify_sklearn.py`, `scripts/verify_stage2.py`).
