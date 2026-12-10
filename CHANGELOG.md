# Changelog

All notable changes to `Dou292/moon_hdbscan` are documented in this file.

## [0.1.0] - Unreleased

### Added
- Initial project setup for `Dou292/moon_hdbscan` with Apache-2.0 license and cross-backend CI (`native`, `js`, `wasm-gc`).
- Core input validation, resource budgets, and six distance metrics (`Euclidean`, `SquaredEuclidean`, `Manhattan`, `Chebyshev`, `Cosine`, `Minkowski`) plus symmetric precomputed distance matrix support.
- $O(n)$-memory implicit Prim mutual reachability MST construction, deterministic single-linkage dendrogram, condensed cluster tree, EOM/Leaf cluster extraction (`cluster_selection_epsilon`, `max_cluster_size`, `allow_single_cluster`), membership probabilities, cluster persistence, centroids, and medoids.
