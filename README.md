# moon_hdbscan (`Dou292/moon_hdbscan`)

Pure MoonBit **Hierarchical Density-Based Spatial Clustering of Applications with Noise (HDBSCAN)** library targeting `native`, `js`, and `wasm-gc` with zero external runtime dependencies and zero FFI.

## Features (Current Stage 1)

- **Multi-Metric & Precomputed Support**: `Euclidean`, `SquaredEuclidean`, `Manhattan`, `Chebyshev`, `Cosine`, `Minkowski(p)`, and validated symmetric precomputed distance matrices.
- **Exact $O(n)$-Memory Implicit Prim MST**: Computes $k$-th nearest neighbor core distances and builds the mutual reachability MST with exact core-distance lower-bound pruning and deterministic tie-breaking.
- **Hierarchy & Condensed Tree**: Deterministic single-linkage dendrogram and condensed cluster tree with safe zero-distance duplicate handling.
- **Flexible Cluster Extraction**: Excess of Mass (`Eom`) stability optimization and `Leaf` selection, with `cluster_selection_epsilon`, `max_cluster_size`, and `allow_single_cluster`.
- **Rich Artifacts**: Cluster labels (`-1` for noise), membership probabilities, cluster persistence, arithmetic centroids, and exact medoids.
- **Strict Contracts**: Pre-allocation resource budgets, full finiteness/shape validation, immutable fitted models, and structured `HdbscanError` returns without panics.

## Quick Example

```moonbit
let points = [
  [0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1], [0.05, 0.05],
  [5.0, 5.0], [5.1, 5.0], [5.0, 5.1], [5.1, 5.1], [5.05, 5.05],
  [20.0, 20.0],
]
let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(3))
let model = @moon_hdbscan.fit(points, config=cfg)
// model.n_clusters() == 2, model.labels()[10] == -1
```

## License

Apache-2.0. See `LICENSE` and `THIRD_PARTY.md`.
