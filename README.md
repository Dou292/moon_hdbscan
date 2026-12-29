# moon_hdbscan (`Dou292/moon_hdbscan`)

Pure MoonBit **Hierarchical Density-Based Spatial Clustering of Applications with Noise (HDBSCAN)** library with dual-path MST acceleration (`Prim` + `KdTreeBoruvka`), **GLOSH** hierarchical outlier scoring, **out-of-sample approximate prediction**, and **DBCV** density-based clustering validation.

Zero external runtime dependencies · Zero FFI · Verified on **`native`**, **`js`**, **`wasm`**, and **`wasm-gc`** (`moonc >= 1.0.0-rc3`).

## Core Capabilities

- **Multi-Metric & Precomputed Distance Engine**: Supports `Euclidean`, `SquaredEuclidean`, `Manhattan`, `Chebyshev`, `Cosine`, `Minkowski(p)` ($p \ge 1$), and validated symmetric precomputed distance matrices, with pre-allocation `ResourceBudget` guards and structured `HdbscanError` returns.
- **Dual-Path Exact Mutual Reachability MST**:
  - `MstAlgorithm::Prim`: $O(n)$-memory implicit Prim with exact core-distance lower-bound pruning (all metrics and precomputed matrices).
  - `MstAlgorithm::KdTreeBoruvka`: Flat KD-Tree + Dual-Tree Borůvka with axis-aligned bounding-box, leaf-point, & component core-distance pruning (reducing distance evaluations by **97.3%** on 2D `N = 2,500` datasets while matching `Prim` MST total weight to $< 10^{-12}$).
  - `MstAlgorithm::Auto`: Automatically routes low-dimensional coordinate Minkowski-family fits (`d <= 16`, `n >= 64`) to `KdTreeBoruvka` and falls back to `Prim` otherwise.
- **Single-Linkage Dendrogram & Condensed Cluster Tree**: Deterministic Union-Find hierarchy construction and safe zero-distance duplicate handling.
- **Cluster Extraction & Artifacts**: Excess of Mass (`Eom`) stability optimization and `Leaf` selection, supporting `cluster_selection_epsilon`, `max_cluster_size`, `allow_single_cluster`, and `alpha`; outputs labels (`-1` for noise), membership probabilities, cluster persistence, arithmetic centroids, and exact medoids.
- **GLOSH Hierarchical Outlier Scores**: $O(N)$ per-point global-local outlier scores in $[0, 1]$ computed directly from the condensed tree (`model.outlier_scores()`).
- **Out-of-Sample Approximate Prediction**: Immutable `model.predict_point(q)` and `model.predict_batch(qs)` returning `(label, probability, attach_distance)` without refitting or mutating the model, reusing the fitted KD-Tree for exact branch-and-bound pruning on Minkowski-family fits.
- **DBCV Validation**: Overflow-safe Moulavi et al. (SDM 2014) Density-Based Clustering Validation (`dbcv(...)` and `model.dbcv()`) with canonical `(mutual_reachability, raw_distance)` internal MST tie-breaking.
- **Portable JSON & CSV Exchange (`Dou292/moon_hdbscan/io`)**: Pure MoonBit JSON job runner (`run_json_job`) and CSV table runner (`run_csv_job`, with column selection, missing-row skipping, and optional z-score standardization) working identically across all three targets.

## Installation

Add `Dou292/moon_hdbscan` from `mooncakes.io`:

```bash
moon add Dou292/moon_hdbscan@0.2.0
```

Or consume a local checkout / unpacked `moon package` archive via a workspace `moon.work` and `moon.mod` (`import { "Dou292/moon_hdbscan@0.2.0" }`), then declare the package import in your `moon.pkg`:

```text
import {
  "Dou292/moon_hdbscan",
  "Dou292/moon_hdbscan/io",
}
```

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
let glosh = model.outlier_scores()
let pred = model.predict_point([0.04, 0.04])
let quality = model.dbcv()
```

## Runnable Examples & Thin File CLI

Run the three built-in examples on any supported backend (`native`, `js`, or `wasm-gc`):

```bash
moon run examples/multidensity_basic --target native
moon run examples/precomputed_leaf --target native
moon run examples/online_predict --target native
```

Run the thin file CLI on JSON jobs or CSV tables (such as the bundled `CC0` Palmer Penguins dataset):

```bash
moon build --target js --release --deny-warn
node scripts/hdbscan_cli.mjs --csv datasets/penguins.csv \
  --columns bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g \
  --standardize --min-cluster-size 10 --min-samples 5
```

## Build, Test & Independent Verification

Requires **`moonc >= 1.0.0-rc3`** (verified on `moonc v1.0.0-rc3+59b6157b9`, `moon 0.1.20261218`).

```bash
moon fmt --check
moon check --target all --deny-warn
moon test  --target all --deny-warn
moon test  --target all --release --deny-warn
```

Differential, CLI, scale, and independent consumer verification:

```bash
moon build --target js --release --deny-warn
python scripts/verify_sklearn.py
python scripts/verify_stage2.py
python scripts/verify_cli.py
python scripts/verify_consumers.py
```

See [docs/CONTRACT.md](docs/CONTRACT.md) for full numerical/error/resource contracts, [docs/EVALUATION.md](docs/EVALUATION.md) for measured accuracy and scale results, [docs/RELATED_WORK.md](docs/RELATED_WORK.md) for ecosystem comparison, [docs/ACCEPTANCE_MATRIX.md](docs/ACCEPTANCE_MATRIX.md) for the proposal-to-acceptance traceability matrix, and [docs/RELEASE_EVIDENCE.md](docs/RELEASE_EVIDENCE.md) for the `mooncakes.io` publication record.

## License & Provenance

Licensed under **Apache-2.0**. See `LICENSE`, `THIRD_PARTY.md`, `AI_USAGE.md`, and `datasets/MANIFEST.md`.
