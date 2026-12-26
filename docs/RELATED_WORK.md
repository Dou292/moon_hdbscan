# Related Work & MoonBit Ecosystem Differentiation

Before initiating `Dou292/moon_hdbscan` on **2026-12-10**, we audited `mooncakes.io` (all 4,368 live modules via `https://mooncakes.io/api/v0/modules`), `moon search hdbscan` / `moon search dbcv`, and GitHub `.mbt` repositories for existing clustering libraries.

## 1. Capability Comparison with Adjacent MoonBit Packages

| Package (Checked 2026-12-10) | License / Scope | Clustering Algorithms | Multi-Density Without Global `eps` | Membership Probabilities & Persistence | Hierarchical Outlier Scoring (GLOSH) | Immutable Out-of-Sample `predict` | Density Validation (DBCV) | Dual-Tree MST Acceleration |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dou292/moon_hdbscan`** | `Apache-2.0` · Zero runtime deps, zero FFI, `native`/`js`/`wasm-gc` | **HDBSCAN** (`Eom` & `Leaf`, hybrid `cluster_selection_epsilon`, 6 metrics + precomputed) | Yes | Yes | Yes ($O(N)$) | Yes (KD-Tree branch-and-bound) | Yes (Moulavi 2014) | Yes (`Prim` + `KdTreeBoruvka`) |
| `moonbitstack/moonml` (`src/cluster`) | General ML toolkit | `KMeans`, `KMeans++`, single-`eps` `DBSCAN`, `AgglomerativeClustering` | No | No | No | `KMeans` centroid only | No | No |
| `Juwan-Hwang/moon-certified` (`ml/`) | Certified ML modules | `dbscan`, `optics`, `hierarchical_clustering` | `OPTICS` ordering only (no condensed EOM extraction) | No | No | No | No | No |
| `walkzzz/moon-geometry` | Computational geometry | Spatial primitives & basic geometric clustering utilities | No | No | No | No | No | No |

## 2. Why a Dedicated Zero-Dependency Library Rather Than an Upstream Patch

1. **Algorithmic Depth & Self-Contained Data Structures**: HDBSCAN is not an incremental tweak to `DBSCAN` or `OPTICS`. It requires an exact mutual-reachability minimum spanning tree (both $O(n)$-memory implicit `Prim` and flat KD-Tree Dual-Tree Borůvka with lower-bound pruning), single-linkage dendrogram construction, condensed cluster tree compression with infinite-$\lambda$ duplicate safety, Excess-of-Mass (EOM) subtree stability dynamic programming, GLOSH outlier scoring, out-of-sample attachment prediction, and Moulavi et al. (2014) DBCV validation.
2. **Reuse Across Runtime Targets Without Heavy Framework Lock-In**: Packaging HDBSCAN as an independent, zero-dependency, zero-FFI module (`Dou292/moon_hdbscan`) plus an optional portable exchange layer (`Dou292/moon_hdbscan/io`) lets CLI tools, browser WASM apps, and server pipelines adopt density clustering and outlier detection directly via `moon add Dou292/moon_hdbscan` without pulling in a full ML framework or native FFI dependencies.
3. **Quantified Practical Advantage on Multi-Density Non-Convex Data**: On the reproducible 4-cluster multi-density non-convex benchmark (`scripts/verify_sklearn.py`, two moons + tight Gaussian + wide Gaussian + noise), `Dou292/moon_hdbscan` achieves **`ARI = 1.0000`** on signal points without tuning `k` or global `eps`, whereas `KMeans (k = 4)` scores `0.6872` and single-radius `DBSCAN` scores `0.4692` (`eps = 0.35`) or `0.6670` (`eps = 1.20`).
