# Proposal-to-Acceptance Traceability Matrix (`0.1.1`)

This document maps every core commitment in the approved `Dou292/moon_hdbscan` project proposal directly to its public API / entry point, automated verification command, and current status so final acceptance can verify 100% of promised items without omission.

## 1. Functional Commitments (Proposal §4.1)

| ID | Proposal Commitment | Public Entry Point / Artifact | Verification Coverage | Status |
| --- | --- | --- | --- | :---: |
| C1 | Input contract, `ResourceBudget`, and 6 metrics (`Euclidean`, `SquaredEuclidean`, `Manhattan`, `Chebyshev`, `Cosine`, `Minkowski(p >= 1)`) + symmetric precomputed matrix; non-mutating, structured `HdbscanError`, no panic | `fit`, `fit_precomputed`, `pairwise_distance`, `Config::new`, `ResourceBudget::new`, `Metric`, `HdbscanError` | `moon_hdbscan_test.mbt` (error variants, budgets, defensive copies, overflow/underflow at `1e200`/`1e-200`, transpose invariance); `docs/CONTRACT.md` | Verified |
| C2 | Dual-path exact mutual reachability MST: $O(n)$-memory implicit `Prim` + flat KD-Tree Dual-Tree `KdTreeBoruvka` + `Auto` routing (`D <= 16, N >= 64` for Minkowski family) | `MstAlgorithm::{Auto, Prim, KdTreeBoruvka}`, `ClusterModel::{mst_edges, mst_total_weight, algorithm_used, distance_evals}` | `moon_hdbscan_test.mbt` (`Auto` boundary routing `N=63/64`, `D=16/17`, `Cosine`, `1e200` multi-leaf); `scripts/verify_stage2.py` (50 randomized/collinear/duplicate cases across 4 metrics); `scripts/benchmark_scale.py` (`97.3%` pruning at 2D `N=2,500`, `N=5,000` in `101.7 ms` in-process) | Verified |
| C3 | Single-linkage dendrogram & condensed cluster tree with safe zero-distance duplicate handling ($\lambda = +\infty$, no `NaN`) | `ClusterModel::{single_linkage, condensed_tree, core_distances}`, `LinkageStep`, `CondensedEntry` | `moon_hdbscan_test.mbt` (exact duplicates, monotonicity, size conservation) | Verified |
| C4 | Cluster extraction (`Eom`, `Leaf`), `cluster_selection_epsilon`, `max_cluster_size`, `allow_single_cluster`, `alpha`; labels, probabilities, persistence, centroids, medoids | `SelectionMethod::{Eom, Leaf}`, `ClusterModel::{labels, probabilities, cluster_persistence, centroids, medoids, selected_cluster_ids}` | `moon_hdbscan_test.mbt` (EOM antichain, `max_cluster_size`, `Leaf`+`allow_single_cluster`+`eps`); `scripts/verify_sklearn.py` (17 cases vs `scikit-learn 1.6.1` covering all metrics & 30D Breast Cancer, 16/16 tie-free `ARI = 1.000000`, `prob_err <= 1.51e-12`, MST tamper check) | Verified |
| C5 | $O(N)$ GLOSH hierarchical outlier scoring in `[0, 1]` | `ClusterModel::outlier_scores` | `scripts/verify_stage2.py` (independent condensed-tree recomputation `max_err = 0.00e+00` + `+0.25` tamper check) | Verified |
| C6 | Immutable out-of-sample approximate prediction (`predict_point`, atomic `predict_batch`) returning `(label, probability, attach_distance)` | `ClusterModel::{predict_point, predict_batch}`, `Prediction` | `moon_hdbscan_test.mbt` (immutability snapshot, dimension/model mismatch, all-noise model, 5-metric KD-Tree vs linear exact match); `scripts/verify_stage2.py` (Palmer Penguins `CC0` 280/62 holdout `ARI = 0.9777`, 3/3 drift outliers rejected; 10-config 1,000-query KD-Tree vs linear match `0.00e+00`) | Verified |
| C7 | Overflow-safe Moulavi et al. (2014) DBCV validation with canonical `(mutual_reachability, raw_distance)` internal MST tie-breaking | `dbcv`, `ClusterModel::dbcv`, `DbcvReport` | `moon_hdbscan_test.mbt` (separated vs scrambled vs all-noise); `scripts/verify_stage2.py` (independent Kruskal oracle `max_err <= 1.78e-15`) | Verified |
| C8 | Portable JSON/CSV exchange package (`Dou292/moon_hdbscan/io`), 3 runnable examples, thin file CLI, docs, and cross-backend CI | `io::{run_json_job, run_csv_job, parse_csv_features}`, `examples/*`, `scripts/hdbscan_cli.mjs`, `docs/*`, `.github/workflows/ci.yml` | `io/json_io_test.mbt` (strict int, dual-input, budget, BOM, RFC 4180 quotes, auto-detect); `scripts/verify_cli.py` (11 CLI tests); `scripts/verify_readme.py`; `scripts/verify_consumers.py` | Verified |

## 2. Explicit Non-Goals (Proposal §3, Out of Scope for `0.1.0`)

The following items were explicitly excluded from `0.1.0` in the approved proposal and are intentionally not implemented:
- Non-Euclidean Ball-Tree / Cover-Tree spatial indexes
- Full soft-clustering probability matrices (`all_points_membership_vectors`)
- Sparse CSR matrix input
- Multi-threading / GPU parallelism
- Interactive frontend visualization UI
- Python `pickle` binary model interoperability

## 3. Hackathon Charter Final Acceptance Checklist (§5.1 Stage 3 & §7)

| # | Charter Requirement | Evidence | Status |
| --- | --- | --- | :---: |
| 1 | Primary language is MoonBit (`moonc >= 1.0.0-rc3`) | Pure MoonBit root library + `io` package, zero FFI, zero external runtime dependencies; migrated cleanly to `moonc v1.0.0-rc3+59b6157b9` (`Int32`, `#derive`, `#export_name`, `pkgtype`, zero warnings under `--deny-warn`) | Verified |
| 2 | Public GitHub repository with clear commit history | https://github.com/Dou292/moon_hdbscan (all commits authored by `Dou292`) | Verified |
| 3 | Clear source layout fulfilling declared core features | Modules `types`, `metrics`, `mst_prim`, `kdtree_boruvka`, `linkage`, `condensed`, `extract`, `outlier`, `predict`, `moon_hdbscan`, `io/{json_io,csv_io}` | Verified |
| 4 | Reproducible `README.md` (goal, installation, usage, example) | `README.md`, automatically verified by `scripts/verify_readme.py` in CI | Verified |
| 5 | CI covering check, build, and test | `.github/workflows/ci.yml` (`moonc >= 1.0.0-rc3` via `setup-moonbit`): Linux, macOS, & Windows (`--target all` debug & `--release`, 3 examples, Windows CLI), Integration (MBTI/CLI/README/consumers), Differential (`scikit-learn 1.6.1` 17 cases + Stage 2 5 suites) | Verified |
| 6 | At least one runnable example | `examples/multidensity_basic`, `examples/precomputed_leaf`, `examples/online_predict`, plus `cmd/main` (all executed in CI) | Verified |
| 7 | Comprehensive tests covering core paths | 26 MoonBit unit & doctest checks × 4 targets (`native`/`js`/`wasm`/`wasm-gc`, debug & `--release`, `--deny-warn`, `87.2%` core branch coverage), 11 CLI tests, 17 `scikit-learn` differential cases, 50 `Prim`/`KdTreeBoruvka` MST cases, 10-config 1,000-query predict equivalence, GLOSH/DBCV/Predict/tamper checks | Verified |
| 8 | Published to `mooncakes.io` | Published `Dou292/moon_hdbscan@0.1.0` (`v0.1.0` @ `f11d8a2`) and `Dou292/moon_hdbscan@0.1.1` (`200 OK`, tag `v0.1.1` @ `032f042`, SHA-256 `ddbdc0e6cae6f3a518718dfe461e8ce5b2a0359b2f646524d32646542cb416c7`); isolated `moon add` + `moon tree --json` + 3-target consumer & README verified in `docs/RELEASE_EVIDENCE.md` | Verified |
| 9 | OSI-approved license & provenance compliance | `LICENSE` (`Apache-2.0`), `THIRD_PARTY.md`, `AI_USAGE.md`, `datasets/MANIFEST.md` (`CC0-1.0` Palmer Penguins, `CC BY 4.0` Iris/Wine) | Verified |
