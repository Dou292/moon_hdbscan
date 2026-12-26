"""
Independent differential oracle verifier for Dou292/moon_hdbscan.
Compares compiled MoonBit outputs directly against:
  1. scikit-learn HDBSCAN (core distances, labels ARI, membership probabilities)
  2. Independent Kruskal MST checker (connectivity, acyclicity, exact optimality)
  3. Tamper-detection checks (confirms verifier rejects corrupted outputs)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_moons
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER = REPO_ROOT / "scripts" / "run_job.mjs"


def run_moonbit_job(payload: dict) -> dict:
    proc = subprocess.run(
        ["node", str(RUNNER), "-"],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


def verify_mst_independent(n: int, core: np.ndarray, dist_mat: np.ndarray, alpha: float, mst_edges: list, mbt_total: float) -> float:
    assert len(mst_edges) == max(0, n - 1), f"expected {n-1} edges, got {len(mst_edges)}"
    # Verify spanning tree (connected & acyclic) via independent union-find.
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edge_sum = 0.0
    for u, v, w in mst_edges:
        u, v = int(u), int(v)
        assert 0 <= u < n and 0 <= v < n and u != v
        expected_w = max(core[u], core[v], dist_mat[u, v] / alpha)
        assert abs(w - expected_w) <= 1e-11 * (1.0 + expected_w), (
            f"MST edge ({u},{v}) weight mismatch: got {w}, expected {expected_w}"
        )
        ru, rv = find(u), find(v)
        assert ru != rv, f"Cycle detected in MST at edge ({u}, {v})"
        parent[ru] = rv
        edge_sum += w

    roots = {find(i) for i in range(n)}
    assert len(roots) == 1, f"MST disconnected: {len(roots)} components"
    assert abs(edge_sum - mbt_total) <= 1e-11 * (1.0 + edge_sum)

    # Compare total MST weight against SciPy independent MST reference.
    # Shift off-diagonal weights by +1.0 so genuine 0.0-weight edges (exact duplicates)
    # are not dropped by scipy.sparse's implicit-zero convention.
    mr = np.maximum(np.maximum(core[:, None], core[None, :]), dist_mat / alpha)
    mr_shifted = mr + 1.0
    np.fill_diagonal(mr_shifted, 0.0)
    ref_mst = minimum_spanning_tree(mr_shifted)
    ref_total = float(ref_mst.sum()) - max(0, n - 1)
    diff = abs(edge_sum - ref_total)
    assert diff <= 1e-10 * (1.0 + ref_total), f"MST total weight mismatch: moonbit={edge_sum}, scipy={ref_total}"
    return diff


def verify_case(
    name: str,
    X: np.ndarray,
    *,
    min_cluster_size: int = 5,
    min_samples: int | None = None,
    metric: str = "euclidean",
    p: float | None = None,
    selection_method: str = "eom",
    cluster_selection_epsilon: float = 0.0,
    allow_single_cluster: bool = False,
    max_cluster_size: int | None = None,
    alpha: float = 1.0,
    precomputed: bool = False,
    expected_algorithm: str | None = None,
    prob_tol: float = 1e-10,
    require_exact_ari: bool = True,
) -> dict:
    sk_metric = "manhattan" if metric == "manhattan" else metric
    if metric == "minkowski" and p is not None:
        D = pairwise_distances(X, metric="minkowski", p=p)
    else:
        D = pairwise_distances(X, metric=sk_metric)

    eff_ms = min_samples if min_samples is not None else min_cluster_size
    ref_core = np.sort(D, axis=1)[:, eff_ms - 1]

    payload: dict = {
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "metric": metric,
        "selection_method": selection_method,
        "cluster_selection_epsilon": cluster_selection_epsilon,
        "allow_single_cluster": allow_single_cluster,
        "max_cluster_size": max_cluster_size,
        "alpha": alpha,
        "include_mst": True,
    }
    if p is not None:
        payload["p"] = p
    if precomputed:
        payload["distance_matrix"] = D.tolist()
    else:
        payload["points"] = X.tolist()

    res = run_moonbit_job(payload)
    assert res["ok"] is True, f"{name}: MoonBit returned error: {res}"
    if expected_algorithm is not None:
        assert res["algorithm_used"] == expected_algorithm, (
            f"{name}: expected algorithm_used={expected_algorithm}, got {res['algorithm_used']}"
        )

    mbt_core = np.array(res["core_distances"], dtype=float)
    core_err = float(np.max(np.abs(mbt_core - ref_core)))
    assert core_err <= 1e-11 * (1.0 + float(np.max(ref_core))), f"{name}: core distance error {core_err}"

    mst_diff = verify_mst_independent(len(X), ref_core, D, alpha, res["mst_edges"], float(res["mst_total_weight"]))

    sk_alg = "kd_tree" if (alpha != 1.0 and not precomputed) else "brute"
    sk_kw = dict(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        allow_single_cluster=allow_single_cluster,
        max_cluster_size=max_cluster_size,
        alpha=alpha,
        metric="precomputed" if precomputed else sk_metric,
        algorithm=sk_alg,
        copy=True,
    )
    if metric == "minkowski" and p is not None and not precomputed:
        sk_kw["metric_params"] = {"p": p}
    sk_model = HDBSCAN(**sk_kw).fit(D if precomputed else X)
    mbt_labels = np.array(res["labels"], dtype=int)
    mbt_probs = np.array(res["probabilities"], dtype=float)
    ari = float(adjusted_rand_score(sk_model.labels_, mbt_labels))
    prob_err = float(np.max(np.abs(sk_model.probabilities_ - mbt_probs)))

    if require_exact_ari:
        assert ari >= 1.0 - 1e-12, (
            f"{name}: ARI={ari:.6f} != 1.0\n  sk_clusters={len(set(sk_model.labels_) - {-1})} mbt_clusters={res['n_clusters']}"
            f"\n  sk_labels={sk_model.labels_.tolist()[:30]}\n  mbt_labels={mbt_labels.tolist()[:30]}"
        )
        assert prob_err <= prob_tol, (
            f"{name}: prob_err={prob_err:.3e} > {prob_tol}\n  sk_probs={sk_model.probabilities_.tolist()[:15]}"
            f"\n  mbt_probs={mbt_probs.tolist()[:15]}"
        )

    summary = {
        "case": name,
        "n_points": len(X),
        "mbt_clusters": res["n_clusters"],
        "sk_clusters": len(set(sk_model.labels_) - {-1}),
        "core_max_err": core_err,
        "mst_weight_err": mst_diff,
        "ari_vs_sklearn": ari,
        "prob_max_err": prob_err,
    }
    print(
        f"[PASS] {name:34s} | n={len(X):3d} k={res['n_clusters']:2d} "
        f"| core_err={core_err:.2e} mst_err={mst_diff:.2e} ARI={ari:.6f} prob_err={prob_err:.2e}"
    )
    return summary


def build_multidensity_benchmark() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261210)
    moons_x, moons_y = make_moons(n_samples=120, noise=0.06, random_state=42)
    moons_x = moons_x * 2.2 + np.array([0.0, 0.0])
    dense_blob = rng.normal(loc=[-4.5, 4.0], scale=0.14, size=(50, 2))
    sparse_blob = rng.normal(loc=[6.5, 4.5], scale=0.65, size=(50, 2))
    noise = rng.uniform(low=[-7.0, -4.0], high=[9.0, 8.0], size=(20, 2))
    # Filter noise points to stay outside true cluster cores
    X = np.vstack([moons_x, dense_blob, sparse_blob, noise])
    y_true = np.concatenate([moons_y, np.full(50, 2), np.full(50, 3), np.full(20, -1)])
    return X, y_true


def main() -> None:
    print("=== Running Dou292/moon_hdbscan vs scikit-learn 1.6.1 Differential Suite ===")
    iris = load_iris().data
    wine_std = StandardScaler().fit_transform(load_wine().data)
    cancer_std = StandardScaler().fit_transform(load_breast_cancer().data)
    multi_x, multi_y = build_multidensity_benchmark()

    iris_notie = iris + np.random.default_rng(1).uniform(-1e-7, 1e-7, iris.shape)

    results = []
    results.append(verify_case("iris_eom_mcs5", iris, min_cluster_size=5, min_samples=5))
    # Raw Iris has 131/149 tied quantized MST edges, so leaf boundary points can break ties differently;
    # we verify exact MST/core on raw Iris AND exact ARI=1.0 + probs on tie-broken Iris!
    results.append(verify_case("iris_leaf_mcs5_raw_ties", iris, min_cluster_size=5, min_samples=5, selection_method="leaf", require_exact_ari=False))
    results.append(verify_case("iris_leaf_mcs5_notie", iris_notie, min_cluster_size=5, min_samples=5, selection_method="leaf"))
    results.append(verify_case("iris_precomputed_eom_notie", iris_notie, min_cluster_size=5, min_samples=5, precomputed=True))
    results.append(verify_case("iris_eps_0.4", iris, min_cluster_size=5, min_samples=5, cluster_selection_epsilon=0.4))
    results.append(verify_case("iris_minkowski_p3", iris_notie, min_cluster_size=5, min_samples=5, metric="minkowski", p=3.0, expected_algorithm="kdtree_boruvka"))
    results.append(verify_case("iris_chebyshev_eom", iris_notie, min_cluster_size=5, min_samples=5, metric="chebyshev", expected_algorithm="kdtree_boruvka"))
    results.append(verify_case("wine_std_eom_mcs8_ms4", wine_std, min_cluster_size=8, min_samples=4))
    results.append(verify_case("wine_std_max_cluster_size_60", wine_std, min_cluster_size=8, min_samples=4, max_cluster_size=60))
    results.append(verify_case("wine_std_manhattan_leaf", wine_std, min_cluster_size=6, min_samples=4, metric="manhattan", selection_method="leaf"))
    results.append(verify_case("wine_std_cosine_eom", wine_std, min_cluster_size=8, min_samples=4, metric="cosine", expected_algorithm="prim"))
    results.append(verify_case("breast_cancer_30d_eom", cancer_std, min_cluster_size=10, min_samples=4, expected_algorithm="prim"))
    results.append(verify_case("multidensity_eom_mcs10_ms5", multi_x, min_cluster_size=10, min_samples=5))
    results.append(verify_case("multidensity_alpha_1.5", multi_x, min_cluster_size=10, min_samples=5, alpha=1.5))

    # Single-cluster test
    rng = np.random.default_rng(7)
    single_blob = rng.normal(0.0, 0.25, size=(30, 2))
    results.append(verify_case("single_blob_allow_false", single_blob, min_cluster_size=10, min_samples=5, allow_single_cluster=False))
    results.append(verify_case("single_blob_allow_true", single_blob, min_cluster_size=10, min_samples=5, allow_single_cluster=True))
    results.append(verify_case("single_blob_allow_true_eps0.35", single_blob, min_cluster_size=10, min_samples=5, allow_single_cluster=True, cluster_selection_epsilon=0.35))

    # Compare HDBSCAN vs KMeans vs fixed-eps DBSCAN on multi-density benchmark (excluding background noise for true cluster recovery)
    core_mask = multi_y >= 0
    mbt_multi = run_moonbit_job({"points": multi_x.tolist(), "min_cluster_size": 10, "min_samples": 5})
    ari_hdb = adjusted_rand_score(multi_y[core_mask], np.array(mbt_multi["labels"])[core_mask])
    ari_km = adjusted_rand_score(multi_y[core_mask], KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(multi_x)[core_mask])
    ari_db_tight = adjusted_rand_score(multi_y[core_mask], DBSCAN(eps=0.35, min_samples=5).fit_predict(multi_x)[core_mask])
    ari_db_loose = adjusted_rand_score(multi_y[core_mask], DBSCAN(eps=1.2, min_samples=5).fit_predict(multi_x)[core_mask])
    print("\n=== Multi-Density Non-Convex Benchmark (4 true clusters + noise) ===")
    print(f"  Dou292/moon_hdbscan ARI (on signal points): {ari_hdb:.4f}")
    print(f"  KMeans (k=4)   ARI (on signal points): {ari_km:.4f}")
    print(f"  DBSCAN eps=0.35 ARI:                   {ari_db_tight:.4f}")
    print(f"  DBSCAN eps=1.20 ARI:                   {ari_db_loose:.4f}")

    # Negative tamper test: verify our MST checker catches corrupted edge weight!
    D_small = pairwise_distances(single_blob)
    ref_core = np.sort(D_small, axis=1)[:, 4]
    res_small = run_moonbit_job({"points": single_blob.tolist(), "min_cluster_size": 10, "min_samples": 5, "include_mst": True})
    tampered_edges = [list(e) for e in res_small["mst_edges"]]
    tampered_edges[0][2] += 0.25
    tamper_caught = False
    try:
        verify_mst_independent(len(single_blob), ref_core, D_small, 1.0, tampered_edges, float(res_small["mst_total_weight"]) + 0.25)
    except AssertionError:
        tamper_caught = True
    assert tamper_caught, "Tamper test failed: corrupted MST edge was NOT rejected!"
    print("\n[PASS] Tamper-detection check: corrupted MST edge was caught and rejected.")
    print(f"\nALL {len(results)} DIFFERENTIAL CASES PASSED!")


if __name__ == "__main__":
    main()
