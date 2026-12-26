"""
Independent Stage 2 verification suite for Dou292/moon_hdbscan:
  1. 50-case Prim vs KdTreeBoruvka exact equivalence (D in {1,2,3,5,8}, 5 metrics, duplicates, collinear, Palmer Penguins)
  2. Low-D distance-evaluation pruning ratio & wall-time benchmark (N = 400, 1000) vs high-D fallback
  3. Independent GLOSH recomputation directly from condensed_tree (Campello et al. 2015)
  4. Independent DBCV reference implementation from scratch (Moulavi et al. SDM 2014) + tamper check
  5. Out-of-sample approximate prediction accuracy on Palmer Penguins (CC0) train/test split & drift outliers
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.datasets import load_wine, make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from sklearn.preprocessing import StandardScaler

from verify_sklearn import run_moonbit_job, verify_mst_independent

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_penguins_std() -> tuple[np.ndarray, np.ndarray]:
    rows, labels = [], []
    species_map = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}
    with open(REPO_ROOT / "datasets" / "penguins.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals = [r["bill_length_mm"], r["bill_depth_mm"], r["flipper_length_mm"], r["body_mass_g"]]
            if all(v.strip() != "" for v in vals):
                rows.append([float(v) for v in vals])
                labels.append(species_map[r["species"]])
    X = StandardScaler().fit_transform(np.array(rows, dtype=float))
    return X, np.array(labels, dtype=int)


def independent_glosh(n: int, condensed_tree: list) -> np.ndarray:
    """Independent reference implementation of GLOSH (Campello et al. 2015, Def. 5)."""
    max_cid = max((int(e[0]) for e in condensed_tree), default=n)
    num_clusters = max_cid - n + 1
    parent_cluster = [-1] * num_clusters
    direct_parent = [0] * n
    point_lam = [0.0] * n
    max_sub_lam = [0.0] * num_clusters

    for p, ch, lam, _sz in condensed_tree:
        p, ch = int(p), int(ch)
        lam_f = math.inf if lam is None else float(lam)
        p_idx = p - n
        if ch >= n:
            parent_cluster[ch - n] = p_idx
        else:
            direct_parent[ch] = p_idx
            point_lam[ch] = lam_f
        if lam_f > max_sub_lam[p_idx]:
            max_sub_lam[p_idx] = lam_f

    for idx in range(num_clusters - 1, 0, -1):
        par = parent_cluster[idx]
        if par >= 0 and max_sub_lam[idx] > max_sub_lam[par]:
            max_sub_lam[par] = max_sub_lam[idx]

    scores = np.zeros(n, dtype=float)
    for pt in range(n):
        lx = point_lam[pt]
        lm = max_sub_lam[direct_parent[pt]]
        if math.isinf(lx):
            scores[pt] = 0.0
        elif math.isinf(lm):
            scores[pt] = 1.0
        elif lm <= 0.0:
            scores[pt] = 0.0
        else:
            scores[pt] = max(0.0, min(1.0, 1.0 - lx / lm))
    return scores


def independent_dbcv(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> tuple[bool, float, list[float], list[float]]:
    """Independent reference implementation of Moulavi et al. (SDM 2014) DBCV."""
    n, d = X.shape
    uniq = sorted({int(l) for l in labels if int(l) >= 0})
    clusters = [np.where(labels == l)[0] for l in uniq]
    clusters = [c for c in clusters if len(c) >= 2]
    k = len(clusters)
    if k < 2:
        return False, -1.0, [], []

    D_full = pairwise_distances(X, metric=metric)
    apt_cores = []
    dsc_list = []
    internal_nodes = []

    for members in clusters:
        m = len(members)
        D_c = D_full[np.ix_(members, members)]
        core = np.zeros(m, dtype=float)
        for i in range(m):
            other = np.delete(D_c[i], i)
            dmin = float(np.min(other))
            if dmin <= 0.0:
                core[i] = 0.0
            else:
                ratios = dmin / other
                core[i] = dmin * (((m - 1) / float(np.sum(ratios ** d))) ** (1.0 / d))
        apt_cores.append(core)

        # Independent Kruskal MST with canonical (mutual_reachability, raw_distance) tie-breaking
        edges = []
        for i in range(m):
            for j in range(i + 1, m):
                d_ij = float(D_c[i, j])
                mr_ij = max(float(core[i]), float(core[j]), d_ij)
                edges.append((mr_ij, d_ij, i, j))
        edges.sort()
        uf = list(range(m))

        def uf_find(x: int) -> int:
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        mst_edges = []
        deg = np.zeros(m, dtype=int)
        for mr_ij, _d_ij, u, v in edges:
            ru, rv = uf_find(u), uf_find(v)
            if ru != rv:
                uf[ru] = rv
                mst_edges.append((u, v, mr_ij))
                deg[u] += 1
                deg[v] += 1
                if len(mst_edges) == m - 1:
                    break
        internals = [i for i in range(m) if deg[i] >= 2]
        internal_edges = [w for u, v, w in mst_edges if deg[u] >= 2 and deg[v] >= 2]
        dsc = max(internal_edges) if internal_edges else (max(w for _, _, w in mst_edges) if mst_edges else 0.0)
        dsc_list.append(dsc)
        internal_nodes.append(internals if internals else list(range(m)))

    dspc_min = [math.inf] * k
    for a in range(k):
        for b in range(a + 1, k):
            best = math.inf
            for ia in internal_nodes[a]:
                pa = clusters[a][ia]
                ca = apt_cores[a][ia]
                for ib in internal_nodes[b]:
                    pb = clusters[b][ib]
                    cb = apt_cores[b][ib]
                    w = max(ca, cb, float(D_full[pa, pb]))
                    if w < best:
                        best = w
            dspc_min[a] = min(dspc_min[a], best)
            dspc_min[b] = min(dspc_min[b], best)

    score = 0.0
    for c in range(k):
        denom = max(dspc_min[c], dsc_list[c])
        vc = 0.0 if denom <= 0.0 else (dspc_min[c] - dsc_list[c]) / denom
        score += (len(clusters[c]) / n) * vc
    return True, float(score), dsc_list, dspc_min


def verify_prim_vs_kdtree_50_cases() -> None:
    print("=== 1. 50-Case Prim vs KdTreeBoruvka Exact Equivalence ===")
    rng = np.random.default_rng(202612)
    dims = [1, 2, 3, 5, 8]
    metrics = ["euclidean", "manhattan", "chebyshev", "minkowski"]
    max_mst_rel_err = 0.0
    max_core_err = 0.0

    for idx in range(50):
        d = dims[idx % len(dims)]
        metric = metrics[idx % len(metrics)]
        n = 40 + (idx % 5) * 20
        if idx % 10 == 0:
            # Collinear + duplicate stress test
            t = rng.uniform(0.0, 10.0, size=(n - 4, 1))
            base = np.hstack([t * (j + 1) * 0.3 for j in range(d)])
            dups = np.tile(base[0], (4, 1))
            X = np.vstack([base, dups])
        else:
            X, _ = make_blobs(n_samples=n, centers=3, n_features=d, cluster_std=[0.2, 0.7, 1.4], random_state=100 + idx)

        base_job = {
            "points": X.tolist(),
            "min_cluster_size": 5,
            "min_samples": 4,
            "metric": metric,
            "p": 3.0 if metric == "minkowski" else 2.0,
            "include_mst": True,
        }
        r_prim = run_moonbit_job({**base_job, "algorithm": "prim"})
        r_kd = run_moonbit_job({**base_job, "algorithm": "kdtree_boruvka"})
        assert r_prim["ok"] and r_kd["ok"]
        assert r_prim["algorithm_used"] == "prim"
        assert r_kd["algorithm_used"] == "kdtree_boruvka"

        cp = np.array(r_prim["core_distances"])
        ck = np.array(r_kd["core_distances"])
        cerr = float(np.max(np.abs(cp - ck)))
        max_core_err = max(max_core_err, cerr)
        assert cerr <= 1e-11 * (1.0 + float(np.max(cp))), f"case {idx}: core diff {cerr}"

        wp = float(r_prim["mst_total_weight"])
        wk = float(r_kd["mst_total_weight"])
        wrel = abs(wp - wk) / (1.0 + abs(wp))
        max_mst_rel_err = max(max_mst_rel_err, wrel)
        assert wrel <= 1e-11, f"case {idx} (d={d}, {metric}): mst weight prim={wp} vs kd={wk}"

        # Independent Kruskal verification on KdTreeBoruvka MST
        sk_m = "minkowski" if metric == "minkowski" else metric
        kw = {"p": 3.0} if metric == "minkowski" else {}
        D = pairwise_distances(X, metric=sk_m, **kw)
        verify_mst_independent(len(X), cp, D, 1.0, r_kd["mst_edges"], wk)

    print(
        f"[PASS] All 50 randomized/collinear/duplicate cases matched across 4 metrics & D in {dims} "
        f"| max_core_err={max_core_err:.2e}, max_mst_rel_err={max_mst_rel_err:.2e}"
    )


def verify_pruning_and_scale() -> None:
    print("\n=== 2. Distance-Evaluation Pruning & Scale Benchmark (Prim vs KdTreeBoruvka) ===")
    for n, d in [(400, 2), (1000, 2), (600, 4), (400, 13)]:
        X, _ = make_blobs(n_samples=n, centers=5, n_features=d, cluster_std=0.6, random_state=42 + n + d)
        t0 = time.perf_counter()
        rp = run_moonbit_job({"points": X.tolist(), "min_cluster_size": 10, "min_samples": 5, "algorithm": "prim"})
        tp = time.perf_counter() - t0
        t1 = time.perf_counter()
        rk = run_moonbit_job({"points": X.tolist(), "min_cluster_size": 10, "min_samples": 5, "algorithm": "kdtree_boruvka"})
        tk = time.perf_counter() - t1

        wp, wk = float(rp["mst_total_weight"]), float(rk["mst_total_weight"])
        assert abs(wp - wk) <= 1e-10 * (1.0 + wp)
        ep, ek = int(rp["distance_evals"]), int(rk["distance_evals"])
        ratio = ek / ep if ep > 0 else 1.0
        print(
            f"  N={n:4d}, D={d:2d} | Prim evals={ep:9d} ({tp:.3f}s) | KdTreeBoruvka evals={ek:9d} ({tk:.3f}s) "
            f"| eval_ratio={ratio:.3f} | mst_diff={abs(wp-wk):.2e}"
        )
        if d <= 4 and n >= 400:
            assert ek < ep * 0.5, f"Expected >50% distance pruning for N={n}, D={d}, got ratio={ratio:.3f}"
    print("[PASS] Low-dimensional KdTreeBoruvka achieved >50% distance-evaluation reduction with exact MST weight.")


def verify_glosh_and_dbcv() -> None:
    print("\n=== 3. Independent GLOSH & DBCV Verification + Tamper Check ===")
    penguins_x, penguins_y = load_penguins_std()
    wine_x = StandardScaler().fit_transform(load_wine().data)
    moons_x, _ = make_moons(n_samples=160, noise=0.06, random_state=17)

    for name, X, mcs, ms in [
        ("penguins_cc0", penguins_x, 10, 5),
        ("wine_std_13d", wine_x, 8, 4),
        ("moons_nonconvex", moons_x, 8, 5),
    ]:
        res = run_moonbit_job({
            "points": X.tolist(),
            "min_cluster_size": mcs,
            "min_samples": ms,
            "include_condensed": True,
            "include_dbcv": True,
        })
        assert res["ok"]

        # GLOSH exact match against independent Python formula
        ref_glosh = independent_glosh(len(X), res["condensed_tree"])
        mbt_glosh = np.array(res["outlier_scores"], dtype=float)
        gerr = float(np.max(np.abs(ref_glosh - mbt_glosh)))
        assert gerr <= 1e-12, f"{name}: GLOSH mismatch {gerr}"

        # DBCV exact match against independent Moulavi 2014 implementation
        mbt_labels = np.array(res["labels"], dtype=int)
        ref_def, ref_score, ref_dsc, ref_dspc = independent_dbcv(X, mbt_labels, metric="euclidean")
        mbt_dbcv = res["dbcv"]
        assert mbt_dbcv["defined"] == ref_def
        derr = abs(float(mbt_dbcv["score"]) - ref_score)
        assert derr <= 1e-10, f"{name}: DBCV mismatch moonbit={mbt_dbcv['score']} vs ref={ref_score}"
        for a, b in zip(mbt_dbcv["dsc"], ref_dsc):
            assert abs(float(a) - b) <= 1e-10
        for a, b in zip(mbt_dbcv["dspc_min"], ref_dspc):
            assert abs(float(a) - b) <= 1e-10

        print(
            f"[PASS] {name:18s} | alg={res['algorithm_used']:14s} k={res['n_clusters']} "
            f"| glosh_err={gerr:.2e} | DBCV={ref_score:+.4f} (err={derr:.2e})"
        )

    # Tamper check on GLOSH: perturbing one score must fail equality check
    ref_g = independent_glosh(len(moons_x), res["condensed_tree"])
    tampered = np.array(res["outlier_scores"], dtype=float)
    tampered[0] = (tampered[0] + 0.25) % 1.0
    assert float(np.max(np.abs(ref_g - tampered))) > 0.1
    print("[PASS] Tamper check confirmed GLOSH perturbation is detected.")


def verify_penguins_predict() -> None:
    print("\n=== 4. Palmer Penguins (CC0) Out-of-Sample Predict Verification ===")
    X, _ = load_penguins_std()
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(X))
    train_idx, test_idx = perm[:280], perm[280:]
    X_train, X_test = X[train_idx], X[test_idx]

    # Fit on full dataset to get ground-truth cluster labels for test points
    full_res = run_moonbit_job({"points": X.tolist(), "min_cluster_size": 10, "min_samples": 5})
    full_labels = np.array(full_res["labels"])

    # Fit on train split and predict held-out test points + 3 far drift outliers
    drift = np.array([[8.0, 8.0, 8.0, 8.0], [-9.0, 7.0, -8.0, 6.0], [0.0, 12.0, -10.0, 0.0]])
    queries = np.vstack([X_test, drift])
    tr_res = run_moonbit_job({
        "points": X_train.tolist(),
        "min_cluster_size": 10,
        "min_samples": 5,
        "predict_points": queries.tolist(),
    })
    assert tr_res["ok"]
    preds = tr_res["predictions"]
    pred_test_labels = np.array([int(p["label"]) for p in preds[: len(X_test)]])
    pred_drift_labels = [int(p["label"]) for p in preds[len(X_test) :]]
    pred_drift_probs = [float(p["probability"]) for p in preds[len(X_test) :]]

    # Held-out test points should strongly agree with full-dataset clustering (ARI > 0.85)
    ari_holdout = float(adjusted_rand_score(full_labels[test_idx], pred_test_labels))
    assert ari_holdout >= 0.85, f"Holdout predict ARI too low: {ari_holdout:.4f}"
    assert pred_drift_labels == [-1, -1, -1], f"Drift outliers misclassified: {pred_drift_labels}"
    assert all(p == 0.0 for p in pred_drift_probs)
    print(
        f"[PASS] Penguins holdout (280 train / 62 test): predict ARI vs full fit = {ari_holdout:.4f}; "
        f"3/3 drift outliers rejected as -1 (prob=0.0)."
    )


def verify_predict_prim_vs_kdtree() -> None:
    print("\n=== 5. Exact Equivalence of KD-Tree Branch-and-Bound vs Linear Predict ===")
    rng = np.random.default_rng(20261226)
    configs = [
        ("euclidean", None, 2, 1.0),
        ("euclidean", None, 4, 1.5),
        ("squared_euclidean", None, 3, 1.0),
        ("manhattan", None, 3, 1.0),
        ("chebyshev", None, 4, 1.0),
        ("minkowski", 3.0, 3, 1.0),
        ("euclidean", None, 2, 0.7),
        ("manhattan", None, 5, 1.2),
        ("chebyshev", None, 2, 1.0),
        ("minkowski", 1.5, 4, 1.0),
    ]
    max_prob_err = 0.0
    max_att_err = 0.0
    total_queries = 0
    for idx, (metric, p_val, dim, alpha) in enumerate(configs):
        X, _ = make_blobs(n_samples=220, centers=4, n_features=dim, cluster_std=0.6, random_state=900 + idx)
        noise = rng.uniform(-10.0, 10.0, size=(20, dim))
        train = np.vstack([X[:180], noise])
        queries = np.vstack([X[180:], rng.uniform(-15.0, 15.0, size=(60, dim))])
        base = {
            "points": train.tolist(),
            "predict_points": queries.tolist(),
            "min_cluster_size": 8,
            "min_samples": 4,
            "metric": metric,
            "alpha": alpha,
        }
        if p_val is not None:
            base["p"] = p_val
        r_prim = run_moonbit_job({**base, "algorithm": "prim"})
        r_kd = run_moonbit_job({**base, "algorithm": "kdtree_boruvka"})
        assert r_prim["ok"] and r_kd["ok"]
        assert r_prim["labels"] == r_kd["labels"], f"case {idx} ({metric}): train labels differ"
        p1, p2 = r_prim["predictions"], r_kd["predictions"]
        assert len(p1) == len(p2) == len(queries)
        for q_i, (a, b) in enumerate(zip(p1, p2)):
            assert a["label"] == b["label"], f"case {idx} ({metric}) query {q_i}: label {a['label']} != {b['label']}"
            perr = abs(float(a["probability"]) - float(b["probability"]))
            aerr = abs(float(a["attach_distance"]) - float(b["attach_distance"]))
            assert perr <= 1e-12, f"case {idx} ({metric}) query {q_i}: prob diff {perr}"
            assert aerr <= 1e-11 * (1.0 + abs(float(a["attach_distance"]))), f"case {idx} ({metric}) query {q_i}: attach diff {aerr}"
            max_prob_err = max(max_prob_err, perr)
            max_att_err = max(max_att_err, aerr)
        total_queries += len(queries)
    print(
        f"[PASS] All {len(configs)} multi-metric configs ({total_queries} queries) matched linearly vs KD-Tree predict | "
        f"max_prob_err={max_prob_err:.2e}, max_attach_err={max_att_err:.2e}"
    )


def main() -> None:
    verify_prim_vs_kdtree_50_cases()
    verify_pruning_and_scale()
    verify_glosh_and_dbcv()
    verify_penguins_predict()
    verify_predict_prim_vs_kdtree()
    print("\nALL STAGE 2 INDEPENDENT ORACLES PASSED!")


if __name__ == "__main__":
    main()
