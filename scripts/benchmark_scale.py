"""
Reproducible scale benchmark comparing Prim vs KdTreeBoruvka across N and D.
Measures median wall time (including Node + JSON serialization) and exact distance evaluations.
"""

from __future__ import annotations

import statistics
import time
from sklearn.datasets import make_blobs
from verify_sklearn import run_moonbit_job


def bench_case(n: int, d: int, reps: int = 3) -> dict:
    X, _ = make_blobs(n_samples=n, centers=6, n_features=d, cluster_std=0.55, random_state=2026 + n + d)
    pts = X.tolist()
    prim_times, kd_times = [], []
    prim_evals, kd_evals = 0, 0
    mst_diff = 0.0

    for _ in range(reps):
        t0 = time.perf_counter()
        rp = run_moonbit_job({"points": pts, "min_cluster_size": 10, "min_samples": 5, "algorithm": "prim"})
        prim_times.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        rk = run_moonbit_job({"points": pts, "min_cluster_size": 10, "min_samples": 5, "algorithm": "kdtree_boruvka"})
        kd_times.append(time.perf_counter() - t1)
        prim_evals = int(rp["distance_evals"])
        kd_evals = int(rk["distance_evals"])
        mst_diff = abs(float(rp["mst_total_weight"]) - float(rk["mst_total_weight"]))

    pm = statistics.median(prim_times)
    km = statistics.median(kd_times)
    return {
        "n": n,
        "d": d,
        "prim_evals": prim_evals,
        "kd_evals": kd_evals,
        "pruned_pct": 100.0 * (1.0 - kd_evals / prim_evals),
        "prim_s": pm,
        "kd_s": km,
        "mst_diff": mst_diff,
    }


def main() -> None:
    cases = [(400, 2), (1000, 2), (2500, 2), (1000, 4), (1000, 8), (600, 16)]
    print("| N | D | Prim Evals | KdTreeBoruvka Evals | Pruned (%) | Prim Median (s) | KdTreeBoruvka Median (s) | MST Weight Diff |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for n, d in cases:
        r = bench_case(n, d, reps=3)
        print(
            f"| {r['n']} | {r['d']} | {r['prim_evals']:,} | {r['kd_evals']:,} | {r['pruned_pct']:.1f}% "
            f"| {r['prim_s']:.3f} | {r['kd_s']:.3f} | {r['mst_diff']:.2e} |"
        )


if __name__ == "__main__":
    main()
