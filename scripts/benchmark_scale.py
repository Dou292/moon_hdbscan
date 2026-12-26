"""
Reproducible scale, predict-acceleration, and RSS memory benchmark for Dou292/moon_hdbscan.
Measures both:
  1. End-to-end subprocess wall time (including Node startup + JSON I/O), and
  2. Persistent in-process JS compute time + peak process RSS (excluding process spawn).
Compares exact `Prim` vs `KdTreeBoruvka` (fit + predict_batch) and verifies exact MST/prediction agreement.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import time
from pathlib import Path
from sklearn.datasets import make_blobs
from verify_sklearn import run_moonbit_job

REPO_ROOT = Path(__file__).resolve().parent.parent

IN_PROCESS_DRIVER = r'''
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { pathToFileURL } from "node:url";

const jsPath = process.argv[process.argv.length - 1];
const { run_json_job } = await import(pathToFileURL(jsPath).href);
const raw = fs.readFileSync(0, "utf8");
const jobs = JSON.parse(raw);

// Warm up V8 JIT with a small job
run_json_job(JSON.stringify({
  points: [[0,0],[0.1,0],[0,0.1],[5,5],[5.1,5],[5,5.1]],
  min_cluster_size: 3,
  min_samples: 3,
}));

const results = [];
let peakRss = process.memoryUsage().rss;
for (const job of jobs) {
  const payload = JSON.stringify(job.payload);
  const times = [];
  let lastParsed = null;
  for (let r = 0; r < job.reps; r += 1) {
    const t0 = performance.now();
    const out = run_json_job(payload);
    const dt = (performance.now() - t0) / 1000.0;
    times.push(dt);
    const rss = process.memoryUsage().rss;
    if (rss > peakRss) peakRss = rss;
    lastParsed = JSON.parse(out);
  }
  times.sort((a, b) => a - b);
  const med = times[Math.floor(times.length / 2)];
  results.push({
    name: job.name,
    median_s: med,
    evals: lastParsed.distance_evals,
    mst_total_weight: lastParsed.mst_total_weight,
    n_clusters: lastParsed.n_clusters,
    pred_checksum: lastParsed.predictions
      ? lastParsed.predictions.reduce((acc, p, i) => acc + (i + 1) * (p.label + 2), 0)
      : null,
  });
}
process.stdout.write(JSON.stringify({ peak_rss_mib: peakRss / (1024 * 1024), results }));
'''


def run_in_process_suite(jobs: list[dict]) -> dict:
    release_js = REPO_ROOT / "_build" / "js" / "release" / "build" / "io" / "io.js"
    debug_js = REPO_ROOT / "_build" / "js" / "debug" / "build" / "io" / "io.js"
    js_path = release_js if release_js.exists() else debug_js
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", IN_PROCESS_DRIVER, str(js_path)],
        input=json.dumps(jobs),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


def bench_fit_case(n: int, d: int, reps: int = 3) -> dict:
    X, _ = make_blobs(n_samples=n, centers=6, n_features=d, cluster_std=0.55, random_state=2026 + n + d)
    pts = X.tolist()
    prim_times, kd_times = [], []
    prim_evals, kd_evals = 0, 0
    mst_diff = 0.0
    run_prim = n <= 2500

    for _ in range(reps):
        if run_prim:
            t0 = time.perf_counter()
            rp = run_moonbit_job({"points": pts, "min_cluster_size": 10, "min_samples": 5, "algorithm": "prim"})
            prim_times.append(time.perf_counter() - t0)
            prim_evals = int(rp["distance_evals"])
        t1 = time.perf_counter()
        rk = run_moonbit_job({"points": pts, "min_cluster_size": 10, "min_samples": 5, "algorithm": "kdtree_boruvka"})
        kd_times.append(time.perf_counter() - t1)
        kd_evals = int(rk["distance_evals"])
        if run_prim:
            mst_diff = abs(float(rp["mst_total_weight"]) - float(rk["mst_total_weight"]))

    pm = statistics.median(prim_times) if run_prim else None
    km = statistics.median(kd_times)
    pruned = 100.0 * (1.0 - kd_evals / prim_evals) if run_prim else None
    return {
        "n": n,
        "d": d,
        "prim_evals": prim_evals if run_prim else None,
        "kd_evals": kd_evals,
        "pruned_pct": pruned,
        "prim_s": pm,
        "kd_s": km,
        "mst_diff": mst_diff if run_prim else None,
    }


def main() -> None:
    print("### End-to-End Subprocess Fit Benchmark (`js --release`, median of 3 runs)")
    print("| N | D | Prim Evals | KdTreeBoruvka Evals | Pruned (%) | Prim Median (s) | KdTreeBoruvka Median (s) | MST Weight Diff |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for n, d in [(400, 2), (1000, 2), (2500, 2), (5000, 2), (1000, 4), (1000, 8), (600, 16)]:
        r = bench_fit_case(n, d, reps=3)
        pe = f"{r['prim_evals']:,}" if r["prim_evals"] is not None else "—"
        pr = f"{r['pruned_pct']:.1f}%" if r["pruned_pct"] is not None else "—"
        ps = f"{r['prim_s']:.3f}" if r["prim_s"] is not None else "—"
        md = f"{r['mst_diff']:.2e}" if r["mst_diff"] is not None else "—"
        print(f"| {r['n']:,} | {r['d']} | {pe} | {r['kd_evals']:,} | {pr} | {ps} | {r['kd_s']:.3f} | {md} |")

    # Persistent in-process benchmark isolating algorithm + JSON cost (and peak process RSS)
    jobs = []
    for n, q, d in [(2500, 1000, 2), (5000, 1000, 2), (2500, 1000, 4)]:
        X, _ = make_blobs(n_samples=n + q, centers=6, n_features=d, cluster_std=0.55, random_state=7000 + n + d)
        train, query = X[:n].tolist(), X[n:].tolist()
        jobs.append({
            "name": f"fit_only_kd_N{n}_D{d}",
            "reps": 5,
            "payload": {"points": train, "min_cluster_size": 10, "min_samples": 5, "algorithm": "kdtree_boruvka"},
        })
        jobs.append({
            "name": f"fit_predict_kd_N{n}_Q{q}_D{d}",
            "reps": 5,
            "payload": {"points": train, "predict_points": query, "min_cluster_size": 10, "min_samples": 5, "algorithm": "kdtree_boruvka"},
        })
        if n <= 2500:
            jobs.append({
                "name": f"fit_only_prim_N{n}_D{d}",
                "reps": 3,
                "payload": {"points": train, "min_cluster_size": 10, "min_samples": 5, "algorithm": "prim"},
            })
            jobs.append({
                "name": f"fit_predict_prim_N{n}_Q{q}_D{d}",
                "reps": 3,
                "payload": {"points": train, "predict_points": query, "min_cluster_size": 10, "min_samples": 5, "algorithm": "prim"},
            })

    inproc = run_in_process_suite(jobs)
    by_name = {r["name"]: r for r in inproc["results"]}
    print(f"\n### In-Process `fit` + `predict_batch` Benchmark (V8 warmed, peak RSS = {inproc['peak_rss_mib']:.1f} MiB)")
    print("| Case | Prim Fit (ms) | Prim Fit+Predict (ms) | KdTree Fit (ms) | KdTree Fit+Predict (ms) | Fit Speedup | Checksum Match |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for n, q, d in [(2500, 1000, 2), (5000, 1000, 2), (2500, 1000, 4)]:
        kf = by_name[f"fit_only_kd_N{n}_D{d}"]["median_s"] * 1000.0
        kfp = by_name[f"fit_predict_kd_N{n}_Q{q}_D{d}"]["median_s"] * 1000.0
        if n <= 2500:
            pf = by_name[f"fit_only_prim_N{n}_D{d}"]["median_s"] * 1000.0
            pfp = by_name[f"fit_predict_prim_N{n}_Q{q}_D{d}"]["median_s"] * 1000.0
            spd = f"{pf / kf:.2f}x" if kf > 0.01 else "—"
            c1 = by_name[f"fit_predict_prim_N{n}_Q{q}_D{d}"]["pred_checksum"]
            c2 = by_name[f"fit_predict_kd_N{n}_Q{q}_D{d}"]["pred_checksum"]
            assert c1 == c2, f"Predict checksum mismatch: {c1} != {c2}"
            print(f"| N={n:,}, Q={q:,}, D={d} | {pf:.1f} | {pfp:.1f} | {kf:.1f} | {kfp:.1f} | {spd} | Exact ({c1}) |")
        else:
            print(f"| N={n:,}, Q={q:,}, D={d} | — | — | {kf:.1f} | {kfp:.1f} | — | — |")


if __name__ == "__main__":
    main()
