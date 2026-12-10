"""
End-to-end CLI verification for Dou292/moon_hdbscan:
  - JSON job file execution
  - Real CC0 Palmer Penguins CSV execution with standardization
  - Non-repository working directory execution
  - Unicode (Chinese) + space paths for both input and output files
  - Existing output file protection (refusal without --force)
  - Malformed / invalid input rejection with non-zero exit code & no partial output file
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI = REPO_ROOT / "scripts" / "hdbscan_cli.mjs"
PENGUINS = REPO_ROOT / "datasets" / "penguins.csv"


def run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["node", str(CLI), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="moon_hdbscan_cli_") as tmp:
        tmp_path = Path(tmp)

        # 1. Real Palmer Penguins CSV executed from a non-repo working directory with Unicode + spaces in paths
        uni_dir = tmp_path / "中文 测试目录"
        uni_dir.mkdir(parents=True)
        uni_csv = uni_dir / "企鹅 数据.csv"
        shutil.copy2(PENGUINS, uni_csv)
        uni_out = uni_dir / "聚类 报告.json"

        p1 = run_cli(
            [
                "--csv", str(uni_csv),
                "--columns", "bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g",
                "--standardize",
                "--min-cluster-size", "10",
                "--min-samples", "5",
                "--out", str(uni_out),
            ],
            cwd=tmp_path,
        )
        assert p1.returncode == 0, f"Penguins CSV CLI failed: {p1.stderr}"
        rep = json.loads(uni_out.read_text(encoding="utf-8"))
        assert rep["ok"] is True
        assert rep["kept_rows"] == 342 and rep["skipped_rows"] == 2
        assert rep["n_clusters"] == 2
        assert rep["algorithm_used"] == "kdtree_boruvka"
        assert rep["dbcv"]["defined"] is True and rep["dbcv"]["score"] > 0.3
        print(f"[PASS] Penguins CSV CLI (Unicode + spaces + non-repo cwd): kept={rep['kept_rows']} skipped={rep['skipped_rows']} k={rep['n_clusters']} DBCV={rep['dbcv']['score']:.4f}")

        # 2. Existing output file protection without --force
        p2 = run_cli(["--csv", str(uni_csv), "--out", str(uni_out)], cwd=tmp_path)
        assert p2.returncode == 3, f"Expected exit code 3 for existing output without --force, got {p2.returncode}"
        print("[PASS] Existing output file refusal without --force (exit=3)")

        # 3. JSON job file with predict_points -> stdout
        job_path = tmp_path / "job.json"
        job_path.write_text(
            json.dumps({
                "min_cluster_size": 3,
                "min_samples": 3,
                "points": [
                    [0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1],
                    [6.0, 6.0], [6.1, 6.0], [6.0, 6.1], [6.1, 6.1],
                    [20.0, 20.0],
                ],
                "predict_points": [[0.05, 0.05], [40.0, 40.0]],
            }),
            encoding="utf-8",
        )
        p3 = run_cli(["--json", str(job_path)], cwd=tmp_path)
        assert p3.returncode == 0, f"JSON CLI failed: {p3.stderr}"
        jrep = json.loads(p3.stdout)
        assert jrep["n_clusters"] == 2
        assert jrep["predictions"][0]["label"] >= 0 and jrep["predictions"][1]["label"] == -1
        print("[PASS] JSON job + out-of-sample predict CLI")

        # 4. Invalid input -> non-zero exit code and NO output file written
        bad_json = tmp_path / "bad.json"
        bad_json.write_text('{"points": []}', encoding="utf-8")
        bad_out = tmp_path / "should_not_exist.json"
        p4 = run_cli(["--json", str(bad_json), "--out", str(bad_out)], cwd=tmp_path)
        assert p4.returncode == 1, f"Expected exit code 1 for empty input, got {p4.returncode}"
        assert not bad_out.exists(), "Error run unexpectedly created output file!"
        print("[PASS] Invalid JSON rejected with exit=1 and zero partial output written")

        # 5. Missing file -> exit code 2
        p5 = run_cli(["--json", str(tmp_path / "missing.json")], cwd=tmp_path)
        assert p5.returncode == 2
        print("[PASS] Missing input file rejected with exit=2")

    print("\nALL CLI END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()
