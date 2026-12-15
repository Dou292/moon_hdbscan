"""
End-to-end CLI verification for Dou292/moon_hdbscan:
  - Real CC0 Palmer Penguins CSV execution with standardization
  - Non-repository working directory execution
  - Unicode (Chinese) + space paths for both input and output files
  - Existing output file protection (exit 3 without --force) and explicit --force overwrite
  - UTF-8 BOM + RFC 4180 escaped quotes CSV + --include-centroids + --strict-missing
  - JSON job file execution with predict_points -> stdout
  - Custom ResourceBudget rejection (exit 1) and zero partial output file
  - Strict CLI flag validation (invalid integer, missing option value, dual modes, directory, missing file)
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

        # 3. Existing output file overwrite succeeds with --force
        p3 = run_cli(
            [
                "--csv", str(uni_csv),
                "--columns", "bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g",
                "--standardize",
                "--min-cluster-size", "10",
                "--min-samples", "5",
                "--include-centroids",
                "--out", str(uni_out),
                "--force",
            ],
            cwd=tmp_path,
        )
        assert p3.returncode == 0, f"Expected --force overwrite to succeed: {p3.stderr}"
        rep_force = json.loads(uni_out.read_text(encoding="utf-8"))
        assert len(rep_force["centroids"]) == 2
        print("[PASS] Existing output file overwrite with --force and --include-centroids")

        # 4. UTF-8 BOM + RFC 4180 escaped quotes + blank in row 1 auto-detect + --strict-missing
        bom_csv = tmp_path / "bom_quoted.csv"
        bom_csv.write_bytes(
            b"\xef\xbb\xbf\"tag, id\",\"x \"\"m\"\"\",y\r\n"
            b"\"r,1\",0.0,\r\n"
            b"\"r,2\",0.0,0.0\r\n"
            b"\"r,3\",0.1,0.0\r\n"
            b"\"r,4\",0.0,0.1\r\n"
            b"\"r,5\",0.1,0.1\r\n"
            b"\"r,6\",8.0,8.0\r\n"
            b"\"r,7\",8.1,8.0\r\n"
            b"\"r,8\",8.0,8.1\r\n"
            b"\"r,9\",8.1,8.1\r\n"
        )
        p4 = run_cli(
            ["--csv", str(bom_csv), "--min-cluster-size", "3", "--min-samples", "3"],
            cwd=tmp_path,
        )
        assert p4.returncode == 0, f"BOM/RFC4180 CSV failed: {p4.stderr}"
        brep = json.loads(p4.stdout)
        assert brep["columns"] == ['x "m"', "y"]
        assert brep["kept_rows"] == 8 and brep["skipped_rows"] == 1
        assert brep["n_clusters"] == 2

        p4_strict = run_cli(
            ["--csv", str(bom_csv), "--strict-missing", "--min-cluster-size", "3"],
            cwd=tmp_path,
        )
        assert p4_strict.returncode == 1
        print("[PASS] UTF-8 BOM + RFC 4180 quotes CSV & --strict-missing check")

        # 5. JSON job file with predict_points -> stdout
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
        p5 = run_cli(["--json", str(job_path)], cwd=tmp_path)
        assert p5.returncode == 0, f"JSON CLI failed: {p5.stderr}"
        jrep = json.loads(p5.stdout)
        assert jrep["n_clusters"] == 2
        assert jrep["predictions"][0]["label"] >= 0 and jrep["predictions"][1]["label"] == -1
        print("[PASS] JSON job + out-of-sample predict CLI")

        # 6. Invalid input -> exit 1 and NO output file written
        bad_json = tmp_path / "bad.json"
        bad_json.write_text('{"points": []}', encoding="utf-8")
        bad_out = tmp_path / "should_not_exist.json"
        p6 = run_cli(["--json", str(bad_json), "--out", str(bad_out)], cwd=tmp_path)
        assert p6.returncode == 1, f"Expected exit code 1 for empty input, got {p6.returncode}"
        assert not bad_out.exists(), "Error run unexpectedly created output file!"
        print("[PASS] Invalid JSON rejected with exit=1 and zero partial output written")

        # 7. Custom budget violation via --max-points -> exit 1 and NO output file written
        p7 = run_cli(
            ["--csv", str(bom_csv), "--max-points", "3", "--out", str(bad_out)],
            cwd=tmp_path,
        )
        assert p7.returncode == 1 and "BudgetExceeded" in p7.stderr
        assert not bad_out.exists()
        print("[PASS] Budget violation (--max-points) rejected with exit=1 and no output file")

        # 8. Invalid numeric flag value -> exit 2 (never silently falls back to default)
        p8 = run_cli(["--csv", str(bom_csv), "--min-cluster-size", "abc"], cwd=tmp_path)
        assert p8.returncode == 2
        p8b = run_cli(["--csv", str(bom_csv), "--min-cluster-size", "3.5"], cwd=tmp_path)
        assert p8b.returncode == 2
        p8c = run_cli(["--csv", str(bom_csv), "--eps", "NaN"], cwd=tmp_path)
        assert p8c.returncode == 2
        print("[PASS] Non-integer / NaN CLI numeric flags rejected with exit=2")

        # 9. Missing option value & conflicting --json/--csv -> exit 2
        p9 = run_cli(["--json", str(job_path), "--out"], cwd=tmp_path)
        assert p9.returncode == 2
        p9b = run_cli(["--json", str(job_path), "--csv", str(bom_csv)], cwd=tmp_path)
        assert p9b.returncode == 2
        print("[PASS] Missing option value and conflicting --json/--csv rejected with exit=2")

        # 10. Directory passed as input -> exit 2
        p10 = run_cli(["--csv", str(tmp_path)], cwd=tmp_path)
        assert p10.returncode == 2
        print("[PASS] Directory input rejected with exit=2")

        # 11. Missing file -> exit 2
        p11 = run_cli(["--json", str(tmp_path / "missing.json")], cwd=tmp_path)
        assert p11.returncode == 2
        print("[PASS] Missing input file rejected with exit=2")

    print("\nALL 11 CLI END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()
