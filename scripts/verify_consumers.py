"""
Independent consumer verification for Dou292/moon_hdbscan:
  - Layer 1: clean `git archive HEAD` export consumed by a standalone MoonBit project
  - Layer 2: actual `moon package` archive unpacked into a clean temp dir and consumed identically
  - Optional Layer 3 (`--registry <version>`): isolated `moon add Dou292/moon_hdbscan@<version>`
    verifying `moon tree --json` has source.kind == "registry" and workspace_member == false.
Tests `native`, `js`, and `wasm-gc` with `--deny-warn` and checks exported public APIs + README example.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["native", "js", "wasm-gc"]

CONSUMER_MAIN_MBT = r'''///|
fn main {
  // README quick-start snippet + full public API surface check
  let points = [
    [0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1], [0.05, 0.05],
    [5.0, 5.0], [5.1, 5.0], [5.0, 5.1], [5.1, 5.1], [5.05, 5.05],
    [20.0, 20.0],
  ]
  try {
    let cfg = @moon_hdbscan.Config::new(
      min_cluster_size=3,
      min_samples=Some(3),
      algorithm=KdTreeBoruvka,
    )
    let model = @moon_hdbscan.fit(points, config=cfg)
    if model.n_clusters() != 2 {
      abort("expected 2 clusters")
    }
    if model.labels()[10] != -1 {
      abort("expected point 10 to be noise")
    }
    let glosh = model.outlier_scores()
    if glosh[10] <= 0.8 {
      abort("expected high GLOSH for outlier")
    }
    let pred_in = model.predict_point([0.04, 0.04])
    let pred_out = model.predict_point([40.0, 40.0])
    if pred_in.label < 0 || pred_out.label != -1 {
      abort("unexpected prediction labels")
    }
    let q = model.dbcv()
    if !q.defined || q.score <= 0.7 {
      abort("unexpected DBCV report")
    }
    // Precomputed fit check
    let dmat = [
      [0.0, 0.1, 0.1, 5.0, 5.0, 5.0],
      [0.1, 0.0, 0.1, 5.0, 5.0, 5.0],
      [0.1, 0.1, 0.0, 5.0, 5.0, 5.0],
      [5.0, 5.0, 5.0, 0.0, 0.1, 0.1],
      [5.0, 5.0, 5.0, 0.1, 0.0, 0.1],
      [5.0, 5.0, 5.0, 0.1, 0.1, 0.0],
    ]
    let m_prec = @moon_hdbscan.fit_precomputed(
      dmat,
      config=@moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(2)),
    )
    if m_prec.n_clusters() != 2 {
      abort("precomputed expected 2 clusters")
    }
    // JSON/CSV io package check
    let json_out = @io.run_json_job(
      "{\"min_cluster_size\":3,\"min_samples\":3,\"points\":[[0,0],[0.1,0],[0,0.1],[5,5],[5.1,5],[5,5.1],[20,20]]}",
    )
    if !json_out.contains("\"ok\":true") {
      abort("io.run_json_job failed")
    }
    println("CONSUMER_OK clusters=\{model.n_clusters()} dbcv=\{q.score}")
  } catch {
    err => abort("consumer error: \{err.to_repr()}")
  }
}
'''


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}) in {cwd}: {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_local_path_consumer(dep_dir: Path, label: str) -> None:
    with tempfile.TemporaryDirectory(prefix=f"consumer_{label}_") as tmp:
        app_dir = Path(tmp) / "app"
        app_dir.mkdir()
        rel_dep = dep_dir.as_posix()
        (app_dir / "moon.mod").write_text(
            f'name = "example/consumer_check"\nversion = "0.1.0"\n\nimport {{\n  "Dou292/moon_hdbscan" @ "{rel_dep}",\n}}\n',
            encoding="utf-8",
        )
        # Check if modern moon.mod uses path deps via moon.work or deps — verify with moon check!
        # Using a moon.work workspace with both modules is portable across moon 0.1.20260920.
        work_dir = Path(tmp)
        (app_dir / "moon.mod").write_text(
            'name = "example/consumer_check"\nversion = "0.1.0"\n\nimport {\n  "Dou292/moon_hdbscan@0.1.0",\n}\n',
            encoding="utf-8",
        )
        (work_dir / "moon.work").write_text(
            f'members = [\n  "{dep_dir.as_posix()}",\n  "app",\n]\n',
            encoding="utf-8",
        )
        (app_dir / "moon.pkg").write_text(
            'import {\n  "Dou292/moon_hdbscan",\n  "Dou292/moon_hdbscan/io",\n}\n\npkgtype(kind: "executable")\n',
            encoding="utf-8",
        )
        (app_dir / "main.mbt").write_text(CONSUMER_MAIN_MBT, encoding="utf-8")

        for t in TARGETS:
            run(["moon", "check", "--target", t, "--deny-warn"], cwd=app_dir)
            out = run(["moon", "run", ".", "--target", t], cwd=app_dir)
            assert "CONSUMER_OK clusters=2" in out.stdout, f"{label} ({t}) unexpected output:\n{out.stdout}"
        print(f"[PASS] {label} standalone consumer passed on {TARGETS}")


def verify_git_archive(ref: str) -> None:
    with tempfile.TemporaryDirectory(prefix="git_archive_moon_hdbscan_") as tmp:
        tmp_path = Path(tmp)
        tar_path = tmp_path / "src.tar"
        run(["git", "archive", "--format=tar", "-o", str(tar_path), ref], cwd=REPO_ROOT)
        extract_dir = tmp_path / "moon_hdbscan"
        extract_dir.mkdir()
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(extract_dir, filter="data")
        run_local_path_consumer(extract_dir, f"git_archive({ref})")


def verify_moon_package() -> str:
    pkg_out = run(["moon", "package"], cwd=REPO_ROOT)
    # Locate the packaged archive under _build/package or target/package
    candidates = sorted(
        list((REPO_ROOT / "_build").glob("**/Dou292-moon_hdbscan-*.zip"))
        + list((REPO_ROOT / "_build").glob("**/moon_hdbscan-*.zip"))
        + list((REPO_ROOT / "_build").glob("**/*.zip"))
        + list((REPO_ROOT / "_build").glob("**/*.tar.gz")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    assert candidates, f"Could not find archive produced by `moon package`.\n{pkg_out.stdout}\n{pkg_out.stderr}"
    archive = candidates[0]
    digest = sha256_file(archive)
    print(f"[INFO] moon package archive: {archive.name} ({archive.stat().st_size} bytes, sha256={digest})")

    with tempfile.TemporaryDirectory(prefix="pkg_extract_moon_hdbscan_") as tmp:
        extract_dir = Path(tmp) / "unpacked"
        extract_dir.mkdir()
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive, "r") as zf:
                zf.extractall(extract_dir)
        else:
            with tarfile.open(archive, "r:*") as tf:
                tf.extractall(extract_dir)

        # Find directory containing moon.mod
        mod_files = list(extract_dir.rglob("moon.mod"))
        assert mod_files, f"moon.mod missing from packaged archive {archive.name}"
        pkg_root = mod_files[0].parent
        for req in ["LICENSE", "README.md", "THIRD_PARTY.md", "moon_hdbscan.mbt"]:
            assert (pkg_root / req).exists(), f"Required file {req} missing from packaged archive"

        run_local_path_consumer(pkg_root, f"moon_package({archive.name})")
    return digest


def verify_registry_consumer(version: str) -> None:
    with tempfile.TemporaryDirectory(prefix="registry_consumer_moon_hdbscan_") as tmp:
        app_dir = Path(tmp) / "reg_app"
        app_dir.mkdir()
        (app_dir / "moon.mod").write_text('name = "example/registry_check"\nversion = "0.1.0"\n', encoding="utf-8")
        (app_dir / "moon.pkg").write_text(
            'import {\n  "Dou292/moon_hdbscan",\n  "Dou292/moon_hdbscan/io",\n}\n\npkgtype(kind: "executable")\n',
            encoding="utf-8",
        )
        (app_dir / "main.mbt").write_text(CONSUMER_MAIN_MBT, encoding="utf-8")

        run(["moon", "add", f"Dou292/moon_hdbscan@{version}"], cwd=app_dir)
        tree_raw = run(["moon", "tree", "--json"], cwd=app_dir).stdout
        tree_str = tree_raw.lower()
        assert "registry" in tree_str and '"workspace_member": false' in tree_str.replace(" ", "").replace('":false', '": false'), (
            f"Expected registry dependency with workspace_member=false in moon tree:\n{tree_raw}"
        )
        for t in TARGETS:
            run(["moon", "check", "--target", t, "--deny-warn"], cwd=app_dir)
            out = run(["moon", "run", ".", "--target", t], cwd=app_dir)
            assert "CONSUMER_OK clusters=2" in out.stdout, f"registry ({t}) unexpected output:\n{out.stdout}"
        print(f"[PASS] Registry consumer for Dou292/moon_hdbscan@{version} passed on {TARGETS}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--registry", default=None, help="Verify exact published version from mooncakes.io")
    args = parser.parse_args()

    verify_git_archive(args.ref)
    verify_moon_package()
    if args.registry:
        verify_registry_consumer(args.registry)
    print("\nALL CONSUMER VERIFICATION LAYERS PASSED!")


if __name__ == "__main__":
    main()
