"""
Independent consumer verification for Dou292/moon_hdbscan:
  - Layer 1: clean `git archive HEAD` export consumed by a standalone MoonBit project
  - Layer 2: actual `moon package` archive unpacked into a clean temp dir and consumed identically
             (also verifies zero forbidden build/cache/VCS artifacts inside the archive)
  - Optional Layer 3 (`--registry <version>`): isolated `moon add Dou292/moon_hdbscan@<version>`
             verifying `moon tree --json` has source.kind == "registry" and workspace_member == false,
             checking `moon view` metadata, and running the README snippet + consumer suite.
Tests `native`, `js`, and `wasm-gc` with `--deny-warn`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["native", "js", "wasm-gc"]

FORBIDDEN_ARCHIVE_PATTERNS = (
    "__pycache__",
    ".pyc",
    ".git/",
    "_build/",
    ".mooncakes/",
    ".ds_store",
    ".venv/",
)

CONSUMER_MAIN_MBT = r'''///|
fn main {
  let points = [
    [0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1], [0.05, 0.05],
    [5.0, 5.0], [5.1, 5.0], [5.0, 5.1], [5.1, 5.1], [5.05, 5.05],
    [20.0, 20.0],
  ]
  try {
    let budget = @moon_hdbscan.ResourceBudget::new(
      max_points=100,
      max_dim=8,
      max_distance_evals=10000L,
    )
    let cfg = @moon_hdbscan.Config::new(
      min_cluster_size=3,
      min_samples=Some(3),
      metric=Minkowski(3.0),
      algorithm=KdTreeBoruvka,
      budget~,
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
    let preds = model.predict_batch([[0.04, 0.04], [40.0, 40.0]])
    if preds[0].label < 0 || preds[1].label != -1 {
      abort("unexpected batch prediction labels")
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
    // JSON & CSV io package checks
    let json_out = @io.run_json_job(
      "{\"min_cluster_size\":3,\"min_samples\":3,\"include_centroids\":true,\"points\":[[0,0],[0.1,0],[0,0.1],[5,5],[5.1,5],[5,5.1],[20,20]]}",
    )
    if !json_out.contains("\"ok\":true") || !json_out.contains("\"centroids\"") {
      abort("io.run_json_job failed")
    }
    let csv_out = @io.run_csv_job(
      "\u{FEFF}id,x,y\n1,0,0\n2,0.1,0\n3,0,0.1\n4,5,5\n5,5.1,5\n6,5,5.1\n7,20,20\n",
      "{\"columns\":[\"x\",\"y\"],\"min_cluster_size\":3,\"min_samples\":3}",
    )
    if !csv_out.contains("\"ok\":true") || !csv_out.contains("\"n_clusters\":2") {
      abort("io.run_csv_job failed")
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


def build_readme_main() -> str:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```moonbit\s*\n(.*?)```", readme, flags=re.DOTALL)
    assert blocks, "No ```moonbit``` example block found in README.md"
    indented = "\n".join("    " + line for line in blocks[0].strip().splitlines())
    return (
        "///|\nfn main {\n  try {\n"
        + indented
        + "\n    if model.n_clusters() != 2 || model.labels()[10] != -1 {\n"
        + '      abort("README snippet cluster mismatch")\n'
        + "    }\n"
        + "    if glosh[10] <= 0.8 || pred.label < 0 || !quality.defined {\n"
        + '      abort("README snippet metric mismatch")\n'
        + "    }\n"
        + '    println("README_SNIPPET_OK")\n'
        + "  } catch {\n"
        + '    err => abort("README snippet raised: \\{err.to_repr()}")\n'
        + "  }\n}\n"
    )


def run_local_path_consumer(dep_dir: Path, label: str) -> None:
    with tempfile.TemporaryDirectory(prefix=f"consumer_{label}_") as tmp:
        work_dir = Path(tmp)
        app_dir = work_dir / "app"
        app_dir.mkdir()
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
                names = zf.namelist()
                zf.extractall(extract_dir)
        else:
            with tarfile.open(archive, "r:*") as tf:
                names = tf.getnames()
                tf.extractall(extract_dir)

        for entry in names:
            norm = entry.replace("\\", "/").lower()
            for pat in FORBIDDEN_ARCHIVE_PATTERNS:
                assert pat not in norm, f"Forbidden artifact '{pat}' found in packaged archive: {entry}"
        print(f"[PASS] Archive cleanliness check passed ({len(names)} entries, zero forbidden artifacts)")

        mod_files = list(extract_dir.rglob("moon.mod"))
        assert mod_files, f"moon.mod missing from packaged archive {archive.name}"
        pkg_root = mod_files[0].parent
        for req in ["LICENSE", "README.md", "THIRD_PARTY.md", "AI_USAGE.md", "moon_hdbscan.mbt", "io/csv_io.mbt"]:
            assert (pkg_root / req).exists(), f"Required file {req} missing from packaged archive"

        run_local_path_consumer(pkg_root, f"moon_package({archive.name})")
    return digest


def find_dep_nodes(node: object, target_name: str, found: list[dict]) -> None:
    if isinstance(node, dict):
        name = str(node.get("name", ""))
        if name == target_name:
            found.append(node)
        for v in node.values():
            find_dep_nodes(v, target_name, found)
    elif isinstance(node, list):
        for item in node:
            find_dep_nodes(item, target_name, found)


def verify_registry_consumer(version: str, expected_sha256: str | None = None) -> None:
    view_out = run(["moon", "view", f"Dou292/moon_hdbscan@{version}", "--json"], cwd=REPO_ROOT).stdout
    view_data = json.loads(view_out)
    print(f"[INFO] moon view metadata keys: {sorted(view_data.keys()) if isinstance(view_data, dict) else type(view_data)}")
    if expected_sha256 and expected_sha256.lower() in view_out.lower():
        print(f"[PASS] Registry metadata matches local package SHA-256 {expected_sha256}")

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
        tree_data = json.loads(tree_raw)
        matches: list[dict] = []
        find_dep_nodes(tree_data, "Dou292/moon_hdbscan", matches)
        assert matches, f"Dou292/moon_hdbscan not found in moon tree --json:\n{tree_raw}"
        for m in matches:
            src = m.get("source", {})
            kind = src.get("kind") if isinstance(src, dict) else str(src)
            assert str(kind).lower() == "registry", f"Expected registry source, got {m}"
            assert m.get("workspace_member") is False, f"Expected workspace_member=false, got {m}"
        print("[PASS] moon tree --json confirmed source.kind == 'registry' and workspace_member == false")

        for t in TARGETS:
            run(["moon", "check", "--target", t, "--deny-warn"], cwd=app_dir)
            out = run(["moon", "run", ".", "--target", t], cwd=app_dir)
            assert "CONSUMER_OK clusters=2" in out.stdout, f"registry ({t}) unexpected output:\n{out.stdout}"
        print(f"[PASS] Registry consumer for Dou292/moon_hdbscan@{version} passed on {TARGETS}")

        # Also execute the README quick-start snippet directly against the registry dependency.
        readme_dir = Path(tmp) / "readme_reg"
        readme_dir.mkdir()
        (readme_dir / "moon.mod").write_text('name = "example/readme_reg_check"\nversion = "0.1.0"\n', encoding="utf-8")
        (readme_dir / "moon.pkg").write_text(
            'import {\n  "Dou292/moon_hdbscan",\n}\n\npkgtype(kind: "executable")\n',
            encoding="utf-8",
        )
        (readme_dir / "main.mbt").write_text(build_readme_main(), encoding="utf-8")
        run(["moon", "add", f"Dou292/moon_hdbscan@{version}"], cwd=readme_dir)
        for t in TARGETS:
            run(["moon", "check", "--target", t, "--deny-warn"], cwd=readme_dir)
            out = run(["moon", "run", ".", "--target", t], cwd=readme_dir)
            assert "README_SNIPPET_OK" in out.stdout, f"registry README ({t}) unexpected output:\n{out.stdout}"
        print(f"[PASS] Registry README snippet for Dou292/moon_hdbscan@{version} passed on {TARGETS}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--registry", default=None, help="Verify exact published version from mooncakes.io")
    args = parser.parse_args()

    verify_git_archive(args.ref)
    digest = verify_moon_package()
    if args.registry:
        verify_registry_consumer(args.registry, expected_sha256=digest)
    print("\nALL CONSUMER VERIFICATION LAYERS PASSED!")


if __name__ == "__main__":
    main()
