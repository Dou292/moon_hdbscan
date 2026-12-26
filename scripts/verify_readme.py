"""
Extracts the ```moonbit``` code block from README.md and compiles & runs it inside an
isolated standalone consumer project across native, js, and wasm-gc with --deny-warn.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["native", "js", "wasm-gc"]


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"Failed ({p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def read_mod_version(mod_dir: Path) -> str:
    text = (mod_dir / "moon.mod").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    assert m, f"Could not parse version from {mod_dir / 'moon.mod'}"
    return m.group(1)


def main() -> None:
    dep_version = read_mod_version(REPO_ROOT)
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```moonbit\s*\n(.*?)```", readme, flags=re.DOTALL)
    assert blocks, "No ```moonbit``` example block found in README.md"
    snippet = blocks[0].strip()

    indented = "\n".join("    " + line for line in snippet.splitlines())
    main_src = (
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

    with tempfile.TemporaryDirectory(prefix="readme_check_moon_hdbscan_") as tmp:
        tmp_path = Path(tmp)
        app_dir = tmp_path / "readme_app"
        app_dir.mkdir()
        (tmp_path / "moon.work").write_text(
            f'members = [\n  "{REPO_ROOT.as_posix()}",\n  "readme_app",\n]\n',
            encoding="utf-8",
        )
        (app_dir / "moon.mod").write_text(
            f'name = "example/readme_check"\nversion = "0.1.0"\n\nimport {{\n  "Dou292/moon_hdbscan@{dep_version}",\n}}\n',
            encoding="utf-8",
        )
        (app_dir / "moon.pkg").write_text(
            'import {\n  "Dou292/moon_hdbscan",\n}\n\npkgtype(kind: "executable")\n',
            encoding="utf-8",
        )
        (app_dir / "main.mbt").write_text(main_src, encoding="utf-8")

        for t in TARGETS:
            run(["moon", "check", "--target", t, "--deny-warn"], cwd=app_dir)
            out = run(["moon", "run", ".", "--target", t], cwd=app_dir)
            assert "README_SNIPPET_OK" in out.stdout, f"README check failed on {t}:\n{out.stdout}"

    print(f"[PASS] README.md ```moonbit``` snippet compiled and ran cleanly on {TARGETS}")


if __name__ == "__main__":
    main()
