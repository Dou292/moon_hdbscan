# Release & Registry Verification Evidence (`0.1.1` / `0.1.0`)

This record captures the verified publications and isolated consumer installation evidence for `Dou292/moon_hdbscan` on `mooncakes.io`.

---

## Latest Release: `0.1.1` (`2026-12-26`)

### 1. Release Identity (`0.1.1`)

| Field | Value |
| --- | --- |
| Module | `Dou292/moon_hdbscan` |
| Version | `0.1.1` (`latest_version = "0.1.1"`, `yanked = false`) |
| Publisher Account | `Dou292` (verified via `moon whoami` prior to publish) |
| Published Timestamp (UTC) | `2026-12-26T08:13:56Z` (`2026-12-26 16:13:56 +08:00`) |
| Registry HTTP Status | `200 OK` |
| Source Commit | `032f0428df03b988d46f858c2a0ca57af3d64fa7` (tag `v0.1.1`) |
| Release Commit CI | [Run 51920264047](https://github.com/Dou292/moon_hdbscan/actions/runs/51920264047) (6/6 jobs) |
| Packaged Archive | `Dou292-moon_hdbscan-0.1.1.zip` (`105,259` bytes, `52` entries, zero forbidden artifacts) |
| Local ZIP SHA-256 | `ddbdc0e6cae6f3a518718dfe461e8ce5b2a0359b2f646524d32646542cb416c7` |
| Registry `metadata.checksum` | `ddbdc0e6cae6f3a518718dfe461e8ce5b2a0359b2f646524d32646542cb416c7` (exact match) |
| Toolchain | `moonc v0.10.14+7d59c7ec9`, `moon 0.1.20260920`, `moonrun 0.1.20260920` |
| License | `Apache-2.0` |

### 2. Three-Layer Independent Consumer Verification (`0.1.1`)

All three layers ran with `--deny-warn` across `native`, `js`, and `wasm-gc`:

| Layer | Source | Result |
| --- | --- | --- |
| Layer 1 (`git archive`) | Clean `git archive 032f042` exported to a temporary directory | `PASS` on `['native', 'js', 'wasm-gc']` |
| Layer 2 (`moon package`) | Unpacked `Dou292-moon_hdbscan-0.1.1.zip` (`52` entries, cleanliness checked) | `PASS` on `['native', 'js', 'wasm-gc']` |
| Layer 3 (`mooncakes.io`) | Fresh isolated directory (no ancestor `moon.work`), `moon add Dou292/moon_hdbscan@0.1.1` | `PASS` on `['native', 'js', 'wasm-gc']` (full public API consumer + `README.md` quick-start snippet) |

### Sanitized `moon tree --json` Dependency Entry (`0.1.1`)

```json
{
  "name": "Dou292/moon_hdbscan",
  "version": "0.1.1",
  "source": { "kind": "registry" },
  "workspace_member": false
}
```

### Reproduction Commands (`0.1.1`)

```bash
moon view Dou292/moon_hdbscan@0.1.1 --json
python scripts/verify_consumers.py --registry 0.1.1 --registry-only \
  --expected-sha256 ddbdc0e6cae6f3a518718dfe461e8ce5b2a0359b2f646524d32646542cb416c7
```

---

## Previous Release: `0.1.0` (`2026-12-15`)

| Field | Value |
| --- | --- |
| Version | `0.1.0` (`yanked = false`) |
| Published Timestamp (UTC) | `2026-12-15T11:13:59Z` (`2026-12-15 19:13:59 +08:00`) |
| Source Commit | `f11d8a2b530adc9bbad488ea399e6142c943af48` (tag `v0.1.0`) |
| Release Commit CI | [Run 49526963414](https://github.com/Dou292/moon_hdbscan/actions/runs/49526963414) (6/6 jobs `success`) |
| Packaged Archive | `Dou292-moon_hdbscan-0.1.0.zip` (`92,635` bytes, `50` entries, zero forbidden artifacts) |
| Local ZIP SHA-256 = Registry Checksum | `d23c415b72b49b5ab173e0e3822046860cb589d0446d276ce04af760efd2066d` |
| Isolated Registry Verification | `PASS` on `['native', 'js', 'wasm-gc']` (`source.kind == "registry"`, `workspace_member == false`) |
