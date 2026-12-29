# Release & Registry Verification Evidence (`0.2.0` / `0.1.1` / `0.1.0`)

This record captures the verified publications and isolated consumer installation evidence for `Dou292/moon_hdbscan` on `mooncakes.io`.

---

## Latest Release: `0.2.0` (`2026-12-29`, `moonc >= 1.0.0-rc3`)

### 1. Release Identity (`0.2.0`)

| Field | Value |
| --- | --- |
| Module | `Dou292/moon_hdbscan` |
| Version | `0.2.0` (`latest_version = "0.2.0"`, `yanked = false`) |
| Publisher Account | `Dou292` (verified via `moon whoami` prior to publish) |
| Published Timestamp (UTC) | `2026-12-29T12:08:12Z` (`2026-12-29 20:08:12 +08:00`) |
| Registry HTTP Status | `200 OK` |
| Source Commit | `b9e522eebdbe3448bdc4b70057e2d2a1ad2e72af` (tag `v0.2.0`) |
| Release Commit CI | [Run 52517260217](https://github.com/Dou292/moon_hdbscan/actions/runs/52517260217) (4/4 jobs `success`: Linux all-targets debug/release, Windows all-targets debug/release + CLI, Integration, Differential Oracles) |
| Packaged Archive | `Dou292-moon_hdbscan-0.2.0.zip` (`105,227` bytes, `51` entries, zero forbidden artifacts) |
| Local ZIP SHA-256 | `63347dee90181efed793b79cb8971732e4c62160ca880ffcdc5867977b8f6dad` |
| Registry `metadata.checksum` | `63347dee90181efed793b79cb8971732e4c62160ca880ffcdc5867977b8f6dad` (exact match) |
| Toolchain | `moonc v1.0.0-rc3+59b6157b9`, `moon 0.1.20261218`, `moonrun 0.1.20261218` |
| License | `Apache-2.0` |

### 2. Three-Layer Independent Consumer Verification (`0.2.0`)

All three layers ran with `--deny-warn` across `native`, `js`, and `wasm-gc` (and core test suite verified across all 4 targets `native`, `js`, `wasm`, `wasm-gc` in both debug and `--release`):

| Layer | Source | Result |
| --- | --- | --- |
| Layer 1 (`git archive`) | Clean `git archive b9e522e` exported to a temporary directory | `PASS` on `['native', 'js', 'wasm-gc']` |
| Layer 2 (`moon package`) | Unpacked `Dou292-moon_hdbscan-0.2.0.zip` (`51` entries, cleanliness checked, `.moonignore` active) | `PASS` on `['native', 'js', 'wasm-gc']` |
| Layer 3 (`mooncakes.io`) | Fresh isolated directory (no ancestor `moon.work`), `moon add Dou292/moon_hdbscan@0.2.0` | `PASS` on `['native', 'js', 'wasm-gc']` (full public API consumer + `README.md` quick-start snippet) |

### Sanitized `moon tree --json` Dependency Entry (`0.2.0`)

```json
{
  "name": "Dou292/moon_hdbscan",
  "version": "0.2.0",
  "source": { "kind": "registry" },
  "workspace_member": false
}
```

### Reproduction Commands (`0.2.0`)

```bash
moon view Dou292/moon_hdbscan@0.2.0 --json
python scripts/verify_consumers.py --registry 0.2.0 --registry-only \
  --expected-sha256 63347dee90181efed793b79cb8971732e4c62160ca880ffcdc5867977b8f6dad
```

---

## Previous Releases

### `0.1.1` (`2026-12-26`, `moonc v0.10.14`)
- **Published Timestamp (UTC)**: `2026-12-26T08:13:56Z` (`200 OK`, `yanked = false`)
- **Source Commit / Tag / CI**: `032f0428df03b988d46f858c2a0ca57af3d64fa7` (`v0.1.1`) · [Run 51920264047](https://github.com/Dou292/moon_hdbscan/actions/runs/51920264047) (6/6 `success`)
- **Archive & SHA-256**: `Dou292-moon_hdbscan-0.1.1.zip` (`105,259` bytes) · `ddbdc0e6cae6f3a518718dfe461e8ce5b2a0359b2f646524d32646542cb416c7`

### `0.1.0` (`2026-12-15`, `moonc v0.10.14`)
- **Published Timestamp (UTC)**: `2026-12-15T11:13:59Z` (`200 OK`, `yanked = false`)
- **Source Commit / Tag / CI**: `f11d8a2b530adc9bbad488ea399e6142c943af48` (`v0.1.0`) · [Run 49526963414](https://github.com/Dou292/moon_hdbscan/actions/runs/49526963414) (6/6 `success`)
- **Archive & SHA-256**: `Dou292-moon_hdbscan-0.1.0.zip` (`92,635` bytes) · `d23c415b72b49b5ab173e0e3822046860cb589d0446d276ce04af760efd2066d`
