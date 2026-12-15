# Release & Registry Verification Evidence (`0.1.0`)

This record captures the verified publication and isolated consumer installation evidence for `Dou292/moon_hdbscan@0.1.0` on `mooncakes.io`.

## 1. Release Identity

| Field | Value |
| --- | --- |
| Module | `Dou292/moon_hdbscan` |
| Version | `0.1.0` |
| Publisher Account | `Dou292` (verified via `moon whoami` prior to publish) |
| Published Timestamp (UTC) | `2026-12-15T11:13:59Z` (`2026-12-15 19:13:59 +08:00`) |
| Registry HTTP Status | `200 OK` |
| Yanked | `false` (`latest_version = "0.1.0"`) |
| Source Commit | `f11d8a2b530adc9bbad488ea399e6142c943af48` (tag `v0.1.0`) |
| Release Commit CI | [Run 49526963414](https://github.com/Dou292/moon_hdbscan/actions/runs/49526963414) (6/6 jobs `success`) |
| Packaged Archive | `Dou292-moon_hdbscan-0.1.0.zip` (`92,635` bytes, `50` entries, zero forbidden artifacts) |
| Local ZIP SHA-256 | `d23c415b72b49b5ab173e0e3822046860cb589d0446d276ce04af760efd2066d` |
| Registry `metadata.checksum` | `d23c415b72b49b5ab173e0e3822046860cb589d0446d276ce04af760efd2066d` (exact match) |
| Toolchain | `moonc v0.10.14+7d59c7ec9`, `moon 0.1.20260920`, `moonrun 0.1.20260920` |
| License | `Apache-2.0` |

## 2. Three-Layer Independent Consumer Verification

All three layers ran with `--deny-warn` across `native`, `js`, and `wasm-gc`:

| Layer | Source | Result |
| --- | --- | --- |
| Layer 1 (`git archive`) | Clean `git archive f11d8a2` exported to a temporary directory | `PASS` on `['native', 'js', 'wasm-gc']` |
| Layer 2 (`moon package`) | Unpacked `Dou292-moon_hdbscan-0.1.0.zip` (`50` entries, cleanliness checked) | `PASS` on `['native', 'js', 'wasm-gc']` |
| Layer 3 (`mooncakes.io`) | Fresh isolated directory (no ancestor `moon.work`), `moon add Dou292/moon_hdbscan@0.1.0` | `PASS` on `['native', 'js', 'wasm-gc']` (full public API consumer + `README.md` quick-start snippet) |

### Sanitized `moon tree --json` Dependency Entry

```json
{
  "name": "Dou292/moon_hdbscan",
  "version": "0.1.0",
  "source": { "kind": "registry" },
  "workspace_member": false
}
```

## 3. Reproduction Commands

Anyone can verify the published release from an isolated directory using:

```bash
moon view Dou292/moon_hdbscan@0.1.0 --json
python scripts/verify_consumers.py --registry 0.1.0 --registry-only \
  --expected-sha256 d23c415b72b49b5ab173e0e3822046860cb589d0446d276ce04af760efd2066d
```
