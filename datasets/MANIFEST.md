# Evaluation Datasets Manifest

All external datasets committed to this repository use permissive public-domain or open licenses and are stored with exact provenance and SHA-256 verification checksums.

| File | Dataset | Records | License | Source | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `penguins.csv` | Palmer Penguins (Horst, Hill, Gorman 2020) | 344 rows (342 complete morphological measurements × 4 features; 2 rows with missing measurements) | `CC0-1.0` (Public Domain Dedication) | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv (derived from https://github.com/allisonhorst/palmerpenguins) | `e07636bd8af74260099ea2f8678e2eabbf35def579940cc76f67061ee16c06c1` |

## Additional Benchmarks Used in Verification Scripts

`scripts/verify_sklearn.py` and `scripts/verify_stage2.py` also evaluate against classic datasets bundled with `scikit-learn` (not re-committed as raw files):
- **UCI Iris** (`150 × 4`, `CC BY 4.0`, Fisher 1936)
- **UCI Wine** (`178 × 13`, `CC BY 4.0`, Aeberhard et al. 1991)
- **UCI Breast Cancer Wisconsin** (`569 × 30`, `CC BY 4.0`, Wolberg, Mangasarian, Street & Street 1995)
- **Seeded Multi-Density Non-Convex Benchmark** (deterministic `NumPy` / `make_moons` + multi-density Gaussians + uniform noise)
