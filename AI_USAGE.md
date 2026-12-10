# AI Assistance Disclosure

In accordance with the 2026 MoonBit Hackathon Charter, this document records how AI coding tools were used during development and how every output was independently verified.

## Scope of AI Assistance

- Assisted with API design review, MoonBit implementation drafting, documentation structuring, and test/verification script scaffolding.
- All algorithmic invariants, numerical edge cases (zero-distance duplicate points, deterministic MST tie-breaking, budget enforcement, error atomicity), and scope boundaries were reviewed and verified against peer-reviewed papers and independent black-box reference oracles.

## Independent Verification Performed

- Every core module is verified by deterministic unit tests executed across `native`, `js`, and `wasm-gc` targets with `--deny-warn`.
- External differential testing compares MoonBit outputs directly against `scikit-learn`'s `HDBSCAN` implementation and an independent Kruskal MST verifier, including intentional output-corruption checks to ensure validators fail on invalid results.
- Package distribution is verified through clean `git archive`, `moon package` archive extraction, and isolated `mooncakes.io` registry consumer installation.
