# bayesian-game

A pure-Rust library for **Bayesian games** (games of incomplete information) with zero external dependencies.

## Features

- **Types and beliefs** — Model private information with type spaces and common prior
- **Bayes-Nash equilibrium** — Find equilibria in games of incomplete information
- **Signaling games** — Separating and pooling equilibria
- **Revelation principle** — Verify incentive compatibility under private types
- **Adverse selection** — Model information asymmetry

## Modules

| Module | Description |
|---|---|
| `types` | Type spaces and common prior distributions |
| `beliefs` | Belief systems and Bayesian updating |
| `equilibrium` | Bayes-Nash equilibrium computation |
| `signaling` | Signaling games and equilibrium refinement |
| `revelation` | Revelation principle and direct mechanisms |

## License

MIT OR Apache-2.0

## Proving ground

Measured on the ProArt proving ground, 2026-12-29:

- cargo test on ProArt (CARGO_BUILD_JOBS=2): 25 passed, 0 failed.
- cargo clippy --all-targets: rc=0, 0 warning lines.
- no example/bench in repo; test counts above are the measured record.
