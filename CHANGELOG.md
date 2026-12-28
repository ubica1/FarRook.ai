# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-29

### Added

- Maia-3 wrapper that returns the probability of every legal move.
- Stockfish evaluator with a fixed node budget and automatic restarts.
- Game tracking from piece placements, which never guesses.
- `farrook selfplay`: parallel self-play with PGN and CSV logs.
- Download script for Stockfish and Maia-3 weights with checksum verification.
- CI job that runs the tests against the real engines.

## [0.1.0] - 2026-12-29

### Added

- Package skeleton with a `farrook --version` command.
- Architecture and licensing documents, README in English and Russian.
- Continuous integration: lint, type check, tests and secret scanning.
- Pre-commit hooks, including a gitleaks rule for Lichess tokens.

### Changed

- License changed from MIT to AGPL-3.0-or-later for compatibility with Maia-3 and python-chess.

[Unreleased]: https://github.com/ubica1/FarRook.ai/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/ubica1/FarRook.ai/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ubica1/FarRook.ai/releases/tag/v0.1.0
