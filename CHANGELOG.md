# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `farrook lichess --challenge BOT` sends casual challenges to other bots, and `--open-page` opens each game
  in the usual browser. The first real game was played against maia1.
- `farrook lichess --check-screen` reads the Lichess board now on the screen.
- A timeline file for every Lichess game with the delay of the page.

### Changed

- The Lichess board is read from the user's browser window (macOS only). Lichess shows a security check to
  automated browsers, and FarRook does not work around it.

### Fixed

- A Lichess game that cannot be continued is aborted or resigned instead of being abandoned.
- The agent stops at once when the opponent ends the game.
- A Lichess stream that falls behind the page no longer makes the agent take back moves it has read correctly.
- After a lost connection the agent repeats requests that were never sent and keeps playing while its clock
  allows, instead of resigning after three attempts.

## [0.6.0] - 2026-12-29

### Added

- `farrook lichess`: a bot for Lichess accounts with the BOT title. It has been tested only against a
  simulated server and has not played on Lichess yet.
- `farrook panel`: a web panel that starts, shows, pauses and stops the agent.
- Rating estimate from games against opponents of known strength.

## [0.5.0] - 2026-12-29

### Added

- Local web board and `farrook play`: the agent reads screenshots, clicks and checks every move.
- Game log with the considered moves, their probability and cost, and the thinking time.

## [0.4.0] - 2026-12-29

### Added

- Board recognition: finding the board, its orientation and all pieces, with confidence for each square.
- Generator of training screenshots, training and evaluation scripts, and a template-matching baseline.
- CI job that trains a small recogniser and tests it.

## [0.3.0] - 2026-12-29

### Added

- Move choice by rating, accuracy, style and largest allowed loss, with four presets.
- Accuracy calibration on the Lichess scale, with warnings about unreachable or unusual targets.
- Attacking and positional style features with configurable weights.
- Thinking-time model fitted on Lichess blitz games.
- Scripts that download Lichess games, calibrate accuracy, fit timing and run the quality checks.

### Changed

- Self-play options: presets and accuracy for each side. Stockfish is now always used.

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

[Unreleased]: https://github.com/ubica1/FarRook.ai/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/ubica1/FarRook.ai/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/ubica1/FarRook.ai/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/ubica1/FarRook.ai/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ubica1/FarRook.ai/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ubica1/FarRook.ai/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ubica1/FarRook.ai/releases/tag/v0.1.0
