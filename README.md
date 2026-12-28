# FarRook.ai

[![CI](https://github.com/ubica1/FarRook.ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ubica1/FarRook.ai/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)

[Русская версия](README.ru.md)

FarRook.ai is an autonomous chess agent in development. The goal: it looks at a board image, works out
the position, picks a human-like move for a chosen rating, accuracy and style, plays it and checks
the result.

> **Status: pre-alpha.** The agent can play against itself at a chosen rating. Accuracy and style
> control, board recognition and Lichess play are not ready yet.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
git clone https://github.com/ubica1/FarRook.ai.git
cd FarRook.ai
uv sync
uv run python scripts/download_engines.py   # Stockfish and Maia-3 5M, about 100 MB
uv run farrook selfplay --games 4
```

The download script supports macOS and Linux. Games are saved to `runs/` as PGN, and every considered
move with its probability and cost as CSV.

## Settings

| Option of `farrook selfplay` | Default | Meaning |
| --- | --- | --- |
| `--games` | 10 | Number of games |
| `--elo-a`, `--elo-b` | 1500 | Ratings of the two agents, 600-2600 recommended |
| `--model` | `maia3-5m` | `maia3-5m` or `maia3-23m` (needs `download_engines.py --models maia3-23m`) |
| `--nodes` | 100000 | Stockfish nodes per search; 0 turns the evaluation off |
| `--seed` | 1 | Same seed, same games |
| `--workers` | 4 | Parallel processes |
| `--out` | `runs/selfplay-<time>` | New folder for the results |

`FARROOK_STOCKFISH` can point to another Stockfish binary, and `FARROOK_HOME` to the folder with
`engines/` and `models/`. `.env.example` shows the variable the Lichess bot will need.

## How it is designed

```mermaid
flowchart TB
    A[Board] -- screenshot --> V[Vision]
    V --> S[Game state]
    S --> M[Maia-3: human move probabilities]
    S --> F[Stockfish: cost of each move]
    M --> P[Move choice]
    F --> P
    P -- move --> A
```

Details are in [docs/architecture.md](docs/architecture.md).

## Roadmap

- [x] Stage 0: plan, repository, CI
- [x] Stage 1: engines, game state, self-play
- [ ] Stage 2: rating, accuracy and style control, move timing
- [ ] Stage 3: board recognition
- [ ] Stage 4: local web board and the full loop
- [ ] Stage 5: Lichess bot
- [ ] Stage 6: web panel and final evaluation

## Limitations

- Ratings follow the Lichess blitz scale used by Maia-3, not FIDE.
- Maia-3 has solid training data for ratings 600-2600; outside this range the program warns you.
- Stockfish only measures the cost of moves for now; it does not influence the choice.

## Fair play

FarRook is meant for its own local board, self-play and a Lichess account with the official BOT
title. It will always say that a program is playing and name its engines. It will not support regular
accounts, automated clicks on third-party chess sites or anti-cheat evasion.

## License

[AGPL-3.0-or-later](LICENSE). Third-party components: [docs/licenses.md](docs/licenses.md).
See also [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
