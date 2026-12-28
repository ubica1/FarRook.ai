# FarRook.ai

[![CI](https://github.com/ubica1/FarRook.ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ubica1/FarRook.ai/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)

[Русская версия](README.ru.md)

FarRook.ai is an autonomous chess agent in development. The goal: it looks at a board image, works out
the position, picks a human-like move for a chosen rating, accuracy and style, plays it and checks
the result.

> **Status: pre-alpha.** The repository contains the project skeleton and the design. The agent
> cannot play yet.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
git clone https://github.com/ubica1/FarRook.ai.git
cd FarRook.ai
uv sync
uv run farrook --version
uv run pytest
```

There are no settings yet. `.env.example` shows the variable the Lichess bot will need.

## How it is designed

```mermaid
flowchart LR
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
- [ ] Stage 1: engines, game state, self-play
- [ ] Stage 2: rating, accuracy and style control, move timing
- [ ] Stage 3: board recognition
- [ ] Stage 4: local web board and the full loop
- [ ] Stage 5: Lichess bot
- [ ] Stage 6: web panel and final evaluation

## Limitations

- Ratings will follow the Lichess blitz scale used by Maia-3, not FIDE.
- The planned rating range is 600-2600, where Maia-3 has training data.

## Fair play

FarRook is meant for its own local board, self-play and a Lichess account with the official BOT
title. It will always say that a program is playing and name its engines. It will not support regular
accounts, automated clicks on third-party chess sites or anti-cheat evasion.

## License

[AGPL-3.0-or-later](LICENSE). Third-party components: [docs/licenses.md](docs/licenses.md).
See also [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
