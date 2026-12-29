# FarRook.ai

[![CI](https://github.com/ubica1/FarRook.ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ubica1/FarRook.ai/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)

[Русская версия](README.ru.md)

FarRook.ai is an autonomous chess agent in development. The goal: it looks at a board image, works out
the position, picks a human-like move for a chosen rating, accuracy and style, plays it and checks
the result.

> **Status: pre-alpha.** The agent plays with a chosen rating, accuracy and style, against itself or on a
> local web board, which it reads from screenshots and controls with clicks. It has
> also played its first casual games on Lichess, reading the board from the browser window (macOS only).

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
git clone https://github.com/ubica1/FarRook.ai.git
cd FarRook.ai
uv sync
uv run python scripts/download_engines.py   # Stockfish and Maia-3 5M, about 100 MB
uv run farrook selfplay --games 4
uv run farrook selfplay --games 4 --preset-a attacker --preset-b positional --elo-a 1800 --elo-b 1800
```

The download script supports macOS and Linux. Games are saved to `runs/` as PGN, and every considered
move with its probability and cost as CSV.

### Board recognition

The recogniser is trained on your computer from generated pictures. It takes about 25 minutes on a
MacBook Air and uses about 220 MB of disk space for Chromium and freely licensed piece sets.

```bash
uv run playwright install --only-shell chromium
uv run python scripts/download_themes.py
uv run python scripts/train_vision.py
```

### Play against it

After the recogniser is trained:

```bash
uv run farrook play --elo 1500
```

![The local board](docs/images/board.png)

Your board opens in the browser. The agent uses its own hidden browser: it takes screenshots, thinks for
about as long as a person would, and clicks. Add `--show` to watch it, or `--opponent 1500 --pace 0` to let
two agents play without pauses.

### Web panel

```bash
uv run farrook panel
```

![The web panel](docs/images/panel.png)

Choose the opponent, rating, accuracy and style, then watch what the agent sees and which moves it considers.
Pause and stop work at any time. The panel listens on this computer only. Its Lichess mode has not been
tried in real games yet; the command below has.

### Lichess

You need an account with the BOT title, its token with the `bot:play` scope in `.env` (see `.env.example`),
macOS and the trained recogniser. In System Settings, allow the program you start FarRook from to record the
screen.

```bash
uv run farrook lichess --check-screen                   # reads the Lichess board now on the screen
uv run farrook lichess --challenge maia1 --open-page    # one casual 5+3 game against another bot
uv run farrook lichess --open-page                      # waits for casual challenges
```

The game page opens in your usual browser. Keep its window visible: the agent reads the board from it and
moves through the Bot API. Only a window with lichess.org in its title is photographed.

### Use the recogniser in your code

```python
import cv2
from farrook.vision import BoardRecognizer

seen = BoardRecognizer().recognise(cv2.imread("screenshot.png"))
print(seen.placement, seen.flipped, seen.min_confidence)
```

## Settings

| Option of `farrook selfplay` | Default | Meaning |
| --- | --- | --- |
| `--games` | 10 | Number of games |
| `--elo-a`, `--elo-b` | 1500 | Ratings of the two agents, 600-2600 recommended |
| `--preset-a`, `--preset-b` | `human` | `human`, `attacker`, `positional` or `max_strength` (plain Stockfish) |
| `--accuracy-a`, `--accuracy-b` | `auto` | Target accuracy on the Lichess scale, 0-100 |
| `--measure-accuracy` | off | Measure the accuracy of each game with a deeper analysis |
| `--model` | `maia3-5m` | `maia3-5m` or `maia3-23m` (needs `download_engines.py --models maia3-23m`) |
| `--nodes` | 100000 | Stockfish nodes per search |
| `--seed` | 1 | Same seed, same games |
| `--workers` | 4 | Parallel processes |
| `--out` | `runs/selfplay-<time>` | New folder for the results |

| Option of `farrook play` | Default | Meaning |
| --- | --- | --- |
| `--games` | 1 | Number of games; colours change after every game |
| `--elo`, `--preset`, `--accuracy` | 1500, `human`, `auto` | The agent, as in self-play |
| `--color` | `white` | Colour of the agent in the first game |
| `--opponent` | `human` | `human` or the rating of a second agent |
| `--pace` | 1.0 | 1 is human-like thinking time, 0 is no waiting |
| `--show` | off | Show the browser the agent uses |
| `--port` | 0 | Port of the board; 0 is any free port |
| `--model`, `--nodes`, `--seed`, `--out` | as in self-play | As in self-play |

| Option of `farrook lichess` | Default | Meaning |
| --- | --- | --- |
| `--challenge` | off | Challenge this BOT account instead of waiting; always casual |
| `--minutes`, `--increment`, `--color` | 5, 3, `random` | The game of a sent challenge |
| `--games` | no limit, or 1 with `--challenge` | Stop after this many games |
| `--open-page` | off | Open each game in your browser; otherwise only its address is printed |
| `--check-screen` | off | Only read the board on the screen |
| `--rated` | off | Also accept rated games |
| `--elo`, `--preset`, `--accuracy`, `--model`, `--nodes`, `--seed`, `--out` | as in self-play | As in self-play |

`farrook panel` has two options: `--port` (8017) and `--no-browser`.

`FARROOK_STOCKFISH` can point to another Stockfish binary, and `FARROOK_HOME` to the folder with
`engines/` and `models/`. `.env.example` shows the variable the Lichess bot needs.

## Measured quality

| What | Result |
| --- | --- |
| Agreement with human moves | 55.3%, Maia-3 alone 55.5%; the difference is within the error |
| Target against measured accuracy | 2.5 points of mean error over 90 games |
| Attacker against Positional | 2.4 times the pressure on the king, twice as many checks |
| Boards read without a single mistake | 99.7% on known themes, 6.8% with new boards and piece sets |
| Boards read from the screen on Lichess | No mistake in 266 positions of 9 games |
| Thinking time | Predicts human times better than random pauses |

How these numbers were obtained: [docs/evaluation.md](docs/evaluation.md).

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
- [x] Stage 2: rating, accuracy and style control, move timing
- [x] Stage 3: board recognition
- [x] Stage 4: local web board and the full loop
- [ ] Stage 5: Lichess bot (first casual games played; more are needed for a useful rating estimate)
- [ ] Stage 6: web panel (ready) and final evaluation (needs more Lichess games)

## Limitations

- Ratings follow the Lichess blitz scale used by Maia-3, not FIDE.
- Maia-3 has solid training data for ratings 600-2600; outside this range the program warns you.
- Board recognition works with the piece sets it was trained on; other sets are read with mistakes.
- Lichess play works only on macOS and needs a visible browser window with the game.
- Accuracy can only be raised above the level that is natural for a rating, not lowered below it.
- Accuracy is calibrated for `maia3-5m` and 100,000 nodes. It is an average over games; a single game
  can differ by 10 points or more.

## Fair play

FarRook is meant for its own local board, self-play and a Lichess account with the official BOT
title. It will always say that a program is playing and name its engines. It will not support regular
accounts, automated clicks on third-party chess sites or anti-cheat evasion.

## License

[AGPL-3.0-or-later](LICENSE). Third-party components: [docs/licenses.md](docs/licenses.md).
See also [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
