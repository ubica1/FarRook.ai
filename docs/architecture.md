# Architecture

> Design document. Nothing below is implemented yet; see the roadmap in the README.

```mermaid
flowchart LR
    A[BoardAdapter] -- screenshot --> V[vision]
    V -- placement + confidence --> S[state]
    S -- position + history --> M[Maia-3]
    S -- position --> F[Stockfish]
    M -- "p(m)" --> P[policy]
    F -- "L(m)" --> P
    P -- move --> T[timing]
    T -- play --> A
```

| Module | Responsibility |
| --- | --- |
| `vision` | Find the board, its orientation and the piece on each square, with confidence |
| `state` | Keep the game in python-chess; accept a placement only if a legal move explains it |
| `engine` | Maia-3 move probabilities and Stockfish win-probability loss |
| `policy` | Choose a move by rating, accuracy and style |
| `timing` | Decide how long to think |
| `adapters` | `capture()`, `play(move)`, `is_my_turn()`, `game_over()` for each environment |
| `app` | Web panel and presets |
| `evaluation` | Quality checks and calibration |

## Move selection

For each candidate move `m`:

`w(m) = p(m)^(1/T) * exp(lambda * S(m) - beta * L(m))`

- `p` is the Maia-3 probability at the chosen rating, `L` the win-probability loss measured by
  Stockfish, `S` the style score and `T` the temperature.
- Moves with `L(m) > max_loss` are dropped. If none remain, the move with the lowest loss is played.
- `beta` is calibrated per rating and target accuracy, and is 0 when accuracy is `auto`.
- `beta` is never negative: the agent does not fake blunders. For weaker play, lower the rating.

## Maia-3

Checked against commit `1e13597` and the [Chessformer paper](https://arxiv.org/abs/2605.19091).

- The UCI engine prints WDL values but not move probabilities, and `MultiPV` is capped at 20. FarRook
  will therefore read the policy output directly from the model.
- The model accepts ratings 0-5000. Training used 100-point bins from 600 to 2600 plus one bin on each
  side, so 600-2600 is treated as the supported range. These are Lichess blitz ratings, not FIDE.
- Training games span January 2023 to July 2025. Evaluation must use later games.
- The input holds piece placement for up to 8 positions, without castling or en passant rights, so
  moves are masked with python-chess.
- Moves made under time pressure were excluded from training.

## Accuracy

From the [Lichess accuracy page](https://lichess.org/page/accuracy) and the
[source code](https://github.com/lichess-org/lila/blob/master/modules/analyse/src/main/AccuracyPercent.scala):

- `Win% = 50 + 50 * (2 / (1 + exp(-0.00368208 * centipawns)) - 1)`
- `Accuracy% = 103.1668 * exp(-0.04354 * (WinBefore - WinAfter)) - 3.1669`

The source code differs from the page: it adds 1 to the move accuracy as an uncertainty bonus, then
limits the result to 0-100. Game accuracy is the average of a volatility-weighted mean and a harmonic
mean of move accuracies. FarRook will follow the source code.

## Lichess

- The agent refuses to start unless the API reports the `BOT` title.
- Public game exports are delayed by 3 moves, so the Bot API stream is the reference for checking
  vision and for recovery.
- Bots play challenge games only: no pools, tournaments or UltraBullet.
- After HTTP 429 the client waits at least one minute.
