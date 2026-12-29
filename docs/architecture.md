# Architecture

> **Implemented:** `engine`, `state`, `vision`, `policy`, `timing`, `evaluation`, the agent loop, the
> `SelfPlay` and `LocalBoard` adapters and the web panel. The Lichess bot is written, but has been
> tested only against a simulated server.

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
- `max_loss` is 50 by default: only 1.2% of human moves lose more.
- `beta` comes from `configs/calibration.json`, measured in self-play per rating and target accuracy.
  It is 0 when accuracy is `auto`.
- `beta` is never negative: the agent does not fake blunders. For weaker play, lower the rating. A
  target that is unreachable, or higher than nine human games in ten, gives a warning.
- `lambda` equals `style_strength`. Moves less likely than 0.1% are not considered.

## Style

Twelve features describe how a move changes the position, each divided by its typical spread. Six are
attacking: pressure on the king zone, checks, sacrifices, lines opened to the king, piece activity and
keeping the queens. Six are positional: pawn structure, own king safety, outposts, space, restricting
the opponent and favourable trades. A sacrifice counts only as far as it is sound. Weights and scales
are in `configs/style.toml`.

## Thinking time

The time for a move is instant with some probability and log-normal otherwise. Both depend on the
remaining time, the number and likelihood of reasonable moves, the phase of the game, recaptures,
checks and the pace of both players. The coefficients in `configs/timing.json` were fitted on Lichess
blitz games; the agent never uses more than a quarter of its remaining time on one move. Self-play does
not wait and does not use this model.

## Maia-3

Checked against commit `1e13597` and the [Chessformer paper](https://arxiv.org/abs/2605.19091).

- The UCI engine prints WDL values but not move probabilities, and `MultiPV` is capped at 20. FarRook
  therefore reads the policy output directly from the model. A test compares its five most likely moves
  with the official engine over a whole game.
- The model accepts ratings 0-5000. Training used 100-point bins from 600 to 2600 plus one bin on each
  side, so 600-2600 is treated as the supported range. These are Lichess blitz ratings, not FIDE.
- Training games span January 2023 to July 2025. Evaluation must use later games.
- The input holds piece placement for up to 8 positions, without castling or en passant rights, so
  moves are masked with python-chess.
- Moves made under time pressure were excluded from training.

## Stockfish

- Each position gets two searches: Stockfish's own best move, then all candidates together with it.
  The loss of a move is its distance to the best result, in win percentage points.
- Searches use one thread, a cleared hash and a fixed node count, so results are reproducible. The
  count is doubled only when it is too small to score every candidate.
- Forced mates count as 100% or 0%; other scores use the Lichess curve below.
- After a crash or a hang the engine is restarted, at most twice per request.

## Seeing the board

- **Finding it.** At the 49 inner crossings of a board, light and dark squares meet in a fixed pattern,
  and pieces rarely reach the corners of their squares. The locator looks for the 7x7 lattice where this
  pattern is strongest, then refines it to the pixel. A page without a convincing lattice is refused.
- **Reading it.** Each of the 64 squares goes through a small convolutional network with 13 classes. The
  confidence of a reading is that of its least certain square; below 90% the picture is taken again.
- **Orientation** follows from where the pieces, above all pawns and kings, stand. It is worked out once
  per game, when the starting position leaves no doubt.
- **Baseline.** Template matching with the same piece sets; see [evaluation.md](evaluation.md).
- **Training data** is generated: random boards, piece sets, sizes, highlights, arrows, coordinates and
  JPEG compression. Three piece sets and five boards are kept out of training to test new themes.

## Reading the game

- A placement is accepted after two equal readings in a row, with enough confidence, and only if one
  sequence of at most two legal half-moves explains it.
- Different moves can leave the same pieces on the board: `e2-e3 dxe3` and `e2-e4 dxe3 e.p.`. Such
  cases raise an error instead of a guess.
- After every move the board is read again to confirm that the move was made. A move is sent again only
  when the board was read reliably and still shows the old position.
- On Lichess the API stream is the reference: it reveals misreadings and lets the agent recover. On the
  local board there is no such help, so the agent stops with an error.

## Local board

`farrook play` starts a small web server that accepts connections from this computer only, and opens
the board in a separate Chromium. The agent takes screenshots of that page and clicks on squares; it
does not use the server's data. Afterwards its game is compared with the server's record. The adapter
refuses any address outside this computer.

## Accuracy

From the [Lichess accuracy page](https://lichess.org/page/accuracy) and the
[source code](https://github.com/lichess-org/lila/blob/master/modules/analyse/src/main/AccuracyPercent.scala):

- `Win% = 50 + 50 * (2 / (1 + exp(-0.00368208 * centipawns)) - 1)`
- `Accuracy% = 103.1668 * exp(-0.04354 * (WinBefore - WinAfter)) - 3.1669`

The source code differs from the page: it adds 1 to the move accuracy as an uncertainty bonus, then
limits the result to 0-100. Game accuracy is the average of a volatility-weighted mean and a harmonic
mean of move accuracies. FarRook follows the source code, and its tests use the reference cases of
Lichess.

## Lichess

- The agent refuses to start unless the API reports the `BOT` title.
- Lichess answers an automated browser with a security check. FarRook does not work around it: the game
  page is open in the user's own browser, and the agent photographs that window (macOS only). The page is
  never clicked; moves go through the Bot API only.
- Only a window whose title names `lichess.org` is photographed. The title is checked before and after
  every picture, so another tab in the same window is not kept. Pictures stay in memory, except for
  misread boards, which are saved to the ignored `runs/` folder.
- If the page disappears during a game, the agent continues from the API stream and counts a recovery.
- A game that cannot be continued is aborted or resigned, so the opponent does not have to wait.
- The bot sends challenges to BOT accounts only, and always casual ones.
- A move is sent once. If the connection breaks while sending, the stream shows whether it arrived.
- Only casual games with a clock of 2 to 30 minutes are accepted by default; `--rated` allows rated ones.
- The bot introduces itself in the chat as a program and names Maia-3 and Stockfish.
- Lichess does not end a game on the third repetition by itself, so the bot claims the draw.
- Public game exports are delayed by 3 moves, so the Bot API stream is the reference for checking
  vision and for recovery.
- Bots play challenge games only: no pools, tournaments or UltraBullet. A bot can play at most 100 games a
  day against other bots.
- If the API stream falls behind the page, the agent waits for it and does not take back moves it has seen.
- After HTTP 429 the client waits at least one minute.
