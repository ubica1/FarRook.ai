# Evaluation

Every number below was measured on a MacBook Air M5 with `maia3-5m` and Stockfish 19 at 100,000 nodes.
Intervals are 95%.

Human games come from the [Lichess database](https://database.lichess.org/) of November 2026: rated
blitz, both players in the same 200-point rating bin, no bots, 2,000 games for each of 11 bins from 600
to 2600. Maia-3 was trained on games up to July 2025, so it has not seen them.

## Agreement with human moves

3,228 positions from games that were not used for tuning, at most two from a game. The opening and
moves made with under 30 seconds left are skipped. "Top move" is how often the most likely choice equals
the human move; "sampled" is the average probability given to the human move.

| Player | Top move | Difference from Maia-3 | Sampled |
| --- | --- | --- | --- |
| Maia-3 alone | 55.5% (53.9 to 57.2) | | 41.7% |
| Human | 55.3% (53.7 to 57.0) | -0.15 points (-0.37 to +0.06) | 42.2% |
| Attacker | 51.3% (49.6 to 53.0) | -4.2 points (-5.3 to -3.0) | 41.8% |
| Positional | 51.8% (50.1 to 53.6) | -3.7 points (-4.8 to -2.6) | 42.0% |

The Human preset is not worse than Maia-3 within the interval. Style costs about four points.

In an earlier comparison on 3,520 other positions, `maia3-23m` agreed with humans in 57.1% of cases and
`maia3-5m` in 55.7%. The larger model needs 10 ms instead of 4 ms per position on a CPU.

## Accuracy control

Calibration used 180 self-play games: five ratings, six values of `beta`, six games for each pair. One
smooth surface with eight parameters was fitted to all of them. The check used 90 new games at ratings
between those of the calibration. Accuracy is measured after the game by a separate search: 200,000 nodes
for one line per position, while the agent shares 100,000 between all the moves it considers.

| Rating | Target | Measured | Interval |
| --- | --- | --- | --- |
| 900 | 76.1 | 79.7 | 76.5 to 83.0 |
| 900 | 82.0 | 87.6 | 84.4 to 90.5 |
| 900 | 88.0 | 89.5 | 87.1 to 91.8 |
| 1500 | 81.8 | 84.1 | 80.9 to 87.1 |
| 1500 | 85.9 | 88.3 | 85.0 to 91.0 |
| 1500 | 90.1 | 91.5 | 88.5 to 93.9 |
| 2200 | 85.5 | 83.0 | 79.0 to 86.7 |
| 2200 | 88.6 | 91.0 | 88.2 to 93.4 |
| 2200 | 91.6 | 90.9 | 88.6 to 93.1 |

The mean absolute error is **2.5 points**; the goal was 3. The agent tends to be more accurate than
asked, by 1.7 points on average, and the largest error is 5.6 points. The intervals treat the two sides of
a game as independent, so they are somewhat too narrow.

The reachable range goes from the natural level (about 70 at 900, 78 at 1500 and 82 at 2200) to about 94.
Human players average 69 to 80 at these ratings, and nine of their games in ten stay below 89 to 93; a
higher target gives a warning. Attacker and Positional are about four points more accurate than the
natural level, because sound moves score better in both styles.

## Style

40 games of Attacker against Positional, both at 1500, with colours swapped after every game. Values
are means per move.

| Feature | Attacker | Positional | Difference |
| --- | --- | --- | --- |
| Pressure on the king zone | 1.39 | 0.59 | +0.81 (+0.42 to +1.17) |
| Checks | 0.158 | 0.080 | +0.078 (+0.025 to +0.124) |
| Activity | 1.24 | 0.98 | +0.26 (+0.11 to +0.40) |
| Own king safety | 0.17 | 0.38 | -0.21 (-0.29 to -0.13) |
| Space | 0.11 | 0.17 | -0.05 (-0.09 to -0.02) |
| Attacking score | 0.80 | 0.43 | +0.38 (+0.21 to +0.53) |
| Positional score | 0.57 | 0.83 | -0.26 (-0.32 to -0.20) |

The other seven features do not differ reliably in this sample: sacrifices, open lines, keeping queens,
pawn structure, outposts, restriction and trades.

## Thinking time

Fitted on four fifths of 9,000 games and tested on 9,000 moves from the rest. The baseline draws a random
pause from the real distribution of the same time control.

| Model | Negative log-likelihood (lower is better) |
| --- | --- |
| Random pauses | 2.54 |
| FarRook | 2.33 |

The rank correlation between predicted and real times is 0.62.

## Board recognition

Generated screenshots of whole pages: random positions, board sizes from 200 to 1100 pixels, both
orientations, highlights, arrows, coordinates, other content on the page, and JPEG compression in 60% of
the pictures. A board counts only if all 64 squares are right. New themes were never used in training.

| Themes | Boards | Fully correct | Interval |
| --- | --- | --- | --- |
| Known boards and pieces | 2,996 | **99.7%** | 99.47 to 99.86% |
| New boards, known pieces | 1,008 | 94.3% | 92.6 to 95.5% |
| Known boards, new pieces | 1,008 | 9.0% | 7.4 to 11.0% |
| New boards and new pieces | 1,008 | 6.8% | 5.4 to 8.5% |
| Baseline (templates), known boards and pieces | 96 | 66.7% | 56.8 to 75.3% |

- The network does not transfer to new piece sets: most squares are right, but bishops are taken for
  pawns and kings for queens. In about 10% of such boards the mistake is confident, so use a known set.
- On known themes a wrong reading was confident (above 90%) in 2 of 2,996 boards. During a game such a
  reading must also match a legal move before it is accepted.
- The orientation was right in 99.97% of the boards with known themes.
- Finding the board and reading it takes 0.47 s, and 0.07 s for the next picture of the same page. This
  was measured with seven processes running at once.

An earlier run on 1,008 other boards with known themes gave 99.6% (98.98 to 99.85%).

These are generated pictures, not photographs or screenshots of every existing site.

## Full games

- **Local board:** 20 games in a row between two agents at 1500, 1,797 moves and replies, with board
  colours changing. The agent only saw screenshots and clicked. All games reached a natural end, no click
  had to be repeated, and the agent's record matched the server's in every game. Rare moves (castling,
  en passant, all promotions, a flipped board, stalemate and repetition) have their own browser tests.
- **Self-play:** 100 games in a row, Attacker against Positional at 1600, without a failure or an engine
  restart. A separate script replayed them: every move was legal, every game was finished, and all 100 were
  different. Attacker won 35, drew 15 and lost 50. In the style check above it scored
  65% of 40 games at 1500, so the two samples together show no difference in strength.

## Lichess

One casual 5+3 game has been played so far, on 29 December 2026: [FarRook at 1500 against
maia1](https://lichess.org/rJQlMD9u) (blitz rating 1398 at the time). It is too little for a rating estimate.

- FarRook lost by checkmate after 55 half-moves. Its costliest move was 13...Nf6, about 50 points of winning
  chances: 13...Nxe5 would have won a bishop. Maia-3 gave the move played a probability of 1.9%.
- All 27 positions in which FarRook was to move were read correctly from the browser window. The reading was
  compared with the Bot API before every move. No recovery and no repeated move was needed.
- A position was accepted 0.64 s (median) after the API had reported it, at most 1.4 s after the first move.
  This includes the delay of the page, its animation and the two equal readings. The first position took
  2.3 s, because the page was still opening.
- An earlier challenge gave no game: the page was opened by hand after 32 s, and the opponent aborted.

One computer, one browser and one board theme were used.

## Reproducing

```bash
uv run python scripts/download_games.py      # reads about 740 MB, keeps 51 MB
uv run python scripts/fit_timing.py
uv run python scripts/calibrate.py --games 6
uv run python scripts/evaluate.py accuracy --games 10
uv run python scripts/evaluate.py match --per-level 300
uv run python scripts/evaluate.py style --games 40
uv run playwright install --only-shell chromium
uv run python scripts/download_themes.py
uv run python scripts/train_vision.py        # 25 minutes
uv run python scripts/evaluate_vision.py
uv run farrook play --games 20 --opponent 1500 --pace 0
uv run farrook selfplay --games 100 --preset-a attacker --preset-b positional --elo-a 1600 --elo-b 1600
```

Calibration and the accuracy check take from 10 to 40 minutes each, depending on how much the computer
slows down when it gets hot.
