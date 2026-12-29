"""Lichess accuracy, reimplemented from the published source code.

Sources: https://lichess.org/page/accuracy and lila's ``AccuracyPercent.scala``. The code adds one
point to every imperfect move, which the page does not mention; this module follows the code.
"""

import math
from collections.abc import Sequence
from itertools import pairwise

import chess
import chess.engine

INITIAL_CP = 15
_CP_LIMIT = 1000
_SLOPE = 0.00368208


def score_to_cp(score: chess.engine.Score) -> int:
    """Clamp a score to +-1000 centipawns; forced mates count as the limit, as on Lichess."""
    cp = score.score(mate_score=1_000_000)
    return max(-_CP_LIMIT, min(_CP_LIMIT, cp))


def win_percent_from_cp(cp: int) -> float:
    """Return the Lichess win percentage for a centipawn score."""
    cp = max(-_CP_LIMIT, min(_CP_LIMIT, cp))
    return 100.0 / (1.0 + math.exp(-_SLOPE * cp))


def move_accuracy(before: float, after: float) -> float:
    """Accuracy of a move from the mover's win percentages before and after it."""
    if after >= before:
        return 100.0
    raw = 103.1668100711649 * math.exp(-0.04354415386753951 * (before - after)) - 3.166924740191411
    return max(0.0, min(100.0, raw + 1.0))


def game_accuracy(
    white_cps: Sequence[int], start: chess.Color = chess.WHITE
) -> dict[chess.Color, float] | None:
    """Return each side's accuracy, or None when a side has no moves.

    ``white_cps`` holds the evaluation from White's side before the first move and after every move.
    """
    wins = [win_percent_from_cp(cp) for cp in white_cps]
    size = max(2, min(8, (len(wins) - 1) // 10))
    first = [wins[:size]] * (min(size, len(wins)) - 2)
    windows = first + [wins[i : i + size] for i in range(max(1, len(wins) - size + 1))]
    accuracies: dict[chess.Color, list[tuple[float, float]]] = {chess.WHITE: [], chess.BLACK: []}
    for index, ((before, after), window) in enumerate(zip(pairwise(wins), windows, strict=False)):
        color = start if index % 2 == 0 else not start
        accuracy = (
            move_accuracy(before, after)
            if color == chess.WHITE
            else move_accuracy(100.0 - before, 100.0 - after)
        )
        accuracies[color].append((accuracy, max(0.5, min(12.0, _deviation(window)))))
    if not all(accuracies.values()):
        return None
    return {color: _combine(moves) for color, moves in accuracies.items()}


def _deviation(values: Sequence[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _combine(moves: Sequence[tuple[float, float]]) -> float:
    """Average of the volatility-weighted mean and the harmonic mean."""
    weighted = sum(a * w for a, w in moves) / sum(w for _, w in moves)
    harmonic = len(moves) / sum(1.0 / max(1.0, a) for a, _ in moves)
    return (weighted + harmonic) / 2
