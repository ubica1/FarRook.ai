"""Convert engine scores to win percentages."""

import math

import chess.engine

# Coefficient and centipawn limit used by Lichess: https://lichess.org/page/accuracy
_SLOPE = 0.00368208
_CP_LIMIT = 1000


def win_percent(score: chess.engine.Score) -> float:
    """Return the win percentage (0-100) from the point of view of ``score``.

    Centipawns use the Lichess curve. Forced mates are exact: 100 when mating, 0 when being mated.
    """
    cp = score.score()
    if cp is None:
        # MateGiven (the game is already won) counts as mating; Mate(0) as mated.
        return 100.0 if score > chess.engine.Cp(0) else 0.0
    cp = max(-_CP_LIMIT, min(_CP_LIMIT, cp))
    return 100.0 / (1.0 + math.exp(-_SLOPE * cp))
