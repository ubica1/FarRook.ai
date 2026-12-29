"""Estimate a rating from games against opponents of known strength."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

# A weak prior keeps the estimate finite after only wins or only losses.
_PRIOR_SD = 700.0
_STEP = 400 / math.log(10)


@dataclass(frozen=True)
class RatingEstimate:
    """The most likely rating with its 95% interval."""

    rating: float
    low: float
    high: float
    games: int


def estimate_rating(games: Sequence[tuple[float, float]]) -> RatingEstimate:
    """Estimate from pairs of opponent rating and score (1, 0.5 or 0).

    Ratings are assumed to follow the Elo curve. The prior is centred on the mean opponent.
    """
    if not games:
        raise ValueError("At least one game is needed.")
    centre = sum(opponent for opponent, _ in games) / len(games)
    rating = centre
    information = 1 / _PRIOR_SD**2
    for _ in range(100):
        gradient = -(rating - centre) / _PRIOR_SD**2
        information = 1 / _PRIOR_SD**2
        for opponent, score in games:
            expected = 1 / (1 + math.exp((opponent - rating) / _STEP))
            gradient += (score - expected) / _STEP
            information += expected * (1 - expected) / _STEP**2
        step = max(-200.0, min(200.0, gradient / information))
        rating += step
        if abs(step) < 1e-6:
            break
    margin = 1.96 / math.sqrt(information)
    return RatingEstimate(rating, rating - margin, rating + margin, len(games))
