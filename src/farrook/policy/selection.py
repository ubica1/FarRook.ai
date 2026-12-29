"""The move-choice formula: ``w(m) = p(m)^(1/T) * exp(lambda * S(m) - beta * L(m))``."""

import math
import random
from collections.abc import Mapping

import chess


def move_weights(
    probabilities: Mapping[chess.Move, float],
    *,
    losses: Mapping[chess.Move, float] | None = None,
    styles: Mapping[chess.Move, float] | None = None,
    beta: float = 0.0,
    style_lambda: float = 0.0,
    temperature: float = 1.0,
    max_loss: float = 100.0,
) -> dict[chess.Move, float]:
    """Return normalised weights of all moves; rejected moves get zero.

    If every move loses more than ``max_loss``, the move with the smallest loss gets all the weight.
    """
    if not probabilities:
        raise ValueError("There are no moves to choose from.")
    if (beta or max_loss < 100) and losses is None:
        raise ValueError("Losses are needed for beta or max_loss.")
    if style_lambda and styles is None:
        raise ValueError("Style scores are needed for a non-zero style strength.")
    kept = [m for m in probabilities if losses is None or losses[m] <= max_loss]
    if not kept:
        assert losses is not None
        safest = min(probabilities, key=lambda m: (losses[m], -probabilities[m]))
        return {m: float(m == safest) for m in probabilities}
    logs = {}
    for move in kept:
        value = math.log(max(probabilities[move], 1e-12)) / temperature
        if beta and losses is not None:
            value -= beta * losses[move]
        if style_lambda and styles is not None:
            value += style_lambda * styles[move]
        logs[move] = value
    top = max(logs.values())
    raw = {move: math.exp(value - top) for move, value in logs.items()}
    total = sum(raw.values())
    return {move: raw.get(move, 0.0) / total for move in probabilities}


def pick(weights: Mapping[chess.Move, float], rng: random.Random) -> chess.Move:
    """Choose a move at random in proportion to its weight."""
    return rng.choices(list(weights), weights=list(weights.values()))[0]
