"""How long a human would think about a move.

The time follows a log-normal distribution, plus a separate chance of an instant move. All three
parameters are linear in the features below; the coefficients in ``configs/timing.json`` were
fitted on Lichess blitz games by ``scripts/fit_timing.py``.
"""

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import chess

from farrook.paths import config_path

# Never spend more than this share of the remaining time on one move.
MAX_CLOCK_SHARE = 0.25
_MIN_SIGMA = 0.1


@dataclass(frozen=True)
class TimingContext:
    """What a player sees when deciding how long to think. Times are in seconds."""

    clock: float
    base: float
    increment: float
    ply: int
    elo: int
    entropy: float
    top_probability: float
    move_probability: float
    legal_moves: int
    recapture: bool
    in_check: bool
    pieces: int
    opponent_spent: float
    own_spent: float

    @classmethod
    def from_position(
        cls,
        board: chess.Board,
        policy: Mapping[chess.Move, float],
        move: chess.Move,
        *,
        clock: float,
        base: float,
        increment: float,
        elo: int,
        opponent_spent: float = 0.0,
        own_spent: float = 0.0,
    ) -> Self:
        """Describe a decision. ``policy`` holds the Maia-3 probabilities of the legal moves."""
        recapture = False
        if board.move_stack:
            last = board.peek()
            previous = board.copy(stack=1)
            previous.pop()
            recapture = move.to_square == last.to_square and previous.is_capture(last)
        values = list(policy.values())
        return cls(
            clock=clock,
            base=base,
            increment=increment,
            ply=board.ply(),
            elo=elo,
            entropy=-sum(p * math.log(p) for p in values if p > 0),
            top_probability=max(values),
            move_probability=policy[move],
            legal_moves=board.legal_moves.count(),
            recapture=recapture,
            in_check=board.is_check(),
            pieces=chess.popcount(board.occupied),
            opponent_spent=opponent_spent,
            own_spent=own_spent,
        )

    def features(self) -> dict[str, float]:
        """Return the model inputs."""
        estimate = self.base + 40 * self.increment
        opening = max(0.0, 1 - self.ply / 16)
        rating = (self.elo - 1600) / 1000
        low_clock = max(0.0, 1 - self.clock / 30)
        return {
            "log_estimate": math.log(estimate / 180),
            "log_clock": math.log((self.clock + 1) / 181),
            "clock_share": min(1.0, self.clock / estimate),
            "low_clock": low_clock,
            "increment": self.increment / 3,
            "opening": opening,
            "late": min(1.0, self.ply / 80),
            "entropy": self.entropy,
            "surprise": min(5.0, -math.log(max(self.move_probability, 1e-4))),
            "top_probability": self.top_probability,
            "options": math.log(self.legal_moves) - 3,
            "rating": rating,
            "recapture": float(self.recapture),
            "in_check": float(self.in_check),
            "opponent_pace": math.log(self.opponent_spent + 1),
            "own_pace": math.log(self.own_spent + 1),
            "pieces": self.pieces / 32,
            "entropy_in_opening": self.entropy * opening,
            "rating_in_time_trouble": rating * low_clock,
        }


@dataclass(frozen=True)
class TimingModel:
    """Zero-inflated log-normal model of thinking time."""

    names: tuple[str, ...]
    instant: tuple[float, ...]
    log_median: tuple[float, ...]
    spread: tuple[float, ...]
    bias: tuple[float, float, float]

    @classmethod
    def load(cls) -> Self:
        """Load the fitted coefficients."""
        with config_path("timing.json").open(encoding="utf-8") as file:
            data = json.load(file)
        return cls(
            names=tuple(data["features"]),
            instant=tuple(data["instant"]),
            log_median=tuple(data["log_median"]),
            spread=tuple(data["spread"]),
            bias=(data["bias"][0], data["bias"][1], data["bias"][2]),
        )

    def parameters(self, context: TimingContext) -> tuple[float, float, float]:
        """Return the chance of an instant move, and the log-normal mean and deviation."""
        features = context.features()
        values = [features[name] for name in self.names]

        def linear(weights: Sequence[float], bias: float) -> float:
            return bias + sum(w * v for w, v in zip(weights, values, strict=True))

        instant = 1 / (1 + math.exp(-linear(self.instant, self.bias[0])))
        spread = math.log1p(math.exp(linear(self.spread, self.bias[2]))) + _MIN_SIGMA
        return instant, linear(self.log_median, self.bias[1]), spread

    def sample(self, context: TimingContext, rng: random.Random) -> float:
        """Draw a thinking time in seconds."""
        instant, mean, spread = self.parameters(context)
        # Both draws always happen, so that a seed gives the same sequence in every branch.
        chance, noise = rng.random(), rng.gauss(0, 1)
        seconds = 0.0 if chance < instant else math.exp(mean + spread * noise)
        return min(seconds, MAX_CLOCK_SHARE * context.clock)


class RandomPauses:
    """The baseline: pauses that ignore the position."""

    def __init__(self, low: float = 0.5, high: float = 8.0) -> None:
        self._low, self._high = low, high

    def sample(self, context: TimingContext, rng: random.Random) -> float:
        """Draw a uniform pause."""
        return min(rng.uniform(self._low, self._high), MAX_CLOCK_SHARE * context.clock)
