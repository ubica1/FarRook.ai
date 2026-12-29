"""Translate a target accuracy into ``beta``, using measured self-play games."""

import json
import warnings
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from farrook.paths import config_path
from farrook.policy.settings import AgentSettings


class AccuracyWarning(UserWarning):
    """The requested accuracy is unreachable or unusual for a human of this rating."""


def _interpolate(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Piecewise-linear interpolation, constant outside the range."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect_right(xs, x)
    share = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + share * (ys[i] - ys[i - 1])


@dataclass(frozen=True)
class Calibration:
    """Mean game accuracy by rating (rows) and beta (columns), and the human range."""

    elos: tuple[float, ...]
    betas: tuple[float, ...]
    accuracy: tuple[tuple[float, ...], ...]
    human_elos: tuple[float, ...]
    human_high: tuple[float, ...]

    @classmethod
    def load(cls, model: str) -> Self:
        """Load the table of one Maia-3 model from ``configs/calibration.json``."""
        with config_path("calibration.json").open(encoding="utf-8") as file:
            data = json.load(file)
        if model not in data["models"]:
            raise ValueError(f"Accuracy has not been calibrated for {model}.")
        table = data["models"][model]
        return cls(
            elos=tuple(table["elos"]),
            betas=tuple(table["betas"]),
            accuracy=tuple(tuple(row) for row in table["accuracy"]),
            human_elos=tuple(data["human"]["elos"]),
            human_high=tuple(data["human"]["p90"]),
        )

    def curve(self, elo: float) -> list[float]:
        """Return the accuracy for each calibrated beta at a rating."""
        return [
            _interpolate(elo, self.elos, [row[column] for row in self.accuracy])
            for column in range(len(self.betas))
        ]

    def reachable(self, elo: float) -> tuple[float, float]:
        """Return the natural and the highest accuracy at a rating."""
        curve = self.curve(elo)
        return curve[0], curve[-1]

    def beta_for(self, elo: float, accuracy: float) -> float:
        """Return the beta that gives ``accuracy``, limited to the calibrated range."""
        return _interpolate(accuracy, self.curve(elo), self.betas)


def resolve_beta(settings: AgentSettings, model: str) -> float:
    """Return beta for the settings and warn when the target makes little sense."""
    if settings.accuracy == "auto" or settings.engine == "stockfish":
        return 0.0
    table = Calibration.load(model)
    natural, highest = table.reachable(settings.elo)
    target = settings.accuracy
    if target < natural:
        warnings.warn(
            f"Accuracy {target:g} is below the natural {natural:.0f} for rating {settings.elo}. "
            "The agent does not fake mistakes; lower the rating instead.",
            AccuracyWarning,
            stacklevel=2,
        )
    elif target > highest:
        warnings.warn(
            f"Accuracy {target:g} is out of reach at rating {settings.elo}; "
            f"the highest is about {highest:.0f}.",
            AccuracyWarning,
            stacklevel=2,
        )
    else:
        usual = _interpolate(settings.elo, table.human_elos, table.human_high)
        if target > usual:
            warnings.warn(
                f"Only one human game in ten at rating {settings.elo} is more accurate than "
                f"{usual:.0f}; an average of {target:g} does not look human.",
                AccuracyWarning,
                stacklevel=2,
            )
    return table.beta_for(settings.elo, target)
