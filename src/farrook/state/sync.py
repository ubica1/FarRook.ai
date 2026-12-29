"""Turn noisy observations into trusted moves, or stop with a clear error."""

import time
from collections.abc import Callable
from dataclasses import dataclass

import chess

from farrook.state.tracker import AmbiguousPlacementError, GameTracker, UnexplainedPlacementError


class StateSyncError(RuntimeError):
    """The board could not be read reliably. The agent must stop instead of guessing."""


@dataclass(frozen=True)
class Observation:
    """A recognised placement and the confidence of its least certain square (0-1)."""

    placement: str
    confidence: float = 1.0


class Synchronizer:
    """Accept a placement only when it is confident, stable and explained by legal moves.

    Two equal consecutive observations are required, so a frame taken during an animation is not
    mistaken for a new position.
    """

    def __init__(
        self,
        tracker: GameTracker,
        observe: Callable[[], Observation],
        *,
        min_confidence: float = 0.9,
        max_failures: int = 5,
        interval: float = 0.1,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.tracker = tracker
        self._observe = observe
        self._min_confidence = min_confidence
        self._max_failures = max_failures
        self._interval = interval
        self._sleep = sleep

    def update(self, *, max_plies: int = 2, first: chess.Move | None = None) -> list[chess.Move]:
        """Read the board and return the new moves; an unchanged board gives an empty list.

        ``first`` is a move that was just sent to the board, if any.
        """
        previous: str | None = None
        reason = "no observation"
        failures = 0
        while failures < self._max_failures:
            seen = self._observe()
            if seen.confidence < self._min_confidence:
                previous = None
                reason = f"low confidence ({seen.confidence:.2f})"
            elif seen.placement != previous:
                # The first sighting is not a failure; a board that keeps changing is.
                if previous is None:
                    previous = seen.placement
                    self._sleep(self._interval)
                    continue
                previous = seen.placement
                reason = "the board keeps changing"
            else:
                try:
                    return self.tracker.observe(seen.placement, max_plies, first=first)
                except (UnexplainedPlacementError, AmbiguousPlacementError) as error:
                    previous = None
                    reason = str(error)
            failures += 1
            self._sleep(self._interval)
        raise StateSyncError(
            f"Could not read the board after {self._max_failures} failures: {reason}"
        )
