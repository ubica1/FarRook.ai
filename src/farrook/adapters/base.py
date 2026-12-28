"""The interface every playing environment implements."""

from typing import Protocol, TypeVar

import chess

FrameT = TypeVar("FrameT", covariant=True)


class MoveRejectedError(RuntimeError):
    """The environment refused a move."""


class BoardAdapter(Protocol[FrameT]):
    """A place where the agent plays one side of one game.

    ``FrameT`` is what the environment lets the agent see: an image, or an exact placement.
    """

    def capture(self) -> FrameT:
        """Return the current view of the board."""
        ...

    def play(self, move: chess.Move) -> None:
        """Make a move, or raise :class:`MoveRejectedError` and leave the board unchanged."""
        ...

    def is_my_turn(self) -> bool:
        """Whether the agent is to move."""
        ...

    def game_over(self) -> bool:
        """Whether the game has ended."""
        ...
