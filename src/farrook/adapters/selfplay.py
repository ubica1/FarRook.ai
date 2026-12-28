"""In-memory games between two agents, without any interface."""

import chess

from farrook.adapters.base import MoveRejectedError
from farrook.state import Observation


class SelfPlayTable:
    """The board shared by both sides; it plays the role of the game server."""

    def __init__(self, board: chess.Board | None = None) -> None:
        self.board = board.copy() if board is not None else chess.Board()

    def outcome(self) -> chess.Outcome | None:
        """Return the result; threefold repetition and the fifty-move rule end the game at once.

        ``chess.Board.outcome(claim_draw=True)`` is not used because it also ends games in which a
        repetition is only possible on the next move.
        """
        outcome = self.board.outcome()
        if outcome is None and self.board.is_repetition(3):
            return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
        if outcome is None and self.board.is_fifty_moves():
            return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
        return outcome


class SelfPlayAdapter:
    """One side's seat at a :class:`SelfPlayTable`."""

    def __init__(self, table: SelfPlayTable, color: chess.Color) -> None:
        self._table = table
        self._color = color

    def capture(self) -> Observation:
        """Return the exact piece placement."""
        return Observation(self._table.board.board_fen())

    def play(self, move: chess.Move) -> None:
        """Make a move; a move out of turn (such as a repeated one) is rejected."""
        if self.game_over():
            raise MoveRejectedError("The game is over.")
        if not self.is_my_turn():
            raise MoveRejectedError("It is not this side's turn.")
        if move not in self._table.board.legal_moves:
            raise MoveRejectedError(f"Illegal move: {move.uci()}")
        self._table.board.push(move)

    def is_my_turn(self) -> bool:
        """Whether this side is to move."""
        return self._table.board.turn == self._color

    def game_over(self) -> bool:
        """Whether the game has ended."""
        return self._table.outcome() is not None
