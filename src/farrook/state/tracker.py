"""Follow a game from piece placements alone.

A picture does not show whose turn it is, castling or en passant rights, or move counters. The
tracker keeps the full game in python-chess and accepts a placement only if legal moves explain it.
"""

import chess


class UnexplainedPlacementError(ValueError):
    """No sequence of legal moves leads to the observed placement."""


class AmbiguousPlacementError(ValueError):
    """More than one sequence of legal moves leads to the observed placement."""


class GameTracker:
    """The authoritative game state."""

    def __init__(self, board: chess.Board | None = None) -> None:
        self._board = board.copy() if board is not None else chess.Board()

    @property
    def board(self) -> chess.Board:
        """A copy of the current position with its full move history."""
        return self._board.copy()

    @property
    def placement(self) -> str:
        """Piece placement of the current position: the first field of FEN."""
        return self._board.board_fen()

    @property
    def ply(self) -> int:
        """Number of half-moves played since the tracker's first position."""
        return len(self._board.move_stack)

    def explain(
        self, placement: str, max_plies: int = 2, *, first: chess.Move | None = None
    ) -> list[chess.Move]:
        """Return the legal moves that lead to ``placement`` without applying them.

        The shortest explanation wins; an unchanged placement gives an empty list. Two half-moves
        are allowed by default because the opponent may answer before the next picture is taken.
        ``first`` is a move already sent to the board: other first moves are not considered.
        """
        wanted = chess.BaseBoard(placement).board_fen()
        if wanted == self.placement:
            return []
        lines: list[list[chess.Move]] = [[]]
        for _ in range(max_plies):
            longer: list[list[chess.Move]] = []
            matches: list[list[chess.Move]] = []
            for line in lines:
                board = self._board.copy(stack=False)
                for move in line:
                    board.push(move)
                for move in board.legal_moves:
                    if not line and first is not None and move != first:
                        continue
                    board.push(move)
                    longer.append([*line, move])
                    if board.board_fen() == wanted:
                        matches.append([*line, move])
                    board.pop()
            if len(matches) == 1:
                return matches[0]
            if matches:
                options = "; ".join(" ".join(m.uci() for m in line) for line in matches)
                raise AmbiguousPlacementError(f"Several move sequences fit: {options}")
            lines = longer
        raise UnexplainedPlacementError(
            f"No legal sequence of up to {max_plies} half-moves explains the placement."
        )

    def observe(
        self, placement: str, max_plies: int = 2, *, first: chess.Move | None = None
    ) -> list[chess.Move]:
        """Apply the moves that explain ``placement`` and return them."""
        moves = self.explain(placement, max_plies, first=first)
        for move in moves:
            self._board.push(move)
        return moves

    def push(self, move: chess.Move) -> None:
        """Apply a move known from a reliable source."""
        if move not in self._board.legal_moves:
            raise ValueError(f"Illegal move: {move.uci()}")
        self._board.push(move)

    def reset(self, board: chess.Board) -> None:
        """Replace the state with one from a reliable source."""
        self._board = board.copy()
