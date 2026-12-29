"""When a game ends."""

import chess


def game_outcome(board: chess.Board) -> chess.Outcome | None:
    """Return the result; threefold repetition and the fifty-move rule end the game at once.

    ``chess.Board.outcome(claim_draw=True)`` is not used because it also ends games in which a
    repetition is only possible on the next move.
    """
    outcome = board.outcome()
    if outcome is None and board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if outcome is None and board.is_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return outcome
