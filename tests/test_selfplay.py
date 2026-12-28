"""Tests for the self-play table, its rules and the playing loop."""

import random

import chess
import chess.pgn
import pytest

from farrook.adapters import MoveRejectedError, SelfPlayAdapter, SelfPlayTable
from farrook.policy import Decision
from farrook.selfplay import OPENINGS, Seat, opening_board
from farrook.state import StateSyncError


def test_same_move_is_not_played_twice() -> None:
    table = SelfPlayTable()
    white = SelfPlayAdapter(table, chess.WHITE)
    move = chess.Move.from_uci("e2e4")
    white.play(move)
    with pytest.raises(MoveRejectedError, match="turn"):
        white.play(move)
    assert len(table.board.move_stack) == 1


def test_illegal_move_is_rejected() -> None:
    with pytest.raises(MoveRejectedError, match="Illegal"):
        SelfPlayAdapter(SelfPlayTable(), chess.WHITE).play(chess.Move.from_uci("e2e5"))


@pytest.mark.parametrize(
    ("fen", "termination", "result"),
    [
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", chess.Termination.CHECKMATE, "1-0"),
        ("7k/8/6Q1/8/8/8/8/K7 b - - 0 1", chess.Termination.STALEMATE, "1/2-1/2"),
        ("7k/8/8/8/8/8/8/K7 w - - 0 1", chess.Termination.INSUFFICIENT_MATERIAL, "1/2-1/2"),
        ("7k/8/8/8/8/8/8/KR6 w - - 100 80", chess.Termination.FIFTY_MOVES, "1/2-1/2"),
    ],
)
def test_game_endings(fen: str, termination: chess.Termination, result: str) -> None:
    table = SelfPlayTable(chess.Board(fen))
    outcome = table.outcome()
    assert outcome is not None
    assert (outcome.termination, outcome.result()) == (termination, result)
    with pytest.raises(MoveRejectedError, match="over"):
        SelfPlayAdapter(table, table.board.turn).play(chess.Move.null())


def test_threefold_repetition_needs_the_third_occurrence() -> None:
    table = SelfPlayTable()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:
        table.board.push_uci(uci)
        assert table.outcome() is None
    table.board.push_uci("f6g8")
    outcome = table.outcome()
    assert outcome is not None
    assert outcome.termination is chess.Termination.THREEFOLD_REPETITION


def test_openings_are_legal_and_distinct() -> None:
    assert len({opening_board(line).fen() for line in OPENINGS}) == len(OPENINGS)


class RandomPlayer:
    """Plays random legal moves, which reach unusual positions quickly."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def choose(self, board: chess.Board) -> Decision:
        return Decision(self._rng.choice(list(board.legal_moves)), (), 0.0)


@pytest.mark.parametrize("seed", range(5))
def test_loop_follows_random_games_exactly(seed: int) -> None:
    table = SelfPlayTable()
    seats = {
        color: Seat(SelfPlayAdapter(table, color), RandomPlayer(seed), chess.Board())
        for color in chess.COLORS
    }
    while table.outcome() is None and len(table.board.move_stack) < 200:
        color = table.board.turn
        seats[color].take_turn()
        assert seats[color].tracker.board == table.board


class DeafAdapter(SelfPlayAdapter):
    """Pretends to accept moves but never makes them."""

    def play(self, move: chess.Move) -> None:
        pass


def test_unconfirmed_move_stops_the_agent() -> None:
    seat = Seat(DeafAdapter(SelfPlayTable(), chess.WHITE), RandomPlayer(1), chess.Board())
    with pytest.raises(StateSyncError, match="not confirmed"):
        seat.take_turn()
