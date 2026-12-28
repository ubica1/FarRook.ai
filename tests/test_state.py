"""Tests for following a game from piece placements."""

from collections.abc import Callable, Iterable

import chess
import pytest

from farrook.state import (
    AmbiguousPlacementError,
    GameTracker,
    Observation,
    StateSyncError,
    Synchronizer,
    UnexplainedPlacementError,
)


def after(fen: str, *moves: str) -> str:
    board = chess.Board(fen)
    for move in moves:
        board.push_uci(move)
    return board.board_fen()


@pytest.mark.parametrize(
    ("fen", "move"),
    [
        pytest.param("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", id="white short castling"),
        pytest.param("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", id="white long castling"),
        pytest.param("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8", id="black short castling"),
        pytest.param("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8", id="black long castling"),
        pytest.param("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", id="white en passant"),
        pytest.param("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", "d4e3", id="black en passant"),
        pytest.param("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8q", id="promotion to queen"),
        pytest.param("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8n", id="promotion to knight"),
        pytest.param("1r5k/P7/8/8/8/8/8/K7 w - - 0 1", "a7b8r", id="promotion with capture"),
        pytest.param("k7/8/8/8/8/8/p6K/8 b - - 0 1", "a2a1b", id="black promotion"),
    ],
)
def test_special_moves_are_recognised(fen: str, move: str) -> None:
    tracker = GameTracker(chess.Board(fen))
    assert tracker.observe(after(fen, move)) == [chess.Move.from_uci(move)]


def test_unchanged_placement_gives_no_moves() -> None:
    tracker = GameTracker()
    assert tracker.observe(tracker.placement) == []
    assert tracker.ply == 0


def test_move_and_reply_are_recognised_together() -> None:
    tracker = GameTracker()
    moves = tracker.observe(after(chess.STARTING_FEN, "e2e4", "e7e5"))
    assert [move.uci() for move in moves] == ["e2e4", "e7e5"]


def test_reply_is_rejected_when_one_ply_is_expected() -> None:
    tracker = GameTracker()
    with pytest.raises(UnexplainedPlacementError):
        tracker.observe(after(chess.STARTING_FEN, "e2e4", "e7e5"), max_plies=1)


def test_impossible_placement_leaves_the_game_unchanged() -> None:
    tracker = GameTracker()
    with pytest.raises(UnexplainedPlacementError):
        tracker.observe("8/8/8/8/8/8/8/K6k")
    assert tracker.board == chess.Board()


def test_castling_after_the_king_has_moved_is_rejected() -> None:
    fen = "4k3/8/8/8/8/8/8/4K2R w - - 0 1"
    with pytest.raises(UnexplainedPlacementError):
        GameTracker(chess.Board(fen)).observe("4k3/8/8/8/8/8/8/5RK1", max_plies=1)


def test_ambiguous_placement_is_never_guessed() -> None:
    # e2-e3 dxe3 and e2-e4 dxe3 en passant leave exactly the same pieces on the board.
    fen = "4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1"
    placement = after(fen, "e2e3", "d4e3")
    assert placement == after(fen, "e2e4", "d4e3")
    tracker = GameTracker(chess.Board(fen))
    with pytest.raises(AmbiguousPlacementError, match="e2e3 d4e3"):
        tracker.observe(placement)
    assert tracker.ply == 0


def test_board_property_is_a_copy() -> None:
    tracker = GameTracker()
    tracker.board.push_san("e4")
    assert tracker.ply == 0


def test_push_rejects_illegal_moves() -> None:
    with pytest.raises(ValueError, match="Illegal move"):
        GameTracker().push(chess.Move.from_uci("e2e5"))


def script(observations: Iterable[Observation]) -> Callable[[], Observation]:
    iterator = iter(observations)
    return lambda: next(iterator)


START = chess.STARTING_BOARD_FEN
E4 = after(chess.STARTING_FEN, "e2e4")
MID_ANIMATION = "rnbqkbnr/pppppppp/8/8/8/8/PPPP1PPP/RNBQKBNR"


def sync(tracker: GameTracker, observations: Iterable[Observation]) -> Synchronizer:
    return Synchronizer(tracker, script(observations), max_failures=3, sleep=lambda _: None)


def test_animation_frame_is_ignored() -> None:
    tracker = GameTracker()
    frames = [Observation(MID_ANIMATION), Observation(E4), Observation(E4)]
    assert [m.uci() for m in sync(tracker, frames).update()] == ["e2e4"]


def test_low_confidence_frame_is_read_again() -> None:
    tracker = GameTracker()
    frames = [Observation(E4, 0.5), Observation(E4), Observation(E4)]
    assert len(sync(tracker, frames).update()) == 1


@pytest.mark.parametrize(
    ("frame", "reason"),
    [
        (Observation(E4, 0.2), "low confidence"),
        (Observation(MID_ANIMATION), "No legal sequence"),
    ],
)
def test_repeated_failures_stop_with_a_clear_error(frame: Observation, reason: str) -> None:
    tracker = GameTracker()
    with pytest.raises(StateSyncError, match=reason):
        sync(tracker, [frame] * 20).update()
    assert tracker.placement == START
