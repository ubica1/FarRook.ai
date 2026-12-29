"""Tests for the autonomous loop with a scripted board instead of a browser."""

import random
from collections.abc import Iterator

import chess
import numpy as np
import pytest

from farrook.adapters.base import MoveRejectedError
from farrook.agent import Agent, AgentStoppedError, Control, Status, VisionReader
from farrook.policy import Candidate, Decision
from farrook.state import Observation, StateSyncError
from farrook.timing import RandomPauses
from farrook.vision import BoardBox, Recognition
from farrook.vision.themes import Image


class FakeBoard:
    """Keeps the true game, answers with scripted moves and can misbehave."""

    def __init__(
        self, replies: list[str], start: chess.Board | None = None, ignore: int = 0
    ) -> None:
        self.board = start.copy() if start else chess.Board()
        self.replies: Iterator[str] = iter(replies)
        self.ignore = ignore
        self.sent: list[str] = []
        self.ended = False

    def capture(self) -> Image:
        """The fake reader looks at the board itself, so the picture is empty."""
        return np.zeros((1, 1, 3), np.uint8)

    def play(self, move: chess.Move) -> None:
        self.sent.append(move.uci())
        if self.ignore:
            self.ignore -= 1
            return
        if move not in self.board.legal_moves:
            raise MoveRejectedError("Illegal move.")
        self.board.push(move)
        reply = next(self.replies, None)
        if reply:
            self.board.push_uci(reply)

    def is_my_turn(self) -> bool:
        return True

    def game_over(self) -> bool:
        # A test may announce the end in advance; it comes after the agent's move.
        return self.ended and bool(self.sent) and self.board.ply() > 0


class FakeReader(VisionReader):
    """Reads the true placement, with an optional queue of bad readings before it."""

    def __init__(self, board: FakeBoard, *, flipped: bool = False) -> None:
        self.source = board
        self.bad: list[Observation] = []
        self.last = Recognition(
            chess.STARTING_BOARD_FEN, (1.0,) * 64, flipped, 1.0, BoardBox(0, 0, 8, 1)
        )

    def read(self, image: Image) -> Observation:
        return self.bad.pop(0) if self.bad else Observation(self.source.board.board_fen())


class Script:
    """A player with a fixed list of moves."""

    def __init__(self, moves: list[str]) -> None:
        self.moves = iter(moves)

    def choose(self, board: chess.Board) -> Decision:
        move = chess.Move.from_uci(next(self.moves))
        assert move in board.legal_moves
        return Decision(move, (Candidate(move, 0.8, 1.0, 0.0, 1.0),), 0.0)


def make_agent(board: FakeBoard, moves: list[str], **options: object) -> Agent:
    reader = FakeReader(board, flipped=bool(options.pop("flipped", False)))
    defaults: dict[str, object] = {"elo": 1500, "poll": 0, "confirm_seconds": 0}
    return Agent(board, reader, Script(moves), **{**defaults, **options})  # type: ignore[arg-type]


def test_plays_a_game_to_mate() -> None:
    board = FakeBoard(["e7e5", "b8c6", "g8f6"])
    statuses: list[Status] = []
    agent = make_agent(board, ["e2e4", "f1c4", "d1h5", "h5f7"], on_status=statuses.append)
    outcome = agent.run()
    assert outcome is not None
    assert outcome.termination is chess.Termination.CHECKMATE
    assert board.sent == ["e2e4", "f1c4", "d1h5", "h5f7"]
    assert agent.tracker.board == board.board
    assert statuses[-1].stage == "finished"
    assert statuses[-1].message == "1-0"


def test_plays_black_when_black_is_at_the_bottom() -> None:
    board = FakeBoard(["g2g4"])
    board.board.push_uci("f2f3")
    agent = make_agent(board, ["e7e5", "d8h4"], flipped=True)
    outcome = agent.run()
    assert outcome is not None
    assert outcome.winner is chess.BLACK
    assert agent.color is chess.BLACK


@pytest.mark.parametrize(
    ("fen", "move"),
    [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
        ("4k3/P6p/8/8/8/8/8/4K3 w - - 0 1", "a7a8n"),
    ],
    ids=["castling", "en passant", "underpromotion"],
)
def test_special_moves_are_confirmed(fen: str, move: str) -> None:
    board = FakeBoard([], chess.Board(fen))
    agent = make_agent(board, [move], start=chess.Board(fen))
    board.ended = True
    assert agent.run() is None
    assert agent.tracker.board.peek().uci() == move


def test_ignored_move_is_sent_again() -> None:
    board = FakeBoard([None], ignore=1)  # type: ignore[list-item]
    board.ended = True
    agent = make_agent(board, ["e2e4"])
    agent.run()
    assert board.sent == ["e2e4", "e2e4"]
    assert agent.retries == 1


def test_unreadable_board_never_leads_to_a_second_send() -> None:
    board = FakeBoard([])
    agent = make_agent(board, ["e2e4"])
    reader = agent._reader
    assert isinstance(reader, FakeReader)
    original = board.play

    def play(move: chess.Move) -> None:
        original(move)
        reader.bad = [Observation(chess.STARTING_BOARD_FEN, 0.2)] * 100

    board.play = play  # type: ignore[method-assign]
    with pytest.raises(StateSyncError, match="low confidence"):
        agent.run()
    assert board.sent == ["e2e4"]


def test_gives_up_when_the_board_never_accepts() -> None:
    board = FakeBoard([], ignore=99)
    with pytest.raises(StateSyncError, match="did not accept e2e4 after 3 attempts"):
        make_agent(board, ["e2e4"]).run()


def test_stops_at_once_when_the_opponent_ends_the_game() -> None:
    board = FakeBoard(["e7e5"])

    def play(move: chess.Move) -> None:
        board.sent.append(move.uci())
        board.ended = True
        raise MoveRejectedError("The game is over.")

    board.board.push_uci("e2e4")
    board.play = play  # type: ignore[method-assign]
    agent = make_agent(board, ["e7e6"], flipped=True)
    assert agent.run() is None
    assert board.sent == ["e7e6"]
    assert agent.retries == 0


def test_similar_moves_are_told_apart_by_the_move_that_was_sent() -> None:
    """e2e3 dxe3 and e2e4 dxe3 e.p. leave the same pieces on the board."""
    start = chess.Board("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1")
    board = FakeBoard(["d4e3"], start)

    def end_after_two(_: Status) -> None:
        board.ended = len(board.sent) == 2

    agent = make_agent(board, ["e2e4", "e1e2"], start=start, on_status=end_after_two)
    agent.run()
    assert [m.uci() for m in agent.tracker.board.move_stack] == ["e2e4", "d4e3", "e1e2"]


def test_stop_and_pause() -> None:
    control = Control()
    board = FakeBoard([])
    control.pause()
    assert control.paused
    control.stop()
    with pytest.raises(AgentStoppedError):
        make_agent(board, ["e2e4"], control=control).run()
    assert board.sent == []


def test_thinking_time_comes_from_the_timing_model() -> None:
    board = FakeBoard([])
    board.ended = True
    seen: list[float] = []
    agent = make_agent(
        board,
        ["e2e4"],
        timing=RandomPauses(2, 3),
        pace=0.0,
        rng=random.Random(1),
        on_decision=lambda _board, _decision, think: seen.append(think),
    )
    agent.run()
    assert len(seen) == 1
    assert 2 <= seen[0] <= 3


def test_recovers_from_the_reference_when_the_picture_is_unreadable() -> None:
    board = FakeBoard(["e7e5", "b8c6", "g8f6"])
    agent = make_agent(
        board, ["e2e4", "f1c4", "d1h5", "h5f7"], reference=lambda: board.board.copy()
    )
    reader = agent._reader
    assert isinstance(reader, FakeReader)
    original = board.play

    def play(move: chess.Move) -> None:
        original(move)
        if move.uci() == "f1c4":
            reader.bad = [Observation(chess.STARTING_BOARD_FEN, 0.2)] * 25

    board.play = play  # type: ignore[method-assign]
    outcome = agent.run()
    assert outcome is not None
    assert outcome.winner is chess.WHITE
    assert agent.recoveries == 1
    assert board.sent == ["e2e4", "f1c4", "d1h5", "h5f7"]


def test_a_misread_move_is_corrected_by_the_reference() -> None:
    """The reader once sees a legal but wrong reply; the agent must not play from it."""
    board = FakeBoard(["e7e5", "b8c6", "g8f6"])
    agent = make_agent(
        board, ["e2e4", "f1c4", "d1h5", "h5f7"], reference=lambda: board.board.copy()
    )
    reader = agent._reader
    assert isinstance(reader, FakeReader)
    original = board.play

    def play(move: chess.Move) -> None:
        original(move)
        if move.uci() == "e2e4":
            wrong = board.board.copy()
            wrong.pop()
            wrong.push_uci("e7e6")
            reader.bad = [Observation(wrong.board_fen())] * 2

    board.play = play  # type: ignore[method-assign]
    assert agent.run() is not None
    assert agent.recoveries == 1
    assert agent.tracker.board.move_stack == board.board.move_stack


def test_a_late_reference_does_not_take_moves_back() -> None:
    board = FakeBoard(["e7e5", "b8c6"])
    late = [2]

    def reference() -> chess.Board:
        """Hide the last two half-moves for a while after the first move, like a slow stream."""
        copy = board.board.copy()
        if len(copy.move_stack) == 2 and late[0]:
            late[0] -= 1
            copy.pop()
            copy.pop()
        return copy

    def end_after_two(_: Status) -> None:
        board.ended = len(board.sent) == 2

    statuses: list[str] = []

    def on_status(status: Status) -> None:
        end_after_two(status)
        statuses.append(status.stage)

    control = Control()
    control.sleep = lambda seconds: None  # type: ignore[method-assign]
    agent = make_agent(
        board, ["e2e4", "g1f3"], reference=reference, control=control, on_status=on_status
    )
    agent.run()
    assert board.sent == ["e2e4", "g1f3"]
    assert agent.recoveries == 0
    assert "waiting for the reference" in statuses
