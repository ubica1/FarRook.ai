"""The full loop in a real browser: screenshots in, clicks out."""

import random
from collections.abc import Iterator

import chess
import pytest

from farrook.adapters.local import LocalBoardAdapter
from farrook.adapters.local_server import BackgroundServer, LocalGame, create_app
from farrook.agent import Agent, VisionReader
from farrook.policy import Decision
from farrook.state import game_outcome
from farrook.vision import BoardRecognizer, NetClassifier

pytestmark = pytest.mark.vision


@pytest.fixture(scope="module")
def recognizer() -> BoardRecognizer:
    return BoardRecognizer(NetClassifier())


class Listed:
    """Plays the given moves."""

    def __init__(self, moves: list[str]) -> None:
        self._moves: Iterator[str] = iter(moves)

    def choose(self, board: chess.Board) -> Decision:
        return Decision(chess.Move.from_uci(next(self._moves)), (), 0.0)


def play(
    recognizer: BoardRecognizer,
    start: chess.Board,
    mine: list[str],
    theirs: list[str],
    color: chess.Color,
    theme: str = "brown",
) -> tuple[Agent, LocalGame]:
    game = LocalGame()
    replies = iter(theirs)
    game.new(
        board=start,
        opponent=lambda _: chess.Move.from_uci(next(replies)),
        opponent_color=not color,
    )
    reader = VisionReader(recognizer, flipped=color == chess.BLACK)
    with (
        BackgroundServer(create_app(game)) as server,
        LocalBoardAdapter(server.url, reader, color=color, theme=theme) as adapter,
    ):
        agent = Agent(
            adapter, reader, Listed(mine), elo=1500, start=start, rng=random.Random(0), pace=0
        )
        agent.run()
    return agent, game


@pytest.mark.parametrize(
    ("fen", "color", "mine", "theirs", "termination"),
    [
        pytest.param(
            "7k/8/5K2/8/8/8/8/R7 w - - 0 1",
            chess.WHITE,
            ["f6f7", "a1h1"],
            ["h8h7"],
            chess.Termination.CHECKMATE,
            id="mate",
        ),
        pytest.param(
            "k7/8/8/8/8/8/5q2/7K b - - 0 1",
            chess.BLACK,
            ["a8b8"],
            [],
            chess.Termination.STALEMATE,
            id="stalemate on a flipped board",
        ),
        pytest.param(
            "6k1/Pp3ppp/8/8/8/8/8/4K2R w K - 0 1",
            chess.WHITE,
            ["e1g1", "a7a8q"],
            ["b7b6"],
            chess.Termination.CHECKMATE,
            id="castling and promotion",
        ),
        pytest.param(
            "4k3/8/8/8/2p5/8/1PK5/8 b - - 0 1",
            chess.BLACK,
            ["e8e7", "c4b3"],
            ["b2b4", "c2b3"],
            chess.Termination.INSUFFICIENT_MATERIAL,
            id="en passant",
        ),
        pytest.param(
            chess.STARTING_FEN,
            chess.WHITE,
            ["g1f3", "f3g1", "g1f3", "f3g1"],
            ["g8f6", "f6g8", "g8f6", "f6g8"],
            chess.Termination.THREEFOLD_REPETITION,
            id="repetition",
        ),
    ],
)
def test_special_cases_on_the_real_page(
    recognizer: BoardRecognizer,
    fen: str,
    color: chess.Color,
    mine: list[str],
    theirs: list[str],
    termination: chess.Termination,
) -> None:
    agent, game = play(recognizer, chess.Board(fen), mine, theirs, color)
    assert agent.tracker.board.move_stack == game.board.move_stack
    outcome = game_outcome(game.board)
    assert outcome is not None
    assert outcome.termination is termination


@pytest.mark.parametrize("piece", ["n", "r", "b"])
@pytest.mark.parametrize("theme", ["blue", "green"])
def test_underpromotion_by_black(recognizer: BoardRecognizer, piece: str, theme: str) -> None:
    start = chess.Board("k7/8/8/8/8/8/K6p/8 b - - 0 1")
    # The opponent never answers, so the agent is stopped after its move.
    game = LocalGame()
    game.new(board=start)
    reader = VisionReader(recognizer, flipped=True)
    move = chess.Move.from_uci(f"h2h1{piece}")
    with (
        BackgroundServer(create_app(game)) as server,
        LocalBoardAdapter(server.url, reader, color=chess.BLACK, theme=theme) as adapter,
    ):
        agent = Agent(adapter, reader, Listed([]), elo=1500, start=start)
        agent._sync.update()
        agent._play(move)
    assert game.board.peek() == move
