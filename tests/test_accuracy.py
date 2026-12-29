"""Conformance with the reference cases in lila's ``AccuracyPercentTest.scala``."""

import chess
import chess.engine
import pytest

from farrook.evaluation.accuracy import game_accuracy, move_accuracy, score_to_cp

CASES = [
    pytest.param([15, 15], 100, 1, 100, 1, id="two good moves"),
    pytest.param([-900, -900], 10, 5, 100, 1, id="white blunders"),
    pytest.param([15, 900], 100, 1, 10, 5, id="black blunders"),
    pytest.param([-900, 0], 10, 5, 10, 5, id="both blunder"),
    pytest.param([15] * 20, 100, 1, 100, 1, id="20 perfect moves"),
    pytest.param([15] * 20 + [-900], 50, 5, 100, 1, id="20 perfect moves and a white blunder"),
    pytest.param([15] * 21 + [900], 100, 1, 50, 5, id="21 perfect moves and a black blunder"),
    pytest.param([-50, 15] * 5, 76, 8, 76, 8, id="5 average moves"),
    pytest.param([-50, 15] * 50, 76, 8, 76, 8, id="50 average moves"),
    pytest.param([-135, 15] * 50, 54, 8, 54, 8, id="50 mediocre moves"),
    pytest.param([-435, 15] * 50, 20, 8, 20, 8, id="50 terrible moves"),
]


@pytest.mark.parametrize(("cps", "white", "white_error", "black", "black_error"), CASES)
def test_matches_lichess(
    cps: list[int], white: float, white_error: float, black: float, black_error: float
) -> None:
    result = game_accuracy([15, *cps])
    assert result is not None
    assert result[chess.WHITE] == pytest.approx(white, abs=white_error)
    assert result[chess.BLACK] == pytest.approx(black, abs=black_error)


@pytest.mark.parametrize("cps", [[], [15]])
def test_needs_a_move_from_each_side(cps: list[int]) -> None:
    assert game_accuracy([15, *cps]) is None


def test_black_may_move_first() -> None:
    result = game_accuracy([15, 900, 900], chess.BLACK)
    assert result is not None
    assert result[chess.BLACK] == pytest.approx(10, abs=5)
    assert result[chess.WHITE] == pytest.approx(100, abs=1)


def test_move_accuracy_limits() -> None:
    assert move_accuracy(50, 60) == 100
    assert move_accuracy(100, 0) == 0
    assert move_accuracy(50, 40) == pytest.approx(64.6, abs=0.1)


@pytest.mark.parametrize(
    ("score", "cp"),
    [
        (chess.engine.Cp(35), 35),
        (chess.engine.Cp(4000), 1000),
        (chess.engine.Mate(2), 1000),
        (chess.engine.Mate(-2), -1000),
        (chess.engine.MateGiven, 1000),
    ],
)
def test_mates_count_as_the_centipawn_limit(score: chess.engine.Score, cp: int) -> None:
    assert score_to_cp(score) == cp
