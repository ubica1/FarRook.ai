"""Tests for the thinking-time model."""

import random
import statistics
from dataclasses import replace

import chess
import pytest

from farrook.timing import RandomPauses, TimingContext, TimingModel

QUIET = TimingContext(
    clock=150,
    base=180,
    increment=0,
    ply=30,
    elo=1500,
    entropy=2.0,
    top_probability=0.3,
    move_probability=0.2,
    legal_moves=35,
    recapture=False,
    in_check=False,
    pieces=24,
    opponent_spent=4,
    own_spent=4,
)


def median(context: TimingContext) -> float:
    model, rng = TimingModel.load(), random.Random(0)
    return statistics.median(model.sample(context, rng) for _ in range(2000))


def test_obvious_moves_are_faster_than_hard_ones() -> None:
    obvious = replace(
        QUIET, entropy=0.1, top_probability=0.98, move_probability=0.98, legal_moves=5
    )
    assert median(obvious) < median(QUIET)


def test_little_time_means_faster_moves() -> None:
    assert median(replace(QUIET, clock=8)) < median(QUIET)


@pytest.mark.parametrize("clock", [0.5, 3, 10, 60, 180])
def test_the_clock_is_never_burned(clock: float) -> None:
    rng = random.Random(1)
    for source in (TimingModel.load(), RandomPauses()):
        times = [source.sample(replace(QUIET, clock=clock), rng) for _ in range(500)]
        assert min(times) >= 0
        assert max(times) <= clock / 4


def test_seed_gives_the_same_time() -> None:
    model = TimingModel.load()
    assert model.sample(QUIET, random.Random(5)) == model.sample(QUIET, random.Random(5))


def test_context_is_read_from_the_position() -> None:
    board = chess.Board()
    for san in ["e4", "d5", "exd5"]:
        board.push_san(san)
    move = board.parse_san("Qxd5")
    other = board.parse_san("Nf6")
    context = TimingContext.from_position(
        board, {move: 0.75, other: 0.25}, move, clock=100, base=180, increment=2, elo=1500
    )
    assert context.recapture
    assert context.move_probability == 0.75
    assert context.entropy == pytest.approx(0.562, abs=0.001)
    assert context.pieces == 31
