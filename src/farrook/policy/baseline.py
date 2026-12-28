"""The baseline player: sample a move from Maia-3, with Stockfish only measuring its cost."""

import random
import time
from dataclasses import dataclass
from typing import Protocol

import chess

from farrook.engine import MaiaModel, StockfishEvaluator

# Moves below this probability are played (rarely) but not listed among the candidates.
MIN_LISTED_PROBABILITY = 0.001


@dataclass(frozen=True)
class Candidate:
    """A move with its Maia-3 probability and its win-percentage loss, if measured."""

    move: chess.Move
    probability: float
    loss: float | None


@dataclass(frozen=True)
class Decision:
    """The chosen move and everything needed to explain it."""

    move: chess.Move
    candidates: tuple[Candidate, ...]
    seconds: float


class Player(Protocol):
    """Chooses moves for one side."""

    def choose(self, board: chess.Board) -> Decision:
        """Choose a move in a position that has at least one legal move."""
        ...


class MaiaPlayer:
    """Plays like an average human of the given rating."""

    def __init__(
        self,
        model: MaiaModel,
        *,
        elo: int,
        oppo_elo: int,
        rng: random.Random,
        judge: StockfishEvaluator | None = None,
    ) -> None:
        self._model = model
        self._elo = elo
        self._oppo_elo = oppo_elo
        self._rng = rng
        self._judge = judge

    def choose(self, board: chess.Board) -> Decision:
        """Sample a move in proportion to its Maia-3 probability."""
        start = time.perf_counter()
        policy = self._model.probabilities(board, self._elo, self._oppo_elo)
        move = self._rng.choices(list(policy), weights=list(policy.values()))[0]
        listed = [m for m, p in policy.items() if p >= MIN_LISTED_PROBABILITY or m == move]
        losses = self._judge.evaluate(board, listed) if self._judge else {}
        candidates = tuple(
            Candidate(m, policy[m], losses[m].loss if m in losses else None) for m in listed
        )
        return Decision(move, candidates, time.perf_counter() - start)
