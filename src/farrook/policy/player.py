"""The agent's decision for one move."""

import random
import time
from dataclasses import dataclass
from typing import Protocol

import chess

from farrook.engine import MaiaModel, StockfishEvaluator
from farrook.policy.calibration import resolve_beta
from farrook.policy.selection import move_weights, pick
from farrook.policy.settings import AgentSettings, load_style_model
from farrook.policy.style import StyleModel, move_features

# Less likely moves are not evaluated by Stockfish. They remain possible only when the choice does
# not depend on Stockfish or style, that is, for a plain Maia-3 player.
MIN_PROBABILITY = 0.001
# Multiplier of the style score at style_strength = 1.
MAX_STYLE_LAMBDA = 1.0
# A sacrifice counts as style only if it is sound: it fades out as the loss reaches this value.
SOUND_SACRIFICE_LOSS = 15.0


@dataclass(frozen=True)
class Candidate:
    """A considered move with every number that led to the decision."""

    move: chess.Move
    probability: float
    loss: float | None
    style: float | None
    weight: float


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


class AgentPlayer:
    """Plays like a human of a given rating, adjusted for accuracy and style."""

    def __init__(
        self,
        settings: AgentSettings,
        *,
        model: MaiaModel,
        judge: StockfishEvaluator | None,
        style_model: StyleModel,
        beta: float,
        oppo_elo: int,
        rng: random.Random,
    ) -> None:
        self.settings = settings
        self._model = model
        self._judge = judge
        self._style_model = style_model
        self._beta = beta
        self._lambda = MAX_STYLE_LAMBDA * settings.style_strength if settings.style else 0.0
        self._oppo_elo = oppo_elo
        self._rng = rng
        self._plain = not (beta or self._lambda or settings.max_loss < 100)
        if not self._plain and judge is None:
            raise ValueError("Accuracy, style and max_loss need Stockfish.")

    def choose(self, board: chess.Board) -> Decision:
        """Weigh the likely human moves and pick one at random by weight."""
        start = time.perf_counter()
        policy = self._model.probabilities(board, self.settings.elo, self._oppo_elo)
        if not self._plain:
            likely = {m: p for m, p in policy.items() if p >= MIN_PROBABILITY}
            policy = likely or policy
        listed = [m for m, p in policy.items() if p >= MIN_PROBABILITY] or list(policy)
        losses = (
            {m: e.loss for m, e in self._judge.evaluate(board, listed).items()}
            if self._judge
            else None
        )
        styles = self._styles(board, listed, losses or {}) if self._lambda else None
        weights = move_weights(
            policy,
            losses=None if self._plain else losses,
            styles=styles,
            beta=self._beta,
            style_lambda=self._lambda,
            temperature=self.settings.temperature,
            max_loss=self.settings.max_loss,
        )
        move = pick(weights, self._rng)
        if move not in listed:
            listed.append(move)
        candidates = tuple(
            Candidate(
                m,
                policy[m],
                losses.get(m) if losses else None,
                styles[m] if styles else None,
                weights[m],
            )
            for m in listed
        )
        return Decision(move, candidates, time.perf_counter() - start)

    def _styles(
        self, board: chess.Board, moves: list[chess.Move], losses: dict[chess.Move, float]
    ) -> dict[chess.Move, float]:
        scores = {}
        for move, raw in move_features(board, moves).items():
            raw["sacrifice"] *= max(0.0, 1.0 - losses[move] / SOUND_SACRIFICE_LOSS)
            scores[move] = self._style_model.score(raw, self.settings.style)
        return scores


class StockfishPlayer:
    """The MaxStrength preset: plays Stockfish's own choice."""

    def __init__(self, judge: StockfishEvaluator) -> None:
        self._judge = judge

    def choose(self, board: chess.Board) -> Decision:
        """Return the best move found within the node budget."""
        start = time.perf_counter()
        move = self._judge.best_move(board)
        return Decision(move, (), time.perf_counter() - start)


def build_player(
    settings: AgentSettings,
    *,
    model: MaiaModel,
    judge: StockfishEvaluator | None,
    oppo_elo: int,
    rng: random.Random,
    beta: float | None = None,
) -> Player:
    """Create the player described by the settings. ``beta`` overrides the calibration."""
    if settings.engine == "stockfish":
        if judge is None:
            raise ValueError("The Stockfish player needs Stockfish.")
        return StockfishPlayer(judge)
    return AgentPlayer(
        settings,
        model=model,
        judge=judge,
        style_model=load_style_model(),
        beta=resolve_beta(settings, model.name) if beta is None else beta,
        oppo_elo=oppo_elo,
        rng=rng,
    )
