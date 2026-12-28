"""Stockfish as a judge: how much win probability each candidate move gives away."""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self, TypeVar

import chess
import chess.engine

from farrook.engine.winprob import win_percent
from farrook.paths import stockfish_path

log = logging.getLogger(__name__)
T = TypeVar("T")

_MAX_DOUBLINGS = 8


class EngineFailure(RuntimeError):
    """Stockfish kept failing after the allowed number of restarts."""


@dataclass(frozen=True)
class MoveEvaluation:
    """Score of a move from the mover's point of view, and its cost."""

    score: chess.engine.Score
    win_percent: float
    loss: float


class StockfishEvaluator:
    """Evaluates candidate moves with a fixed node budget; restarts the engine if it dies.

    The budget is doubled only when it is too small to score every candidate.

    With one thread and the hash cleared before each search, equal inputs give equal results.
    """

    def __init__(
        self,
        *,
        nodes: int = 100_000,
        hash_mb: int = 32,
        path: Path | None = None,
        max_restarts: int = 2,
        time_limit: float = 60.0,
    ) -> None:
        self.nodes = nodes
        self.restarts = 0
        self._path = path or stockfish_path()
        self._hash_mb = hash_mb
        self._max_restarts = max_restarts
        # A safety net only: searches normally stop at the node limit. python-chess waits forever
        # for a hung engine unless a time limit is given.
        self._time_limit = time_limit
        self._engine: chess.engine.SimpleEngine | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Stop the engine process."""
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def best_move(self, board: chess.Board) -> chess.Move:
        """Return Stockfish's own choice (used as the reference and by the MaxStrength preset)."""
        info = self._retry(lambda engine: self._search(engine, board, None))
        return info[0][0]

    def evaluate(
        self, board: chess.Board, candidates: Iterable[chess.Move]
    ) -> dict[chess.Move, MoveEvaluation]:
        """Evaluate candidate moves in one search, together with Stockfish's best move.

        Loss is measured in win percentage points against the best evaluated move. The result
        contains only the candidates.
        """
        moves = list(dict.fromkeys(candidates))
        illegal = [move.uci() for move in moves if move not in board.legal_moves]
        if illegal:
            raise ValueError(f"Illegal candidate moves: {', '.join(illegal)}")
        if not moves:
            return {}
        roots = list(dict.fromkeys([self.best_move(board), *moves]))
        results = dict(self._retry(lambda engine: self._search(engine, board, roots)))
        percents = {move: win_percent(score) for move, score in results.items()}
        best = max(percents.values())
        return {
            move: MoveEvaluation(results[move], percents[move], best - percents[move])
            for move in moves
        }

    def _search(
        self,
        engine: chess.engine.SimpleEngine,
        board: chess.Board,
        roots: list[chess.Move] | None,
    ) -> list[tuple[chess.Move, chess.engine.Score]]:
        expected = len(roots) if roots else 1
        nodes = self.nodes
        for _ in range(_MAX_DOUBLINGS + 1):
            limit = chess.engine.Limit(nodes=nodes, time=self._time_limit)
            # A new game object makes python-chess send "ucinewgame", which clears the hash.
            lines = engine.analyse(board, limit, multipv=expected, game=object(), root_moves=roots)
            found = [
                (line["pv"][0], line["score"].pov(board.turn))
                for line in lines
                if line.get("pv") and "score" in line
            ]
            if len(found) == expected:
                return found
            # The budget ran out before every candidate was scored. The same search would end the
            # same way, so search deeper instead of restarting the engine.
            nodes *= 2
        raise chess.engine.EngineError("Stockfish did not score every candidate.")

    def _retry(self, action: Callable[[chess.engine.SimpleEngine], T]) -> T:
        """Run an engine action, restarting the process after a crash or a hang."""
        for attempt in range(self._max_restarts + 1):
            try:
                if self._engine is None:
                    self._engine = self._start()
                return action(self._engine)
            except (chess.engine.EngineError, TimeoutError, OSError) as error:
                log.warning("Stockfish failed (attempt %d): %s", attempt + 1, type(error).__name__)
                self.restarts += 1
                self.close()
                last_error = error
        raise EngineFailure(
            f"Stockfish failed {self._max_restarts + 1} times in a row."
        ) from last_error

    def _start(self) -> chess.engine.SimpleEngine:
        engine = chess.engine.SimpleEngine.popen_uci(str(self._path.resolve()))
        try:
            engine.configure({"Threads": 1, "Hash": self._hash_mb})
        except BaseException:
            engine.close()
            raise
        return engine
