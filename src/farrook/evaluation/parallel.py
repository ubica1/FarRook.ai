"""Evaluate many positions with Stockfish in parallel processes."""

import multiprocessing
from collections.abc import Sequence

import chess

from farrook.engine import StockfishEvaluator

_judge: StockfishEvaluator | None = None


def _start(nodes: int) -> None:
    global _judge
    _judge = StockfishEvaluator(nodes=nodes)


def _losses(task: tuple[str, list[str]]) -> dict[str, float]:
    if _judge is None:
        raise RuntimeError("The worker was not initialised.")
    fen, moves = task
    results = _judge.evaluate(chess.Board(fen), [chess.Move.from_uci(m) for m in moves])
    return {move.uci(): result.loss for move, result in results.items()}


def losses_for(
    tasks: Sequence[tuple[chess.Board, Sequence[chess.Move]]], *, nodes: int, workers: int = 6
) -> list[dict[chess.Move, float]]:
    """Return the win-percentage loss of every listed move in every position."""
    plain = [(board.fen(), [move.uci() for move in moves]) for board, moves in tasks]
    with multiprocessing.get_context("spawn").Pool(workers, _start, (nodes,)) as pool:
        found = pool.map(_losses, plain, chunksize=8)
    return [{chess.Move.from_uci(m): loss for m, loss in item.items()} for item in found]
