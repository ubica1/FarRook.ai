"""Post-game analysis that is deeper than, and separate from, the one used to choose moves."""

import chess
import chess.engine

from farrook.evaluation.accuracy import game_accuracy, score_to_cp
from farrook.paths import stockfish_path

# One line at this budget gets far more nodes than any candidate does during play, where the
# budget is shared by all considered moves.
DEEP_NODES = 200_000


def analyse_game(game: chess.Board, *, nodes: int = DEEP_NODES) -> list[int]:
    """Return White's centipawn score of every position, from the first one to the last."""
    replay = game.root()
    cps = []
    with chess.engine.SimpleEngine.popen_uci(str(stockfish_path().resolve())) as engine:
        engine.configure({"Threads": 1, "Hash": 64})
        for move in [None, *game.move_stack]:
            if move is not None:
                replay.push(move)
            outcome = replay.outcome()
            if outcome is not None:
                mated = outcome.winner is not None
                cps.append((1000 if outcome.winner else -1000) if mated else 0)
                continue
            limit = chess.engine.Limit(nodes=nodes, time=60)
            info = engine.analyse(replay, limit, game=game)
            cps.append(score_to_cp(info["score"].white()))
    return cps


def deep_accuracy(game: chess.Board, *, skip: int = 0) -> dict[chess.Color, float] | None:
    """Return Lichess accuracy of both sides, ignoring the first ``skip`` opening half-moves."""
    start = game.root()
    for move in game.move_stack[:skip]:
        start.push(move)
    trimmed = start.copy(stack=False)
    for move in game.move_stack[skip:]:
        trimmed.push(move)
    return game_accuracy(analyse_game(trimmed), start.turn)
