"""Human games as test data: positions, clocks and server evaluations."""

import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn

from farrook.evaluation.accuracy import INITIAL_CP, score_to_cp


@dataclass(frozen=True)
class HumanMove:
    """One human decision. ``board`` keeps the full move history."""

    board: chess.Board
    move: chess.Move
    elo: int
    oppo_elo: int
    level: int
    clock: float
    oppo_clock: float
    spent: float
    base: float
    increment: float


@dataclass(frozen=True)
class HumanGame:
    """A game with its moves; ``white_cps`` is set only if Lichess analysed it."""

    level: int
    moves: list[HumanMove]
    white_cps: list[int] | None


def read_games(path: Path) -> Iterator[HumanGame]:
    """Read the sample written by ``scripts/download_games.py``."""
    with path.open(encoding="utf-8") as file:
        while (game := chess.pgn.read_game(file)) is not None:
            if not game.errors:
                yield _convert(game)


def _convert(game: chess.pgn.Game) -> HumanGame:
    headers = game.headers
    level = int(headers["Bin"])
    base, increment = (float(part) for part in headers["TimeControl"].split("+"))
    elos = {chess.WHITE: int(headers["WhiteElo"]), chess.BLACK: int(headers["BlackElo"])}
    clocks = {chess.WHITE: base, chess.BLACK: base}
    cps: list[int] | None = [INITIAL_CP]
    moves = []
    board = game.board()
    for node in game.mainline():
        color = board.turn
        after = node.clock()
        after = clocks[color] if after is None else after
        moves.append(
            HumanMove(
                board=board.copy(stack=8),
                move=node.move,
                elo=elos[color],
                oppo_elo=elos[not color],
                level=level,
                clock=clocks[color],
                oppo_clock=clocks[not color],
                spent=max(0.0, clocks[color] + increment - after),
                base=base,
                increment=increment,
            )
        )
        clocks[color] = after
        board.push(node.move)
        score = node.eval()
        if score is not None and cps is not None:
            cps.append(score_to_cp(score.white()))
        elif not board.is_game_over():
            cps = None
    return HumanGame(level, moves, cps)


def sample_moves(
    games: Iterator[HumanGame], *, per_level: int, per_game: int, seed: int
) -> list[HumanMove]:
    """Sample decisions evenly over rating levels.

    As in the Maia-3 paper, the first ten moves of each side are skipped (they are often memorised),
    and so are moves made with less than 30 seconds left.
    """
    rng = random.Random(seed)
    counts: dict[int, int] = {}
    chosen = []
    for game in games:
        have = counts.get(game.level, 0)
        if have >= per_level:
            continue
        usable = [m for m in game.moves[20:] if m.clock >= 30 and m.board.legal_moves.count() > 1]
        picked = rng.sample(usable, min(per_game, len(usable), per_level - have))
        counts[game.level] = have + len(picked)
        chosen += picked
    return chosen
