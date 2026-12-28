"""Run batches of self-play games through the same capture-decide-play-verify loop as real play."""

import csv
import multiprocessing
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.pgn

from farrook.adapters import BoardAdapter, SelfPlayAdapter, SelfPlayTable
from farrook.engine import MaiaModel, StockfishEvaluator
from farrook.policy import Decision, MaiaPlayer, Player
from farrook.state import GameTracker, Observation, StateSyncError, Synchronizer

# Common openings, so that games differ even at low temperature. Each is played with both colours.
OPENINGS = (
    "e4 e5 Nf3 Nc6 Bb5 a6",
    "e4 e5 Nf3 Nc6 Bc4 Bc5",
    "e4 e5 Nf3 Nf6",
    "e4 e5 Nf3 Nc6 d4 exd4 Nxd4",
    "e4 e5 f4 exf4",
    "e4 e5 Nc3 Nf6",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3",
    "e4 c5 Nf3 Nc6 Bb5",
    "e4 c5 Nc3 Nc6 g3",
    "e4 c5 c3 Nf6",
    "e4 e6 d4 d5 Nc3",
    "e4 e6 d4 d5 e5 c5",
    "e4 c6 d4 d5 e5 Bf5",
    "e4 c6 d4 d5 exd5 cxd5",
    "e4 d5 exd5 Qxd5 Nc3",
    "e4 d6 d4 Nf6 Nc3 g6",
    "d4 d5 c4 e6 Nc3 Nf6",
    "d4 d5 c4 c6 Nf3 Nf6",
    "d4 d5 c4 dxc4",
    "d4 d5 Bf4 Nf6 e3",
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6",
    "d4 Nf6 c4 e6 Nc3 Bb4",
    "d4 Nf6 c4 e6 Nf3 b6",
    "d4 f5 g3 Nf6",
    "c4 e5 Nc3 Nf6",
    "c4 c5 Nf3 Nf6",
    "Nf3 d5 g3 Nf6 Bg2",
    "b3 e5 Bb2 Nc6",
)


@dataclass(frozen=True)
class SelfPlayConfig:
    """Settings of a batch. Side A plays White in even games and Black in odd ones."""

    games: int = 100
    elo_a: int = 1500
    elo_b: int = 1500
    model: str = "maia3-5m"
    nodes: int = 100_000
    seed: int = 1
    workers: int = 4


@dataclass
class GameRecord:
    """A finished game with its decisions."""

    index: int
    pgn: str
    result: str
    termination: str
    plies: int
    rows: list[dict[str, object]]
    engine_restarts: int = 0


@dataclass
class Summary:
    """Totals of a batch."""

    games: int = 0
    plies: int = 0
    engine_restarts: int = 0
    results: Counter[str] = field(default_factory=Counter)
    terminations: Counter[str] = field(default_factory=Counter)


class Seat:
    """An agent at the board: reads it, decides, moves and checks that the move was made."""

    def __init__(
        self, adapter: BoardAdapter[Observation], player: Player, start: chess.Board
    ) -> None:
        self._adapter = adapter
        self._player = player
        self.tracker = GameTracker(start)
        self._sync = Synchronizer(self.tracker, adapter.capture, interval=0)

    def take_turn(self) -> tuple[chess.Board, Decision]:
        """Play one move and return the position it was chosen in, with the decision."""
        self._sync.update()
        before = self.tracker.board
        decision = self._player.choose(before)
        self._adapter.play(decision.move)
        made = self._sync.update(max_plies=1)
        if made != [decision.move]:
            raise StateSyncError(f"Move {decision.move.uci()} was not confirmed on the board.")
        return before, decision


def opening_board(line: str) -> chess.Board:
    """Return the position after an opening line in SAN."""
    board = chess.Board()
    for san in line.split():
        board.push_san(san)
    return board


def play_game(
    index: int, config: SelfPlayConfig, model: MaiaModel, judge: StockfishEvaluator | None
) -> GameRecord:
    """Play one game. The result depends only on the index and the configuration."""
    rng = random.Random(f"{config.seed}:{index}")
    start = opening_board(OPENINGS[index // 2 % len(OPENINGS)])
    white, black = config.elo_a, config.elo_b
    if index % 2:
        white, black = black, white
    elos = {chess.WHITE: white, chess.BLACK: black}
    table = SelfPlayTable(start)
    seats = {
        color: Seat(
            SelfPlayAdapter(table, color),
            MaiaPlayer(model, elo=elos[color], oppo_elo=elos[not color], rng=rng, judge=judge),
            start,
        )
        for color in chess.COLORS
    }
    restarts = judge.restarts if judge else 0
    rows: list[dict[str, object]] = []
    while (outcome := table.outcome()) is None:
        color = table.board.turn
        before, decision = seats[color].take_turn()
        for candidate in decision.candidates:
            rows.append(
                {
                    "game": index,
                    "ply": before.ply() + 1,
                    "side": chess.COLOR_NAMES[color],
                    "elo": elos[color],
                    "move": candidate.move.uci(),
                    "probability": f"{candidate.probability:.5f}",
                    "loss": "" if candidate.loss is None else f"{candidate.loss:.3f}",
                    "chosen": int(candidate.move == decision.move),
                    "seconds": f"{decision.seconds:.3f}",
                }
            )
    termination = outcome.termination.name.lower()
    game = chess.pgn.Game.from_board(table.board)
    game.headers["Event"] = "FarRook self-play"
    game.headers["Site"] = "local"
    game.headers["Round"] = str(index + 1)
    game.headers["White"] = f"FarRook {config.model} ({white})"
    game.headers["Black"] = f"FarRook {config.model} ({black})"
    game.headers["Result"] = outcome.result()
    game.headers["Termination"] = termination
    return GameRecord(
        index=index,
        pgn=str(game),
        result=outcome.result(),
        termination=termination,
        plies=len(table.board.move_stack),
        rows=rows,
        engine_restarts=(judge.restarts - restarts) if judge else 0,
    )


_worker: tuple[SelfPlayConfig, MaiaModel, StockfishEvaluator | None] | None = None


def _start_worker(config: SelfPlayConfig) -> None:
    global _worker
    import torch

    # One thread per process: small models gain nothing from more, and workers would compete.
    torch.set_num_threads(1)
    judge = StockfishEvaluator(nodes=config.nodes) if config.nodes else None
    _worker = (config, MaiaModel(config.model), judge)


def _play_in_worker(index: int) -> GameRecord:
    if _worker is None:
        raise RuntimeError("The worker was not initialised.")
    config, model, judge = _worker
    return play_game(index, config, model, judge)


def play_games(config: SelfPlayConfig) -> Iterator[GameRecord]:
    """Play a batch in parallel processes and yield the games in order."""
    context = multiprocessing.get_context("spawn")
    with context.Pool(config.workers, _start_worker, (config,)) as pool:
        yield from pool.imap(_play_in_worker, range(config.games))


def run_batch(config: SelfPlayConfig, out: Path) -> Iterator[tuple[GameRecord, Summary]]:
    """Play a batch, saving ``games.pgn`` and ``moves.csv``, and yield progress after each game."""
    out.mkdir(parents=True, exist_ok=False)
    summary = Summary()
    with (
        (out / "games.pgn").open("w", encoding="utf-8") as pgn_file,
        (out / "moves.csv").open("w", encoding="utf-8", newline="") as csv_file,
    ):
        writer: csv.DictWriter[str] | None = None
        for record in play_games(config):
            print(record.pgn, end="\n\n", file=pgn_file, flush=True)
            if writer is None and record.rows:
                writer = csv.DictWriter(csv_file, list(record.rows[0]))
                writer.writeheader()
            if writer is not None:
                writer.writerows(record.rows)
            csv_file.flush()
            summary.games += 1
            summary.plies += record.plies
            summary.engine_restarts += record.engine_restarts
            summary.results[record.result] += 1
            summary.terminations[record.termination] += 1
            yield record, summary
