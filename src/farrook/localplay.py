"""Games on the local web board: the full loop from a screenshot to a verified move."""

import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import chess
import chess.pgn

from farrook.adapters.local import LocalBoardAdapter
from farrook.adapters.local_server import BackgroundServer, LocalGame, Opponent, create_app
from farrook.agent import Agent, Clock, Control, Status, VisionReader
from farrook.engine import MaiaModel, StockfishEvaluator
from farrook.gamelog import GameLog, decision_rows
from farrook.policy import AgentSettings, Decision, build_player
from farrook.state import StateSyncError, game_outcome
from farrook.timing import TimingModel
from farrook.vision import BoardRecognizer

THEMES = ("brown", "blue", "green", "purple")


@dataclass(frozen=True)
class LocalPlayConfig:
    """Settings of a series. The agent changes colour after every game."""

    settings: AgentSettings
    # None: a person plays against the agent in a browser.
    opponent: AgentSettings | None
    games: int = 1
    color: chess.Color = chess.WHITE
    model: str = "maia3-5m"
    nodes: int = 100_000
    seed: int = 1
    # 1 means human-like thinking time, 0 means no waiting.
    pace: float = 1.0
    clock: tuple[float, float] = (300.0, 3.0)
    theme: str | None = None
    port: int = 0
    headless: bool = True


@dataclass(frozen=True)
class LocalResult:
    """A game as the agent saw it, compared with the server's record."""

    number: int
    color: chess.Color
    result: str
    termination: str
    plies: int
    retries: int
    seconds: float
    matches_server: bool
    error: str = ""


def play_local(
    config: LocalPlayConfig,
    out: Path,
    *,
    control: Control | None = None,
    on_status: Callable[[Status], None] = lambda _: None,
    on_ready: Callable[[str], None] = lambda _: None,
) -> Iterator[LocalResult]:
    """Play a series and yield each result. ``on_ready`` receives the address of the board."""
    model = MaiaModel(config.model)
    recognizer = BoardRecognizer()
    game = LocalGame()
    with (
        GameLog(out) as log,
        StockfishEvaluator(nodes=config.nodes) as judge,
        # The opponent thinks in another thread, so it needs its own engine.
        StockfishEvaluator(nodes=config.nodes) as other_judge,
        BackgroundServer(create_app(game), config.port) as server,
    ):
        on_ready(server.url)
        for number in range(config.games):
            color = config.color if number % 2 == 0 else not config.color
            rng = random.Random(f"{config.seed}:{number}")
            opponent = _opponent(config, model, other_judge, random.Random(rng.random()))
            game.new(opponent=opponent, opponent_color=not color)
            player = build_player(
                config.settings,
                model=model,
                judge=judge,
                oppo_elo=config.opponent.elo if config.opponent else config.settings.elo,
                rng=rng,
            )
            reader = VisionReader(recognizer, flipped=color == chess.BLACK)
            started = time.perf_counter()
            error = ""
            theme = config.theme or THEMES[number % len(THEMES)]
            with LocalBoardAdapter(
                server.url, reader, color=color, theme=theme, headless=config.headless
            ) as adapter:
                agent = Agent(
                    adapter,
                    reader,
                    player,
                    elo=config.settings.elo,
                    timing=TimingModel.load(),
                    clock=Clock(*config.clock),
                    rng=random.Random(f"{config.seed}:{number}:time"),
                    control=control,
                    on_status=on_status,
                    on_decision=partial(_log_decision, log, number, config.settings.elo),
                    pace=config.pace,
                )
                try:
                    agent.run()
                except StateSyncError as problem:
                    error = str(problem)
            truth = game.board
            outcome = game_outcome(truth)
            names = ["FarRook", "Human" if config.opponent is None else "FarRook opponent"]
            record = chess.pgn.Game.from_board(truth)
            record.headers["Event"] = "FarRook local board"
            record.headers["Site"] = "local"
            record.headers["Round"] = str(number + 1)
            record.headers["White"], record.headers["Black"] = names if color else names[::-1]
            record.headers["Result"] = outcome.result() if outcome else "*"
            log.add_game(str(record))
            yield LocalResult(
                number=number,
                color=color,
                result=outcome.result() if outcome else "*",
                termination=outcome.termination.name.lower() if outcome else "unfinished",
                plies=truth.ply(),
                retries=agent.retries,
                seconds=time.perf_counter() - started,
                matches_server=agent.tracker.board.move_stack == truth.move_stack,
                error=error,
            )


def _log_decision(
    log: GameLog, number: int, elo: int, board: chess.Board, decision: Decision, think: float
) -> None:
    log.add_rows(decision_rows(number, board, decision, elo=elo, think=think))


def _opponent(
    config: LocalPlayConfig, model: MaiaModel, judge: StockfishEvaluator, rng: random.Random
) -> Opponent | None:
    if config.opponent is None:
        return None
    player = build_player(
        config.opponent, model=model, judge=judge, oppo_elo=config.settings.elo, rng=rng
    )
    return lambda board: player.choose(board).move
