"""Accept or send challenges on Lichess and play them, one game at a time."""

import contextlib
import csv
import random
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import chess
import chess.pgn
import cv2

from farrook.adapters.lichess import FeedClock, GameFeed, LichessAdapter
from farrook.adapters.lichess_api import Event, LichessClient, LichessError, UncertainRequestError
from farrook.adapters.screen import LichessWindow, ScreenError
from farrook.agent import Agent, AgentStoppedError, Control, Status, VisionReader
from farrook.engine import MaiaModel, StockfishEvaluator
from farrook.engine.maia import MAX_ELO, MIN_ELO
from farrook.gamelog import GameLog, decision_rows
from farrook.policy import AgentSettings, build_player
from farrook.state import StateSyncError
from farrook.timing import TimingModel
from farrook.vision import BoardRecognizer
from farrook.vision.themes import Image

SOURCE = "https://github.com/ubica1/FarRook.ai"
# The stage in which the user has to open the page named in the message.
OPEN_PAGE = "open the game page"
# After a lost connection the game goes on while the clock allows it.
MOVE_ATTEMPTS = 20
GREETING = (
    "Hi! I am FarRook, a chess program, not a person. My moves come from the Maia-3 network and "
    "are checked by Stockfish. Good luck!"
)
PROFILE = (
    "FarRook.ai is an autonomous chess program (BOT). It picks human-like moves with the Maia-3 "
    f"neural network and checks them with Stockfish. Source code: {SOURCE}"
)


@dataclass(frozen=True)
class BotConfig:
    """Which games to accept and how to play them."""

    settings: AgentSettings
    model: str = "maia3-5m"
    nodes: int = 100_000
    seed: int = 1
    rated: bool = False
    max_games: int | None = None
    # Limits in seconds. Looking at the page takes time, so bullet is not accepted.
    min_base: int = 120
    max_base: int = 1800
    max_increment: int = 30
    # A BOT account to challenge. Challenges from others are then ignored.
    opponent: str | None = None
    base: int = 300
    increment: int = 3
    color: str = "random"
    # The program opens the game page itself, so no page has to be on the screen before a game.
    opens_page: bool = False

    def __post_init__(self) -> None:
        if self.opponent is None:
            return
        if self.rated:
            raise ValueError("FarRook sends only casual challenges.")
        if not (self.min_base <= self.base <= self.max_base and self.base % 60 == 0):
            raise ValueError(
                f"The clock must be {self.min_base // 60}-{self.max_base // 60} whole minutes."
            )
        if not 0 <= self.increment <= self.max_increment:
            raise ValueError(f"The increment must be 0-{self.max_increment} seconds.")


@dataclass(frozen=True)
class BotResult:
    """One finished game, for the rating estimate and the vision statistics."""

    game: str
    color: str
    opponent: str
    opponent_title: str
    opponent_rating: int | None
    rated: bool
    score: float | None
    status: str
    plies: int
    recoveries: int
    retries: int
    error: str = ""


def decline_reason(challenge: Event, config: BotConfig, *, busy: bool) -> str | None:
    """Return why a challenge is declined, in the words of the API, or None to accept it."""
    if challenge.get("variant", {}).get("key") != "standard":
        return "standard"
    control = challenge.get("timeControl", {})
    if control.get("type") != "clock":
        return "timeControl"
    if control["limit"] < config.min_base:
        return "tooFast"
    if control["limit"] > config.max_base or control["increment"] > config.max_increment:
        return "tooSlow"
    if challenge.get("rated") and not config.rated:
        return "casual"
    return "later" if busy else None


def natural_outcome(board: chess.Board) -> chess.Outcome | None:
    """Return only the endings that Lichess applies by itself; other draws must be claimed."""
    return board.outcome()


class Timeline:
    """Records how far the page lags behind the API, and a picture of every misread board."""

    def __init__(self, path: Path, feed: GameFeed, capture: Callable[[], Image]) -> None:
        self._path = path
        self._feed = feed
        self._capture = capture
        self._last: tuple[str, int] | None = None

    def __enter__(self) -> Self:
        self._file = self._path.open("w", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["ply", "stage", "lag", "clock", "message"])
        return self

    def __exit__(self, *_: object) -> None:
        self._file.close()

    def add(self, status: Status) -> None:
        """Write the first report of each stage in a position."""
        ply = status.board.ply()
        if (status.stage, ply) == self._last or status.stage == "waiting":
            return
        self._last = (status.stage, ply)
        # The lag is meaningful only when the page has just shown the opponent's move.
        seen = status.stage == "thinking" and self._feed.board.ply() == ply
        lag = f"{self._feed.seconds_since_move():.3f}" if seen else ""
        clock = f"{self._feed.seconds_left():.1f}"
        self._writer.writerow([ply, status.stage, lag, clock, status.message])
        self._file.flush()
        if status.stage == "recovered":
            cv2.imwrite(str(self._path.with_name(f"{self._path.stem}-{ply}.png")), self._capture())


class LichessBot:
    """Listens for challenges, or sends them, and plays each game in its own thread."""

    def __init__(
        self,
        client: LichessClient,
        config: BotConfig,
        out: Path,
        *,
        control: Control | None = None,
        on_status: Callable[[Status], None] = lambda _: None,
        on_result: Callable[[BotResult], None] = lambda _: None,
        play: Callable[[str], BotResult] | None = None,
    ) -> None:
        self._client = client
        self._config = config
        self._control = control or Control()
        self._on_status = on_status
        self._on_result = on_result
        self._play = play or self._play_game
        self._out = out
        self._game: threading.Thread | None = None
        self._accepted: tuple[str, float] | None = None
        self._played: set[str] = set()
        self._failure: Exception | None = None

    def run(self) -> None:
        """Check the account, then play until the limit is reached or Stop is pressed."""
        self._name = self._client.require_bot()
        opponent = self._config.opponent
        if opponent and self._client.title(opponent) != "BOT":
            raise LichessError(f"{opponent} is not a BOT account. FarRook challenges only bots.")
        if self._play == self._play_game:
            LichessWindow().require(opened=not self._config.opens_page)
        self._log = GameLog(self._out)
        if self._play == self._play_game:
            # Loaded before the first challenge, so that no game waits for it.
            self._model = MaiaModel(self._config.model)
            self._judge = StockfishEvaluator(nodes=self._config.nodes)
            self._recognizer = BoardRecognizer()
        failures = 0
        try:
            if opponent:
                self._challenge(opponent)
            while not opponent and not self._finished():
                for event in self._client.events():
                    failures = 0
                    self._control.check()
                    self._handle(event)
                    if self._finished():
                        break
                else:
                    failures += 1
                    self._control.sleep(min(60.0, 2.0**failures))
        except AgentStoppedError:
            pass
        except KeyboardInterrupt:
            self._control.stop()
            raise
        finally:
            if self._game:
                self._game.join(timeout=120)
            self._log.close()
            if hasattr(self, "_judge"):
                self._judge.close()
        if self._failure:
            raise self._failure

    def _challenge(self, opponent: str) -> None:
        """Play the wanted number of games against one bot, one after another."""
        config = self._config
        for _ in range(config.max_games or 1):
            self._control.check()
            game = self._client.challenge(
                opponent, limit=config.base, increment=config.increment, color=config.color
            )
            self._start(game)
            assert self._game
            self._game.join()
            if self._failure:
                return

    def _start(self, game: str) -> None:
        self._played.add(game)
        self._game = threading.Thread(target=self._run_game, args=(game,), name=f"game-{game}")
        self._game.start()

    def _finished(self) -> bool:
        if self._failure:
            return True
        limit = self._config.max_games
        reached = limit is not None and len(self._played) >= limit
        if reached and self._game:
            # Nothing more will be accepted, so just wait for the last game.
            self._game.join()
        return reached

    def _busy(self) -> bool:
        if self._game and self._game.is_alive():
            return True
        # An accepted challenge that never became a game must not block the bot for ever.
        return self._accepted is not None and time.monotonic() - self._accepted[1] < 60

    def _handle(self, event: Event) -> None:
        kind = event.get("type")
        if kind == "challenge":
            self._answer(event["challenge"])
        elif kind == "gameStart":
            game = str(event["game"]["gameId"])
            if game in self._played or (self._game and self._game.is_alive()):
                return
            self._accepted = None
            self._start(game)

    def _answer(self, challenge: Event) -> None:
        if str(challenge["challenger"]["id"]).lower() == self._name.lower():
            return
        reason = decline_reason(challenge, self._config, busy=self._busy())
        try:
            if reason is None and self._play == self._play_game:
                try:
                    LichessWindow().require(opened=not self._config.opens_page)
                except ScreenError:
                    reason = "later"
            if reason:
                self._client.decline(challenge["id"], reason)
            else:
                self._client.accept(challenge["id"])
                self._accepted = (str(challenge["id"]), time.monotonic())
        except LichessError:
            # The challenge was withdrawn or has expired.
            pass

    def _run_game(self, game: str) -> None:
        try:
            result = self._play(game)
        except AgentStoppedError:
            self._leave(game)
            return
        except Exception as error:
            self._leave(game)
            self._failure = error
            return
        with (self._out / "results.csv").open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, list(asdict(result)))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(asdict(result))
        self._on_result(result)

    def _leave(self, game: str) -> None:
        """End a game that cannot be continued, so that the opponent does not have to wait."""
        try:
            self._client.abort(game)
        except LichessError:
            with contextlib.suppress(LichessError):
                self._client.resign(game)

    def _play_game(self, game: str) -> BotResult:
        config = self._config
        number = len(self._played)
        with GameFeed(self._client, game, self._name) as feed:
            if feed.start == chess.Board() and feed.board.ply() < 2:
                for room in ("player", "spectator"):
                    try:
                        self._client.chat(game, room, GREETING)
                    except (LichessError, UncertainRequestError):
                        break
            rating = feed.opponent_rating or config.settings.elo
            player = build_player(
                config.settings,
                model=self._model,
                judge=self._judge,
                oppo_elo=max(MIN_ELO, min(MAX_ELO, rating)),
                rng=random.Random(f"{config.seed}:{game}"),
            )
            reader = VisionReader(self._recognizer, flipped=feed.color == chess.BLACK)
            error = ""
            window = LichessWindow(self._name, feed.opponent)
            adapter = LichessAdapter(self._client, feed, window, sleep=self._control.sleep)
            self._on_status(Status(OPEN_PAGE, feed.board, feed.color, message=adapter.url))
            adapter.wait_until_shown(reader)
            with Timeline(self._out / f"timeline-{game}.csv", feed, adapter.capture) as timeline:

                def on_status(status: Status) -> None:
                    timeline.add(status)
                    self._on_status(status)

                agent = Agent(
                    adapter,
                    reader,
                    player,
                    elo=config.settings.elo,
                    timing=TimingModel.load(),
                    clock=FeedClock(feed),
                    rng=random.Random(f"{config.seed}:{game}:time"),
                    start=feed.board,
                    control=self._control,
                    on_status=on_status,
                    on_decision=lambda board, decision, think: self._log.add_rows(
                        decision_rows(number, board, decision, elo=config.settings.elo, think=think)
                    ),
                    outcome=natural_outcome,
                    reference=lambda: feed.board,
                    max_attempts=MOVE_ATTEMPTS,
                )
                try:
                    agent.run()
                except StateSyncError as problem:
                    error = str(problem)
                    if not feed.over:
                        self._client.resign(game)
            feed.wait_for_ply(10**6, 10)
            self._log.add_game(str(self._record(feed)))
            return BotResult(
                game=game,
                color=chess.COLOR_NAMES[feed.color],
                opponent=feed.opponent,
                opponent_title=feed.opponent_title,
                opponent_rating=feed.opponent_rating,
                rated=feed.rated,
                score=self._score(feed),
                status=feed.status,
                plies=feed.board.ply(),
                recoveries=agent.recoveries,
                retries=agent.retries,
                error=error,
            )

    @staticmethod
    def _score(feed: GameFeed) -> float | None:
        if feed.status in ("aborted", "noStart", "created", "started"):
            return None
        if feed.winner is None:
            return 0.5
        return float((feed.winner == "white") == (feed.color == chess.WHITE))

    def _record(self, feed: GameFeed) -> chess.pgn.Game:
        record = chess.pgn.Game.from_board(feed.board)
        names = [self._name, feed.opponent]
        record.headers["Event"] = "Lichess"
        record.headers["Site"] = f"https://lichess.org/{feed.game}"
        record.headers["White"], record.headers["Black"] = names if feed.color else names[::-1]
        record.headers["Result"] = (
            {"white": "1-0", "black": "0-1"}.get(feed.winner or "", "1/2-1/2")
            if self._score(feed) is not None
            else "*"
        )
        record.headers["Termination"] = feed.status
        return record
