"""LichessBot: see the game page, move through the Bot API."""

import contextlib
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import Self

import chess
import cv2
import numpy as np
from playwright.sync_api import Browser, Playwright, sync_playwright

from farrook.adapters.base import MoveRejectedError
from farrook.adapters.lichess_api import (
    BASE_URL,
    Event,
    LichessClient,
    LichessError,
    UncertainRequestError,
)
from farrook.vision.themes import Image

_RUNNING = ("created", "started")


class GameFeed:
    """The game as reported by the API: the reference for vision and the way to recover."""

    def __init__(self, client: LichessClient, game: str, me: str) -> None:
        self.game = game
        self.color: chess.Color = chess.WHITE
        self.opponent = ""
        self.opponent_rating: int | None = None
        self.opponent_title = ""
        self.rated = False
        self.initial = 0.0
        self.increment = 0.0
        self.status = "created"
        self.winner: str | None = None
        self.start = chess.Board()
        self._client = client
        self._me = me.lower()
        self._board = chess.Board()
        self._clock = {chess.WHITE: 0.0, chess.BLACK: 0.0}
        self._updated = time.monotonic()
        self._changed = threading.Condition()
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._error: Exception | None = None
        self._draw_ply = -1
        self._claim: threading.Timer | None = None
        self._thread = threading.Thread(target=self._run, name=f"feed-{game}", daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        if not self._ready.wait(60) or self._error:
            self._closed.set()
            raise LichessError(f"The stream of game {self.game} did not start: {self._error}")
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._closed.set()
        if self._claim:
            self._claim.cancel()

    @property
    def over(self) -> bool:
        """Whether Lichess has ended the game."""
        return self.status not in _RUNNING

    @property
    def board(self) -> chess.Board:
        """A copy of the true position with its history."""
        with self._changed:
            return self._board.copy()

    def seconds_left(self) -> float:
        """The bot's own clock now."""
        with self._changed:
            left = self._clock[self.color]
            if self._board.turn == self.color and self._board.ply() - self.start.ply() >= 2:
                left -= time.monotonic() - self._updated
            return max(0.0, left)

    def seconds_since_move(self) -> float:
        """The time since the API reported the current position."""
        with self._changed:
            return time.monotonic() - self._updated

    def wait_for_ply(self, ply: int, timeout: float) -> bool:
        """Wait until the game has at least ``ply`` half-moves."""
        with self._changed:
            return self._changed.wait_for(lambda: self._board.ply() >= ply or self.over, timeout)

    def _run(self) -> None:
        failures = 0
        while not self._closed.is_set() and not self.over:
            try:
                for event in self._client.game_events(self.game):
                    failures = 0
                    self.handle(event)
                    if self._closed.is_set() or self.over:
                        return
            except Exception as error:
                self._error = error
                self._ready.set()
                return
            failures += 1
            self._closed.wait(min(30.0, 2.0**failures))

    def handle(self, event: Event) -> None:
        """Apply one event of the stream."""
        kind = event.get("type")
        if kind == "gameFull":
            self._describe(event)
            self._apply(event["state"])
            self._ready.set()
        elif kind == "gameState":
            self._apply(event)
        elif kind == "opponentGone":
            self._opponent_gone(event)

    def _describe(self, event: Event) -> None:
        sides = {chess.WHITE: event["white"], chess.BLACK: event["black"]}
        names = {
            color: str(side.get("id") or side.get("name", "")).lower()
            for color, side in sides.items()
        }
        if self._me not in names.values():
            raise LichessError(f"Game {self.game} belongs to other players.")
        self.color = names[chess.WHITE] == self._me
        other = sides[not self.color]
        self.opponent = str(other.get("name") or f"Stockfish level {other.get('aiLevel')}")
        self.opponent_rating = other.get("rating")
        self.opponent_title = str(other.get("title") or "")
        self.rated = bool(event.get("rated"))
        clock = event.get("clock") or {}
        self.initial = clock.get("initial", 0) / 1000
        self.increment = clock.get("increment", 0) / 1000
        fen = event.get("initialFen", "startpos")
        self.start = chess.Board() if fen == "startpos" else chess.Board(fen)

    def _apply(self, state: Event) -> None:
        board = self.start.copy()
        for uci in str(state["moves"]).split():
            # Castling may be written as "king takes rook"; push_uci accepts only legal moves.
            move = board.parse_uci(uci)
            board.push(move)
        with self._changed:
            self._board = board
            self._clock = {
                chess.WHITE: state["wtime"] / 1000,
                chess.BLACK: state["btime"] / 1000,
            }
            self._updated = time.monotonic()
            self.status = str(state["status"])
            self.winner = state.get("winner")
            self._changed.notify_all()
        # Lichess does not end a game on the third repetition by itself.
        drawn = board.is_repetition(3) or board.is_fifty_moves()
        if drawn and not self.over and self._draw_ply != board.ply():
            self._draw_ply = board.ply()
            self._ignore_refusal(lambda: self._client.draw(self.game))

    def _opponent_gone(self, event: Event) -> None:
        if self._claim:
            self._claim.cancel()
            self._claim = None
        seconds = event.get("claimWinInSeconds")
        if event.get("gone") and seconds is not None:
            self._claim = threading.Timer(
                float(seconds) + 1,
                lambda: self._ignore_refusal(lambda: self._client.claim_victory(self.game)),
            )
            self._claim.daemon = True
            self._claim.start()

    @staticmethod
    def _ignore_refusal(action: Callable[[], None]) -> None:
        with contextlib.suppress(LichessError):
            action()


class FeedClock:
    """The bot's real clock, in the form the agent expects."""

    def __init__(self, feed: GameFeed) -> None:
        self._feed = feed
        self.base = feed.initial
        self.increment = feed.increment

    @property
    def left(self) -> float:
        """Seconds left."""
        return self._feed.seconds_left()

    def spend(self, seconds: float) -> None:
        """Do nothing: Lichess keeps the time."""


class LichessAdapter:
    """Watches the public game page as an anonymous spectator and moves through the API.

    The page is never clicked, and no account is signed in to the browser.
    """

    def __init__(self, client: LichessClient, feed: GameFeed, *, headless: bool = True) -> None:
        self._client = client
        self._feed = feed
        self._headless = headless
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    def __enter__(self) -> Self:
        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(headless=self._headless)
            self._page = self._browser.new_page(viewport={"width": 1200, "height": 800})
            side = "white" if self._feed.color == chess.WHITE else "black"
            self._page.goto(f"{BASE_URL}/{self._feed.game}/{side}")
            self._page.wait_for_selector("cg-board piece", timeout=30_000)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()
        self._browser = self._playwright = None

    def capture(self) -> Image:
        """Return a screenshot of the game page as a BGR picture."""
        data = np.frombuffer(self._page.screenshot(scale="css"), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("The screenshot could not be decoded.")
        return np.asarray(image, np.uint8)

    def play(self, move: chess.Move) -> None:
        """Send a move once; after a lost connection, ask the stream whether it arrived."""
        send_move(self._client, self._feed, move)

    def is_my_turn(self) -> bool:
        """Whether the API says the bot is to move."""
        return self._feed.board.turn == self._feed.color

    def game_over(self) -> bool:
        """Whether Lichess has ended the game."""
        return self._feed.over


def send_move(
    client: LichessClient, feed: GameFeed, move: chess.Move, *, patience: float = 10.0
) -> None:
    """Send a move unless the game already contains it."""
    board = feed.board
    if feed.over:
        raise MoveRejectedError("The game is over.")
    if board.turn != feed.color:
        # An earlier attempt got through; the page is only slow to show it.
        return
    if move not in board.legal_moves:
        raise MoveRejectedError(f"Illegal move: {move.uci()}")
    try:
        client.move(feed.game, move.uci())
    except UncertainRequestError:
        if not feed.wait_for_ply(board.ply() + 1, patience):
            raise MoveRejectedError("The connection failed before the move arrived.") from None
    except LichessError as error:
        raise MoveRejectedError(str(error)) from None
