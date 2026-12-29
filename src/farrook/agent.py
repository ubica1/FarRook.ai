"""The autonomous loop: look, decide, think, move, verify."""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event
from typing import Protocol

import chess

from farrook.adapters.base import BoardAdapter, MoveRejectedError
from farrook.policy import Decision, Player
from farrook.state import GameTracker, Observation, StateSyncError, Synchronizer, game_outcome
from farrook.timing import TimingContext
from farrook.vision.recognise import BoardNotFoundError, BoardRecognizer, Recognition
from farrook.vision.themes import Image

# The orientation of the first picture must be at least this certain.
MIN_ORIENTATION = 0.95


class AgentStoppedError(RuntimeError):
    """The user pressed Stop."""


class VisionReader:
    """Turns pictures into observations and remembers where the board is."""

    def __init__(self, recognizer: BoardRecognizer, *, flipped: bool | None = None) -> None:
        self._recognizer = recognizer
        self._flipped = flipped
        self.last: Recognition | None = None

    def read(self, image: Image) -> Observation:
        """Read a picture. A missing board is an observation without confidence, not a crash."""
        try:
            seen = self._recognizer.recognise(image, flipped=self._flipped)
        except BoardNotFoundError:
            return Observation(chess.Board(None).board_fen(), 0.0)
        if seen.orientation_confidence < MIN_ORIENTATION:
            return Observation(seen.placement, 0.0)
        # A board does not turn around in the middle of a game.
        self._flipped = seen.flipped
        self.last = seen
        return Observation(seen.placement, seen.min_confidence)


class PauseSource(Protocol):
    """Decides how long to think: the timing model or random pauses."""

    def sample(self, context: TimingContext, rng: random.Random) -> float:
        """Return a time in seconds."""
        ...


class ClockSource(Protocol):
    """A chess clock: the real one, or a pretended one when the board has none."""

    base: float
    increment: float

    @property
    def left(self) -> float:
        """Seconds left."""
        ...

    def spend(self, seconds: float) -> None:
        """Record the time used for one move."""
        ...


@dataclass
class Clock:
    """The agent's thinking time in seconds; it only shapes the pace when the board has no clock."""

    base: float = 300.0
    increment: float = 3.0
    left: float = field(default=0.0)

    def __post_init__(self) -> None:
        self.left = self.left or self.base

    def spend(self, seconds: float) -> None:
        """Take the time of one move off the clock."""
        self.left = max(1.0, self.left - seconds) + self.increment


@dataclass(frozen=True)
class Status:
    """What the agent knows and does now, for the log and the web panel."""

    stage: str
    board: chess.Board
    color: chess.Color
    recognition: Recognition | None = None
    decision: Decision | None = None
    think: float | None = None
    message: str = ""


class Control:
    """Pause and Stop buttons, safe to press from another thread."""

    def __init__(self) -> None:
        self._stop = Event()
        self._running = Event()
        self._running.set()

    def pause(self) -> None:
        """Hold the agent before its next action."""
        self._running.clear()

    def resume(self) -> None:
        """Continue after a pause."""
        self._running.set()

    def stop(self) -> None:
        """End the game loop as soon as possible."""
        self._stop.set()
        self._running.set()

    @property
    def paused(self) -> bool:
        """Whether the agent is on hold."""
        return not self._running.is_set()

    def check(self) -> None:
        """Wait while paused; raise :class:`AgentStoppedError` after Stop."""
        self._running.wait()
        if self._stop.is_set():
            raise AgentStoppedError("Stopped by the user.")

    def sleep(self, seconds: float) -> None:
        """Sleep, but react to the buttons at once."""
        deadline = time.monotonic() + seconds
        while True:
            self.check()
            left = deadline - time.monotonic()
            if left <= 0:
                return
            self._stop.wait(min(left, 0.1))


def _is_behind(reference: chess.Board, board: chess.Board) -> bool:
    """Whether the reference has only the first moves of a game that ``board`` continues."""
    known = len(reference.move_stack)
    return known < len(board.move_stack) and board.move_stack[:known] == reference.move_stack


class Agent:
    """Plays one game on a board it can only see and touch."""

    def __init__(
        self,
        adapter: BoardAdapter[Image],
        reader: VisionReader,
        player: Player,
        *,
        elo: int,
        timing: PauseSource | None = None,
        clock: ClockSource | None = None,
        rng: random.Random | None = None,
        start: chess.Board | None = None,
        control: Control | None = None,
        on_status: Callable[[Status], None] = lambda _: None,
        on_decision: Callable[[chess.Board, Decision, float], None] = lambda *_: None,
        pace: float = 1.0,
        poll: float = 0.15,
        confirm_seconds: float = 4.0,
        max_attempts: int = 3,
        outcome: Callable[[chess.Board], chess.Outcome | None] = game_outcome,
        reference: Callable[[], chess.Board] | None = None,
    ) -> None:
        """Prepare a game.

        ``reference`` returns the true position where the environment knows it. The agent still
        plays from what it sees; the reference is used to count reading errors and to recover.
        """
        self.tracker = GameTracker(start)
        self.control = control or Control()
        self.color: chess.Color = chess.WHITE
        self.retries = 0
        self.recoveries = 0
        self._outcome = outcome
        self._reference = reference
        self._adapter = adapter
        self._reader = reader
        self._player = player
        self._elo = elo
        self._timing = timing
        self._clock = clock or Clock()
        self._rng = rng or random.Random()
        self._on_status = on_status
        self._on_decision = on_decision
        self._pace = pace
        self._poll = poll
        self._confirm_seconds = confirm_seconds
        self._max_attempts = max_attempts
        self._decision: Decision | None = None
        self._think: float | None = None
        self._spent = {chess.WHITE: 0.0, chess.BLACK: 0.0}
        self._sync = Synchronizer(
            self.tracker,
            lambda: reader.read(adapter.capture()),
            interval=0.08,
            max_failures=25,
            sleep=self.control.sleep,
        )

    def run(self) -> chess.Outcome | None:
        """Play to the end. Returns None if the board ended the game early, e.g. by resignation."""
        self._look()
        if self._reader.last is None:
            raise StateSyncError("The board was not recognised.")
        # The agent sits at the bottom of the board, like any player.
        self.color = chess.BLACK if self._reader.last.flipped else chess.WHITE
        waiting_since = time.monotonic()
        while True:
            self.control.check()
            outcome = self._outcome(self.tracker.board)
            if outcome is not None:
                self._report("finished", message=outcome.result())
                return outcome
            if self.tracker.board.turn == self.color:
                if self._adapter.game_over():
                    # The opponent resigned, aborted the game or ran out of time.
                    self._report("finished", message="The board ended the game.")
                    return None
                self._take_turn()
                waiting_since = time.monotonic()
                continue
            self._report("waiting")
            if self._look(max_plies=1):
                self._spent[not self.color] = time.monotonic() - waiting_since
            elif self._adapter.game_over():
                # The last move may have appeared between the picture and this check.
                if not self._look(max_plies=1):
                    self._report("finished", message="The board ended the game.")
                    return None
            else:
                self.control.sleep(self._poll)

    def _look(self, *, max_plies: int = 2, first: chess.Move | None = None) -> list[chess.Move]:
        """Read the board. If that fails and the true position is known, continue from it."""
        try:
            return self._sync.update(max_plies=max_plies, first=first)
        except StateSyncError as error:
            if self._reference is None:
                raise
            return self._recover(str(error))

    def _recover(self, reason: str) -> list[chess.Move]:
        """Continue from the reference and return the moves that were missed."""
        assert self._reference is not None
        known = self.tracker.board.move_stack
        truth = self._reference()
        self.recoveries += 1
        if _is_behind(truth, self.tracker.board):
            # A late reference must not take back moves that were already seen.
            self._report("recovered", message=reason)
            return []
        self.tracker.reset(truth)
        self._report("recovered", message=reason)
        same = truth.move_stack[: len(known)] == known
        return truth.move_stack[len(known) :] if same else truth.move_stack[-1:]

    def _take_turn(self) -> None:
        board = self.tracker.board
        if self._reference is not None and self._reference().move_stack != board.move_stack:
            # The page and the stream can differ for a moment; a lasting difference is a misreading.
            self.control.sleep(1.0)
            while _is_behind(self._reference(), board):
                # The page is ahead: the connection is slow, or a move was imagined. The reference
                # will tell, and until then no move can be sent safely.
                if self._adapter.game_over():
                    return
                self._report("waiting for the reference")
                self.control.sleep(self._poll)
            if self._reference().move_stack != board.move_stack:
                self._recover("The board was read differently from the reference.")
                return
        started = time.monotonic()
        self._decision = self._think = None
        self._report("thinking")
        decision = self._player.choose(board)
        think = self._think_time(board, decision)
        self._decision, self._think = decision, think
        self._report("thinking")
        self._on_decision(board, decision, think)
        self.control.sleep(max(0.0, think * self._pace - (time.monotonic() - started)))
        self._play(decision.move)
        self._clock.spend(think)
        self._spent[self.color] = think

    def _think_time(self, board: chess.Board, decision: Decision) -> float:
        if self._timing is None or not decision.candidates:
            return 0.0
        policy = {c.move: c.probability for c in decision.candidates}
        context = TimingContext.from_position(
            board,
            policy,
            decision.move,
            clock=self._clock.left,
            base=self._clock.base,
            increment=self._clock.increment,
            elo=self._elo,
            opponent_spent=self._spent[not self.color],
            own_spent=self._spent[self.color],
        )
        return self._timing.sample(context, self._rng)

    def _play(self, move: chess.Move) -> None:
        """Make a move and wait until the board shows it.

        The move is sent again only if the board was read reliably and still shows the old
        position, so it can never be made twice.
        """
        for attempt in range(self._max_attempts):
            self.control.check()
            self.retries += attempt > 0
            self._report("moving", message=move.uci())
            try:
                self._adapter.play(move)
            except MoveRejectedError as error:
                # It may have been rejected because an earlier attempt did get through.
                self._report("moving", message=str(error))
                if self._adapter.game_over():
                    return
            deadline = time.monotonic() + self._confirm_seconds
            while True:
                if self._look(max_plies=2, first=move):
                    self._report("moved", message=move.uci())
                    return
                if time.monotonic() > deadline:
                    break
                self.control.sleep(self._poll)
        raise StateSyncError(
            f"The board did not accept {move.uci()} after {self._max_attempts} attempts."
        )

    def _report(self, stage: str, message: str = "") -> None:
        self._on_status(
            Status(
                stage,
                self.tracker.board,
                self.color,
                self._reader.last,
                self._decision,
                self._think,
                message,
            )
        )
