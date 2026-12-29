"""The web panel: start the agent, watch what it sees and thinks, pause or stop it."""

import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import chess
from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from farrook.adapters.local_server import HOST, add_piece_pictures
from farrook.agent import AgentStoppedError, Control, Status
from farrook.policy import AgentSettings, resolve_beta
from farrook.policy.settings import preset_table

Mode = Literal["human", "agent", "selfplay", "lichess"]


class StartRequest(BaseModel):
    """Everything that can be chosen in the panel."""

    mode: Mode = "human"
    settings: AgentSettings = Field(default_factory=AgentSettings)
    opponent_elo: int = Field(1500, ge=0, le=5000)
    color: Literal["white", "black"] = "white"
    games: int = Field(1, ge=1, le=1000)
    pace: float = Field(1.0, ge=0, le=3)
    model: Literal["maia3-5m", "maia3-23m"] = "maia3-5m"


Action = Literal["pause", "resume", "stop"]
Runner = Callable[["StartRequest", "Session"], None]


class Session:
    """One run of the agent in a background thread."""

    def __init__(self, request: StartRequest, runner: Runner) -> None:
        self.request = request
        self.control = Control()
        self.board_url = ""
        self.results: list[str] = []
        self.notes: list[str] = []
        self.error = ""
        self._status: Status | None = None
        self._runner = runner
        self._thread = threading.Thread(target=self._run, name="agent", daemon=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolve_beta(request.settings, request.model)
        self.notes += [str(w.message) for w in caught]
        self._thread.start()

    def _run(self) -> None:
        try:
            self._runner(self.request, self)
        except AgentStoppedError:
            self.notes.append("Stopped.")
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"

    @property
    def running(self) -> bool:
        """Whether the agent is still at work."""
        return self._thread.is_alive()

    def update(self, status: Status) -> None:
        """Receive the newest status from the agent."""
        self._status = status

    def view(self) -> dict[str, object]:
        """Return what the panel shows."""
        status = self._status
        result: dict[str, object] = {
            "running": self.running,
            "paused": self.control.paused,
            "board_url": self.board_url,
            "results": self.results[-12:],
            "notes": self.notes[-6:],
            "error": self.error,
            "stage": status.stage if status else "loading",
            "message": status.message if status else "",
        }
        if status is None:
            return result
        board = status.board
        decision = status.decision
        candidates = sorted(decision.candidates, key=lambda c: -c.weight)[:8] if decision else []
        # The decision belongs to the position before the move was made.
        before = board.copy()
        while decision and before.move_stack and decision.move not in before.legal_moves:
            before.pop()
        result |= {
            "pieces": {
                chess.square_name(s): ("w" if p.color else "b") + p.symbol().upper()
                for s, p in board.piece_map().items()
            },
            "flipped": status.color == chess.BLACK,
            "last": [
                chess.square_name(s) for s in (board.peek().from_square, board.peek().to_square)
            ]
            if board.move_stack
            else [],
            "confidence": {
                chess.square_name(s): round(value, 4)
                for s, value in enumerate(status.recognition.confidence)
            }
            if status.recognition
            else {},
            "think": status.think,
            "chosen": decision.move.uci() if decision else None,
            "candidates": [
                {
                    "move": c.move.uci(),
                    "san": before.san(c.move) if c.move in before.legal_moves else c.move.uci(),
                    "probability": c.probability,
                    "loss": c.loss,
                    "style": c.style,
                    "weight": c.weight,
                }
                for c in candidates
            ],
        }
        return result


def run_session(request: StartRequest, session: Session) -> None:
    """Run the chosen mode until it ends or Stop is pressed."""
    out = Path("runs") / time.strftime(f"panel-{request.mode}-%Y%m%d-%H%M%S")
    if request.mode in ("human", "agent"):
        from farrook.localplay import LocalPlayConfig, play_local

        opponent = AgentSettings(elo=request.opponent_elo) if request.mode == "agent" else None
        color = chess.WHITE if request.color == "white" else chess.BLACK
        config = LocalPlayConfig(
            settings=request.settings,
            opponent=opponent,
            games=request.games,
            color=color,
            model=request.model,
            pace=request.pace,
            seed=int(time.time()),
        )

        def ready(url: str) -> None:
            session.board_url = f"{url}?side={'black' if color == chess.WHITE else 'white'}"

        for game in play_local(
            config, out, control=session.control, on_status=session.update, on_ready=ready
        ):
            note = f"  {game.error}" if game.error else ""
            session.results.append(
                f"Game {game.number + 1}: {game.result}, {chess.COLOR_NAMES[game.color]}, "
                f"{game.plies} plies, {game.termination}{note}"
            )
    elif request.mode == "selfplay":
        from farrook.selfplay import SelfPlayConfig, run_batch

        batch = SelfPlayConfig(
            games=request.games,
            side_a=request.settings,
            side_b=AgentSettings(elo=request.opponent_elo),
            model=request.model,
            seed=int(time.time()),
            workers=min(4, request.games),
        )
        for record, _ in run_batch(batch, out):
            session.control.check()
            session.results.append(
                f"Game {record.index + 1}: {record.result}, {record.plies} plies, "
                f"{record.termination}"
            )
    else:
        from farrook.adapters.lichess_api import LichessClient, read_token
        from farrook.lichessbot import BotConfig, LichessBot

        with LichessClient(read_token()) as client:
            bot = BotConfig(request.settings, model=request.model, max_games=request.games)
            LichessBot(
                client,
                bot,
                out,
                control=session.control,
                on_status=session.update,
                on_result=lambda r: session.results.append(
                    f"{r.game}: {r.color} against {r.opponent} ({r.opponent_rating}), {r.status}"
                ),
            ).run()
    session.notes.append(f"Saved to {out}")


def create_panel(runner: Runner = run_session) -> FastAPI:
    """Build the panel application. Only one session runs at a time."""
    app = FastAPI(title="FarRook panel", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])
    add_piece_pictures(app)
    page = (Path(__file__).parent / "web" / "panel.html").read_text(encoding="utf-8")
    lock = threading.Lock()
    current: list[Session] = []

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(page)

    @app.get("/presets")
    def presets() -> dict[str, dict[str, object]]:
        return preset_table()

    @app.get("/state")
    def state() -> dict[str, object]:
        return current[0].view() if current else {"running": False, "stage": "idle"}

    @app.post("/start")
    def start(request: StartRequest) -> dict[str, bool]:
        with lock:
            if current and current[0].running:
                raise HTTPException(409, "The agent is already running. Stop it first.")
            current[:] = [Session(request, runner)]
        return {"ok": True}

    @app.post("/control/{action}")
    def control(
        action: Literal["pause", "resume", "stop"], body: dict[str, str]
    ) -> dict[str, bool]:
        # The body only forces a JSON request, which other web sites cannot send here.
        if not current:
            raise HTTPException(409, "The agent is not running.")
        getattr(current[0].control, action)()
        return {"ok": True}

    return app
