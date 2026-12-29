"""The local web board: a small game server that only this computer can reach."""

import threading
import time
from collections.abc import Callable
from pathlib import Path

import chess
import chess.pgn
import chess.svg
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from farrook.state import game_outcome

HOST = "127.0.0.1"
Opponent = Callable[[chess.Board], chess.Move]


class MoveRequest(BaseModel):
    """A move made on the page. ``ply`` protects against sending the same move twice."""

    move: str
    ply: int


class LocalGame:
    """The rules side of the board; it also makes the opponent's moves."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._board = chess.Board()
        self._opponent: Opponent | None = None
        self._opponent_color = chess.BLACK
        self._number = 0
        self.error: str | None = None

    def new(
        self,
        *,
        board: chess.Board | None = None,
        opponent: Opponent | None = None,
        opponent_color: chess.Color = chess.BLACK,
    ) -> None:
        """Start a game. Without an opponent both sides are moved on the page."""
        with self._lock:
            self._board = board.copy() if board else chess.Board()
            self._opponent = opponent
            self._opponent_color = opponent_color
            self._number += 1
            self.error = None
        self._answer()

    @property
    def board(self) -> chess.Board:
        """A copy of the true position with its history, for checking the agent afterwards."""
        with self._lock:
            return self._board.copy()

    def move(self, uci: str, ply: int) -> bool:
        """Make a move from the page; False if it is illegal, late or not this side's turn."""
        with self._lock:
            mine = self._opponent is None or self._board.turn != self._opponent_color
            if not mine or ply != self._board.ply() or game_outcome(self._board):
                return False
            try:
                move = chess.Move.from_uci(uci)
            except chess.InvalidMoveError:
                return False
            if move not in self._board.legal_moves:
                return False
            self._board.push(move)
        self._answer()
        return True

    def _answer(self) -> None:
        with self._lock:
            over = game_outcome(self._board) is not None
            if self._opponent is None or over or self._board.turn != self._opponent_color:
                return
            opponent, board, number = self._opponent, self._board.copy(), self._number

        def run() -> None:
            try:
                move = opponent(board)
            except Exception as error:
                self.error = f"The opponent failed: {error}"
                raise
            with self._lock:
                if number == self._number and move in self._board.legal_moves:
                    self._board.push(move)

        threading.Thread(target=run, name="opponent", daemon=True).start()

    def state(self) -> dict[str, object]:
        """Return everything the page draws."""
        with self._lock:
            board = self._board
            outcome = game_outcome(board)
            mine = self._opponent is None or board.turn != self._opponent_color
            last = board.peek() if board.move_stack else None
            king = board.king(board.turn) if board.is_check() else None
            return {
                "game": self._number,
                "ply": board.ply(),
                "pieces": {
                    chess.square_name(square): ("w" if piece.color else "b")
                    + piece.symbol().upper()
                    for square, piece in board.piece_map().items()
                },
                "turn": "White" if board.turn else "Black",
                "legal": [m.uci() for m in board.legal_moves] if mine and not outcome else [],
                "last": [chess.square_name(s) for s in (last.from_square, last.to_square)]
                if last
                else [],
                "check": None if king is None else chess.square_name(king),
                "over": outcome is not None,
                "result": outcome.result() if outcome else "",
                "moves": board.root().variation_san(board.move_stack),
            }


def add_piece_pictures(app: FastAPI) -> None:
    """Serve the piece set that comes with python-chess (Colin M.L. Burnett, GPL)."""

    @app.get("/pieces/{code}.svg")
    def piece(code: str) -> Response:
        if len(code) != 2 or code[0] not in "wb" or code[1] not in "PNBRQK":
            raise HTTPException(404)
        symbol = code[1] if code[0] == "w" else code[1].lower()
        svg = str(chess.svg.piece(chess.Piece.from_symbol(symbol)))
        return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "max-age=86400"})


def create_app(game: LocalGame) -> FastAPI:
    """Build the web application for one board."""
    app = FastAPI(title="FarRook local board", docs_url=None, redoc_url=None, openapi_url=None)
    # Rejects requests that other web sites send to this computer under their own host name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])
    page = (Path(__file__).parent / "web" / "board.html").read_text(encoding="utf-8")

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(page)

    @app.get("/state")
    def state() -> dict[str, object]:
        return game.state()

    @app.post("/move")
    def move(request: MoveRequest) -> dict[str, bool]:
        return {"accepted": game.move(request.move, request.ply)}

    add_piece_pictures(app)
    return app


class BackgroundServer:
    """Runs a web application in a thread and picks a free port when none is given."""

    def __init__(self, app: FastAPI, port: int = 0) -> None:
        config = uvicorn.Config(app, host=HOST, port=port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="web", daemon=True)

    @property
    def url(self) -> str:
        """The address of the page."""
        port = self._server.servers[0].sockets[0].getsockname()[1]
        return f"http://{HOST}:{port}/"

    def __enter__(self) -> "BackgroundServer":
        self._thread.start()
        deadline = time.monotonic() + 15
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("The local web server did not start. Is the port in use?")
            time.sleep(0.02)
        return self

    def __exit__(self, *_: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)
