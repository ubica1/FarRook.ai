"""A small client for the parts of the Lichess Bot API that FarRook uses.

Reference: https://lichess.org/api. One request is sent at a time, and after HTTP 429 the client
waits at least a minute.
"""

import contextlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import quote

import httpx

BASE_URL = "https://lichess.org"
RATE_LIMIT_SECONDS = 60.0
# Streams send an empty line every few seconds, so a longer silence means a lost connection.
STREAM_TIMEOUT = 15.0
# How long an opponent may take to answer a challenge.
CHALLENGE_SECONDS = 30.0

Event = dict[str, Any]


class LichessError(RuntimeError):
    """Lichess refused a request. The message never contains the token."""


class NotABotError(LichessError):
    """The token belongs to an ordinary account."""


class ChallengeRefusedError(LichessError):
    """The opponent declined a challenge or did not answer it."""


class UncertainRequestError(LichessError):
    """The connection failed after sending, so it is unknown whether the request took effect."""


def read_token(env_file: Path = Path(".env")) -> str:
    """Return ``LICHESS_TOKEN`` from the environment or from ``.env``."""
    token = os.environ.get("LICHESS_TOKEN", "")
    if not token and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "LICHESS_TOKEN":
                token = value.strip().strip("\"'")
    if not token:
        raise LichessError("LICHESS_TOKEN is not set. Copy .env.example to .env and fill it in.")
    return token


class LichessClient:
    """Sends requests on behalf of one BOT account."""

    def __init__(
        self,
        token: str,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 5,
    ) -> None:
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"Authorization": f"Bearer {token}", "User-Agent": "FarRook.ai chess bot"},
            timeout=httpx.Timeout(15.0),
            transport=transport,
        )
        self._sleep = sleep
        self._max_attempts = max_attempts
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return "LichessClient(token=hidden)"

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._http.close()

    def _request(self, method: str, path: str, data: dict[str, str] | None = None) -> Any:
        """Send one request at a time; repeat it only when that is safe."""
        with self._lock:
            for attempt in range(self._max_attempts):
                try:
                    response = self._http.request(method, path, data=data)
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    # Nothing was sent, so it is safe to repeat.
                    self._sleep(2.0**attempt)
                    continue
                except httpx.TransportError as error:
                    if method != "GET":
                        raise UncertainRequestError(
                            f"{method} {path}: {type(error).__name__}"
                        ) from None
                    self._sleep(2.0**attempt)
                    continue
                if response.status_code == 429:
                    self._sleep(self._pause(attempt))
                    continue
                if response.status_code >= 500 and method == "GET":
                    self._sleep(2.0**attempt)
                    continue
                if response.is_error:
                    raise LichessError(_explain(method, path, response))
                return response.json() if response.content else {}
            raise LichessError(f"{method} {path} failed {self._max_attempts} times.")

    @staticmethod
    def _pause(attempt: int) -> float:
        return RATE_LIMIT_SECONDS * (1.0 + attempt)

    def _stream(self, path: str) -> Iterator[Event]:
        """Yield the events of one connection; it ends when the connection does."""
        timeout = httpx.Timeout(15.0, read=STREAM_TIMEOUT)
        try:
            with self._http.stream("GET", path, timeout=timeout) as response:
                if response.status_code == 429:
                    self._sleep(RATE_LIMIT_SECONDS)
                    return
                if response.is_error:
                    response.read()
                    raise LichessError(_explain("GET", path, response))
                for line in response.iter_lines():
                    if line.strip():
                        yield json.loads(line)
        except httpx.TransportError:
            return

    def require_bot(self) -> str:
        """Return the account name, or raise unless the account has the BOT title."""
        account = self._request("GET", "/api/account")
        if account.get("title") != "BOT":
            raise NotABotError("This Lichess account is not a BOT account. FarRook will not play.")
        return str(account["username"])

    def events(self) -> Iterator[Event]:
        """Stream challenges and game starts until the connection ends."""
        return self._stream("/api/stream/event")

    def game_events(self, game: str) -> Iterator[Event]:
        """Stream one game until it or the connection ends."""
        return self._stream(f"/api/bot/game/stream/{game}")

    def move(self, game: str, uci: str) -> None:
        """Make a move."""
        self._request("POST", f"/api/bot/game/{game}/move/{uci}")

    def chat(self, game: str, room: str, text: str) -> None:
        """Write to the ``player`` or ``spectator`` chat."""
        self._request("POST", f"/api/bot/game/{game}/chat", {"room": room, "text": text})

    def draw(self, game: str) -> None:
        """Offer a draw, or claim it when the position has occurred three times."""
        self._request("POST", f"/api/bot/game/{game}/draw/yes")

    def claim_victory(self, game: str) -> None:
        """Win a game that the opponent has left."""
        self._request("POST", f"/api/bot/game/{game}/claim-victory")

    def abort(self, game: str) -> None:
        """End a game without a result; possible only in its first moves."""
        self._request("POST", f"/api/bot/game/{game}/abort")

    def resign(self, game: str) -> None:
        """Resign a game."""
        self._request("POST", f"/api/bot/game/{game}/resign")

    def title(self, name: str) -> str:
        """Return the public title of a player, such as ``BOT``, or an empty string."""
        return str(self._request("GET", f"/api/user/{quote(name, safe='')}").get("title") or "")

    def challenge(self, name: str, *, limit: int, increment: int, color: str) -> str:
        """Challenge a player to a casual game, wait for the answer and return the game.

        The challenge lives only while this connection is open. It is sent once: if it fails or is
        not accepted in time, it is withdrawn and :class:`ChallengeRefusedError` is raised.
        """
        path = f"/api/challenge/{quote(name, safe='')}"
        data = {
            "rated": "false",
            "clock.limit": str(limit),
            "clock.increment": str(increment),
            "color": color,
            "variant": "standard",
            "keepAliveStream": "true",
        }
        game = answer = ""
        deadline = time.monotonic() + CHALLENGE_SECONDS
        try:
            timeout = httpx.Timeout(15.0, read=CHALLENGE_SECONDS)
            with self._http.stream("POST", path, data=data, timeout=timeout) as response:
                if response.is_error:
                    response.read()
                    if response.status_code == 429:
                        # Hold every later request of this program as well.
                        self._sleep(RATE_LIMIT_SECONDS)
                    raise LichessError(_explain("POST", path, response))
                for line in response.iter_lines():
                    event = json.loads(line) if line.strip() else {}
                    game = game or str(event.get("id") or event.get("challenge", {}).get("id", ""))
                    answer = str(event.get("done", ""))
                    if answer or time.monotonic() > deadline:
                        break
        except httpx.TransportError as error:
            answer = f"no answer ({type(error).__name__})"
        if answer == "accepted" and game:
            return game
        if game and answer != "declined":
            # This also aborts a game that started while the connection was failing.
            with contextlib.suppress(LichessError):
                self.cancel(game)
        raise ChallengeRefusedError(f"{name} did not accept the challenge: {answer or 'no answer'}")

    def cancel(self, challenge: str) -> None:
        """Withdraw a challenge, or abort its game if nobody has moved."""
        self._request("POST", f"/api/challenge/{challenge}/cancel")

    def accept(self, challenge: str) -> None:
        """Accept a challenge."""
        self._request("POST", f"/api/challenge/{challenge}/accept")

    def decline(self, challenge: str, reason: str) -> None:
        """Decline a challenge with one of the reasons known to Lichess."""
        self._request("POST", f"/api/challenge/{challenge}/decline", {"reason": reason})


def _explain(method: str, path: str, response: httpx.Response) -> str:
    try:
        detail = str(response.json().get("error", ""))
    except (ValueError, AttributeError):
        detail = ""
    return f"{method} {path}: HTTP {response.status_code} {detail}".rstrip()
