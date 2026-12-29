"""Tests for the Lichess bot. No request leaves the computer: the server is simulated."""

import csv
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import httpx
import numpy as np
import pytest

from farrook.adapters.base import MoveRejectedError
from farrook.adapters.lichess import FeedClock, GameFeed, LichessAdapter, send_move
from farrook.adapters.lichess_api import (
    ChallengeRefusedError,
    LichessClient,
    LichessError,
    NotABotError,
    UncertainRequestError,
    read_token,
)
from farrook.adapters.screen import LichessWindow, ScreenError
from farrook.agent import Status, VisionReader
from farrook.evaluation.elo import estimate_rating
from farrook.lichessbot import (
    GREETING,
    PROFILE,
    BotConfig,
    BotResult,
    LichessBot,
    Timeline,
    decline_reason,
    natural_outcome,
)
from farrook.policy import AgentSettings
from farrook.state import Observation

# Not a real token, and deliberately not in the format of one.
TOKEN = "test-only-secret-value"
Handler = Callable[[httpx.Request], httpx.Response]


def client(handler: Handler, pauses: list[float] | None = None) -> LichessClient:
    record = pauses if pauses is not None else []
    return LichessClient(TOKEN, transport=httpx.MockTransport(handler), sleep=record.append)


def ndjson(*events: dict[str, object]) -> httpx.Response:
    return httpx.Response(200, text="\n" + "\n".join(json.dumps(e) for e in events) + "\n")


def full_game(moves: str = "", **changes: object) -> dict[str, object]:
    return {
        "type": "gameFull",
        "id": "game1",
        "rated": False,
        "white": {"id": "farrook-ai", "name": "FarRook-ai", "title": "BOT", "rating": 3000},
        "black": {"id": "someone", "name": "Someone", "rating": 1650},
        "clock": {"initial": 300000, "increment": 3000},
        "initialFen": "startpos",
        "state": state(moves),
        **changes,
    }


def state(moves: str, **changes: object) -> dict[str, object]:
    return {
        "type": "gameState",
        "moves": moves,
        "wtime": 200000,
        "btime": 100000,
        "winc": 3000,
        "binc": 3000,
        "status": "started",
        **changes,
    }


def challenge(**changes: object) -> dict[str, object]:
    return {
        "id": "c1",
        "challenger": {"id": "someone", "name": "Someone"},
        "variant": {"key": "standard"},
        "rated": False,
        "timeControl": {"type": "clock", "limit": 300, "increment": 3},
        **changes,
    }


@pytest.mark.parametrize("title", [None, "GM"])
def test_refuses_to_start_without_the_bot_title(title: str | None, tmp_path: Path) -> None:
    requests = []

    def server(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(200, json={"username": "Person", "title": title})

    bot = LichessBot(client(server), BotConfig(AgentSettings()), tmp_path / "run")
    with pytest.raises(NotABotError):
        bot.run()
    assert requests == ["/api/account"]


def test_waits_at_least_a_minute_after_429() -> None:
    answers = iter([httpx.Response(429), httpx.Response(429), httpx.Response(200, json={})])
    pauses: list[float] = []
    client(lambda _: next(answers), pauses).accept("c1")
    assert pauses == [60.0, 120.0]


def test_stream_waits_a_minute_after_429() -> None:
    pauses: list[float] = []
    assert list(client(lambda _: httpx.Response(429), pauses).events()) == []
    assert pauses == [60.0]


def test_token_is_sent_but_never_shown(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    seen = []

    def server(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        return httpx.Response(401, json={"error": "No such token"})

    api = client(server)
    with pytest.raises(LichessError) as error:
        api.require_bot()
    assert seen == [f"Bearer {TOKEN}"]
    assert TOKEN not in str(error.value) + repr(error.value) + repr(api) + caplog.text


def test_token_is_read_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LICHESS_TOKEN", raising=False)
    file = tmp_path / ".env"
    with pytest.raises(LichessError, match="not set"):
        read_token(file)
    file.write_text(f"# comment\nLICHESS_TOKEN='{TOKEN}'\n")
    assert read_token(file) == TOKEN
    monkeypatch.setenv("LICHESS_TOKEN", "from-environment")
    assert read_token(file) == "from-environment"


def test_only_safe_requests_are_repeated_after_a_lost_connection() -> None:
    count = 0

    def server(request: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        if count < 3:
            raise httpx.ReadTimeout("lost", request=request)
        return httpx.Response(200, json={"username": "FarRook-ai", "title": "BOT"})

    api = client(server)
    assert api.require_bot() == "FarRook-ai"
    count = 0
    with pytest.raises(UncertainRequestError):
        api.move("game1", "e2e4")
    assert count == 1


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
def test_a_request_that_was_never_sent_is_repeated(error: type[httpx.TransportError]) -> None:
    count = 0

    def server(request: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        if count < 3:
            raise error("no route", request=request)
        return httpx.Response(200, json={"ok": True})

    client(server).move("game1", "e2e4")
    assert count == 3


def feed_with(api: LichessClient, *events: dict[str, object]) -> GameFeed:
    feed = GameFeed(api, "game1", "FarRook-ai")
    for event in events:
        feed.handle(event)
    return feed


def test_feed_follows_the_game() -> None:
    feed = feed_with(client(lambda _: httpx.Response(200, json={})), full_game())
    assert feed.color is chess.WHITE
    assert (feed.opponent, feed.opponent_rating) == ("Someone", 1650)
    feed.handle(state("e2e4 e7e5"))
    assert feed.board.ply() == 2
    clock = FeedClock(feed)
    assert (clock.base, clock.increment) == (300.0, 3.0)
    assert clock.left == pytest.approx(200, abs=1)
    feed.handle(state("e2e4 e7e5", status="resign", winner="white"))
    assert feed.over


def test_feed_rejects_a_game_of_other_players() -> None:
    other = full_game(white={"id": "a", "name": "A"})
    with pytest.raises(LichessError, match="other players"):
        feed_with(client(lambda _: httpx.Response(200, json={})), other)


def test_threefold_repetition_is_claimed_once() -> None:
    claims = []

    def server(request: httpx.Request) -> httpx.Response:
        claims.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    shuffle = "g1f3 g8f6 f3g1 f6g8 " * 2
    feed = feed_with(client(server), full_game(shuffle.strip()))
    feed.handle(state(shuffle.strip()))
    assert claims == ["/api/bot/game/game1/draw/yes"]
    assert natural_outcome(feed.board) is None


def test_a_move_is_never_sent_twice() -> None:
    sent = []

    def server(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    api = client(server)
    feed = feed_with(api, full_game())
    move = chess.Move.from_uci("e2e4")
    send_move(api, feed, move)
    feed.handle(state("e2e4"))
    send_move(api, feed, move)
    assert sent == ["/api/bot/game/game1/move/e2e4"]


@pytest.mark.parametrize("arrived", [True, False])
def test_lost_connection_is_resolved_by_the_stream(arrived: bool) -> None:
    feed: GameFeed | None = None

    def server(request: httpx.Request) -> httpx.Response:
        assert feed is not None
        if arrived:
            feed.handle(state("e2e4"))
        raise httpx.ReadTimeout("lost", request=request)

    api = client(server)
    feed = feed_with(api, full_game())
    move = chess.Move.from_uci("e2e4")
    if arrived:
        send_move(api, feed, move, patience=0.01)
    else:
        with pytest.raises(MoveRejectedError):
            send_move(api, feed, move, patience=0.01)


@pytest.mark.parametrize(
    ("changes", "busy", "reason"),
    [
        ({}, False, None),
        ({}, True, "later"),
        ({"rated": True}, False, "casual"),
        ({"variant": {"key": "chess960"}}, False, "standard"),
        ({"timeControl": {"type": "unlimited"}}, False, "timeControl"),
        ({"timeControl": {"type": "clock", "limit": 60, "increment": 0}}, False, "tooFast"),
        ({"timeControl": {"type": "clock", "limit": 5400, "increment": 0}}, False, "tooSlow"),
    ],
)
def test_challenge_rules(changes: dict[str, object], busy: bool, reason: str | None) -> None:
    config = BotConfig(AgentSettings())
    assert decline_reason(challenge(**changes), config, busy=busy) == reason


def test_rated_games_need_an_explicit_choice() -> None:
    config = BotConfig(AgentSettings(), rated=True)
    assert decline_reason(challenge(rated=True), config, busy=False) is None


def test_bot_accepts_plays_and_records(tmp_path: Path) -> None:
    log = []

    def server(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        log.append(path)
        if path == "/api/account":
            return httpx.Response(200, json={"username": "FarRook-ai", "title": "BOT"})
        if path == "/api/stream/event":
            return ndjson(
                {"type": "challenge", "challenge": challenge()},
                {"type": "challenge", "challenge": challenge(id="c2")},
                {"type": "gameStart", "game": {"gameId": "game1"}},
            )
        return httpx.Response(200, json={"ok": True})

    def play(game: str) -> BotResult:
        return BotResult(
            game=game,
            color="white",
            opponent="Someone",
            opponent_title="",
            opponent_rating=1650,
            rated=False,
            score=1.0,
            status="mate",
            plies=40,
            recoveries=0,
            retries=0,
        )

    results: list[BotResult] = []
    config = BotConfig(AgentSettings(), max_games=1)
    out = tmp_path / "run"
    LichessBot(client(server), config, out, play=play, on_result=results.append).run()
    assert "/api/challenge/c1/accept" in log
    assert "/api/challenge/c2/decline" in log
    assert [r.game for r in results] == ["game1"]
    assert "game1,white,Someone" in (out / "results.csv").read_text()


def result(game: str) -> BotResult:
    return BotResult(
        game=game,
        color="white",
        opponent="maia1",
        opponent_title="BOT",
        opponent_rating=1400,
        rated=False,
        score=1.0,
        status="mate",
        plies=40,
        recoveries=0,
        retries=0,
    )


def challenge_server(
    log: list[httpx.Request], *lines: dict[str, object], title: str = "BOT"
) -> Handler:
    def server(request: httpx.Request) -> httpx.Response:
        log.append(request)
        path = request.url.path
        if path == "/api/account":
            return httpx.Response(200, json={"username": "FarRook-ai", "title": "BOT"})
        if path == "/api/user/maia1":
            return httpx.Response(200, json={"id": "maia1", "title": title})
        if path == "/api/challenge/maia1":
            return ndjson(*lines)
        return httpx.Response(200, json={"ok": True})

    return server


def test_bot_challenges_another_bot_to_one_casual_game(tmp_path: Path) -> None:
    log: list[httpx.Request] = []
    api = client(challenge_server(log, challenge(id="sent1"), {"done": "accepted"}))
    config = BotConfig(AgentSettings(), opponent="maia1", color="white")
    results: list[BotResult] = []
    LichessBot(api, config, tmp_path / "run", play=result, on_result=results.append).run()
    assert [r.game for r in results] == ["sent1"]
    # The event stream is never opened, so nobody else's challenge can be accepted.
    paths = [r.url.path for r in log]
    assert paths == ["/api/account", "/api/user/maia1", "/api/challenge/maia1"]
    sent = dict(httpx.QueryParams(log[-1].content.decode()))
    assert sent["rated"] == "false"
    assert (sent["clock.limit"], sent["clock.increment"]) == ("300", "3")
    assert (sent["color"], sent["variant"]) == ("white", "standard")


def test_bot_never_challenges_a_person(tmp_path: Path) -> None:
    log: list[httpx.Request] = []
    api = client(challenge_server(log, title=""))
    bot = LichessBot(api, BotConfig(AgentSettings(), opponent="maia1"), tmp_path / "run")
    with pytest.raises(LichessError, match="only bots"):
        bot.run()
    assert all(r.method == "GET" for r in log)


@pytest.mark.parametrize(
    ("lines", "withdrawn"),
    [([{"done": "declined"}], False), ([], True)],
)
def test_refused_challenge_is_not_repeated(lines: list[dict[str, object]], withdrawn: bool) -> None:
    log: list[httpx.Request] = []
    api = client(challenge_server(log, challenge(id="sent1"), *lines))
    with pytest.raises(ChallengeRefusedError):
        api.challenge("maia1", limit=300, increment=3, color="random")
    paths = [r.url.path for r in log]
    assert paths.count("/api/challenge/maia1") == 1
    assert ("/api/challenge/sent1/cancel" in paths) is withdrawn


def test_challenge_waits_a_minute_after_429() -> None:
    pauses: list[float] = []
    api = client(lambda _: httpx.Response(429), pauses)
    with pytest.raises(LichessError, match="429"):
        api.challenge("maia1", limit=300, increment=3, color="random")
    assert pauses == [60.0]


@pytest.mark.parametrize(
    "changes", [{"rated": True}, {"base": 60}, {"base": 3600}, {"base": 150}, {"increment": 60}]
)
def test_sent_challenges_follow_the_same_limits(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"casual|clock|increment"):
        BotConfig(AgentSettings(), opponent="maia1", **changes)


def test_timeline_records_the_lag_and_keeps_misread_boards(tmp_path: Path) -> None:
    feed = feed_with(client(lambda _: httpx.Response(200, json={})), full_game("e2e4 e7e5"))
    path = tmp_path / "timeline.csv"
    with Timeline(path, feed, lambda: np.zeros((8, 8, 3), np.uint8)) as timeline:
        for stage in ("thinking", "thinking", "waiting", "recovered"):
            timeline.add(Status(stage, feed.board, chess.WHITE, message=stage))
    rows = list(csv.DictReader(path.open()))
    assert [(r["ply"], r["stage"]) for r in rows] == [("2", "thinking"), ("2", "recovered")]
    assert 0 <= float(rows[0]["lag"]) < 1
    assert (tmp_path / "timeline-2.png").is_file()


def test_a_failed_game_is_not_abandoned(tmp_path: Path) -> None:
    log: list[httpx.Request] = []
    server = challenge_server(log, challenge(id="sent1"), {"done": "accepted"})

    def late(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/abort"):
            log.append(request)
            return httpx.Response(400, json={"error": "too late"})
        return server(request)

    def play(game: str) -> BotResult:
        raise ScreenError("not seen")

    config = BotConfig(AgentSettings(), opponent="maia1", max_games=3)
    with pytest.raises(ScreenError):
        LichessBot(client(late), config, tmp_path / "run", play=play).run()
    paths = [r.url.path for r in log]
    assert paths[-2:] == ["/api/bot/game/sent1/abort", "/api/bot/game/sent1/resign"]
    assert paths.count("/api/challenge/maia1") == 1


def test_nothing_is_sent_while_the_page_cannot_be_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def blind(_: LichessWindow, *, opened: bool = True) -> None:
        raise ScreenError("no window")

    monkeypatch.setattr(LichessWindow, "require", blind)
    log: list[httpx.Request] = []
    config = BotConfig(AgentSettings(), opponent="maia1")
    with pytest.raises(ScreenError):
        LichessBot(client(challenge_server(log)), config, tmp_path / "run").run()
    assert all(r.method == "GET" for r in log)


class FakeReader(VisionReader):
    """Reads the given placements one after another."""

    def __init__(self, *placements: str) -> None:
        self._placements = list(placements)

    def read(self, image: np.ndarray[Any, Any]) -> Observation:
        return Observation(self._placements.pop(0), 1.0)


def test_waits_for_the_page_of_this_game() -> None:
    api = client(lambda _: httpx.Response(200, json={}))
    feed = feed_with(api, full_game("e2e4"))
    adapter = LichessAdapter(api, feed, LichessWindow(), sleep=lambda _: None)
    adapter.capture = lambda: np.zeros((8, 8, 3), np.uint8)  # type: ignore[method-assign]
    assert adapter.url == "https://lichess.org/game1/white"
    reader = FakeReader(chess.STARTING_BOARD_FEN, feed.board.board_fen(), "never read")
    adapter.wait_until_shown(reader)
    assert reader._placements == ["never read"]
    with pytest.raises(ScreenError, match="game1/white"):
        adapter.wait_until_shown(reader, seconds=0)


def test_the_bot_says_that_it_is_a_program() -> None:
    for text in (GREETING, PROFILE):
        assert "program" in text
        assert "Maia-3" in text
        assert "Stockfish" in text
    # The chat accepts at most 140 characters per message.
    assert len(GREETING) <= 140


def test_rating_estimate() -> None:
    even = estimate_rating([(1500, 1), (1500, 0)] * 50)
    assert even.rating == pytest.approx(1500, abs=1)
    assert even.high - even.low == pytest.approx(2 * 1.96 * 34.7, rel=0.05)
    strong = estimate_rating([(1500, 1), (1500, 1), (1500, 1), (1500, 0)] * 25)
    assert strong.rating == pytest.approx(1500 + 190.8, abs=8)
    assert 1500 < estimate_rating([(1500, 1)] * 3).rating < 2500
    with pytest.raises(ValueError, match="At least one"):
        estimate_rating([])
