"""Tests for the Lichess bot. No request leaves the computer: the server is simulated."""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import chess
import httpx
import pytest

from farrook.adapters.base import MoveRejectedError
from farrook.adapters.lichess import FeedClock, GameFeed, send_move
from farrook.adapters.lichess_api import (
    LichessClient,
    LichessError,
    NotABotError,
    UncertainRequestError,
    read_token,
)
from farrook.evaluation.elo import estimate_rating
from farrook.lichessbot import (
    GREETING,
    PROFILE,
    BotConfig,
    BotResult,
    LichessBot,
    decline_reason,
    natural_outcome,
)
from farrook.policy import AgentSettings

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
