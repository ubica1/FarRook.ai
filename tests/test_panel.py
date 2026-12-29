"""Tests for the web panel."""

import threading
import time

import chess
from fastapi.testclient import TestClient

from farrook.agent import Status
from farrook.app.panel import Session, StartRequest, create_panel
from farrook.policy import Candidate, Decision


def wait_until(condition: object) -> None:
    deadline = time.monotonic() + 5
    while not condition():  # type: ignore[operator]
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_start_watch_pause_and_stop() -> None:
    entered = threading.Event()

    def runner(request: StartRequest, session: Session) -> None:
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        decision = Decision(move, (Candidate(move, 0.6, 1.5, None, 1.0),), 0.1)
        board.push(move)
        session.update(Status("moved", board, chess.WHITE, None, decision, 2.0, "e2e4"))
        entered.set()
        while True:
            session.control.sleep(0.01)

    web = TestClient(create_panel(runner), base_url="http://127.0.0.1")
    assert "FarRook" in web.get("/").text
    assert web.get("/state").json() == {"running": False, "stage": "idle"}
    assert set(web.get("/presets").json()) >= {"human", "attacker", "positional", "max_strength"}
    assert web.post("/start", json={"settings": {"elo": 1700}}).status_code == 200
    assert entered.wait(5)
    view = web.get("/state").json()
    assert view["running"]
    assert view["pieces"]["e4"] == "wP"
    assert view["candidates"][0]["san"] == "e4"
    assert web.post("/start", json={}).status_code == 409
    web.post("/control/pause", json={})
    assert web.get("/state").json()["paused"]
    web.post("/control/stop", json={})
    wait_until(lambda: not web.get("/state").json()["running"])
    assert "Stopped." in web.get("/state").json()["notes"]


def test_errors_are_shown_and_bad_settings_refused() -> None:
    def runner(request: StartRequest, session: Session) -> None:
        raise RuntimeError("engine missing")

    web = TestClient(create_panel(runner), base_url="http://127.0.0.1")
    assert web.post("/start", json={"settings": {"elo": -5}}).status_code == 422
    assert (
        web.post("/start", content="{}", headers={"Content-Type": "text/plain"}).status_code == 422
    )
    assert web.post("/start", json={}).status_code == 200
    wait_until(lambda: web.get("/state").json()["error"])
    assert "engine missing" in web.get("/state").json()["error"]
    assert web.get("/state", headers={"Host": "evil.example"}).status_code == 400
