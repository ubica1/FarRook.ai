"""Tests for the local board server."""

import time

import chess
import pytest
from fastapi.testclient import TestClient

from farrook.adapters.local import LocalBoardAdapter
from farrook.adapters.local_server import LocalGame, create_app
from farrook.agent import VisionReader


def client(game: LocalGame) -> TestClient:
    return TestClient(create_app(game), base_url="http://127.0.0.1")


def test_page_moves_and_state() -> None:
    game = LocalGame()
    web = client(game)
    assert "FarRook local board" in web.get("/").text
    assert web.get("/state").json()["pieces"]["e2"] == "wP"
    assert web.post("/move", json={"move": "e2e4", "ply": 0}).json() == {"accepted": True}
    state = web.get("/state").json()
    assert state["turn"] == "Black"
    assert state["last"] == ["e2", "e4"]
    assert state["moves"] == "1. e4"


@pytest.mark.parametrize("request_body", [("e2e4", 0), ("e7e9", 1), ("a1a1", 1), ("nonsense", 1)])
def test_repeated_or_wrong_moves_are_refused(request_body: tuple[str, int]) -> None:
    game = LocalGame()
    assert game.move("e2e4", 0)
    assert not game.move(*request_body)
    assert game.board.ply() == 1


def test_opponent_answers_and_cannot_be_moved_for() -> None:
    game = LocalGame()
    game.new(opponent=lambda board: next(iter(board.legal_moves)), opponent_color=chess.BLACK)
    assert game.move("e2e4", 0)
    deadline = time.monotonic() + 5
    while game.board.ply() < 2 and time.monotonic() < deadline:
        assert not game.move("e7e5", 1)
        time.sleep(0.01)
    assert game.board.ply() == 2


def test_game_over_is_reported() -> None:
    game = LocalGame()
    game.new(board=chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"))
    assert game.move("a1a8", 0)
    state = client(game).get("/state").json()
    assert state["over"]
    assert state["result"] == "1-0"
    assert state["check"] == "g8"
    assert state["legal"] == []


def test_other_host_names_and_pieces_are_refused() -> None:
    web = client(LocalGame())
    assert web.get("/state", headers={"Host": "evil.example"}).status_code == 400
    assert web.get("/pieces/wK.svg").headers["content-type"] == "image/svg+xml"
    assert web.get("/pieces/xx.svg").status_code == 404


def test_adapter_refuses_other_sites() -> None:
    with pytest.raises(ValueError, match="this computer"):
        LocalBoardAdapter("https://lichess.org/", VisionReader(None))  # type: ignore[arg-type]
