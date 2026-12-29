"""Tests for the command-line entry point."""

import csv
from pathlib import Path

import chess.pgn
import pytest

from farrook import __version__
from farrook.cli import main


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"farrook {__version__}"


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: farrook" in capsys.readouterr().out


def test_selfplay_rejects_an_impossible_rating(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["selfplay", "--elo-a", "9000"]) == 2
    assert "elo: Input should be less than or equal to 5000" in capsys.readouterr().err


def test_selfplay_explains_missing_downloads(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FARROOK_HOME", str(tmp_path))
    assert main(["selfplay"]) == 1
    assert "download_engines.py" in capsys.readouterr().err


@pytest.mark.engines
def test_selfplay_saves_games_and_moves(tmp_path: Path) -> None:
    out = tmp_path / "run"
    args = ["--games", "2", "--workers", "2", "--nodes", "2000", "--elo-a", "1100"]
    assert main(["selfplay", *args, "--out", str(out)]) == 0
    with (out / "games.pgn").open() as file:
        games = [chess.pgn.read_game(file) for _ in range(2)]
    with (out / "moves.csv").open() as file:
        rows = list(csv.DictReader(file))
    for index, game in enumerate(games):
        assert game is not None
        assert not game.errors
        played = [move.uci() for move in game.mainline_moves()]
        chosen = [r["move"] for r in rows if r["game"] == str(index) and r["chosen"] == "1"]
        assert played[-len(chosen) :] == chosen
    assert games[0] is not None
    assert "1100" in games[0].headers["White"]
