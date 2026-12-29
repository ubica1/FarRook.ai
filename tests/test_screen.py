"""Tests for photographing the Lichess window. No real window is looked at."""

from typing import Any

import numpy as np
import pytest

from farrook.adapters import screen
from farrook.adapters.screen import LichessWindow, ScreenError, pick_window


def window(number: int, title: str | None, size: int = 900, layer: int = 0) -> dict[str, Any]:
    return {
        "kCGWindowNumber": number,
        "kCGWindowName": title,
        "kCGWindowLayer": layer,
        "kCGWindowBounds": {"X": 0, "Y": 0, "Width": size, "Height": size},
    }


def test_only_a_lichess_window_is_chosen() -> None:
    windows = [
        window(1, "My bank", 2000),
        window(2, None, 2000),
        window(3, "maia1 vs FarRook-ai \u2022 lichess.org"),
        window(4, "maia1 vs FarRook-ai \u2022 lichess.org", 1000),
        window(5, "lichess.org", 100),
        window(6, "lichess.org", 2000, layer=25),
        window(7, "Puzzles \u2022 lichess.org", 1500),
    ]
    assert pick_window(windows, []) == 7
    assert pick_window(windows, ["farrook-AI", "someone"]) == 4
    assert pick_window(windows, ["someone"]) == 7
    assert pick_window(windows[:2], []) is None


def test_a_picture_is_dropped_if_the_tab_has_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    picture = np.ones((4, 4, 3), np.uint8)
    lists = [[window(1, "lichess.org")], [window(1, "lichess.org")]]
    monkeypatch.setattr(screen, "list_windows", lambda: lists.pop(0))
    monkeypatch.setattr(screen, "photograph", lambda _: picture)
    assert LichessWindow().capture() is picture
    lists[:] = [[window(1, "lichess.org")], [window(1, "My bank")]]
    assert LichessWindow().capture() is None


def test_other_windows_are_never_photographed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(screen, "list_windows", lambda: [window(1, "My bank")])
    monkeypatch.setattr(screen, "photograph", lambda _: pytest.fail("photographed"))
    assert LichessWindow().capture() is None


@pytest.mark.parametrize(
    ("platform", "permission", "message"),
    [("linux", True, "macOS"), ("darwin", False, "System Settings"), ("darwin", True, "Open any")],
)
def test_problems_are_explained(
    platform: str, permission: bool, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.platform", platform)
    monkeypatch.setattr(screen, "allowed", lambda: permission)
    monkeypatch.setattr(screen, "list_windows", list)
    with pytest.raises(ScreenError, match=message):
        LichessWindow().require()


def test_a_page_that_opens_later_may_be_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(screen, "list_windows", list)
    monkeypatch.setattr(screen, "allowed", lambda: True)
    LichessWindow().require(opened=False)
    monkeypatch.setattr(screen, "allowed", lambda: False)
    with pytest.raises(ScreenError, match="System Settings"):
        LichessWindow().require(opened=False)
