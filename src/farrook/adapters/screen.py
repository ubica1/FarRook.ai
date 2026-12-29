"""Read-only pictures of the one browser window in which the user has opened Lichess (macOS).

FarRook never opens, clicks or signs in to a page of Lichess. The user opens the page, and only a
window whose title names Lichess is photographed. Other windows and the rest of the screen are not.
"""

import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from farrook.vision.themes import Image

SITE = "lichess.org"
# Retina pictures are larger than the recogniser needs.
MAX_WIDTH = 1200
MIN_SIDE = 300


class ScreenError(RuntimeError):
    """The page cannot be seen. The message tells the user what to do."""


def pick_window(windows: Iterable[Mapping[str, Any]], names: Iterable[str]) -> int | None:
    """Return the number of the Lichess window: one that names a player if possible, or the largest.

    A spectator's title names both players, the title of a signed-in player only the opponent.
    """
    names = [name.casefold() for name in names]
    best: tuple[bool, float, int] | None = None
    for window in windows:
        title = str(window.get("kCGWindowName") or "").casefold()
        bounds = window.get("kCGWindowBounds") or {}
        width, height = float(bounds.get("Width", 0)), float(bounds.get("Height", 0))
        if window.get("kCGWindowLayer", 0) != 0 or min(width, height) < MIN_SIDE:
            continue
        if SITE in title:
            named = any(name in title for name in names)
            found = (named, width * height, int(window["kCGWindowNumber"]))
            best = max(best or found, found)
    return best[2] if best else None


def list_windows() -> list[Mapping[str, Any]]:
    """Return the windows now on the screen."""
    import Quartz

    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    return list(Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or [])


def allowed() -> bool:
    """Whether macOS lets this program see other windows. This does not ask the user."""
    import Quartz

    return bool(Quartz.CGPreflightScreenCaptureAccess())


def photograph(window: int) -> Image:
    """Return a picture of one window without its shadow."""
    with tempfile.TemporaryDirectory(prefix="farrook-") as folder:
        path = Path(folder) / "window.bmp"
        subprocess.run(
            ["/usr/sbin/screencapture", "-x", "-o", "-a", "-t", "bmp", f"-l{window}", str(path)],
            check=False,
            capture_output=True,
            timeout=10,
        )
        image = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
    if image is None:
        raise ScreenError("The window with Lichess could not be photographed.")
    if image.shape[1] > MAX_WIDTH:
        height = round(image.shape[0] * MAX_WIDTH / image.shape[1])
        image = cv2.resize(image, (MAX_WIDTH, height), interpolation=cv2.INTER_AREA)
    return np.asarray(image, np.uint8)


class LichessWindow:
    """The browser window with Lichess, found again for every picture."""

    def __init__(self, *names: str) -> None:
        self._names = names

    def require(self, *, opened: bool = True) -> None:
        """Raise :class:`ScreenError` unless a page of Lichess can be seen.

        With ``opened=False`` the page may still be missing, because it will be opened later.
        """
        if sys.platform != "darwin":
            raise ScreenError("Reading Lichess from the screen works only on macOS so far.")
        if not allowed():
            raise ScreenError(
                "macOS does not let this program see the screen. Allow it in System Settings, "
                "Privacy & Security, Screen & System Audio Recording, then restart the program "
                "that FarRook runs in."
            )
        if opened and self._find() is None:
            raise ScreenError(
                f"No window with {SITE} is on the screen. Open any page of {SITE} in your browser "
                "and keep its window visible."
            )

    def capture(self) -> Image | None:
        """Return a picture of the page, or None while the page is not on the screen."""
        window = self._find()
        if window is None:
            return None
        image = photograph(window)
        # The user may have changed the tab in the meantime: then the picture is not of Lichess.
        return image if self._find() == window else None

    def _find(self) -> int | None:
        return pick_window(list_windows(), self._names)
