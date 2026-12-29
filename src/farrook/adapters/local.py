"""LocalBoard: play on our own web board using screenshots and mouse clicks only."""

from types import TracebackType
from typing import Self
from urllib.parse import urlencode, urlsplit

import chess
import cv2
import numpy as np
from playwright.sync_api import Browser, Playwright, sync_playwright

from farrook.adapters.base import MoveRejectedError
from farrook.agent import VisionReader
from farrook.vision.themes import Image

_PROMOTION_ORDER = (chess.QUEEN, chess.KNIGHT, chess.ROOK, chess.BISHOP)


class LocalBoardAdapter:
    """A Chromium page with the local board.

    Playwright objects belong to the thread that created them, so open and use the adapter in the
    same thread.
    """

    def __init__(
        self,
        url: str,
        reader: VisionReader,
        *,
        color: chess.Color = chess.WHITE,
        theme: str = "brown",
        headless: bool = True,
        viewport: tuple[int, int] = (1100, 760),
    ) -> None:
        if urlsplit(url).hostname not in ("127.0.0.1", "localhost"):
            raise ValueError("LocalBoard only works with a board on this computer.")
        side = "white" if color == chess.WHITE else "black"
        self._url = f"{url}?{urlencode({'side': side, 'theme': theme})}"
        self._color = color
        self._reader = reader
        self._headless = headless
        self._viewport = viewport
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    def __enter__(self) -> Self:
        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(headless=self._headless)
            width, height = self._viewport
            self._page = self._browser.new_page(viewport={"width": width, "height": height})
            self._page.goto(self._url)
            self._page.wait_for_function("document.querySelectorAll('.piece').length > 1")
            self._page.wait_for_function("[...document.images].every((i) => i.complete)")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()
        self._browser = self._playwright = None

    def capture(self) -> Image:
        """Return a screenshot of the page as a BGR picture."""
        data = np.frombuffer(self._page.screenshot(scale="css"), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("The screenshot could not be decoded.")
        return np.asarray(image, np.uint8)

    def play(self, move: chess.Move) -> None:
        """Click the two squares and, for a promotion, the chosen piece."""
        self._click(move.from_square)
        self._click(move.to_square)
        if move.promotion is not None:
            step = _PROMOTION_ORDER.index(move.promotion)
            self._click(move.to_square + (-8 if self._color == chess.WHITE else 8) * step)

    def is_my_turn(self) -> bool:
        """Read whose turn it is from the page."""
        turn = self._page.locator("#status").get_attribute("data-turn")
        return turn == ("White" if self._color == chess.WHITE else "Black")

    def game_over(self) -> bool:
        """Read from the page whether the game has ended."""
        return bool(self._page.locator("#status").get_attribute("data-over"))

    def _click(self, square: chess.Square) -> None:
        seen = self._reader.last
        if seen is None:
            raise MoveRejectedError("The board has not been located yet.")
        column, row = chess.square_file(square), 7 - chess.square_rank(square)
        if seen.flipped:
            column, row = 7 - column, 7 - row
        cell = seen.box.size / 8
        self._page.mouse.click(
            seen.box.left + (column + 0.5) * cell, seen.box.top + (row + 0.5) * cell
        )
