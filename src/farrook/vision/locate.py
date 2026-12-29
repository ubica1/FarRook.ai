"""Find an axis-aligned chess board in a screenshot.

At the 49 inner crossings of a board the four neighbouring squares alternate between light and
dark, and pieces rarely reach so close to the corners of their squares. The board is the 7x7
lattice on which this pattern is the strongest.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray

from farrook.vision.themes import Image

Floats = NDArray[np.float32]

_SEARCH_PIXELS = 480
_MIN_BOARD = 160
_CONTRAST = 6.0


@dataclass(frozen=True)
class BoardBox:
    """The board rectangle in pixels. ``score`` is 1 for a perfect pattern."""

    left: float
    top: float
    size: float
    score: float


def _crossings(gray: Floats, reach: int) -> Floats:
    """Return how strongly each pixel looks like a crossing, from -1 to 1.

    The value at (y, x) describes the corner shared by pixels (y-1, x-1) and (y, x).
    """
    height, width = gray.shape
    padded = cv2.copyMakeBorder(gray, reach, reach, reach, reach, cv2.BORDER_REPLICATE)
    table = cv2.integral(padded, sdepth=cv2.CV_64F)

    def mean(dy: int, dx: int) -> NDArray[np.float64]:
        y, x = reach + dy, reach + dx
        a = table[y : y + height, x : x + width]
        b = table[y + reach : y + reach + height, x : x + width]
        c = table[y : y + height, x + reach : x + reach + width]
        d = table[y + reach : y + reach + height, x + reach : x + reach + width]
        result: NDArray[np.float64] = (d - b - c + a) / reach**2
        return result

    first, second = mean(-reach, -reach), mean(0, 0)
    third, fourth = mean(-reach, 0), mean(0, -reach)
    # Both light squares must be lighter than both dark ones; an ordinary edge gives zero.
    light = np.minimum(first, second) - np.maximum(third, fourth)
    dark = np.minimum(third, fourth) - np.maximum(first, second)
    contrast: Floats = np.tanh((np.maximum(light, 0) - np.maximum(dark, 0)) / _CONTRAST).astype(
        np.float32
    )
    return contrast


def _lattice(response: Floats, cell: float) -> tuple[float, int, int]:
    """Return the best score and board corner for one square size."""
    offsets = [round(cell * k) for k in range(1, 8)]
    height, width = response.shape
    rows, columns = height - round(8 * cell) + 1, width - round(8 * cell) + 1
    if rows <= 0 or columns <= 0:
        return -1.0, 0, 0
    partial = np.zeros((height, columns), np.float32)
    for k, offset in enumerate(offsets):
        partial += (1 if k % 2 == 0 else -1) * response[:, offset : offset + columns]
    total = np.zeros((rows, columns), np.float32)
    for k, offset in enumerate(offsets):
        total += (1 if k % 2 == 0 else -1) * partial[offset : offset + rows]
    y, x = np.unravel_index(int(total.argmax()), total.shape)
    return float(total[y, x]) / 49, int(y), int(x)


_SIGNS = np.array([[1 if (i + j) % 2 == 0 else -1 for j in range(7)] for i in range(7)])


def _score(response: Floats, left: float, top: float, size: float) -> float:
    """Return the pattern strength of one exact board position."""
    steps = np.arange(1, 8) * size / 8
    ys, xs = np.rint(top + steps).astype(int), np.rint(left + steps).astype(int)
    height, width = response.shape
    if ys[0] < 0 or xs[0] < 0 or ys[-1] >= height or xs[-1] >= width:
        return -1.0
    return float((response[ys[:, None], xs] * _SIGNS).mean())


def _climb(response: Floats, box: BoardBox) -> BoardBox:
    """Improve the position and size, first in large steps, then by pixels."""
    best = replace(box, score=-1.0)
    slack = max(2, round(box.size / 8 * 0.12))
    step = max(1, slack // 3)
    while True:
        centre = best
        moves = range(-slack, slack + 1, step)
        for delta in moves:
            for dy in moves:
                for dx in moves:
                    left, top = centre.left + dx - delta / 2, centre.top + dy - delta / 2
                    score = _score(response, left, top, centre.size + delta)
                    if score > best.score:
                        best = BoardBox(left, top, centre.size + delta, score)
        if step == 1:
            return best
        slack, step = step, max(1, step // 3)


def _refine(gray: Floats, box: BoardBox) -> BoardBox:
    """Find the exact board at full resolution, starting from a rough position."""
    cell = box.size / 8
    response = _crossings(gray, max(2, round(cell * 0.08)))
    best = _climb(response, box)
    # A lattice that is one square off still matches most crossings, so compare the neighbours.
    cell = best.size / 8
    neighbours = [
        replace(best, left=best.left + dx * cell, top=best.top + dy * cell)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if dx or dy
    ]
    rival = max(neighbours, key=lambda b: _score(response, b.left, b.top, b.size))
    if _score(response, rival.left, rival.top, rival.size) > best.score:
        best = _climb(response, rival)
    return best


def locate_board(image: Image, *, min_score: float = 0.5) -> BoardBox | None:
    """Find the board, or return None when no lattice is convincing."""
    gray = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), np.float32)
    shrink = min(1.0, _SEARCH_PIXELS / min(gray.shape))
    height, width = (round(side * shrink) for side in gray.shape)
    small = np.asarray(cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA), np.float32)
    # Response windows that suit small and large squares.
    responses = {reach: _crossings(small, reach) for reach in (2, 4)}
    best = BoardBox(0, 0, 0, -1.0)
    size = _MIN_BOARD * shrink
    while size <= min(height, width):
        cell = size / 8
        score, y, x = _lattice(responses[2 if cell < 36 else 4], cell)
        if score > best.score:
            best = BoardBox(x / shrink, y / shrink, size / shrink, score)
        size += max(1.0, size / 160)
    if best.score < min_score * 0.6:
        return None
    best = _refine(gray, best)
    return best if best.score >= min_score else None
