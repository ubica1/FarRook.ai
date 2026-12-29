"""Draw screenshots of chess boards with exact labels."""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import chess
import cv2
import numpy as np

from farrook.vision.themes import CLASSES, Image, load_board, load_pieces


@dataclass(frozen=True)
class Scene:
    """A page picture, the board rectangle in it, and what is on the board."""

    image: Image
    left: float
    top: float
    size: float
    placement: str
    flipped: bool


def random_placement(rng: random.Random) -> str:
    """Scatter pieces at random; classes are far more balanced than in real games."""
    board = chess.Board(None)
    density = rng.uniform(0.2, 0.7)
    for square in chess.SQUARES:
        if rng.random() < density:
            board.set_piece_at(square, chess.Piece.from_symbol(rng.choice(CLASSES[1:])))
    return board.board_fen()


def game_placement(rng: random.Random, plies: int | None = None) -> str:
    """Return a placement from a random legal game."""
    board = chess.Board()
    for _ in range(rng.randrange(120) if plies is None else plies):
        moves = list(board.legal_moves)
        if not moves:
            break
        board.push(rng.choice(moves))
    return board.board_fen()


@cache
def _pieces(name: str) -> tuple[Image, ...]:
    return tuple(load_pieces(name))


@cache
def _board(name: str) -> Image:
    return load_board(name)


def _vary(pieces: Sequence[Image], rng: random.Random) -> list[Image]:
    """Turn a piece set into a new-looking one: other proportions, outlines and colours."""
    size = pieces[0].shape[0]
    stretch, squeeze = rng.uniform(0.82, 1.12), rng.uniform(0.85, 1.12)
    shear = rng.gauss(0, 0.05)
    matrix = np.array(
        [
            [stretch, shear, size * (1 - stretch - shear) / 2],
            [0, squeeze, size * (1 - squeeze) * rng.uniform(0.3, 0.9)],
        ],
        np.float32,
    )
    mirror = rng.random() < 0.3
    thicken = rng.choice([0, 0, 2, 4, 6])
    gamma = rng.uniform(0.6, 1.6)
    recolour = rng.random() < 0.5
    result = []
    for index, piece in enumerate(pieces):
        art = piece.copy()
        if recolour:
            # Map brightness to a random pair of colours; White stays lighter than Black.
            white = index < 6
            random_state = random.Random(f"{stretch}{white}")
            low, high = (0, 110) if white else (0, 60)
            ink = np.array([random_state.uniform(low, high) for _ in range(3)])
            low, high = (195, 255) if white else (60, 150)
            fill = np.array([random_state.uniform(low, high) for _ in range(3)])
            gray = cv2.cvtColor(piece[..., :3], cv2.COLOR_BGR2GRAY)[..., None] / 255
            art[..., :3] = (ink + (fill - ink) * gray**gamma).astype(np.uint8)
        art = np.asarray(cv2.warpAffine(art, matrix, (size, size), flags=cv2.INTER_AREA), np.uint8)
        if thicken:
            # Draw a wider dark silhouette under the piece.
            wide = cv2.dilate(art[..., 3], np.ones((thicken, thicken), np.uint8))
            inner = art[..., 3:].astype(np.float32) / 255
            edge = np.zeros_like(art[..., :3]) if index < 6 else np.full_like(art[..., :3], 25)
            art[..., :3] = (art[..., :3] * inner + edge * (1 - inner)).astype(np.uint8)
            art[..., 3] = wide
        result.append(np.asarray(art[:, ::-1] if mirror else art))
    return result


def _blend(target: Image, source: Image, alpha: np.ndarray) -> None:
    """Draw ``source`` over ``target`` in place."""
    weight = alpha[..., None].astype(np.float32)
    target[:] = (source * weight + target * (1 - weight)).astype(np.uint8)


def _colour(rng: random.Random) -> tuple[int, int, int]:
    return rng.randrange(256), rng.randrange(256), rng.randrange(256)


def _squares(size: int, name: str | None, rng: random.Random) -> Image:
    """Draw an empty board: a picture, or two plain colours when ``name`` is None."""
    if name is not None:
        return np.asarray(cv2.resize(_board(name), (size, size), interpolation=cv2.INTER_AREA))
    while True:
        light, dark = np.array(_colour(rng)), np.array(_colour(rng))
        gap = float((light - dark) @ (0.114, 0.587, 0.299))
        if 25 < gap < 170:
            break
    edges = np.linspace(0, size, 9).round().astype(int)
    index = np.searchsorted(edges, np.arange(size), side="right") - 1
    parity = (index[:, None] + index[None, :]) % 2
    return np.where(parity[..., None] == 0, light, dark).astype(np.uint8)


def _decorate(board: Image, rng: random.Random) -> None:
    """Add what chess sites draw under the pieces: highlights, a check glow and coordinates."""
    size = len(board)
    cell = size / 8

    def area(square: int) -> tuple[slice, slice]:
        row, column = divmod(square, 8)
        return (
            slice(round(row * cell), round((row + 1) * cell)),
            slice(round(column * cell), round((column + 1) * cell)),
        )

    if rng.random() < 0.7:
        colour = rng.choice([(0, 199, 155), (105, 246, 246), (80, 200, 255), _colour(rng)])
        for square in rng.sample(range(64), rng.choice([2, 2, 2, 3])):
            part = board[area(square)]
            _blend(
                part, np.full_like(part, colour), np.full(part.shape[:2], rng.uniform(0.25, 0.65))
            )
    if rng.random() < 0.2:
        part = board[area(rng.randrange(64))]
        rows, columns = np.mgrid[: part.shape[0], : part.shape[1]] / cell - 0.5
        glow = np.clip(1.2 - 2 * np.hypot(rows, columns), 0, 1) * rng.uniform(0.6, 1)
        _blend(part, np.full_like(part, (0, 0, 255)), glow)
    if rng.random() < 0.6:
        scale = cell / 170
        for i in range(8):
            for text, x, y in (
                ("abcdefgh"[i], (i + 0.05) * cell, size - 0.06 * cell),
                (str(i + 1), size - 0.2 * cell, (7 - i + 0.22) * cell),
            ):
                shade = int(board[min(size - 1, int(y)), min(size - 1, int(x))].mean())
                ink = (240, 240, 240) if shade < 130 else (90, 90, 90)
                cv2.putText(board, text, (int(x), int(y)), 0, scale, ink, 1, cv2.LINE_AA)


def _annotate(board: Image, rng: random.Random, chance: float) -> None:
    """Add what chess sites draw over the pieces: legal-move dots, circles and arrows."""
    cell = len(board) / 8

    def centre(square: int) -> tuple[int, int]:
        return round((square % 8 + 0.5) * cell), round((square // 8 + 0.5) * cell)

    if rng.random() < chance:
        layer = board.copy()
        for square in rng.sample(range(64), rng.randrange(1, 9)):
            if rng.random() < 0.7:
                cv2.circle(layer, centre(square), round(cell * 0.15), (30, 85, 20), -1, cv2.LINE_AA)
            else:
                width = max(1, round(cell * 0.08))
                cv2.circle(
                    layer, centre(square), round(cell * 0.46), (30, 85, 20), width, cv2.LINE_AA
                )
        board[:] = cv2.addWeighted(layer, 0.5, board, 0.5, 0)
    if rng.random() < chance:
        layer = board.copy()
        for _ in range(rng.randrange(1, 4)):
            start, end = rng.sample(range(64), 2)
            colour = rng.choice([(27, 120, 21), (32, 32, 136), (136, 48, 0), (0, 143, 230)])
            width = max(2, round(cell * rng.uniform(0.1, 0.18)))
            cv2.arrowedLine(
                layer, centre(start), centre(end), colour, width, cv2.LINE_AA, tipLength=0.15
            )
        opacity = rng.uniform(0.4, 0.75)
        board[:] = cv2.addWeighted(layer, opacity, board, 1 - opacity, 0)


def _page(width: int, height: int, rng: random.Random) -> Image:
    """Draw a page with panels and text for the board to lie on."""
    base = rng.choice([(33, 21, 22), (237, 235, 237), (255, 255, 255), _colour(rng)])
    page = np.full((height, width, 3), base, np.uint8)
    for _ in range(rng.randrange(6)):
        x, y = rng.randrange(width), rng.randrange(height)
        corner = (x + rng.randrange(30, 300), y + rng.randrange(20, 300))
        cv2.rectangle(page, (x, y), corner, _colour(rng), rng.choice([-1, 1, 2]))
    for _ in range(rng.randrange(12)):
        text = "".join(rng.choice("abcdefgh12345678 NBRQKx+") for _ in range(rng.randrange(3, 20)))
        where = (rng.randrange(width), rng.randrange(height))
        cv2.putText(page, text, where, 0, rng.uniform(0.35, 0.8), _colour(rng), 1, cv2.LINE_AA)
    return page


def draw_scene(
    rng: random.Random,
    *,
    sets: Sequence[str],
    boards: Sequence[str | None],
    placement: str,
    page: bool = True,
    vary: bool = False,
    marks: float = 0.25,
) -> Scene:
    """Draw a random screenshot of ``placement``.

    ``vary`` also changes the look of the pieces, which helps training but is not a real theme.
    ``marks`` is the chance of dots and that of arrows over the pieces.
    """
    size = round(rng.triangular(200, 1100, 480))
    cell = size / 8
    flipped = rng.random() < 0.5
    board = _squares(size, rng.choice(boards), rng)
    _decorate(board, rng)
    pieces: Sequence[Image] = _pieces(rng.choice(sets))
    if vary:
        pieces = _vary(pieces, rng)
    extent = round(cell * rng.choice([1.0, 1.0, rng.uniform(0.82, 1.0)]))
    method = rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR])
    resized: dict[int, Image] = {}
    for square, piece in chess.Board(f"{placement} w - - 0 1").piece_map().items():
        index = CLASSES.index(piece.symbol()) - 1
        if index not in resized:
            resized[index] = np.asarray(
                cv2.resize(pieces[index], (extent, extent), interpolation=method), np.uint8
            )
        column, row = chess.square_file(square), 7 - chess.square_rank(square)
        if flipped:
            column, row = 7 - column, 7 - row
        x = min(size - extent, round(column * cell + (cell - extent) / 2))
        y = min(size - extent, round(row * cell + (cell - extent) / 2))
        art = resized[index]
        _blend(board[y : y + extent, x : x + extent], art[..., :3], art[..., 3] / 255)
    _annotate(board, rng, marks)

    left = top = 0
    image = board
    if page:
        left, top = rng.randrange(10, 400), rng.randrange(10, 200)
        width, height = left + size + rng.randrange(10, 500), top + size + rng.randrange(10, 200)
        image = _page(width, height, rng)
        if rng.random() < 0.3:
            frame = rng.randrange(1, 25)
            corner = (left + size + frame, top + size + frame)
            cv2.rectangle(image, (left - frame, top - frame), corner, _colour(rng), -1)
        image[top : top + size, left : left + size] = board
    if rng.random() < 0.6:
        quality = [cv2.IMWRITE_JPEG_QUALITY, rng.randrange(35, 96)]
        encoded = cv2.imencode(".jpg", image, quality)[1]
        image = np.asarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR), np.uint8)
    return Scene(image, left, top, size, placement, flipped)
