"""Recognise the piece on each of the 64 squares."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import chess
import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from farrook.paths import MissingAssetError, home
from farrook.vision.locate import BoardBox
from farrook.vision.themes import CLASSES, PIECE_NAMES, Image, load_pieces

SQUARE_PIXELS = 32

Probabilities = NDArray[np.float32]


def crop_squares(image: Image, box: BoardBox) -> Image:
    """Cut the board into 64 pictures, row by row from the top left; shape (64, 32, 32, 3)."""
    side = 8 * SQUARE_PIXELS
    scale = box.size / side
    if scale > 1:
        # Shrink with averaging first: a direct warp would skip pixels and lose thin outlines.
        height, width = image.shape[:2]
        x0, y0 = max(0, int(box.left)), max(0, int(box.top))
        x1, y1 = min(width, int(box.left + box.size) + 1), min(height, int(box.top + box.size) + 1)
        part = image[y0:y1, x0:x1]
        target = (max(1, round((x1 - x0) / scale)), max(1, round((y1 - y0) / scale)))
        source = np.asarray(cv2.resize(part, target, interpolation=cv2.INTER_AREA))
        left, top = (box.left - x0) / scale, (box.top - y0) / scale
        scale = 1.0
    else:
        source, left, top = image, box.left, box.top
    matrix = np.array(
        [[scale, 0, left + scale / 2 - 0.5], [0, scale, top + scale / 2 - 0.5]], np.float32
    )
    board = cv2.warpAffine(
        source,
        matrix,
        (side, side),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    cells = board.reshape(8, SQUARE_PIXELS, 8, SQUARE_PIXELS, 3).swapaxes(1, 2)
    return np.asarray(cells.reshape(64, SQUARE_PIXELS, SQUARE_PIXELS, 3), np.uint8)


def labels_for(placement: str, flipped: bool) -> NDArray[np.int64]:
    """Return the class of each square in the order used by :func:`crop_squares`."""
    board = chess.Board(f"{placement} w - - 0 1")
    labels = np.zeros(64, np.int64)
    for square, piece in board.piece_map().items():
        index = square ^ 56
        labels[63 - index if flipped else index] = CLASSES.index(piece.symbol())
    return labels


class SquareClassifier(Protocol):
    """Anything that turns 64 square pictures into class probabilities."""

    def predict(self, squares: Image) -> Probabilities:
        """Return probabilities of shape (64, 13)."""
        ...


class SquareNet(nn.Module):
    """A small convolutional network for 32x32 colour pictures."""

    def __init__(self) -> None:
        super().__init__()

        def block(inputs: int, outputs: int) -> list[nn.Module]:
            return [
                nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(),
            ]

        self.layers = nn.Sequential(
            *block(3, 32),
            *block(32, 32),
            nn.MaxPool2d(2),
            *block(32, 64),
            *block(64, 64),
            nn.MaxPool2d(2),
            *block(64, 128),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 16, len(CLASSES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits for uint8 pictures of shape (n, 32, 32, 3)."""
        x = x.permute(0, 3, 1, 2).float() / 255
        # Judge shapes relative to the picture's own brightness.
        x = (x - x.mean((1, 2, 3), keepdim=True)) / 0.25
        logits: torch.Tensor = self.layers(x)
        return logits


def classifier_path() -> Path:
    """Return where the trained weights are stored."""
    return home() / "models" / "squares.pt"


class NetClassifier:
    """Square classifier backed by :class:`SquareNet`."""

    def __init__(self, net: SquareNet | None = None) -> None:
        if net is None:
            path = classifier_path()
            if not path.is_file():
                raise MissingAssetError(
                    "The board recogniser has not been trained. "
                    "Run `uv run python scripts/train_vision.py` from the repository root."
                )
            net = SquareNet()
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self._net = net.eval()

    def predict(self, squares: Image) -> Probabilities:
        """Return probabilities of shape (64, 13)."""
        with torch.inference_mode():
            logits = self._net(torch.from_numpy(squares))
            return np.asarray(torch.softmax(logits, -1).numpy(), np.float32)


class TemplateClassifier:
    """The baseline: compare each square with stored pictures of the pieces."""

    # Templates may be shifted by this many pixels against the square.
    _SHIFT = 2

    def __init__(self, sets: Sequence[str]) -> None:
        self._templates: list[tuple[int, NDArray[np.float32], NDArray[np.float32]]] = []
        inner = SQUARE_PIXELS - 2 * self._SHIFT
        for name in sets:
            for index, picture in enumerate(load_pieces(name)[: len(PIECE_NAMES)]):
                small = cv2.resize(
                    picture, (SQUARE_PIXELS, SQUARE_PIXELS), interpolation=cv2.INTER_AREA
                )
                part = small[self._SHIFT :, self._SHIFT :][:inner, :inner].astype(np.float32)
                mask = part[..., 3:] / 255
                self._templates.append((index + 1, part[..., :3], np.repeat(mask, 3, axis=2)))

    def predict(self, squares: Image) -> Probabilities:
        """Return pseudo-probabilities based on the masked colour difference."""
        result = np.zeros((64, len(CLASSES)), np.float32)
        for row, square in enumerate(squares.astype(np.float32)):
            edge = np.concatenate([square[:3, :3], square[:3, -3:], square[-3:, :3]])
            background = np.median(edge.reshape(-1, 3), axis=0)
            errors = np.full(len(CLASSES), 1e9, np.float32)
            # An empty square is a template of the background alone.
            errors[0] = np.sqrt(np.mean((square[3:-3, 3:-3] - background) ** 2))
            for label, colour, mask in self._templates:
                model = colour * mask + background * (1 - mask)
                # Sum of squared differences at every shift.
                error = cv2.matchTemplate(square, model.astype(np.float32), cv2.TM_SQDIFF).min()
                errors[label] = min(errors[label], np.sqrt(max(0.0, error) / model.size))
            scores = np.exp(-(errors - errors.min()) / 4)
            result[row] = scores / scores.sum()
        return result
