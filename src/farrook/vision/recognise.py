"""From a screenshot to a placement, with a confidence for every square."""

from dataclasses import dataclass

import chess
import numpy as np

from farrook.vision.classify import NetClassifier, Probabilities, SquareClassifier, crop_squares
from farrook.vision.locate import BoardBox, locate_board
from farrook.vision.themes import CLASSES, Image


class BoardNotFoundError(RuntimeError):
    """No chess board was found in the picture."""


@dataclass(frozen=True)
class Recognition:
    """What the picture shows.

    ``confidence`` holds the probability of the chosen class for each square, from a1 to h8.
    """

    placement: str
    confidence: tuple[float, ...]
    flipped: bool
    orientation_confidence: float
    box: BoardBox

    @property
    def min_confidence(self) -> float:
        """Confidence of the least certain square."""
        return min(self.confidence)


def _to_board(labels: np.ndarray, flipped: bool) -> chess.Board:
    board = chess.Board(None)
    for index, label in enumerate(labels[::-1] if flipped else labels):
        if label:
            board.set_piece_at(index ^ 56, chess.Piece.from_symbol(CLASSES[label]))
    return board


def orientation(labels: np.ndarray) -> tuple[bool, float]:
    """Guess whether Black is at the bottom, and how certain that is (0.5 to 1).

    White's pieces, and above all its king and pawns, stay closer to White's side.
    """
    rows = np.arange(64) // 8 - 3.5
    evidence = 0.0
    for symbol, weight in {"P": 1.0, "K": 0.6, "R": 0.3, "N": 0.2, "B": 0.2, "Q": 0.15}.items():
        for is_white in (True, False):
            label = CLASSES.index(symbol if is_white else symbol.lower())
            towards_bottom = float(rows[labels == label].sum())
            evidence += weight * (towards_bottom if is_white else -towards_bottom)
    # Pawns never stand on the first or the last rank, so they say nothing certain on their own.
    probability = 1 / (1 + float(np.exp(-abs(evidence) / 2)))
    return evidence < 0, probability


class BoardRecognizer:
    """Find the board, classify its squares and work out the orientation.

    The board location is remembered and only checked again when recognition becomes uncertain, so
    later frames of the same game are fast.
    """

    def __init__(self, classifier: SquareClassifier | None = None) -> None:
        self._classifier = classifier or NetClassifier()
        self._box: BoardBox | None = None
        self._shape: tuple[int, ...] = ()

    def recognise(self, image: Image, *, flipped: bool | None = None) -> Recognition:
        """Read a BGR picture. Pass ``flipped`` when the orientation is already known."""
        box, probabilities = self._read(image)
        labels = probabilities.argmax(1)
        certainty = 1.0
        if flipped is None:
            flipped, certainty = orientation(labels)
        best = probabilities.max(1)
        ordered = best[::-1] if flipped else best
        confidence = tuple(float(ordered[square ^ 56]) for square in chess.SQUARES)
        return Recognition(
            _to_board(labels, flipped).board_fen(), confidence, flipped, certainty, box
        )

    def _read(self, image: Image) -> tuple[BoardBox, Probabilities]:
        if self._box is not None and image.shape == self._shape:
            probabilities = self._classifier.predict(crop_squares(image, self._box))
            if probabilities.max(1).min() > 0.9:
                return self._box, probabilities
        box = locate_board(image)
        if box is None:
            self._box = None
            raise BoardNotFoundError("No chess board was found in the picture.")
        self._box, self._shape = box, image.shape
        return box, self._classifier.predict(crop_squares(image, box))
