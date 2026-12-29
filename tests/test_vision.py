"""Tests for board recognition. They draw their own pieces, so no downloads are needed."""

import random

import chess
import cv2
import numpy as np
import pytest

from farrook.vision import BoardBox, BoardNotFoundError, BoardRecognizer, locate_board
from farrook.vision import synthetic as synthetic_module
from farrook.vision.classify import SquareNet, crop_squares, labels_for
from farrook.vision.recognise import orientation
from farrook.vision.synthetic import draw_scene, game_placement
from farrook.vision.themes import CLASSES, PIECE_NAMES, Image

START = chess.STARTING_BOARD_FEN


def plain_pieces() -> tuple[Image, ...]:
    """Discs with a letter: enough to test geometry without real piece sets."""
    result = []
    for name in PIECE_NAMES:
        picture = np.zeros((128, 128, 4), np.uint8)
        fill, ink = ((250, 250, 250, 255), (0, 0, 0, 255))
        if name[0] == "b":
            fill, ink = ink, fill
        cv2.circle(picture, (64, 64), 44, fill, -1)
        cv2.putText(picture, name[1], (40, 84), 0, 2, ink, 5)
        result.append(picture)
    return tuple(result)


@pytest.fixture(autouse=True)
def _own_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    pieces = plain_pieces()
    monkeypatch.setattr(synthetic_module, "_pieces", lambda _: pieces)


class Oracle:
    """A classifier that knows the answer, so that only the rest of the pipeline is tested."""

    def __init__(self, labels: np.ndarray, confidence: float = 0.99) -> None:
        self.probabilities = np.full((64, 13), (1 - confidence) / 12, np.float32)
        self.probabilities[np.arange(64), labels] = confidence

    def predict(self, squares: Image) -> np.ndarray:
        assert squares.shape == (64, 32, 32, 3)
        return self.probabilities


@pytest.mark.parametrize("seed", range(12))
def test_board_is_found_on_a_busy_page(seed: int) -> None:
    rng = random.Random(seed)
    scene = draw_scene(rng, sets=["any"], boards=[None], placement=game_placement(rng))
    box = locate_board(scene.image)
    assert box is not None
    tolerance = scene.size / 8 * 0.06
    assert box.left == pytest.approx(scene.left, abs=tolerance)
    assert box.top == pytest.approx(scene.top, abs=tolerance)
    assert box.size == pytest.approx(scene.size, abs=tolerance)


def test_page_without_a_board_is_rejected() -> None:
    page = np.full((600, 800, 3), 240, np.uint8)
    cv2.rectangle(page, (100, 100), (500, 500), (30, 90, 160), -1)
    for x in range(100, 500, 50):
        cv2.line(page, (x, 100), (x, 500), (0, 0, 0), 2)
        cv2.line(page, (100, x), (500, x), (0, 0, 0), 2)
    assert locate_board(page) is None
    with pytest.raises(BoardNotFoundError):
        BoardRecognizer(Oracle(np.zeros(64, int))).recognise(page)


@pytest.mark.parametrize("size", [203, 256, 480, 1001])
def test_squares_are_cut_in_order(size: int) -> None:
    edges = np.linspace(0, size, 9).round().astype(int)
    image = np.zeros((size + 30, size + 20, 3), np.uint8)
    for row in range(8):
        for column in range(8):
            image[
                5 + edges[row] : 5 + edges[row + 1], 9 + edges[column] : 9 + edges[column + 1]
            ] = (row * 8 + column) * 4
    squares = crop_squares(image, BoardBox(9, 5, size, 1.0))
    centres = squares[:, 8:24, 8:24].reshape(64, -1)
    assert (centres.min(1) == centres.max(1)).all()
    assert centres[:, 0].tolist() == [i * 4 for i in range(64)]


@pytest.mark.parametrize("flipped", [False, True])
def test_flipped_board_is_read_correctly(flipped: bool) -> None:
    rng = random.Random(3)
    placement = "r3k2r/pp1n1ppp/2p1pn2/8/3P4/2N2N2/PPP2PPP/R3K2R"
    scene = draw_scene(rng, sets=["any"], boards=[None], placement=placement)
    labels = labels_for(placement, flipped)
    seen = BoardRecognizer(Oracle(labels)).recognise(scene.image)
    assert seen.placement == placement
    assert seen.flipped == flipped
    assert seen.orientation_confidence > 0.9
    assert seen.min_confidence == pytest.approx(0.99)


def test_confidence_belongs_to_the_right_square() -> None:
    oracle = Oracle(labels_for(START, True))
    # With Black at the bottom the first picture (top left) is h1.
    oracle.probabilities[0] = 0.4 / 12
    oracle.probabilities[0, CLASSES.index("R")] = 0.6
    scene = draw_scene(random.Random(1), sets=["any"], boards=[None], placement=START)
    seen = BoardRecognizer(oracle).recognise(scene.image)
    assert seen.confidence[chess.H1] == pytest.approx(0.6)
    assert seen.confidence[chess.A8] == pytest.approx(0.99)


def test_orientation_is_uncertain_without_evidence() -> None:
    assert orientation(np.zeros(64, int))[1] == pytest.approx(0.5)


def test_board_that_moved_is_found_again() -> None:
    """The remembered location must not survive a page that scrolled."""
    rng = random.Random(5)
    first = draw_scene(rng, sets=["any"], boards=[None], placement=START)
    moved = np.roll(first.image, 7, axis=1)
    labels = labels_for(START, False)

    class Sharp(Oracle):
        reference: np.ndarray

        def predict(self, squares: Image) -> np.ndarray:
            same = np.abs(squares.astype(int) - self.reference).mean() < 2
            return self.probabilities if same else np.full((64, 13), 1 / 13, np.float32)

    oracle = Sharp(labels)
    recognizer = BoardRecognizer(oracle)
    box = locate_board(first.image)
    assert box is not None
    oracle.reference = crop_squares(first.image, box).astype(int)
    assert recognizer.recognise(first.image).box.left == pytest.approx(first.left, abs=1.5)
    assert recognizer.recognise(moved).box.left == pytest.approx(first.left + 7, abs=1.5)


def test_network_output_shape() -> None:
    import torch

    net = SquareNet().eval()
    assert net(torch.zeros(64, 32, 32, 3, dtype=torch.uint8)).shape == (64, 13)
