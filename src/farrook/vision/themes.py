"""Piece sets and boards used to train and test board recognition."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from farrook.paths import MissingAssetError, home

Image = NDArray[np.uint8]

# Class 0 is an empty square; the rest follow this order.
CLASSES = ".PNBRQKpnbrqk"
PIECE_NAMES = ("wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK")

KNOWN_SETS = (
    "cburnett",
    "merida",
    "fantasy",
    "spatial",
    "rhosgfx",
    "pirouetti",
    "mpchess",
    "kiwen-suwi",
    "firi",
    "papercut",
    "pixel",
)
# Never seen in training. Chosen before the first training run.
NEW_SETS = ("chessnut", "celtic", "totoy")
PIECE_SETS = (*KNOWN_SETS, *NEW_SETS)

KNOWN_BOARDS = (
    "blue.png",
    "brown.png",
    "green.png",
    "ic.png",
    "purple.png",
    "blue2.jpg",
    "canvas2.jpg",
    "grey.jpg",
    "leather.jpg",
    "maple.jpg",
    "marble.jpg",
    "metal.jpg",
    "olive.jpg",
    "wood.jpg",
    "wood2.jpg",
    "wood4.jpg",
)
NEW_BOARDS = ("blue3.jpg", "blue-marble.jpg", "green-plastic.png", "maple2.jpg", "wood3.jpg")
BOARDS = (*KNOWN_BOARDS, *NEW_BOARDS)

_HINT = "Run `uv run python scripts/download_themes.py` from the repository root."


def themes_dir() -> Path:
    """Return the folder with rasterised piece sets and boards."""
    return home() / "data" / "themes"


def load_pieces(name: str) -> list[Image]:
    """Load the 12 BGRA pictures of a set in the order of :data:`PIECE_NAMES`."""
    strip = cv2.imread(str(themes_dir() / "pieces" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    if strip is None:
        raise MissingAssetError(f"Piece set {name} was not found. {_HINT}")
    return [np.asarray(part, np.uint8) for part in np.split(strip, len(PIECE_NAMES), axis=1)]


def load_board(name: str) -> Image:
    """Load the BGR picture of an empty board."""
    picture = cv2.imread(str(themes_dir() / "boards" / name), cv2.IMREAD_COLOR)
    if picture is None:
        raise MissingAssetError(f"Board {name} was not found. {_HINT}")
    return np.asarray(picture, np.uint8)
