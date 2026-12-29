"""Locations of downloaded engines and model weights."""

import os
import shutil
from pathlib import Path


class MissingAssetError(FileNotFoundError):
    """An engine binary or a weights file has not been downloaded."""


_HINT = "Run `uv run python scripts/download_engines.py` from the repository root."


def home() -> Path:
    """Return the folder that holds ``engines/`` and ``models/`` (default: current folder)."""
    return Path(os.environ.get("FARROOK_HOME", "."))


def stockfish_path() -> Path:
    """Find Stockfish: ``FARROOK_STOCKFISH``, then ``engines/``, then ``PATH``."""
    configured = os.environ.get("FARROOK_STOCKFISH")
    if configured:
        path = Path(configured)
        if path.is_file():
            return path
        raise MissingAssetError("FARROOK_STOCKFISH does not point to a file.")
    local = home() / "engines" / "stockfish"
    if local.is_file():
        return local
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    raise MissingAssetError(f"Stockfish was not found. {_HINT}")


def maia_weights_path(model: str) -> Path:
    """Find the weights of a Maia-3 model such as ``maia3-5m``."""
    path = home() / "models" / f"{model}.pt"
    if path.is_file():
        return path
    raise MissingAssetError(f"Weights for {model} were not found. {_HINT}")


def config_path(name: str) -> Path:
    """Find a file in ``configs/``: under :func:`home`, then in the source checkout."""
    for root in (home(), Path(__file__).resolve().parents[2]):
        path = root / "configs" / name
        if path.is_file():
            return path
    raise MissingAssetError(f"configs/{name} was not found. Run from the repository root.")
