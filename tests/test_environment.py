"""Guards against dependency conflicts that would break a fresh installation."""

from importlib.metadata import PackageNotFoundError, version

import chess
import pytest


def test_only_the_modern_chess_package_is_installed() -> None:
    assert chess.__version__ == version("chess")
    with pytest.raises(PackageNotFoundError):
        version("python-chess")
