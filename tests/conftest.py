"""Shared fixtures. Tests marked ``engines`` are skipped when the downloads are missing."""

import pytest

from farrook.engine import MaiaModel, StockfishEvaluator
from farrook.paths import MissingAssetError, maia_weights_path, stockfish_path


def _missing_assets() -> str | None:
    try:
        stockfish_path()
        maia_weights_path("maia3-5m")
    except MissingAssetError as error:
        return str(error)
    return None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    reason = _missing_assets()
    if reason is None:
        return
    for item in items:
        if "engines" in item.keywords:
            item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(scope="session")
def maia() -> MaiaModel:
    return MaiaModel("maia3-5m")


@pytest.fixture
def stockfish() -> StockfishEvaluator:
    return StockfishEvaluator(nodes=20_000)
