"""Shared fixtures. Tests are skipped when the downloads they need are missing."""

import pytest

from farrook.engine import MaiaModel, StockfishEvaluator
from farrook.paths import MissingAssetError, maia_weights_path, stockfish_path
from farrook.vision.classify import classifier_path


def _missing_engines() -> str | None:
    try:
        stockfish_path()
        maia_weights_path("maia3-5m")
    except MissingAssetError as error:
        return str(error)
    return None


def _missing_vision() -> str | None:
    if not classifier_path().is_file():
        return "The board recogniser has not been trained."
    from playwright.sync_api import Error, sync_playwright

    with sync_playwright() as playwright:
        try:
            playwright.chromium.launch().close()
        except Error:
            return "Chromium has not been installed."
    return None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for marker, find_reason in (("engines", _missing_engines), ("vision", _missing_vision)):
        marked = [item for item in items if marker in item.keywords]
        reason = find_reason() if marked else None
        if reason:
            for item in marked:
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(scope="session")
def maia() -> MaiaModel:
    return MaiaModel("maia3-5m")


@pytest.fixture
def stockfish() -> StockfishEvaluator:
    return StockfishEvaluator(nodes=20_000)
