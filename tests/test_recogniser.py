"""Tests with real piece sets and the trained network."""

import random

import pytest

from farrook.vision import BoardRecognizer, NetClassifier
from farrook.vision.synthetic import draw_scene, game_placement
from farrook.vision.themes import themes_dir

pytestmark = pytest.mark.vision


def test_common_themes_are_read() -> None:
    """A smoke test; the real measurement is ``scripts/evaluate_vision.py``."""
    if not (themes_dir() / "pieces").is_dir():
        pytest.skip("The themes have not been downloaded.")
    rng = random.Random(77)
    classifier = NetClassifier()
    correct = 0
    for _ in range(20):
        placement = game_placement(rng, rng.randrange(80))
        scene = draw_scene(
            rng,
            sets=["cburnett", "merida"],
            boards=["brown.png", "blue.png", "green.png"],
            placement=placement,
        )
        seen = BoardRecognizer(classifier).recognise(scene.image)
        correct += seen.placement == placement and seen.flipped == scene.flipped
        # A mistake is tolerable only if the agent would notice it and look again.
        assert seen.placement == placement or seen.min_confidence < 0.9
    assert correct >= 18
