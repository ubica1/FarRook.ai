"""Game tracking: match recognised placements to legal moves."""

from farrook.state.rules import game_outcome
from farrook.state.sync import Observation, StateSyncError, Synchronizer
from farrook.state.tracker import AmbiguousPlacementError, GameTracker, UnexplainedPlacementError

__all__ = [
    "AmbiguousPlacementError",
    "GameTracker",
    "Observation",
    "StateSyncError",
    "Synchronizer",
    "UnexplainedPlacementError",
    "game_outcome",
]
