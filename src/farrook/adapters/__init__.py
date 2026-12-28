"""Board adapters: LocalBoard, LichessBot and SelfPlay."""

from farrook.adapters.base import BoardAdapter, MoveRejectedError
from farrook.adapters.selfplay import SelfPlayAdapter, SelfPlayTable

__all__ = ["BoardAdapter", "MoveRejectedError", "SelfPlayAdapter", "SelfPlayTable"]
