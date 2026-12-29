"""Rows of the move log: every considered move with the numbers behind the decision."""

import csv
from pathlib import Path
from typing import TextIO

import chess
import chess.pgn

from farrook.policy import Decision


def decision_rows(
    game: int, board: chess.Board, decision: Decision, *, elo: int, think: float | None = None
) -> list[dict[str, object]]:
    """Describe a decision made in ``board``: one row for each considered move.

    ``seconds`` is the computing time and ``think`` the human-like time shown to the opponent.
    """
    shared: dict[str, object] = {
        "game": game,
        "ply": board.ply() + 1,
        "side": chess.COLOR_NAMES[board.turn],
        "elo": elo,
    }
    timing: dict[str, object] = {
        "seconds": f"{decision.seconds:.3f}",
        "think": "" if think is None else f"{think:.2f}",
    }
    rows = [
        {
            **shared,
            "move": candidate.move.uci(),
            "probability": f"{candidate.probability:.5f}",
            "loss": "" if candidate.loss is None else f"{candidate.loss:.3f}",
            "style": "" if candidate.style is None else f"{candidate.style:.3f}",
            "weight": f"{candidate.weight:.5f}",
            "chosen": int(candidate.move == decision.move),
            **timing,
        }
        for candidate in decision.candidates
    ]
    if rows:
        return rows
    # The MaxStrength preset asks Stockfish directly and has no candidates.
    empty = dict.fromkeys(("probability", "loss", "style", "weight"), "")
    return [{**shared, "move": decision.move.uci(), **empty, "chosen": 1, **timing}]


class GameLog:
    """Writes ``games.pgn`` and ``moves.csv`` into a new folder."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=False)
        self.folder = folder
        self._pgn: TextIO = (folder / "games.pgn").open("w", encoding="utf-8")
        self._csv: TextIO = (folder / "moves.csv").open("w", encoding="utf-8", newline="")
        self._writer: csv.DictWriter[str] | None = None

    def add_rows(self, rows: list[dict[str, object]]) -> None:
        """Append rows to ``moves.csv``."""
        if self._writer is None and rows:
            self._writer = csv.DictWriter(self._csv, list(rows[0]))
            self._writer.writeheader()
        if self._writer is not None:
            self._writer.writerows(rows)
        self._csv.flush()

    def add_game(self, pgn: str) -> None:
        """Append a finished game to ``games.pgn``."""
        print(pgn, end="\n\n", file=self._pgn, flush=True)

    def close(self) -> None:
        """Close both files."""
        self._pgn.close()
        self._csv.close()

    def __enter__(self) -> "GameLog":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
