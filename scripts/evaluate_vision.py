"""Measure recognition of full screenshots on known and new themes."""

import argparse
import json
import multiprocessing
import random
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import chess
import cv2
import numpy as np
import torch

from farrook.vision import BoardNotFoundError, BoardRecognizer, NetClassifier, TemplateClassifier
from farrook.vision.synthetic import draw_scene, game_placement
from farrook.vision.themes import KNOWN_BOARDS, KNOWN_SETS, NEW_BOARDS, NEW_SETS

ROOT = Path(__file__).resolve().parent.parent
PLAIN: tuple[str | None, ...] = (None,) * 8
GROUPS: dict[str, tuple[Sequence[str], Sequence[str | None]]] = {
    "known themes": (KNOWN_SETS, (*KNOWN_BOARDS, *PLAIN)),
    "new boards, known pieces": (KNOWN_SETS, NEW_BOARDS),
    "known boards, new pieces": (NEW_SETS, (*KNOWN_BOARDS, *PLAIN)),
    "new boards and pieces": (NEW_SETS, NEW_BOARDS),
}


def wilson(successes: int, total: int) -> tuple[float, float]:
    """Return the 95% confidence interval of a share."""
    z, p = 1.96, successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / (1 + z * z / total)
    return round(centre - half, 4), round(centre + half, 4)


@dataclass
class Tally:
    """Counts from a series of screenshots."""

    correct: int = 0
    confident_wrong: int = 0
    orientation: int = 0
    mistakes: Counter[str] = field(default_factory=Counter)
    times: list[float] = field(default_factory=list)
    repeat_times: list[float] = field(default_factory=list)

    def add(self, other: "Tally") -> None:
        """Include the counts of another series."""
        self.correct += other.correct
        self.confident_wrong += other.confident_wrong
        self.orientation += other.orientation
        self.mistakes += other.mistakes
        self.times += other.times
        self.repeat_times += other.repeat_times


def check(task: tuple[str, str, int, int]) -> Tally:
    """Read ``count`` generated screenshots; the seeds are disjoint from the training seeds."""
    method, group, seed, count = task
    # Workers would compete for the same cores.
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rng = random.Random(900_000_000 + seed)
    sets, boards = GROUPS[group]
    classifier = NetClassifier() if method == "cnn" else TemplateClassifier(KNOWN_SETS)
    tally = Tally()
    for _ in range(count):
        placement = game_placement(rng, rng.randrange(100))
        scene = draw_scene(rng, sets=sets, boards=boards, placement=placement)
        recognizer = BoardRecognizer(classifier)
        started = time.perf_counter()
        try:
            seen = recognizer.recognise(scene.image, flipped=scene.flipped)
        except BoardNotFoundError:
            tally.mistakes["board not found"] += 1
            continue
        tally.times.append(time.perf_counter() - started)
        started = time.perf_counter()
        tally.orientation += recognizer.recognise(scene.image).flipped == scene.flipped
        tally.repeat_times.append(time.perf_counter() - started)
        if seen.placement == placement:
            tally.correct += 1
            continue
        tally.confident_wrong += seen.min_confidence >= 0.9
        truth, found = chess.Board(f"{placement} w - - 0 1"), chess.Board(f"{seen.placement} w - -")
        for square in chess.SQUARES:
            a, b = truth.piece_at(square), found.piece_at(square)
            if a != b:
                tally.mistakes[f"{a or '.'} read as {b or '.'}"] += 1
    return tally


def main() -> int:
    """Run every group and save the result to ``runs/evaluation``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", type=int, default=1000, help="boards per group for the CNN")
    parser.add_argument("--template-boards", type=int, default=120)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    args = parser.parse_args()
    parts = args.workers * 2
    result: dict[str, object] = {}
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for method, boards in (("cnn", args.boards), ("templates", args.template_boards)):
            if not boards:
                continue
            for group in args.groups:
                each = max(1, boards // parts)
                tasks = [(method, group, args.seed + 1000 * i, each) for i in range(parts)]
                found = pool.map(check, tasks)
                total = each * parts
                tally = Tally()
                for part in found:
                    tally.add(part)
                result[f"{method}: {group}"] = row = {
                    "boards": total,
                    "correct": round(tally.correct / total, 4),
                    "interval": wilson(tally.correct, total),
                    "wrong but confident": tally.confident_wrong,
                    "orientation": round(tally.orientation / total, 4),
                    "median ms": round(float(np.median(tally.times)) * 1000),
                    "median ms, next picture": round(float(np.median(tally.repeat_times)) * 1000),
                    "mistakes": dict(tally.mistakes.most_common(6)),
                }
                print(f"{method}: {group}: {json.dumps(row)}", flush=True)
    out = ROOT / "runs" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "vision.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
