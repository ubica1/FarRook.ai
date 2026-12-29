"""Measure accuracy over a grid of ratings and betas in self-play."""

import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from farrook.policy import AgentSettings
from farrook.selfplay import SelfPlayConfig, play_tasks

ELOS = (600, 1100, 1600, 2100, 2600)
BETAS = (0.0, 0.01, 0.03, 0.08, 0.2, 0.6)
FIELDS = ("model", "elo", "beta", "game", "accuracy_white", "accuracy_black")


def measure_grid(
    path: Path,
    *,
    model: str,
    games: int,
    nodes: int,
    workers: int,
    elos: Sequence[int] = ELOS,
    betas: Sequence[float] = BETAS,
    seed: int = 1000,
) -> None:
    """Play mirror games for every cell and append the accuracies to a CSV file.

    Games already in the file are skipped, so an interrupted run can be continued.
    """
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as file:
            done = {
                (row["model"], int(row["elo"]), float(row["beta"]), int(row["game"]))
                for row in csv.DictReader(file)
            }
    # Ordered by game first, so that an unfinished run covers the whole grid evenly.
    cells = [
        (elo, beta, game)
        for game in range(games)
        for elo in elos
        for beta in betas
        if (model, elo, beta, game) not in done
    ]
    tasks = []
    for elo, beta, game in cells:
        side = AgentSettings(elo=elo)
        config = SelfPlayConfig(
            side_a=side, side_b=side, model=model, seed=seed, beta=beta, measure_accuracy=True
        )
        # Even indices only: both sides are equal, so swapping colours would repeat the opening.
        tasks.append((2 * game, config))
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(FIELDS)
        records = play_tasks(tasks, model=model, nodes=nodes, workers=workers)
        for (elo, beta, game), record in zip(cells, records, strict=True):
            if record.accuracy_a is None or record.accuracy_b is None:
                continue
            writer.writerow([model, elo, beta, game, record.accuracy_a, record.accuracy_b])
            file.flush()


def fit_table(path: Path, model: str) -> dict[str, object]:
    """Turn the samples into a smooth table: quadratic in rating, non-decreasing in beta."""
    cells: dict[tuple[int, float], list[float]] = defaultdict(list)
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["model"] == model:
                cells[int(row["elo"]), float(row["beta"])] += [
                    float(row["accuracy_white"]),
                    float(row["accuracy_black"]),
                ]
    elos = sorted({elo for elo, _ in cells})
    betas = sorted({beta for _, beta in cells})
    means = np.array([[np.mean(cells[elo, beta]) for beta in betas] for elo in elos])
    x = (np.array(elos) - 1600) / 1000
    smooth = np.column_stack(
        [np.polyval(np.polyfit(x, means[:, j], 2), x) for j in range(len(betas))]
    )
    # Accuracy must grow with beta; keep the steps strictly positive so that it can be inverted.
    for j in range(1, len(betas)):
        smooth[:, j] = np.maximum(smooth[:, j], smooth[:, j - 1] + 0.05)
    return {
        "elos": elos,
        "betas": betas,
        "accuracy": [[round(float(v), 2) for v in row] for row in smooth],
        "measured": [[round(float(v), 2) for v in row] for row in means],
        "samples_per_cell": min(len(values) for values in cells.values()),
    }
