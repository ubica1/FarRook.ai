"""Measure accuracy over a grid of ratings and betas in self-play."""

import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from farrook.policy import AgentSettings
from farrook.selfplay import SelfPlayConfig, play_tasks

Floats = NDArray[np.float64]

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


def _surface(p: Floats, x: Floats, beta: Floats) -> Floats:
    """Accuracy at scaled rating ``x``: from the natural level towards a ceiling as beta grows."""
    natural = p[0] + p[1] * x + p[2] * x**2
    ceiling = p[3] + p[4] * x
    scale = np.exp(p[5] + p[6] * x)
    result: Floats = ceiling - (ceiling - natural) * np.exp(-((beta / scale) ** np.exp(p[7])))
    return result


def _fit_surface(x: Floats, beta: Floats, y: Floats, sigma: Floats) -> Floats:
    """Fit the eight parameters by the Levenberg-Marquardt method."""

    def residuals(p: Floats) -> Floats:
        return np.asarray((_surface(p, x, beta) - y) / sigma)

    p = np.array([77.0, 6.0, 0.0, 97.0, 0.0, np.log(0.15), 0.0, np.log(0.7)])
    r = residuals(p)
    damping = 1.0
    for _ in range(500):
        jacobian = np.column_stack([(residuals(p + step) - r) / 1e-5 for step in np.eye(8) * 1e-5])
        normal = jacobian.T @ jacobian
        change = np.linalg.solve(normal + damping * np.diag(np.diag(normal)), -jacobian.T @ r)
        trial = residuals(p + change)
        if trial @ trial < r @ r:
            finished = r @ r - trial @ trial < 1e-9
            p, r, damping = p + change, trial, damping / 3
            if finished:
                break
        else:
            damping *= 4
            if damping > 1e12:
                break
    return p


def fit_table(path: Path, model: str) -> dict[str, object]:
    """Fit a smooth surface to the samples and tabulate it.

    Single cells are noisy, because the accuracy of one game varies by 5 to 15 points, so all cells
    are fitted together.
    """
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
    # Spread depends mostly on beta, so it is pooled over ratings.
    spread = {b: float(np.mean([np.std(cells[elo, b]) for elo in elos])) for b in betas}
    rows = [(elo, beta, value) for (elo, beta), values in cells.items() for value in values]
    data = np.array(rows, dtype=np.float64)
    sigma = np.array([spread[beta] for _, beta, _ in rows])
    parameters = _fit_surface((data[:, 0] - 1600) / 1000, data[:, 1], data[:, 2], sigma)
    grid_elos = [float(elo) for elo in range(min(elos), max(elos) + 1, 100)]
    # Denser in beta than the measurements, because the table is interpolated linearly.
    grid_betas = [0.0, *(round(float(b), 5) for b in np.geomspace(0.002, max(betas), 24))]
    accuracy = [
        [
            round(float(v), 2)
            for v in _surface(
                parameters, np.full(len(grid_betas), (elo - 1600) / 1000), np.array(grid_betas)
            )
        ]
        for elo in grid_elos
    ]
    return {
        "elos": grid_elos,
        "betas": grid_betas,
        "accuracy": accuracy,
        "measured": {
            str(elo): {str(beta): round(float(np.mean(cells[elo, beta])), 1) for beta in betas}
            for elo in elos
        },
        "games": len(rows) // 2,
    }
