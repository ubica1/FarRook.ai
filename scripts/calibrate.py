"""Measure accuracy in self-play and write ``configs/calibration.json``."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from farrook.evaluation.accuracy import game_accuracy
from farrook.evaluation.calibrate import fit_table, measure_grid
from farrook.evaluation.human_games import read_games

ROOT = Path(__file__).resolve().parent.parent


def human_range(path: Path) -> dict[str, list[float]]:
    """Return human accuracy by rating, from games analysed by Lichess."""
    levels: dict[int, list[float]] = {}
    for game in read_games(path):
        accuracy = game_accuracy(game.white_cps) if game.white_cps else None
        if accuracy and len(game.moves) >= 20:
            levels.setdefault(game.level, []).extend(accuracy.values())
    # Smooth over rating: few games of very weak and very strong players have been analysed.
    elos = sorted(level for level, values in levels.items() if len(values) >= 20)
    weights = [len(levels[elo]) ** 0.5 for elo in elos]
    x = (np.array(elos) - 1600) / 1000
    result: dict[str, list[float]] = {"elos": [float(elo) for elo in elos]}
    for name, statistic in (
        ("mean", np.mean),
        ("p10", lambda v: np.quantile(v, 0.1)),
        ("p90", lambda v: np.quantile(v, 0.9)),
    ):
        raw = [float(statistic(levels[elo])) for elo in elos]
        smooth = np.polyval(np.polyfit(x, raw, 1, w=weights), x)
        result[name] = [round(float(v), 1) for v in smooth]
    result["samples"] = [float(len(levels[elo])) for elo in elos]
    return result


def _compact(data: object) -> str:
    """Format as JSON with every innermost list on one line."""
    text = json.dumps(data, indent=2)
    return re.sub(r"\[[^\[\]{}]*\]", lambda m: re.sub(r"\s+", " ", m.group()), text)


def main() -> int:
    """Run the measurement, then fit and save the table."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", default="maia3-5m")
    parser.add_argument("--games", type=int, default=12, help="games per cell")
    parser.add_argument("--nodes", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--samples", type=Path, default=ROOT / "runs/calibration/samples.csv")
    parser.add_argument("--fit-only", action="store_true", help="use the samples measured so far")
    parser.add_argument("--data", type=Path, default=ROOT / "data/lichess-2026-11-blitz.pgn")
    args = parser.parse_args()
    if not args.fit_only:
        measure_grid(
            args.samples, model=args.model, games=args.games, nodes=args.nodes, workers=args.workers
        )
    path = ROOT / "configs" / "calibration.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"models": {}}
    data["human"] = human_range(args.data)
    data["models"][args.model] = {"nodes": args.nodes, **fit_table(args.samples, args.model)}
    path.write_text(_compact(data) + "\n", encoding="utf-8")
    print(json.dumps(data["human"]))
    print(json.dumps(data["models"][args.model]["measured"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
