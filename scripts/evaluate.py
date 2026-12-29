"""Quality checks: agreement with humans, accuracy control and style."""

import argparse
import io
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from farrook.engine import MaiaModel, MaiaQuery
from farrook.evaluation.human_games import read_games, sample_moves
from farrook.evaluation.parallel import losses_for
from farrook.policy import AgentSettings, load_preset, load_style_model, move_weights
from farrook.policy.calibration import Calibration
from farrook.policy.player import MAX_STYLE_LAMBDA, MIN_PROBABILITY, SOUND_SACRIFICE_LOSS
from farrook.policy.style import ATTACKING, FEATURES, POSITIONAL, move_features
from farrook.selfplay import SelfPlayConfig, play_tasks

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "lichess-2026-11-blitz.pgn"


def interval(values: Sequence[float], *, seed: int = 0, rounds: int = 2000) -> tuple[float, float]:
    """Return the bootstrap 95% confidence interval of the mean."""
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [array[rng.integers(0, len(array), len(array))].mean() for _ in range(rounds)]
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def summary(values: Sequence[float]) -> dict[str, float]:
    """Return the mean with its confidence interval."""
    low, high = interval(values)
    return {"mean": round(float(np.mean(values)), 4), "low": round(low, 4), "high": round(high, 4)}


def match(args: argparse.Namespace) -> dict[str, object]:
    """Compare our choices with human moves that Maia-3 has not seen in training."""
    # A different seed and games from the end of the file: nothing here was used for tuning.
    games = (g for i, g in enumerate(read_games(DATA)) if i >= 9000)
    moves = sample_moves(games, per_level=args.per_level, per_game=2, seed=99)
    model = MaiaModel(args.model, device=args.device)
    policies: list[dict[chess.Move, float]] = []
    for start in range(0, len(moves), 64):
        batch = [MaiaQuery(m.board, m.elo, m.oppo_elo) for m in moves[start : start + 64]]
        policies += model.probabilities_batch(batch)
    likely = [
        {m: p for m, p in policy.items() if p >= MIN_PROBABILITY} or policy for policy in policies
    ]
    losses = losses_for(
        [(m.board, list(p)) for m, p in zip(moves, likely, strict=True)],
        nodes=args.nodes,
        workers=args.workers,
    )
    style_model = load_style_model()
    pure_top = [float(next(iter(p)) == m.move) for p, m in zip(policies, moves, strict=True)]
    pure_share = [p[m.move] for p, m in zip(policies, moves, strict=True)]
    result: dict[str, object] = {
        "model": args.model,
        "positions": len(moves),
        "pure Maia-3": {"top move": summary(pure_top), "sampled": summary(pure_share)},
    }
    for name in ("human", "attacker", "positional"):
        settings = load_preset(name)
        strength = MAX_STYLE_LAMBDA * settings.style_strength
        top, share = [], []
        for human, policy, loss in zip(moves, likely, losses, strict=True):
            styles = {}
            for move, raw in move_features(human.board, policy).items():
                raw["sacrifice"] *= max(0.0, 1.0 - loss[move] / SOUND_SACRIFICE_LOSS)
                styles[move] = style_model.score(raw, settings.style)
            weights = move_weights(
                policy,
                losses=loss,
                styles=styles,
                style_lambda=strength,
                temperature=settings.temperature,
                max_loss=settings.max_loss,
            )
            top.append(float(max(weights, key=lambda m: weights[m]) == human.move))
            share.append(weights.get(human.move, 0.0))
        result[name] = {
            "top move": summary(top),
            "sampled": summary(share),
            "top move minus Maia-3": summary(np.subtract(top, pure_top).tolist()),
            "sampled minus Maia-3": summary(np.subtract(share, pure_share).tolist()),
        }
    return result


def accuracy(args: argparse.Namespace) -> dict[str, object]:
    """Compare target and measured accuracy in new games at ratings between the grid points."""
    table = Calibration.load(args.model)
    cells = []
    for elo in args.elos:
        natural, highest = table.reachable(elo)
        for share in args.shares:
            cells.append((elo, round(natural + share * (highest - natural), 1)))
    tasks = []
    for number in range(args.games):
        for elo, target in cells:
            side = AgentSettings(elo=elo, accuracy=target)
            config = SelfPlayConfig(
                side_a=side,
                side_b=side,
                model=args.model,
                nodes=args.nodes,
                seed=777,
                measure_accuracy=True,
            )
            tasks.append((2 * number, config))
    records = list(play_tasks(tasks, model=args.model, nodes=args.nodes, workers=args.workers))
    rows = []
    for column, (elo, target) in enumerate(cells):
        values = [
            value
            for record in records[column :: len(cells)]
            for value in (record.accuracy_a, record.accuracy_b)
            if value is not None
        ]
        rows.append({"elo": elo, "target": target, "games": len(values) // 2, **summary(values)})
    errors = [abs(float(row["mean"]) - float(row["target"])) for row in rows]
    return {"cells": rows, "mean absolute error": round(sum(errors) / len(errors), 2)}


def style(args: argparse.Namespace) -> dict[str, object]:
    """Let Attacker and Positional play each other at equal rating and compare their moves."""
    config = SelfPlayConfig(
        side_a=load_preset("attacker", elo=args.elo),
        side_b=load_preset("positional", elo=args.elo),
        model=args.model,
        nodes=args.nodes,
        seed=4242,
        measure_accuracy=True,
    )
    tasks = [(index, config) for index in range(args.games)]
    records = list(play_tasks(tasks, model=args.model, nodes=args.nodes, workers=args.workers))
    model = load_style_model()
    names = (*FEATURES, "attacking score", "positional score")
    means: dict[str, dict[str, list[float]]] = {n: {"a": [], "b": []} for n in names}
    for index, record in enumerate(records):
        chosen = {int(str(r["ply"])): str(r["move"]) for r in record.rows if r["chosen"]}
        game = chess.pgn.read_game(io.StringIO(record.pgn))
        assert game is not None
        board = game.board()
        per_side: dict[str, dict[str, list[float]]] = {n: {"a": [], "b": []} for n in names}
        for move in game.mainline_moves():
            if board.ply() + 1 in chosen:
                side = "a" if (board.turn == chess.WHITE) == (index % 2 == 0) else "b"
                raw = move_features(board, [move])[move]
                raw["attacking score"] = model.axis(raw, ATTACKING)
                raw["positional score"] = model.axis(raw, POSITIONAL)
                for name in names:
                    per_side[name][side].append(raw[name])
            board.push(move)
        for name in names:
            for side in ("a", "b"):
                if per_side[name][side]:
                    means[name][side].append(float(np.mean(per_side[name][side])))
    table = {}
    for name in names:
        size = min(len(means[name]["a"]), len(means[name]["b"]))
        attacker = means[name]["a"][:size]
        positional = means[name]["b"][:size]
        difference = np.subtract(attacker, positional)
        table[name] = {
            "attacker": round(float(np.mean(attacker)), 3),
            "positional": round(float(np.mean(positional)), 3),
            "difference": summary(difference.tolist()),
        }
    points = [
        {"1-0": 1.0, "0-1": 0.0}.get(r.result, 0.5)
        if i % 2 == 0
        else 1 - {"1-0": 1.0, "0-1": 0.0}.get(r.result, 0.5)
        for i, r in enumerate(records)
    ]
    return {
        "games": len(records),
        "elo": args.elo,
        "attacker score": summary(points),
        "accuracy attacker": summary([r.accuracy_a for r in records if r.accuracy_a is not None]),
        "accuracy positional": summary([r.accuracy_b for r in records if r.accuracy_b is not None]),
        "features": table,
    }


def main() -> int:
    """Run one check and save its result to ``runs/evaluation``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="maia3-5m")
    parser.add_argument("--nodes", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    commands = parser.add_subparsers(dest="check", required=True)
    commands.add_parser("match").add_argument("--per-level", type=int, default=400)
    control = commands.add_parser("accuracy")
    control.add_argument("--games", type=int, default=20, help="games per cell")
    control.add_argument("--elos", type=int, nargs="+", default=[900, 1500, 2200])
    control.add_argument("--shares", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    styles = commands.add_parser("style")
    styles.add_argument("--games", type=int, default=60)
    styles.add_argument("--elo", type=int, default=1500)
    args = parser.parse_args()
    checks: dict[str, Callable[[argparse.Namespace], dict[str, object]]] = {
        "match": match,
        "accuracy": accuracy,
        "style": style,
    }
    result = checks[args.check](args)
    out = ROOT / "runs" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2)
    (out / f"{args.check}-{args.model}.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
