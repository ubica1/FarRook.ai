"""Fit the move-time model on human games and compare it with simple random pauses."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from farrook.engine import MaiaModel, MaiaQuery
from farrook.evaluation.human_games import read_games
from farrook.timing import TimingContext

ROOT = Path(__file__).resolve().parent.parent
MAX_SECONDS = 120


def main() -> int:
    """Fit on four fifths of the games, test on the rest and save the coefficients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "lichess-2026-11-blitz.pgn")
    parser.add_argument("--games", type=int, default=9000)
    parser.add_argument("--moves-per-game", type=int, default=5)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    rng = random.Random(2)
    torch.manual_seed(0)

    samples = []
    for number, game in enumerate(read_games(args.data)):
        if number >= args.games:
            break
        usable = [
            i
            for i in range(2, len(game.moves))
            if game.moves[i].clock >= 2 and game.moves[i].board.legal_moves.count() > 1
        ]
        for i in rng.sample(usable, min(args.moves_per_game, len(usable))):
            samples.append(
                (number, game.moves[i], game.moves[i - 1].spent, game.moves[i - 2].spent)
            )

    model = MaiaModel(device=args.device)
    contexts = []
    for start in range(0, len(samples), 128):
        batch = [move for _, move, _, _ in samples[start : start + 128]]
        policies = model.probabilities_batch([MaiaQuery(m.board, m.elo, m.oppo_elo) for m in batch])
        for (_, move, theirs, own), policy in zip(
            samples[start : start + 128], policies, strict=True
        ):
            contexts.append(
                TimingContext.from_position(
                    move.board,
                    policy,
                    move.move,
                    clock=move.clock,
                    base=move.base,
                    increment=move.increment,
                    elo=move.elo,
                    opponent_spent=theirs,
                    own_spent=own,
                )
            )

    features = [context.features() for context in contexts]
    names = list(features[0])
    x = torch.tensor([[f[n] for n in names] for f in features], dtype=torch.float32)
    y = torch.tensor([min(MAX_SECONDS, move.spent) for _, move, _, _ in samples]).round().float()
    test = torch.tensor([number % 5 == 0 for number, _, _, _ in samples])
    mean, scale = x[~test].mean(0), x[~test].std(0)
    z = (x - mean) / scale

    def loss(output: torch.Tensor, seconds: torch.Tensor) -> torch.Tensor:
        """Negative log-likelihood; clocks show whole seconds, so times are intervals."""
        normal = torch.distributions.Normal(0.0, 1.0)
        instant = torch.sigmoid(output[:, 0])
        spread = torch.nn.functional.softplus(output[:, 2]) + 0.1
        high = normal.cdf((torch.log(seconds + 0.5) - output[:, 1]) / spread)
        below = (seconds - 0.5).clamp(min=1e-3)
        low = normal.cdf((torch.log(below) - output[:, 1]) / spread) * (seconds > 0)
        mass = (1 - instant) * (high - low).clamp(min=1e-7) + instant * (seconds == 0)
        return -torch.log(mass)

    layer = torch.nn.Linear(len(names), 3)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.02, weight_decay=1e-4)
    for _ in range(400):
        optimizer.zero_grad()
        loss(layer(z[~test]), y[~test]).mean().backward()
        optimizer.step()
    with torch.no_grad():
        output = layer(z)
        fitted = float(loss(output[test], y[test]).mean())

    # Baseline: random pauses drawn from the true distribution for the same time control.
    groups = defaultdict(list)
    for i, (_, move, _, _) in enumerate(samples):
        groups[move.base, move.increment].append(i)
    total = 0.0
    seconds = y.numpy().astype(int)
    for indices in groups.values():
        chosen = np.array(indices)
        is_test = test.numpy()[chosen]
        counts = np.bincount(seconds[chosen[~is_test]], minlength=MAX_SECONDS + 1) + 0.5
        total -= float(np.log(counts / counts.sum())[seconds[chosen[is_test]]].sum())
    baseline = total / int(test.sum())

    expected = ((1 - torch.sigmoid(output[:, 0])) * torch.exp(output[:, 1]))[test].numpy()
    predicted_rank, real_rank = (
        np.argsort(np.argsort(v)).astype(float) for v in (expected, y[test].numpy())
    )
    correlation = float(np.corrcoef(predicted_rank, real_rank)[0, 1])

    weights = (layer.weight.detach() / scale).numpy()
    bias = (layer.bias.detach() - (layer.weight.detach() / scale) @ mean).numpy()
    result = {
        "source": f"{args.data.name}, {len(samples)} moves from {samples[-1][0] + 1} games",
        "test": {
            "nll_model": round(fitted, 4),
            "nll_random_pauses": round(baseline, 4),
            "rank_correlation": round(correlation, 3),
            "moves": int(test.sum()),
        },
        "features": names,
        "instant": [round(float(v), 5) for v in weights[0]],
        "log_median": [round(float(v), 5) for v in weights[1]],
        "spread": [round(float(v), 5) for v in weights[2]],
        "bias": [round(float(v), 5) for v in bias],
    }
    path = ROOT / "configs" / "timing.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["test"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
