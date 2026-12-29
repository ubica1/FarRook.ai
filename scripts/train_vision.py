"""Train the square classifier on generated boards and save it to ``models/squares.pt``."""

import argparse
import multiprocessing
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from farrook.vision.classify import SquareNet, classifier_path, crop_squares, labels_for
from farrook.vision.locate import BoardBox
from farrook.vision.synthetic import draw_scene, game_placement, random_placement
from farrook.vision.themes import KNOWN_BOARDS, KNOWN_SETS

BOARDS_PER_TASK = 25


def make_squares(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw a few boards and cut them into labelled squares."""
    cv2.setNumThreads(1)  # workers would compete for the same cores
    rng = random.Random(seed)
    pictures, labels = [], []
    for _ in range(BOARDS_PER_TASK):
        placement = random_placement(rng) if rng.random() < 0.75 else game_placement(rng)
        plain: list[str | None] = [None] * (len(KNOWN_BOARDS) // 2)
        scene = draw_scene(
            rng,
            sets=KNOWN_SETS,
            boards=[*KNOWN_BOARDS, *plain],
            placement=placement,
            page=False,
            vary=rng.random() < 0.4,
            marks=0.45,
        )
        # Imitate small errors of the board locator.
        cell = scene.size / 8
        box = BoardBox(
            scene.left + rng.gauss(0, 0.02) * cell,
            scene.top + rng.gauss(0, 0.02) * cell,
            scene.size + rng.gauss(0, 0.03) * cell,
            1.0,
        )
        pictures.append(crop_squares(scene.image, box))
        labels.append(labels_for(placement, scene.flipped))
    return np.concatenate(pictures), np.concatenate(labels)


def augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Vary colour, contrast and brightness of each picture."""
    n = len(x)
    gain = 1 + 0.25 * torch.randn(n, 1, 1, 3, generator=generator).clamp(-2, 2)
    shift = 20 * torch.randn(n, 1, 1, 1, generator=generator)
    return (x * gain.to(x.device) + shift.to(x.device)).clamp(0, 255)


def main() -> int:
    """Generate data, train and save."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=classifier_path())
    args = parser.parse_args()
    started = time.perf_counter()
    torch.manual_seed(args.seed)

    seeds = [args.seed * 100_000 + i for i in range(args.boards // BOARDS_PER_TASK)]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        parts = pool.map(make_squares, seeds)
    x = torch.from_numpy(np.concatenate([p for p, _ in parts]))
    y = torch.from_numpy(np.concatenate([t for _, t in parts]))
    print(f"{len(x)} squares from {args.boards} boards in {time.perf_counter() - started:.0f} s")

    device = torch.device(args.device)
    net = SquareNet().to(device)
    batch = 512
    steps = args.epochs * (len(x) // batch)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=4e-3, total_steps=steps)
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for start in range(0, len(x) - batch + 1, batch):
            chosen = order[start : start + batch]
            pictures = augment(x[chosen].to(device).float(), generator)
            loss = torch.nn.functional.cross_entropy(net(pictures), y[chosen].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += float(loss.detach())
        print(f"epoch {epoch + 1}: loss {total / (len(x) // batch):.5f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, args.out)
    print(f"Saved {args.out.name} after {time.perf_counter() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
