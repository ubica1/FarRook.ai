"""Command-line entry point."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from farrook import __version__


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _accuracy(text: str) -> float | str:
    return text if text == "auto" else float(text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="farrook", description="Autonomous, human-like chess agent (pre-alpha)."
    )
    parser.add_argument("--version", action="version", version=f"farrook {__version__}")
    commands = parser.add_subparsers(dest="command")
    selfplay = commands.add_parser(
        "selfplay",
        help="play games between two agents without a board interface",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    selfplay.add_argument("--games", type=_positive, default=10)
    for side, label in (("a", "first"), ("b", "second")):
        selfplay.add_argument(f"--elo-{side}", type=int, default=1500, help=f"{label} agent rating")
        selfplay.add_argument(
            f"--preset-{side}",
            choices=("human", "attacker", "positional", "max_strength"),
            default="human",
            help=f"{label} agent preset",
        )
        selfplay.add_argument(
            f"--accuracy-{side}",
            type=_accuracy,
            default="auto",
            help=f"{label} agent target accuracy, 0-100 or auto",
        )
    selfplay.add_argument(
        "--measure-accuracy",
        action="store_true",
        help="measure the accuracy of each game with a separate, deeper analysis",
    )
    selfplay.add_argument("--model", choices=("maia3-5m", "maia3-23m"), default="maia3-5m")
    selfplay.add_argument(
        "--nodes", type=_positive, default=100_000, help="Stockfish nodes per search"
    )
    selfplay.add_argument("--seed", type=int, default=1)
    selfplay.add_argument("--workers", type=_positive, default=4)
    selfplay.add_argument("--out", type=Path, help="new folder (default: runs/selfplay-<time>)")
    return parser


def _selfplay(args: argparse.Namespace) -> int:
    # Imported here so that --help and --version stay fast.
    import warnings

    from pydantic import ValidationError

    from farrook.engine.maia import SUPPORTED_ELO
    from farrook.paths import MissingAssetError, maia_weights_path, stockfish_path
    from farrook.policy import load_preset, resolve_beta
    from farrook.selfplay import SelfPlayConfig, run_batch

    try:
        side_a = load_preset(args.preset_a, elo=args.elo_a, accuracy=args.accuracy_a)
        side_b = load_preset(args.preset_b, elo=args.elo_b, accuracy=args.accuracy_b)
    except ValidationError as error:
        for problem in error.errors():
            print(f"{problem['loc'][0]}: {problem['msg']}", file=sys.stderr)
        return 2
    for side in (side_a, side_b):
        if side.engine == "maia" and side.elo not in SUPPORTED_ELO:
            print(
                f"Warning: Maia-3 has little training data for rating {side.elo}.", file=sys.stderr
            )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolve_beta(side, args.model)
        for warning in caught:
            print(f"Warning: {warning.message}", file=sys.stderr)
    try:
        maia_weights_path(args.model)
        stockfish_path()
    except MissingAssetError as error:
        print(error, file=sys.stderr)
        return 1
    out = args.out or Path("runs") / time.strftime("selfplay-%Y%m%d-%H%M%S")
    config = SelfPlayConfig(
        games=args.games,
        side_a=side_a,
        side_b=side_b,
        measure_accuracy=args.measure_accuracy,
        model=args.model,
        nodes=args.nodes,
        seed=args.seed,
        workers=min(args.workers, args.games),
    )
    start = time.perf_counter()
    summary = None
    for record, summary in run_batch(config, out):
        print(
            f"[{summary.games}/{config.games}] {record.result:7} "
            f"{record.plies:3} plies  {record.termination}"
        )
    if summary is not None:
        print(f"Results: {dict(summary.results)}")
        print(f"Endings: {dict(summary.terminations)}")
        for name, values in (("A", summary.accuracy_a), ("B", summary.accuracy_b)):
            if values:
                print(f"Accuracy {name}: {sum(values) / len(values):.1f} on average")
        print(
            f"{summary.plies} plies, {summary.engine_restarts} engine restarts, "
            f"{time.perf_counter() - start:.0f} s. Saved to {out}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the FarRook command line and return the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "selfplay":
        return _selfplay(args)
    parser.print_help()
    return 0
