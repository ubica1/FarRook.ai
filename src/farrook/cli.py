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
    selfplay.add_argument("--elo-a", type=int, default=1500, help="rating of the first agent")
    selfplay.add_argument("--elo-b", type=int, default=1500, help="rating of the second agent")
    selfplay.add_argument("--model", choices=("maia3-5m", "maia3-23m"), default="maia3-5m")
    selfplay.add_argument(
        "--nodes", type=int, default=100_000, help="Stockfish nodes per search; 0 turns it off"
    )
    selfplay.add_argument("--seed", type=int, default=1)
    selfplay.add_argument("--workers", type=_positive, default=4)
    selfplay.add_argument("--out", type=Path, help="new folder (default: runs/selfplay-<time>)")
    return parser


def _selfplay(args: argparse.Namespace) -> int:
    # Imported here so that --help and --version stay fast.
    from farrook.engine.maia import MAX_ELO, MIN_ELO, SUPPORTED_ELO
    from farrook.paths import MissingAssetError, maia_weights_path, stockfish_path
    from farrook.selfplay import SelfPlayConfig, run_batch

    for elo in (args.elo_a, args.elo_b):
        if not MIN_ELO <= elo <= MAX_ELO:
            print(f"Rating {elo} is outside {MIN_ELO}-{MAX_ELO}.", file=sys.stderr)
            return 2
        if elo not in SUPPORTED_ELO:
            print(f"Warning: Maia-3 has little training data for rating {elo}.", file=sys.stderr)
    try:
        maia_weights_path(args.model)
        if args.nodes:
            stockfish_path()
    except MissingAssetError as error:
        print(error, file=sys.stderr)
        return 1
    out = args.out or Path("runs") / time.strftime("selfplay-%Y%m%d-%H%M%S")
    config = SelfPlayConfig(
        games=args.games,
        elo_a=args.elo_a,
        elo_b=args.elo_b,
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
