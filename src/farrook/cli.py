"""Command-line entry point."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from farrook import __version__

if TYPE_CHECKING:
    from farrook.policy import AgentSettings

PRESETS = ("human", "attacker", "positional", "max_strength")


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
            choices=PRESETS,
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
    play = commands.add_parser(
        "play",
        help="play on the local web board: the agent sees screenshots and clicks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    play.add_argument("--games", type=_positive, default=1)
    play.add_argument("--elo", type=int, default=1500, help="agent rating")
    play.add_argument("--preset", choices=PRESETS, default="human", help="agent preset")
    play.add_argument("--accuracy", type=_accuracy, default="auto", help="0-100 or auto")
    play.add_argument("--color", choices=("white", "black"), default="white", help="first game")
    play.add_argument(
        "--opponent",
        default="human",
        help="human (you, in a browser) or the rating of a second agent",
    )
    play.add_argument("--pace", type=float, default=1.0, help="1: human-like pauses, 0: none")
    play.add_argument("--show", action="store_true", help="show the browser the agent uses")
    play.add_argument("--port", type=int, default=0, help="0: any free port")
    play.add_argument("--model", choices=("maia3-5m", "maia3-23m"), default="maia3-5m")
    play.add_argument("--nodes", type=_positive, default=100_000)
    play.add_argument("--seed", type=int, default=1)
    play.add_argument("--out", type=Path, help="new folder (default: runs/local-<time>)")
    lichess = commands.add_parser(
        "lichess",
        help="play on Lichess with a BOT account (needs LICHESS_TOKEN)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    lichess.add_argument("--elo", type=int, default=1500, help="agent rating")
    lichess.add_argument("--preset", choices=PRESETS, default="human", help="agent preset")
    lichess.add_argument("--accuracy", type=_accuracy, default="auto", help="0-100 or auto")
    mode = lichess.add_mutually_exclusive_group()
    mode.add_argument("--rated", action="store_true", help="also accept rated games")
    mode.add_argument(
        "--challenge", metavar="BOT", help="challenge this bot to casual games instead of waiting"
    )
    lichess.add_argument("--minutes", type=_positive, default=5, help="clock of a sent challenge")
    lichess.add_argument("--increment", type=int, default=3, help="increment of a sent challenge")
    lichess.add_argument("--color", choices=("random", "white", "black"), default="random")
    lichess.add_argument(
        "--games", type=_positive, help="stop after this many games (default with --challenge: 1)"
    )
    lichess.add_argument("--model", choices=("maia3-5m", "maia3-23m"), default="maia3-5m")
    lichess.add_argument("--nodes", type=_positive, default=100_000)
    lichess.add_argument("--seed", type=int, default=1)
    lichess.add_argument("--out", type=Path, help="new folder (default: runs/lichess-<time>)")
    lichess.add_argument(
        "--open-page",
        action="store_true",
        help="open each game in your usual browser instead of printing its address only",
    )
    lichess.add_argument(
        "--check-screen",
        action="store_true",
        help="only read the Lichess board now on the screen; needs no account",
    )
    panel = commands.add_parser(
        "panel",
        help="open the web panel",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    panel.add_argument("--port", type=int, default=8017)
    panel.add_argument("--no-browser", action="store_true", help="do not open a browser")
    return parser


def _settings(preset: str, elo: int, accuracy: float | str, model: str) -> "AgentSettings":
    """Build and check the settings of one agent; print warnings about unusual choices."""
    import warnings

    from farrook.engine.maia import SUPPORTED_ELO
    from farrook.policy import load_preset, resolve_beta

    settings = load_preset(preset, elo=elo, accuracy=accuracy)
    if settings.engine == "maia" and settings.elo not in SUPPORTED_ELO:
        print(
            f"Warning: Maia-3 has little training data for rating {settings.elo}.", file=sys.stderr
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolve_beta(settings, model)
    for warning in caught:
        print(f"Warning: {warning.message}", file=sys.stderr)
    return settings


def _play(args: argparse.Namespace) -> int:
    import webbrowser

    import chess

    from farrook.localplay import LocalPlayConfig, play_local
    from farrook.paths import maia_weights_path, stockfish_path

    settings = _settings(args.preset, args.elo, args.accuracy, args.model)
    human = args.opponent == "human"
    opponent = None if human else _settings("human", int(args.opponent), "auto", args.model)
    maia_weights_path(args.model)
    stockfish_path()
    color = args.color == "white"
    config = LocalPlayConfig(
        settings=settings,
        opponent=opponent,
        games=args.games,
        color=color,
        model=args.model,
        nodes=args.nodes,
        seed=args.seed,
        pace=args.pace,
        port=args.port,
        headless=not args.show,
    )
    out = args.out or Path("runs") / time.strftime("local-%Y%m%d-%H%M%S")

    def ready(url: str) -> None:
        page = f"{url}?side={'black' if color == chess.WHITE else 'white'}"
        print(f"Board: {page}")
        if human:
            webbrowser.open(page)

    failed = 0
    for result in play_local(config, out, on_ready=ready):
        failed += bool(result.error) or not result.matches_server
        print(
            f"[{result.number + 1}/{config.games}] {chess.COLOR_NAMES[result.color]:5} "
            f"{result.result:7} {result.plies:3} plies  {result.termination}  "
            f"{result.retries} retries  {result.seconds:.0f} s"
            + ("" if result.matches_server else "  DIFFERS FROM THE SERVER")
            + (f"  {result.error}" if result.error else ""),
            flush=True,
        )
    print(f"{config.games - failed} of {config.games} games without problems. Saved to {out}")
    return 1 if failed else 0


def _check_screen() -> int:
    """Read the Lichess page on the screen once and print what was seen."""
    import cv2

    from farrook.adapters.screen import LichessWindow, ScreenError
    from farrook.agent import VisionReader
    from farrook.vision import BoardRecognizer

    window = LichessWindow()
    try:
        window.require()
        reader = VisionReader(BoardRecognizer())
        started = time.perf_counter()
        image = window.capture()
        taken = time.perf_counter() - started
    except ScreenError as error:
        print(error, file=sys.stderr)
        return 1
    if image is None:
        print("The page disappeared while it was photographed.", file=sys.stderr)
        return 1
    seen = reader.read(image)
    if reader.last is None:
        path = Path("runs") / time.strftime("screen-%Y%m%d-%H%M%S.png")
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), image)
        print(f"No board was recognised. The picture of the window: {path}", file=sys.stderr)
        return 1
    side = "black" if reader.last.flipped else "white"
    print(f"{seen.placement}\n{side} at the bottom, least certain square {seen.confidence:.3f}")
    print(f"picture {taken:.2f} s, first reading {time.perf_counter() - started - taken:.2f} s")
    return 0


def _lichess(args: argparse.Namespace) -> int:
    if args.check_screen:
        return _check_screen()
    import webbrowser

    from farrook.adapters.lichess_api import LichessClient, LichessError, read_token
    from farrook.adapters.screen import ScreenError
    from farrook.agent import Status
    from farrook.lichessbot import OPEN_PAGE, BotConfig, BotResult, LichessBot
    from farrook.paths import maia_weights_path, stockfish_path

    settings = _settings(args.preset, args.elo, args.accuracy, args.model)
    maia_weights_path(args.model)
    stockfish_path()
    out = args.out or Path("runs") / time.strftime("lichess-%Y%m%d-%H%M%S")

    def show(result: BotResult) -> None:
        print(
            f"{result.game}: {result.color} against {result.opponent} "
            f"({result.opponent_rating}), {result.status}, score {result.score}, "
            f"{result.recoveries} recoveries" + (f"  {result.error}" if result.error else ""),
            flush=True,
        )

    def tell(status: Status) -> None:
        if status.stage == OPEN_PAGE:
            print(f"Open this page in your browser now: {status.message}", flush=True)
            if args.open_page:
                webbrowser.open(status.message)

    try:
        config = BotConfig(
            settings=settings,
            model=args.model,
            nodes=args.nodes,
            seed=args.seed,
            rated=args.rated,
            max_games=args.games,
            opponent=args.challenge,
            base=args.minutes * 60,
            increment=args.increment,
            color=args.color,
            opens_page=args.open_page,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    try:
        with LichessClient(read_token()) as client:
            waiting = (
                f"Challenging {args.challenge}" if args.challenge else "Waiting for challenges"
            )
            print(f"{waiting}. Press Ctrl+C to stop.", flush=True)
            LichessBot(client, config, out, on_status=tell, on_result=show).run()
    except (LichessError, ScreenError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Saved to {out}")
    return 0


def _panel(args: argparse.Namespace) -> int:
    import webbrowser

    from farrook.adapters.local_server import BackgroundServer
    from farrook.app.panel import create_panel

    with BackgroundServer(create_panel(), args.port) as server:
        print(f"Panel: {server.url}  Press Ctrl+C to stop.")
        if not args.no_browser:
            webbrowser.open(server.url)
        while True:
            time.sleep(3600)


def _selfplay(args: argparse.Namespace) -> int:
    # Imported here so that --help and --version stay fast.
    from farrook.paths import maia_weights_path, stockfish_path
    from farrook.selfplay import SelfPlayConfig, run_batch

    side_a = _settings(args.preset_a, args.elo_a, args.accuracy_a, args.model)
    side_b = _settings(args.preset_b, args.elo_b, args.accuracy_b, args.model)
    maia_weights_path(args.model)
    stockfish_path()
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
    commands = {"selfplay": _selfplay, "play": _play, "lichess": _lichess, "panel": _panel}
    if args.command not in commands:
        parser.print_help()
        return 0
    # Imported here so that --help and --version stay fast.
    from pydantic import ValidationError

    from farrook.paths import MissingAssetError

    try:
        return commands[args.command](args)
    except ValidationError as error:
        for problem in error.errors():
            print(f"{problem['loc'][0]}: {problem['msg']}", file=sys.stderr)
        return 2
    except MissingAssetError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
