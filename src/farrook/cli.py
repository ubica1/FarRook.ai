"""Command-line entry point."""

import argparse
from collections.abc import Sequence

from farrook import __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Run the FarRook command line and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="farrook",
        description="Autonomous, human-like chess agent (pre-alpha: no playing modes yet).",
    )
    parser.add_argument("--version", action="version", version=f"farrook {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0
