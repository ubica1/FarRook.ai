"""Stream part of a monthly Lichess dump and keep a rating-balanced sample of blitz games.

Maia-3 was trained on blitz games up to July 2025, so later months are unseen. The dump is
filtered while it downloads: nothing else is stored, and player names are removed.
"""

import argparse
import re
import ssl
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import IO

import truststore
import zstandard

ROOT = Path(__file__).resolve().parent.parent
URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
TAG = re.compile(r'^\[(\w+) "([^"]*)"\]$', re.MULTILINE)
KEPT_TAGS = ("Site", "UTCDate", "WhiteElo", "BlackElo", "Result", "TimeControl", "Termination")
FIRST_BIN, LAST_BIN, BIN = 600, 2600, 200


class CountingReader:
    """A readable wrapper that counts the bytes taken from the network."""

    def __init__(self, source: IO[bytes], seen: list[int]) -> None:
        self._source = source
        self._seen = seen

    def read(self, size: int = -1) -> bytes:
        """Read and count."""
        chunk = self._source.read(size)
        self._seen[0] += len(chunk)
        return chunk


def stream_games(month: str, max_bytes: int, seen: list[int]) -> Iterator[str]:
    """Yield raw PGN games, stopping after ``max_bytes`` of compressed data."""
    request = urllib.request.Request(
        URL.format(month=month),
        headers={"User-Agent": "farrook-setup", "Range": f"bytes=0-{max_bytes - 1}"},
    )
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tail = b""
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        if response.status != 206:
            raise SystemExit("The server ignored the size limit; stopping.")
        # The dump is a sequence of many zstd frames.
        reader = zstandard.ZstdDecompressor().stream_reader(
            CountingReader(response, seen), read_across_frames=True
        )
        while chunk := reader.read(1 << 22):
            *games, tail = (tail + chunk).split(b"\n\n[Event ")
            for game in games:
                yield game.decode("utf-8", "replace")


def rating_bin(tags: dict[str, str]) -> int | None:
    """Return the shared rating bin of both players, or None if the game is not suitable."""
    if tags.get("WhiteTitle") == "BOT" or tags.get("BlackTitle") == "BOT":
        return None
    if tags.get("Termination") not in ("Normal", "Time forfeit"):
        return None
    try:
        white, black = int(tags["WhiteElo"]), int(tags["BlackElo"])
    except (KeyError, ValueError):
        return None
    bins = {round(elo / BIN) * BIN for elo in (white, black)}
    if len(bins) != 1:
        return None
    found = bins.pop()
    return found if FIRST_BIN <= found <= LAST_BIN else None


def main() -> int:
    """Download, filter and save the sample."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--month", default="2026-11", help="after 2025-07 to avoid training data")
    parser.add_argument("--per-bin", type=int, default=2000, help="games per 200-point rating bin")
    parser.add_argument("--max-mb", type=int, default=1000, help="limit of compressed data")
    args = parser.parse_args()
    out = ROOT / "data" / f"lichess-{args.month}-blitz.pgn"
    out.parent.mkdir(exist_ok=True)
    counts: Counter[int] = Counter()
    seen = [0]
    total = 0
    start = time.monotonic()
    wanted = range(FIRST_BIN, LAST_BIN + 1, BIN)
    partial = out.with_suffix(".part")
    with partial.open("w", encoding="utf-8") as file:
        for game in stream_games(args.month, args.max_mb * 1_000_000, seen):
            total += 1
            if not game.startswith('"Rated Blitz') or "%clk" not in game:
                continue
            header, _, moves = game.partition("\n\n")
            tags = dict(TAG.findall(header))
            level = rating_bin(tags)
            # At least ten full moves by each side.
            if level is None or counts[level] >= args.per_bin or " 10... " not in moves:
                continue
            counts[level] += 1
            lines = ['[Event "Lichess blitz"]']
            lines += [f'[{name} "{tags[name]}"]' for name in KEPT_TAGS if name in tags]
            file.write("\n".join(lines) + f'\n[Bin "{level}"]\n\n{moves.strip()}\n\n')
            if all(counts[b] >= args.per_bin for b in wanted):
                break
    partial.replace(out)
    print(f"Read {seen[0] / 1e6:.0f} MB, {total} games in {time.monotonic() - start:.0f} s")
    print("Kept per rating bin:", dict(sorted(counts.items())))
    print(f"Saved to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
