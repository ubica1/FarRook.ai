"""Download freely licensed piece sets and boards and rasterise them for training.

Everything goes to ``data/themes/``, which git ignores. Only sets whose licence allows changes and
any use are listed; see ``docs/licenses.md`` for the authors.
"""

import argparse
import base64
import ssl
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import truststore
from playwright.sync_api import Browser, sync_playwright

from farrook.vision.themes import BOARDS, PIECE_NAMES, PIECE_SETS, themes_dir

# Pinned so that everybody trains on the same pictures.
REVISION = "04c1b027cd1e7bd9b38f0c098d0cc099fa07648a"
BASE = f"https://raw.githubusercontent.com/lichess-org/lila/{REVISION}/public/"
PIECE_PIXELS = 128


def fetch(path: str) -> bytes:
    """Download one file of the pinned Lichess revision."""
    request = urllib.request.Request(BASE + path, headers={"User-Agent": "farrook-setup"})
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        data: bytes = response.read()
    return data


def rasterise(browser: Browser, svgs: list[bytes]) -> np.ndarray:
    """Draw SVG pieces next to each other on a transparent background; return a BGRA strip."""
    images = "".join(
        f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg).decode()}">' for svg in svgs
    )
    style = f"body{{margin:0;display:flex}}img{{width:{PIECE_PIXELS}px;height:{PIECE_PIXELS}px}}"
    page = browser.new_page(viewport={"width": PIECE_PIXELS * len(svgs), "height": PIECE_PIXELS})
    page.set_content(f"<style>{style}</style>{images}", wait_until="load")
    png = page.screenshot(omit_background=True)
    page.close()
    strip = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if strip is None or strip.shape != (PIECE_PIXELS, PIECE_PIXELS * len(svgs), 4):
        raise RuntimeError("Chromium returned an unexpected picture.")
    return strip


def main() -> int:
    """Download what is missing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="download again")
    args = parser.parse_args()
    out = themes_dir()
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    (out / "boards").mkdir(exist_ok=True)

    sets = [s for s in PIECE_SETS if args.force or not (out / "pieces" / f"{s}.png").exists()]
    boards = [b for b in BOARDS if args.force or not (out / "boards" / b).exists()]
    with ThreadPoolExecutor(8) as pool:
        for name, data in zip(
            boards, pool.map(lambda b: fetch(f"images/board/{b}"), boards), strict=True
        ):
            (out / "boards" / name).write_bytes(data)
        paths = [f"piece/{s}/{piece}.svg" for s in sets for piece in PIECE_NAMES]
        svgs = list(pool.map(fetch, paths))
    if sets:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            for i, name in enumerate(sets):
                strip = rasterise(browser, svgs[12 * i : 12 * (i + 1)])
                cv2.imwrite(str(out / "pieces" / f"{name}.png"), strip)
            browser.close()
    print(f"{len(PIECE_SETS)} piece sets and {len(BOARDS)} boards are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
