"""Download Stockfish and Maia-3 weights and verify their checksums.

Files go to ``engines/`` and ``models/``, which git ignores.
"""

import argparse
import hashlib
import platform
import shutil
import ssl
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import truststore

ROOT = Path(__file__).resolve().parent.parent
STOCKFISH_URL = "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"
MAIA_URL = "https://huggingface.co/UofTCSSLab/{repo}/resolve/{revision}/{file}"


@dataclass(frozen=True)
class Asset:
    """A remote file with its expected SHA-256 digest."""

    url: str
    sha256: str


STOCKFISH = {
    ("Darwin", "arm64"): Asset(
        STOCKFISH_URL + "stockfish-macos-universal.tar.gz",
        "a1f0e3bcc5a6927a11fe6fc8e54a779754645f3c2bae2cf13420fd1957adaa77",
    ),
    ("Darwin", "x86_64"): Asset(
        STOCKFISH_URL + "stockfish-macos-universal.tar.gz",
        "a1f0e3bcc5a6927a11fe6fc8e54a779754645f3c2bae2cf13420fd1957adaa77",
    ),
    ("Linux", "x86_64"): Asset(
        STOCKFISH_URL + "stockfish-linux-x86-64-universal.tar.gz",
        "9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f",
    ),
    ("Linux", "aarch64"): Asset(
        STOCKFISH_URL + "stockfish-linux-arm64-universal.tar.gz",
        "fe26cfd1d9db4c8af3d21e24d9ff34cacb31c1f940085a7583da11796f2bac01",
    ),
}

MAIA = {
    "maia3-5m": Asset(
        MAIA_URL.format(
            repo="Maia3-5M",
            revision="b6559de2398d7140b985f28fd2c19fb5e47ddabe",
            file="maia3-5m.pt",
        ),
        "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f",
    ),
    "maia3-23m": Asset(
        MAIA_URL.format(
            repo="Maia3-23M",
            revision="51a0145a8178046f7de23119160b136672deeb2b",
            file="maia3-23m.pt",
        ),
        "bce6cd1af5f0399ac7eed33fabb7a6a2ef6193662c2740f262bf93af7bfb3569",
    ),
}


def fetch(asset: Asset, target: Path) -> None:
    """Download an asset to ``target``; fail if the checksum does not match."""
    print(f"Downloading {asset.url}")
    request = urllib.request.Request(asset.url, headers={"User-Agent": "farrook-setup"})
    # The system trust store works even where Python ships without CA certificates (macOS).
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    digest = hashlib.sha256()
    with (
        urllib.request.urlopen(request, timeout=60, context=context) as response,
        target.open("wb") as out,
    ):
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != asset.sha256:
        target.unlink()
        raise SystemExit(f"Checksum mismatch for {asset.url}; the file was deleted.")


def install_stockfish(force: bool) -> None:
    """Install the Stockfish binary for this platform into ``engines/``."""
    target = ROOT / "engines" / "stockfish"
    if target.exists() and not force:
        print(f"Already present: {target.relative_to(ROOT)}")
        return
    asset = STOCKFISH.get((platform.system(), platform.machine()))
    if asset is None:
        raise SystemExit(
            "No Stockfish build is configured for this platform. Install it yourself and set "
            "FARROOK_STOCKFISH to its path."
        )
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "stockfish.tar.gz"
        fetch(asset, archive)
        with tarfile.open(archive) as tar:
            # Copy only the two files we need instead of extracting the whole archive.
            for member in tar.getmembers():
                name = Path(member.name).name
                is_binary = member.name.count("/") == 1 and name.startswith("stockfish-")
                if not member.isfile() or not (is_binary or name == "Copying.txt"):
                    continue
                source = tar.extractfile(member)
                if source is None:
                    continue
                out = Path(tmp) / ("stockfish" if is_binary else "stockfish-license.txt")
                with source, out.open("wb") as file:
                    shutil.copyfileobj(source, file)
                out.chmod(0o755 if is_binary else 0o644)
                out.replace(target.parent / out.name)
    if not target.exists():
        raise SystemExit("The Stockfish archive did not contain the expected binary.")


def install_maia(name: str, force: bool) -> None:
    """Install Maia-3 weights into ``models/``."""
    target = ROOT / "models" / f"{name}.pt"
    if target.exists() and not force:
        print(f"Already present: {target.relative_to(ROOT)}")
        return
    target.parent.mkdir(exist_ok=True)
    partial = target.with_suffix(".part")
    fetch(MAIA[name], partial)
    partial.replace(target)


def main() -> int:
    """Parse arguments and download what is missing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", choices=sorted(MAIA), default=["maia3-5m"])
    parser.add_argument("--force", action="store_true", help="download again")
    args = parser.parse_args()
    install_stockfish(args.force)
    for name in args.models:
        install_maia(name, args.force)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
