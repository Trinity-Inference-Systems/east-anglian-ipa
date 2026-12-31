"""Download and SHA-256 verify the upstream UK/CMU seed lexicons from data/raw/manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and SHA-256 verify seed lexicons listed in data/raw/manifest.json"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing files against manifest.json without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if local file already matches SHA-256",
    )
    args = parser.parse_args(argv)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for src in manifest["sources"]:
        name: str = src["name"]
        dest = RAW_DIR / src["file"]
        expected: str = src["sha256"]
        url: str = src["url"]

        if dest.exists() and not args.force:
            actual = _sha256(dest)
            if actual == expected:
                print(f"[ok] {name}: {dest.name} ({expected[:12]}...)")
                continue
            if args.check:
                print(
                    f"[FAIL] {name}: checksum mismatch for {dest.name} "
                    f"(got {actual}, expected {expected})",
                    file=sys.stderr,
                )
                return 1

        if args.check:
            print(f"[MISSING] {name}: {dest}", file=sys.stderr)
            return 1

        print(f"[fetch] {name} <- {url}")
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        urllib.request.urlretrieve(url, tmp)
        actual = _sha256(tmp)
        if actual != expected:
            tmp.unlink(missing_ok=True)
            print(
                f"[FAIL] {name}: downloaded SHA-256 {actual} != expected {expected}",
                file=sys.stderr,
            )
            return 1
        tmp.replace(dest)
        print(f"[ok] {name}: verified {dest.name} ({expected[:12]}...)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
