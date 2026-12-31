"""Package compiled dist/ dictionaries into per-period .tar.gz release archives + SHA256SUMS.txt."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PERIODS = ("tea_early19", "tea_late19_early20")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _files_for_period(dist_dir: Path, period: str) -> list[Path]:
    matched = [
        p
        for p in sorted(dist_dir.rglob("*"))
        if p.is_file() and (period in p.name or p.name == "period_diff.json")
    ]
    return matched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package dist/ into compressed per-period release tarballs and SHA256SUMS.txt"
    )
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--out", type=Path, default=ROOT / "releases")
    parser.add_argument("--version", default="0.1.0")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    checksum_lines: list[str] = []

    for period in PERIODS:
        files = _files_for_period(args.dist, period)
        if not files:
            raise FileNotFoundError(
                f"No compiled files found for {period} under {args.dist}; run `ea-ipa build` first"
            )
        archive_name = f"east-anglian-ipa-v{args.version}-{period}.tar.gz"
        archive_path = args.out / archive_name
        with tarfile.open(archive_path, "w:gz", compresslevel=9) as tar:
            for src in files:
                arcname = Path(f"east-anglian-ipa-v{args.version}-{period}") / src.relative_to(
                    args.dist
                )
                tar.add(src, arcname=str(arcname))
            for doc in ("README.md", "LICENSE", "LICENSE-DATA", "THIRD_PARTY_NOTICES.md"):
                doc_path = ROOT / doc
                if doc_path.exists():
                    tar.add(
                        doc_path,
                        arcname=str(Path(f"east-anglian-ipa-v{args.version}-{period}") / doc),
                    )
        digest = _sha256(archive_path)
        checksum_lines.append(f"{digest}  {archive_name}")
        size_mb = archive_path.stat().st_size / (1024 * 1024)
        print(f"Wrote {archive_path} ({size_mb:.2f} MB, {len(files)} dist files)")

    sums_path = args.out / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"Wrote {sums_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
