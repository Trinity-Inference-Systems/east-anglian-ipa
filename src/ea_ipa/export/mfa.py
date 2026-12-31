"""Montreal Forced Aligner (MFA) IPA dictionary exporter and round-trip reader."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ea_ipa.ipa_validate import (
    is_ctrl_char,
    tokenize_ipa,
    validate_lexicon_entry,
    validate_mfa_phone_sequence,
)
from ea_ipa.schema import LexiconEntry, Period

_PROSODY_STRIP: frozenset[str] = frozenset({"ˈ", "ˌ", "."})


def format_mfa_phones(
    ipa: str, period: Period, *, strip_stress: bool = True
) -> tuple[str, ...]:
    """Convert canonical IPA into space-separated MFA phone tokens."""
    toks = tokenize_ipa(ipa, period)
    if strip_stress:
        return tuple(t for t in toks if t not in _PROSODY_STRIP and t != " ")
    return tuple(t for t in toks if t != " ")


def export_mfa_dictionary(
    entries: Sequence[LexiconEntry],
    period: Period,
    out_dir: Path,
    *,
    strip_stress: bool = True,
) -> tuple[Path, Path]:
    """Write ``<period>_mfa.dict`` and ``<period>_mfa_phones.txt`` for MFA training/alignment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dict_path = out_dir / f"{period.value}_mfa.dict"
    phones_path = out_dir / f"{period.value}_mfa_phones.txt"

    seen_phones: set[str] = set()
    seen_words: set[str] = set()
    lines: list[str] = []

    for entry in sorted(entries, key=lambda e: e.word):
        if entry.period != period:
            raise ValueError(
                f"Period mismatch in MFA export: {entry.word!r} has "
                f"{entry.period.value}, expected {period.value}"
            )
        validate_lexicon_entry(entry, f"export_mfa_dictionary:{period.value}")
        word = entry.word
        if word in seen_words:
            raise ValueError(f"Duplicate headword in MFA export: {word!r}")
        seen_words.add(word)
        all_ipas = (entry.ipa_primary, *entry.ipa_variants)
        seen_for_word: set[tuple[str, ...]] = set()
        for ipa in all_ipas:
            phones = format_mfa_phones(ipa, period, strip_stress=strip_stress)
            if not phones or phones in seen_for_word:
                continue
            seen_for_word.add(phones)
            seen_phones.update(phones)
            lines.append(f"{word}\t{' '.join(phones)}")

    dict_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    phones_path.write_text(
        "\n".join(sorted(seen_phones)) + ("\n" if seen_phones else ""), encoding="utf-8"
    )
    return dict_path, phones_path


def read_mfa_dictionary(
    path: Path,
    *,
    period: Period | None = None,
) -> dict[str, list[tuple[str, ...]]]:
    """Parse and validate an MFA pronunciation dictionary into ``word -> list[phone_tuple]``."""
    eff_period = period if period is not None else Period.LATE19_EARLY20
    out: dict[str, list[tuple[str, ...]]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for lineno, line in enumerate(handle, start=1):
            if line.endswith("\r\n"):
                raw_line = line[:-2]
            elif line.endswith("\n"):
                raw_line = line[:-1]
            else:
                raw_line = line
            if any(is_ctrl_char(ch) and ch != "\t" for ch in raw_line):
                raise ValueError(
                    f"Illegal control character in MFA dict at {path}:{lineno}"
                )
            if not raw_line.strip(" \t"):
                continue
            if "\t" not in raw_line:
                raise ValueError(f"Missing tab separator in MFA dict at {path}:{lineno}")
            word, phone_str = raw_line.split("\t", 1)
            if not word or any(ch.isspace() or is_ctrl_char(ch) for ch in word):
                raise ValueError(
                    f"Illegal whitespace, control character, or empty headword {word!r} "
                    f"at {path}:{lineno}"
                )
            if any(
                is_ctrl_char(ch) or (ch.isspace() and ch != " ")
                for ch in phone_str
            ):
                raise ValueError(
                    f"Illegal control character or extra tab / non-ASCII whitespace in MFA phones "
                    f"{phone_str!r} at {path}:{lineno}"
                )
            phones = tuple(p for p in phone_str.strip().split() if p)
            if not phones:
                raise ValueError(f"Empty phone list for {word!r} at {path}:{lineno}")
            validate_mfa_phone_sequence(phones, eff_period, f"{word!r} at {path}:{lineno}")
            existing = out.setdefault(word, [])
            if phones in existing:
                raise ValueError(
                    f"Duplicate pronunciation {phones!r} for {word!r} at {path}:{lineno}"
                )
            existing.append(phones)
    return out
