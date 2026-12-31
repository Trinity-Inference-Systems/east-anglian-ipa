"""NVIDIA Magpie-TTS / NeMo ``IpaG2p`` & Speech NIM custom dictionary export adapter.

Produces two complementary artifacts per chronological period:
1. **NeMo ``IpaG2p`` / ``IPATokenizer`` Training & Fine-Tuning Dictionary**
   (``<period>_magpie_nemo_dict.txt`` + ``<period>_magpie_nemo_phonemes.txt``):
   Zero-loss Traditional East Anglian IPA in CMU/NeMo ``ipa_cmudict`` format
   (``WORD  p h o n e m e s`` with ``(2)``/``(3)`` variant numbering and ``use_stresses: true``).
2. **Stock Magpie-TTS / Speech NIM Runtime Custom Dictionary**
   (``<period>_magpie_nemo_nim_custom_dict.json`` + ``<period>_magpie_nemo_nim_loss_report.json``):
   Drop-in ``{"word": "ipa"}`` JSON dictionary projected onto standard pretrained English IPA
   symbols (zero OOV characters for off-the-shelf ``nvidia/magpie_tts_multilingual_357m``),
   plus exact distortion reporting.
"""

from __future__ import annotations

import collections
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ea_ipa.export.neural_tts import project_ipa_string
from ea_ipa.ipa_validate import is_ctrl_char, tokenize_ipa, validate_lexicon_entry
from ea_ipa.schema import LexiconEntry, Period


@dataclass(frozen=True, slots=True)
class MagpieNemoExportReport:
    """Summary of NVIDIA Magpie-TTS / NeMo dictionary and NIM projection export."""

    period: Period
    total_entries: int
    total_pronunciations: int
    native_phoneme_count: int
    nim_modified_entries: int
    nim_token_collapses: dict[str, int]


def format_nemo_ipa_tokens(ipa: str, period: Period) -> tuple[str, ...]:
    """Convert canonical TEA IPA to NeMo ``IpaG2p`` space-separated IPA phoneme tokens.

    Preserves stress markers ``ˈ``/``ˌ`` as explicit tokens (``use_stresses: true``) and
    strips syllable dots ``.`` which are not NeMo dictionary phoneme tokens.
    """
    toks = tokenize_ipa(ipa, period)
    return tuple(t for t in toks if t not in {".", " "})


def read_magpie_nemo_dict(path: Path) -> dict[str, list[tuple[str, ...]]]:
    """Parse and round-trip validate a NeMo ``IpaG2p`` ``WORD  p h o n e m e s`` file."""
    out: dict[str, list[tuple[str, ...]]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for lineno, line in enumerate(handle, start=1):
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            if any(is_ctrl_char(ch) for ch in raw):
                raise ValueError(f"Illegal control char in NeMo dict at {path}:{lineno}")
            if "  " not in raw:
                raise ValueError(f"Missing two-space separator in NeMo dict at {path}:{lineno}")
            head, phone_str = raw.split("  ", 1)
            if not head:
                raise ValueError(f"Empty headword in NeMo dict at {path}:{lineno}")
            # Strip CMU/NeMo variant suffix WORD(2) -> WORD
            base_word = head
            if head.endswith(")") and "(" in head:
                stem, num = head[:-1].rsplit("(", 1)
                if stem and num.isdigit():
                    base_word = stem
            phones = tuple(p for p in phone_str.strip().split(" ") if p)
            if not phones:
                raise ValueError(f"Empty phone sequence for {head!r} at {path}:{lineno}")
            out.setdefault(base_word, []).append(phones)
    return out


def export_magpie_nemo(
    entries: Sequence[LexiconEntry],
    period: Period,
    out_dir: Path,
) -> tuple[Path, Path, Path, Path, MagpieNemoExportReport]:
    """Export NeMo ``IpaG2p`` dict, phoneme list, and stock Magpie NIM custom JSON dict."""
    out_dir.mkdir(parents=True, exist_ok=True)

    dict_lines: list[str] = []
    seen_words: set[str] = set()
    seen_phones: set[str] = set()
    total_prons = 0

    nim_lex: dict[str, str] = {}
    nim_collapses: collections.Counter[str] = collections.Counter()
    nim_modified = 0

    for entry in sorted(entries, key=lambda e: e.word):
        if entry.period != period:
            raise ValueError(
                f"Period mismatch in Magpie/NeMo export: {entry.word!r} has "
                f"{entry.period.value}, expected {period.value}"
            )
        validate_lexicon_entry(entry, f"export_magpie_nemo:{period.value}")
        if entry.word in seen_words:
            raise ValueError(f"Duplicate headword in Magpie/NeMo export: {entry.word!r}")
        seen_words.add(entry.word)

        # 1. Zero-loss NeMo IpaG2p dictionary lines (UPPERCASE headword + (2)/(3) variants)
        head_upper = entry.word.upper()
        seen_for_word: set[tuple[str, ...]] = set()
        pron_idx = 0
        for ipa in (entry.ipa_primary, *entry.ipa_variants):
            phones = format_nemo_ipa_tokens(ipa, period)
            if not phones or phones in seen_for_word:
                continue
            seen_for_word.add(phones)
            seen_phones.update(phones)
            pron_idx += 1
            total_prons += 1
            label = head_upper if pron_idx == 1 else f"{head_upper}({pron_idx})"
            dict_lines.append(f"{label}  {' '.join(phones)}")

        # 2. Stock Magpie-TTS / Speech NIM custom dictionary (projected to standard English IPA)
        nim_ipa, collapsed = project_ipa_string(entry.ipa_primary, period, "piper_en_gb")
        nim_lex[entry.word] = nim_ipa
        if collapsed or nim_ipa != entry.ipa_primary:
            nim_modified += 1
            for tok in collapsed:
                nim_collapses[tok] += 1

    dict_path = out_dir / f"{period.value}_magpie_nemo_dict.txt"
    dict_path.write_text("\n".join(dict_lines) + ("\n" if dict_lines else ""), encoding="utf-8")

    phones_path = out_dir / f"{period.value}_magpie_nemo_phonemes.txt"
    phones_path.write_text(
        "\n".join(sorted(seen_phones)) + ("\n" if seen_phones else ""),
        encoding="utf-8",
    )

    nim_dict_path = out_dir / f"{period.value}_magpie_nemo_nim_custom_dict.json"
    nim_dict_path.write_text(
        json.dumps(
            {
                "period": period.value,
                "target": "magpie_nemo_nim_stock",
                "model_family": "nvidia/magpie_tts_multilingual_357m",
                "format": "custom_dictionary_word_to_ipa",
                "entry_count": len(nim_lex),
                "custom_dictionary": nim_lex,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report = MagpieNemoExportReport(
        period=period,
        total_entries=len(entries),
        total_pronunciations=total_prons,
        native_phoneme_count=len(seen_phones),
        nim_modified_entries=nim_modified,
        nim_token_collapses=dict(nim_collapses.most_common()),
    )
    nim_report_path = out_dir / f"{period.value}_magpie_nemo_nim_loss_report.json"
    nim_report_path.write_text(
        json.dumps(
            {
                "target": "magpie_nemo",
                "period": period.value,
                "total_entries": report.total_entries,
                "total_pronunciations": report.total_pronunciations,
                "native_nemo_dict_mode": "zero_loss_ipa_g2p",
                "native_phoneme_count": report.native_phoneme_count,
                "nim_stock_modified_entries": report.nim_modified_entries,
                "nim_stock_modified_pct": round(
                    100.0 * report.nim_modified_entries / max(1, report.total_entries), 2
                ),
                "nim_stock_token_collapses": report.nim_token_collapses,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dict_path, phones_path, nim_dict_path, nim_report_path, report
