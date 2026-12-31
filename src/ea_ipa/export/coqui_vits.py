"""Coqui TTS VITS (``TTS.tts.utils.text.characters.IPAPhonemes``) export adapter.

Coqui's ``IPAPhonemes`` vocabulary natively includes nearly every Traditional East Anglian
vowel and consonant (``ɐ, ʉː, ɪi, eː, æɪ, ʊu, ʌʊ, aː, ɒɪ, ɛʉ, æː, ɛː, ɑ, ʔ, ˈ, ˌ, ː``),
preserving the dialect with near-zero phonetic loss. Only two diacritics outside Coqui's
default ``IPAPhonemes`` string are deterministically normalized:
- Glottal reinforcement ``ˀp, ˀt, ˀk`` (U+02C0) -> ``ʔp, ʔt, ʔk`` (using native ``ʔ``)
- Syllabic diacritic ``l̩, n̩`` (U+0329) -> ``əl, ən``
"""

from __future__ import annotations

import collections
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ea_ipa.ipa_validate import tokenize_ipa, validate_lexicon_entry
from ea_ipa.schema import LexiconEntry, Period

# Exact default character pool from Coqui TTS TTS/tts/utils/text/characters.py (IPAPhonemes)
COQUI_IPA_PHONEMES_CHARS: str = (
    "iyɨʉɯuɪʏʊeøɘəɵɤoɛœɜɞʌɔæɐaɶɑɒᵻʘɓǀɗǃʄǂɠǁʛ"
    "pbtdʈɖcɟkɡqɢʔɴŋɲɳnɱmʙrʀⱱɾɽɸβfvθðszʃʒʂʐçʝxɣχʁħʕhɦɬɮʋɹɻjɰlɭʎʟ"
    "ˈˌːˑʍwɥʜʢʡɕʑɺɧɚ˞ɫ"
)
COQUI_PUNCTUATIONS: str = "!',-.:;? "
COQUI_ALLOWED_CHARS: frozenset[str] = frozenset(COQUI_IPA_PHONEMES_CHARS + COQUI_PUNCTUATIONS)

_COQUI_NORMALIZE_MAP: dict[str, tuple[str, str]] = {
    "ˀp": ("ʔp", "glottal reinforcement [ˀp] -> [ʔp] using native Coqui [ʔ]"),
    "ˀt": ("ʔt", "glottal reinforcement [ˀt] -> [ʔt] using native Coqui [ʔ]"),
    "ˀk": ("ʔk", "glottal reinforcement [ˀk] -> [ʔk] using native Coqui [ʔ]"),
    "l̩": ("əl", "syllabic clear [l̩] -> [əl] (U+0329 absent from Coqui IPAPhonemes)"),
    "n̩": ("ən", "syllabic [n̩] -> [ən] (U+0329 absent from Coqui IPAPhonemes)"),
}


@dataclass(frozen=True, slots=True)
class CoquiExportReport:
    """Summary of Coqui VITS IPAPhonemes export and normalization statistics."""

    period: Period
    total_entries: int
    normalized_entries: int
    token_normalizations: dict[str, int]
    used_characters: str


def format_coqui_ipa(ipa: str, period: Period) -> tuple[str, list[str]]:
    """Convert canonical Traditional East Anglian IPA into Coqui ``IPAPhonemes``-clean IPA."""
    toks = tokenize_ipa(ipa, period)
    out: list[str] = []
    normalized: list[str] = []
    for tok in toks:
        if tok in _COQUI_NORMALIZE_MAP:
            mapped, _note = _COQUI_NORMALIZE_MAP[tok]
            normalized.append(tok)
        else:
            mapped = tok
        if out and out[-1] != ".":
            prev_s = out[-1]
            if (prev_s.endswith("t") and mapped.startswith("ʃ")) or (
                prev_s.endswith("d") and mapped.startswith("ʒ")
            ):
                out.append(".")
        out.append(mapped)
    result = "".join(out)
    illegal = sorted(set(result) - COQUI_ALLOWED_CHARS)
    if illegal:
        raise ValueError(
            f"Coqui IPAPhonemes OOV character(s) {illegal!r} emitted for {ipa!r} ({period.value})"
        )
    return result, normalized


def export_coqui_vits(
    entries: Sequence[LexiconEntry],
    period: Period,
    out_dir: Path,
) -> tuple[Path, Path, Path, CoquiExportReport]:
    """Export Coqui TTS VITS lexicon, drop-in ``CharactersConfig``, and normalization report."""
    out_dir.mkdir(parents=True, exist_ok=True)

    norm_counts: collections.Counter[str] = collections.Counter()
    modified = 0
    used_chars: set[str] = set()
    lex_payload: dict[str, dict[str, object]] = {}

    for entry in sorted(entries, key=lambda e: e.word):
        if entry.period != period:
            raise ValueError(
                f"Period mismatch in Coqui VITS export: {entry.word!r} has "
                f"{entry.period.value}, expected {period.value}"
            )
        validate_lexicon_entry(entry, f"export_coqui_vits:{period.value}")
        if entry.word in lex_payload:
            raise ValueError(f"Duplicate headword in Coqui VITS export: {entry.word!r}")

        coqui_primary, norms = format_coqui_ipa(entry.ipa_primary, period)
        used_chars.update(coqui_primary)
        if norms:
            modified += 1
            for tok in norms:
                norm_counts[tok] += 1

        coqui_variants: list[str] = []
        seen_v: set[str] = {coqui_primary}
        for v in entry.ipa_variants:
            cv, _vn = format_coqui_ipa(v, period)
            used_chars.update(cv)
            if cv not in seen_v:
                seen_v.add(cv)
                coqui_variants.append(cv)

        lex_payload[entry.word] = {
            "ipa": coqui_primary,
            "variants": coqui_variants,
        }

    used_phoneme_chars = "".join(
        ch for ch in COQUI_IPA_PHONEMES_CHARS if ch in used_chars
    )

    lex_path = out_dir / f"{period.value}_coqui_vits_lexicon.json"
    lex_path.write_text(
        json.dumps(
            {
                "period": period.value,
                "target": "coqui_vits",
                "characters_class": "TTS.tts.utils.text.characters.IPAPhonemes",
                "entry_count": len(lex_payload),
                "lexicon": lex_payload,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    chars_path = out_dir / f"{period.value}_coqui_vits_characters.json"
    chars_path.write_text(
        json.dumps(
            {
                "characters": {
                    "characters_class": "TTS.tts.utils.text.characters.IPAPhonemes",
                    "vocab_dict": None,
                    "pad": "<PAD>",
                    "eos": "<EOS>",
                    "bos": "<BOS>",
                    "blank": "<BLNK>",
                    "characters": used_phoneme_chars,
                    "punctuations": COQUI_PUNCTUATIONS,
                    "phonemes": None,
                    "is_unique": True,
                    "is_sorted": True,
                }
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report = CoquiExportReport(
        period=period,
        total_entries=len(entries),
        normalized_entries=modified,
        token_normalizations=dict(norm_counts.most_common()),
        used_characters=used_phoneme_chars,
    )
    report_path = out_dir / f"{period.value}_coqui_vits_report.json"
    report_path.write_text(
        json.dumps(
            {
                "target": "coqui_vits",
                "period": period.value,
                "total_entries": report.total_entries,
                "normalized_entries": report.normalized_entries,
                "normalized_pct": round(
                    100.0 * report.normalized_entries / max(1, report.total_entries), 2
                ),
                "token_normalizations": report.token_normalizations,
                "normalization_notes": {
                    tok: _COQUI_NORMALIZE_MAP[tok][1] for tok in report.token_normalizations
                },
                "used_phoneme_char_count": len(used_phoneme_chars),
                "used_phoneme_characters": used_phoneme_chars,
                "oov_characters": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return lex_path, chars_path, report_path, report
