"""Modern neural TTS export adapters (Piper / Kokoro / Misaki / Matcha-TTS / VITS).

Provides two modes:
1. **Native Training Mode** (``export_neural_native``): Full zero-loss canonical IPA
   plus deterministic ``phoneme_id_map.json`` for training/fine-tuning a genuine
   Traditional East Anglian neural TTS voice.
2. **Stock-Engine Projection Mode** (``export_neural_projected``): Lossy, strictly
   idempotent deterministic projection onto a pretrained stock checkpoint's supported
   IPA token inventory (``piper_en_gb`` or ``kokoro_gb``), emitting a full
   machine-readable collapse/loss report.
"""

from __future__ import annotations

import collections
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ea_ipa.ipa_validate import tokenize_ipa, validate_lexicon_entry
from ea_ipa.schema import VALID_IPA_TOKENS, LexiconEntry, Period

# Deterministic stock-checkpoint projection maps (zero unmapped tokens, strictly idempotent!)
# Target 1: Piper / eSpeak-NG en-GB pretrained IPA token inventory
_PIPER_EN_GB_PROJECTION: dict[str, tuple[str, str]] = {
    # token -> (projected_ipa, contrast_note)
    "ɐ": ("ɜː", "7th short NURSE [ɐ] -> [ɜː]"),
    "ʉː": ("uː", "fronted GOOSE [ʉː] -> [uː]"),
    "ɪi": ("iː", "upgliding FLEECE [ɪi] -> [iː]"),
    "eː": ("eɪ", "FACE I monophthong [eː] -> [eɪ] (collapses FACE I/II)"),
    "æɪ": ("eɪ", "FACE II wide diphthong [æɪ] -> [eɪ] (collapses FACE I/II)"),
    "ʊu": ("əʊ", "GOAT I [ʊu] -> [əʊ] (collapses GOAT I/II)"),
    "ʌʊ": ("əʊ", "GOAT II [ʌʊ] -> [əʊ] (collapses GOAT I/II)"),
    "aː": ("ɑː", "front START/BATH [aː] -> back [ɑː]"),
    "ɒɪ": ("aɪ", "backed PRICE [ɒɪ] -> [aɪ]"),
    "ɛʉ": ("aʊ", "fronted MOUTH [ɛʉ] -> [aʊ]"),
    "æː": ("ɛə", "smoothed [æː] -> [ɛə]"),
    "ɛː": ("ɛə", "merged NEAR/SQUARE [ɛː] -> [ɛə]"),
    "ɑ": ("ɒ", "unrounded LOT [ɑ] -> rounded [ɒ]"),
    "ʔ": ("t", "glottal stop [ʔ] -> [t]"),
    "ˀp": ("p", "glottal reinforcement [ˀp] -> [p]"),
    "ˀt": ("t", "glottal reinforcement [ˀt] -> [t]"),
    "ˀk": ("k", "glottal reinforcement [ˀk] -> [k]"),
    "l̩": ("əl", "syllabic clear [l̩] -> [əl]"),
    "n̩": ("ən", "syllabic [n̩] -> [ən]"),
}

# Target 2: Kokoro / Misaki en-GB pretrained IPA token inventory (preserves more vowel quality!)
_KOKORO_GB_PROJECTION: dict[str, tuple[str, str]] = {
    "ɐ": ("ʌ", "7th short NURSE [ɐ] -> [ʌ]"),
    "ʉː": ("uː", "fronted GOOSE [ʉː] -> [uː]"),
    "ɪi": ("iː", "upgliding FLEECE [ɪi] -> [iː]"),
    "eː": ("ɛː", "FACE I monophthong [eː] -> [ɛː] (keeps FACE I distinct from FACE II!)"),
    "æɪ": ("aɪ", "FACE II wide diphthong [æɪ] -> [aɪ]"),
    "ʊu": ("uː", "GOAT I [ʊu] -> [uː] (keeps GOAT I distinct from GOAT II!)"),
    "ʌʊ": ("əʊ", "GOAT II [ʌʊ] -> [əʊ]"),
    "aː": ("ɑː", "front START/BATH [aː] -> [ɑː]"),
    "ɒɪ": ("ɔɪ", "backed PRICE [ɒɪ] -> [ɔɪ] (preserves backed quality; merges w/ CHOICE)"),
    "ɛʉ": ("aʊ", "fronted MOUTH [ɛʉ] -> [aʊ]"),
    "æː": ("ɛː", "smoothed [æː] -> [ɛː] (in-vocabulary for Kokoro en-GB!)"),
    "ɑ": ("ɒ", "unrounded LOT [ɑ] -> [ɒ]"),
    "ʔ": ("t", "glottal stop [ʔ] -> [t]"),
    "ˀp": ("p", "glottal reinforcement [ˀp] -> [p]"),
    "ˀt": ("t", "glottal reinforcement [ˀt] -> [t]"),
    "ˀk": ("k", "glottal reinforcement [ˀk] -> [k]"),
    "l̩": ("əl", "syllabic clear [l̩] -> [əl]"),
    "n̩": ("ən", "syllabic [n̩] -> [ən]"),
}

# Target 3: hexgrad/Kokoro-82M Misaki British English (lang_code='b') exact token inventory.
# Uses Misaki's single-char British symbols: A=/eɪ/, I=/aɪ/, Q=/əʊ/, W=/aʊ/, Y=/ɔɪ/, ʧ=tʃ, ʤ=dʒ.
# Every emitted character belongs to hexgrad/Kokoro-82M config.json vocab for bf_*/bm_* voices.
_KOKORO_82M_GB_PROJECTION: dict[str, tuple[str, str]] = {
    "tʃ": ("ʧ", "affricate [tʃ] -> Misaki single-char [ʧ] (U+02A7)"),
    "dʒ": ("ʤ", "affricate [dʒ] -> Misaki single-char [ʤ] (U+02A4)"),
    "ɐ": ("ʌ", "7th short NURSE [ɐ] -> [ʌ]"),
    "ʉː": ("uː", "fronted GOOSE [ʉː] -> [uː]"),
    "ɪi": ("iː", "upgliding FLEECE [ɪi] -> [iː]"),
    "eː": ("ɛː", "FACE I monophthong [eː] -> [ɛː] (distinct from FACE II [A])"),
    "æɪ": ("A", "FACE II wide diphthong [æɪ] -> Misaki [A] (/eɪ/)"),
    "ʊu": ("uː", "GOAT I [ʊu] -> [uː] (distinct from GOAT II [Q])"),
    "ʌʊ": ("Q", "GOAT II [ʌʊ] -> Misaki British [Q] (/əʊ/)"),
    "aː": ("ɑː", "front START/BATH [aː] -> back [ɑː]"),
    "ɒɪ": ("Y", "backed PRICE [ɒɪ] -> Misaki [Y] (/ɔɪ/, preserves backed onset)"),
    "ɔɪ": ("Y", "CHOICE [ɔɪ] -> Misaki [Y] (/ɔɪ/)"),
    "ɛʉ": ("W", "fronted MOUTH [ɛʉ] -> Misaki [W] (/aʊ/)"),
    "æː": ("ɛː", "smoothed [æː] -> [ɛː] (in-vocabulary for Kokoro-82M en-GB)"),
    "ɑ": ("ɒ", "unrounded LOT [ɑ] -> rounded [ɒ]"),
    "ʔ": ("t", "glottal stop [ʔ] -> [t]"),
    "ˀp": ("p", "glottal reinforcement [ˀp] -> [p]"),
    "ˀt": ("t", "glottal reinforcement [ˀt] -> [t]"),
    "ˀk": ("k", "glottal reinforcement [ˀk] -> [k]"),
    "l̩": ("əl", "syllabic clear [l̩] -> [əl]"),
    "n̩": ("ən", "syllabic [n̩] -> [ən]"),
}

KOKORO_82M_GB_ALLOWED_CHARS: frozenset[str] = frozenset(
    "pbtdkɡfvθðszʃʒhʧʤmnŋlɹjw"
    "iɪɛæɑɒɔʊuʌɜəːAIQWYˈˌ. "
)

STOCK_TARGETS: dict[str, dict[str, tuple[str, str]]] = {
    "piper_en_gb": _PIPER_EN_GB_PROJECTION,
    "kokoro_gb": _KOKORO_GB_PROJECTION,
    "kokoro_82m_gb": _KOKORO_82M_GB_PROJECTION,
}


@dataclass(frozen=True, slots=True)
class ProjectionLossReport:
    """Quantified phonetic distortion report when projecting onto a stock neural checkpoint."""

    target: str
    period: Period
    total_entries: int
    modified_entries: int
    token_collapses: dict[str, int]
    mapping_notes: dict[str, str]


def build_phoneme_id_map(period: Period) -> dict[str, int]:
    """Build a deterministic phoneme -> integer ID map for native neural TTS training."""
    special = ["<pad>", "<unk>", "<bos>", "<eos>", " "]
    sorted_ipa = sorted(VALID_IPA_TOKENS[period])
    all_tokens = [*special, *sorted_ipa]
    return {tok: idx for idx, tok in enumerate(all_tokens)}


def export_neural_native(
    entries: Sequence[LexiconEntry],
    period: Period,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Export full zero-loss canonical IPA + phoneme_id_map for native neural TTS training."""
    out_dir.mkdir(parents=True, exist_ok=True)
    id_map = build_phoneme_id_map(period)
    map_path = out_dir / f"{period.value}_phoneme_id_map.json"
    map_path.write_text(json.dumps(id_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lex_payload: dict[str, dict[str, object]] = {}
    for entry in sorted(entries, key=lambda e: e.word):
        if entry.period != period:
            raise ValueError(
                f"Period mismatch in neural_tts export: entry {entry.word!r} has "
                f"{entry.period.value}, expected {period.value}"
            )
        validate_lexicon_entry(entry, f"export_neural_native:{period.value}")
        if entry.word in lex_payload:
            raise ValueError(f"Duplicate headword in neural TTS native export: {entry.word!r}")
        toks = list(tokenize_ipa(entry.ipa_primary, period))
        token_ids = [id_map[t] for t in toks]
        lex_payload[entry.word] = {
            "ipa": entry.ipa_primary,
            "tokens": toks,
            "token_ids": token_ids,
            "variants": [
                {
                    "ipa": v,
                    "tokens": list(tokenize_ipa(v, period)),
                    "token_ids": [id_map[t] for t in tokenize_ipa(v, period)],
                }
                for v in entry.ipa_variants
            ],
        }

    lex_path = out_dir / f"{period.value}_neural_native.json"
    lex_path.write_text(
        json.dumps(
            {
                "period": period.value,
                "mode": "native_zero_loss",
                "vocab_size": len(id_map),
                "entry_count": len(lex_payload),
                "lexicon": lex_payload,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return lex_path, map_path


def project_ipa_string(
    ipa: str,
    period: Period,
    target: str,
) -> tuple[str, list[str]]:
    """Project a canonical Traditional East Anglian IPA string onto a stock checkpoint inventory.

    Guards against projection-induced artifacts (H4):
    - Preserves explicit hiatus syllable dots (``dryish`` ``ˈdɹɪ.əʃ``, ``nucleic`` ``nuːˈklɪ.ək``).
    - Inserts '.' before ʃ/ʒ when glottal ``ʔ -> t`` would create a false affricate ``tʃ``/``dʒ``.
    - Rewrites preceding ``ə`` (even across ``ˈ``/``ˌ``!) to ``ɪ`` before ``əʊ`` in
      ``piper_en_gb``, inserting '.' when directly adjacent so greedy tokenizers never
      mis-parse ``ɪ.əʊ`` as ``(ɪə, ʊ)`` (*audio, cameo, antonio, casio, cardiovascular*).
    """
    if target not in STOCK_TARGETS:
        raise ValueError(
            f"Unknown stock TTS target {target!r}; choose from {sorted(STOCK_TARGETS)}"
        )
    proj_map = STOCK_TARGETS[target]
    toks = tokenize_ipa(ipa, period)
    out: list[str] = []
    collapsed: list[str] = []
    for tok in toks:
        if tok == ".":
            out.append(".")
            continue
        if tok in proj_map:
            mapped, _note = proj_map[tok]
            collapsed.append(tok)
        else:
            mapped = tok

        # Prevent projection-induced 'əəʊ', 'əˌəʊ', 'əˈəʊ', 'ɪəəʊ', 'ɛəəʊ', and greedy
        # stock multi-character collisions ({ɪ,ɛ,ʊ}+{əʊ,əl,ən}, t+ʃ, d+ʒ) across ALL pairs (H4/M9)
        if mapped == "əʊ" and out:
            prev_idx = len(out) - 1
            while prev_idx >= 0 and out[prev_idx] in {"ˈ", "ˌ", "."}:
                prev_idx -= 1
            if prev_idx >= 0 and out[prev_idx] == "ə":
                # Guard against creating OOV diphthongs ('æɪ', 'ɒɪ', 'aɪ', 'ɔɪ', 'eɪ')
                # when rewriting 'ə' -> 'ɪ' directly after an open/mid vowel (P33-M4)
                if prev_idx > 0 and out[prev_idx - 1].endswith(("æ", "ɒ", "a", "ɔ", "e")):
                    out.insert(prev_idx, ".")
                    prev_idx += 1
                out[prev_idx] = "ɪ"
                if prev_idx == len(out) - 1:
                    out.append(".")
        if out and out[-1] != ".":
            prev_s = out[-1]
            needs_dot = (
                (prev_s.endswith("t") and mapped.startswith("ʃ"))
                or (prev_s.endswith("d") and mapped.startswith("ʒ"))
                or (prev_s in {"ɪ", "ɛ", "ʊ"} and mapped.startswith("ə"))
                or (prev_s.endswith("ə") and mapped.startswith("ə"))
                or (prev_s.endswith(("ɒ", "æ", "a", "ɔ", "e")) and mapped.startswith("ɪ"))
            )
            if needs_dot:
                out.append(".")
        out.append(mapped)
    return "".join(out), collapsed


def export_neural_projected(
    entries: Sequence[LexiconEntry],
    period: Period,
    target: str,
    out_dir: Path,
) -> tuple[Path, Path, ProjectionLossReport]:
    """Export lossy stock-engine IPA projection + quantified phonetic distortion report."""
    if target not in STOCK_TARGETS:
        raise ValueError(f"Unknown stock TTS target {target!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    proj_map = STOCK_TARGETS[target]

    collapse_counts: collections.Counter[str] = collections.Counter()
    modified = 0
    projected_lex: dict[str, str] = {}

    for entry in sorted(entries, key=lambda e: e.word):
        if entry.period != period:
            raise ValueError(
                f"Period mismatch in neural_tts projected export: {entry.word!r} has "
                f"{entry.period.value}, expected {period.value}"
            )
        validate_lexicon_entry(entry, f"export_neural_projected:{period.value}")
        if entry.word in projected_lex:
            raise ValueError(f"Duplicate headword in neural TTS projected export: {entry.word!r}")
        proj_ipa, collapsed = project_ipa_string(entry.ipa_primary, period, target)
        projected_lex[entry.word] = proj_ipa
        if collapsed or proj_ipa != entry.ipa_primary:
            modified += 1
            for tok in collapsed:
                collapse_counts[tok] += 1

    notes = {tok: proj_map[tok][1] for tok in collapse_counts}
    report = ProjectionLossReport(
        target=target,
        period=period,
        total_entries=len(entries),
        modified_entries=modified,
        token_collapses=dict(collapse_counts.most_common()),
        mapping_notes=notes,
    )

    lex_path = out_dir / f"{period.value}_{target}_projected.json"
    lex_path.write_text(
        json.dumps(
            {
                "period": period.value,
                "mode": "stock_projected",
                "target": target,
                "entry_count": len(projected_lex),
                "lexicon": projected_lex,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report_path = out_dir / f"{period.value}_{target}_loss_report.json"
    report_path.write_text(
        json.dumps(
            {
                "target": report.target,
                "period": report.period.value,
                "total_entries": report.total_entries,
                "modified_entries": report.modified_entries,
                "modified_pct": round(
                    100.0 * report.modified_entries / max(1, report.total_entries), 2
                ),
                "token_collapses": report.token_collapses,
                "mapping_notes": report.mapping_notes,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return lex_path, report_path, report
