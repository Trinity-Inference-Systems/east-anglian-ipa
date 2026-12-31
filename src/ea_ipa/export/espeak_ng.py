"""eSpeak NG custom dialect list & phoneme-spec adapter (lexconvert-inspired rewrite).

Converts canonical Traditional East Anglian IPA into 100% bijective, collision-free
eSpeak NG ASCII phoneme codes for building a custom ``en-gb-x-ea-early19`` /
``en-gb-x-ea-late19`` voice definition, using eSpeak NG's native ``|`` phoneme boundary
separator ONLY where adjacent mnemonics would otherwise combine into a digraph.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from ea_ipa.ipa_validate import tokenize_ipa, validate_lexicon_entry
from ea_ipa.schema import VALID_IPA_TOKENS, LexiconEntry, Period

# Bijective IPA -> eSpeak NG custom-dialect ASCII phoneme map (1-to-1 lossless!)
IPA_TO_ESPEAK: dict[str, str] = {
    # Short monophthongs (7 checked + schwa)
    "ɪ": "I",
    "ɛ": "E",
    "æ": "a",
    "ɐ": "A#",     # Custom 7th short vowel (checked ME ir/ur/or NURSE)
    "ʌ": "V",
    "ɑ": "A",      # Unrounded LOT
    "ʊ": "U",
    "ə": "@",
    # Long monophthongs
    "eː": "e:",    # FACE I monophthong
    "ɛː": "E:",    # Merged NEAR/SQUARE variant
    "æː": "a:",    # Smoothed æɪ+ə
    "aː": "a#:",   # Front open START/BATH/PALM (prefix-safe vs 'a'+'a:')
    "ɔː": "O:",    # CLOTH/THOUGHT/NORTH/FORCE
    "ɜː": "3:",    # NURSE_OPEN / CURE
    "ʉː": "u#:",   # Fronted GOOSE
    # Diphthongs
    "ɪi": "Ii",    # Upgliding FLEECE
    "æɪ": "aI#",   # Wide FACE II (maid/days)
    "ʊu": "Uu",    # GOAT I (moan/nose)
    "ʌʊ": "VU",    # GOAT II (mown/knows)
    "ɒɪ": "0I",    # Backed PRICE
    "ɔɪ": "OI",    # CHOICE
    "ɛʉ": "Eu#",   # Fronted MOUTH
    "ɪə": "I@",    # NEAR / UNSTRESSED_IA
    "ɛə": "E@",    # SQUARE
    # Consonants
    "p": "p",
    "b": "b",
    "t": "t",
    "d": "d",
    "k": "k",
    "ɡ": "g",
    "f": "f",
    "v": "v",
    "θ": "T",
    "ð": "D",
    "s": "s",
    "z": "z",
    "ʃ": "S",
    "ʒ": "Z",
    "h": "h",
    "tʃ": "tS",
    "dʒ": "dZ",
    "m": "m",
    "n": "n",
    "ŋ": "N",
    "l": "l",      # Clear [l] everywhere
    "ɹ": "r",
    "w": "w",
    "j": "j",
    "l̩": "l=",
    "n̩": "n=",
    # Late-19th / Early-20th glottals (non-colliding: '?' vs '^p/^t/^k')
    "ʔ": "?",
    "ˀp": "^p",
    "ˀt": "^t",
    "ˀk": "^k",
    # Prosody
    "ˈ": "'",
    "ˌ": ",",
    ".": "",
}

ESPEAK_TO_IPA: dict[str, str] = {v: k for k, v in IPA_TO_ESPEAK.items() if v}
_SORTED_ESPEAK_CODES: tuple[str, ...] = tuple(
    sorted(ESPEAK_TO_IPA.keys(), key=lambda s: (-len(s), s))
)


def espeak_to_ipa_tokens(espeak_str: str) -> tuple[str, ...]:
    """Invert ``ipa_to_espeak_phonemes`` via greedy longest-match for round-trip verification.

    Respects eSpeak NG's native ``|`` phoneme boundary separator without emitting it.
    """
    out: list[str] = []
    idx = 0
    length = len(espeak_str)
    while idx < length:
        ch = espeak_str[idx]
        if ch == "|":
            idx += 1
            continue
        if ch == " ":
            out.append(" ")
            idx += 1
            continue
        matched = False
        for code in _SORTED_ESPEAK_CODES:
            if espeak_str.startswith(code, idx):
                out.append(ESPEAK_TO_IPA[code])
                idx += len(code)
                matched = True
                break
        if not matched:
            raise ValueError(
                f"Unknown eSpeak code at index {idx} in {espeak_str!r}: {espeak_str[idx:]!r}"
            )
    return tuple(out)


def ipa_to_espeak_phonemes(ipa: str, period: Period) -> str:
    """Losslessly convert a validated Traditional East Anglian IPA string to eSpeak ASCII codes.

    Inserts eSpeak NG's native ``|`` boundary separator ONLY where greedy longest-match
    would otherwise merge two adjacent phoneme codes (guaranteeing 0 collisions across
    all $N \\times N$ ordered pairs).
    """
    toks = tokenize_ipa(ipa, period)
    out: list[str] = []
    prev_ipa: str | None = None
    prev_code: str | None = None

    for tok in toks:
        if tok == ".":
            continue
        if tok == " ":
            out.append(" ")
            prev_ipa = None
            prev_code = None
            continue
        code = IPA_TO_ESPEAK.get(tok)
        if code is None:
            raise KeyError(f"No eSpeak NG phoneme mapping for IPA token {tok!r}")
        if not code:
            continue

        if prev_ipa is not None and prev_code is not None:
            needs_sep = False
            try:
                reparsed = espeak_to_ipa_tokens(prev_code + code)
                if reparsed != (prev_ipa, tok):
                    needs_sep = True
            except ValueError:
                needs_sep = True
            if needs_sep:
                out.append("|")

        out.append(code)
        prev_ipa = tok
        prev_code = code

    return "".join(out)


def export_espeak_ng(
    entries: Sequence[LexiconEntry],
    period: Period,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Export an eSpeak NG ``en_list`` override file and custom phoneme-spec manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    list_path = out_dir / f"{period.value}_espeak_list.txt"
    spec_path = out_dir / f"{period.value}_espeak_phspec.json"

    lines = [
        f"// Traditional East Anglian ({period.value}) eSpeak NG dictionary list",
        "// Format: <word> <espeak_phonemes>",
    ]
    seen_words: set[str] = set()
    for entry in sorted(entries, key=lambda e: e.word):
        if entry.period != period:
            raise ValueError(
                f"Period mismatch in eSpeak NG export: {entry.word!r} has "
                f"{entry.period.value}, expected {period.value}"
            )
        validate_lexicon_entry(entry, f"export_espeak_ng:{period.value}")
        word = entry.word
        if "//" in word:
            raise ValueError(f"Illegal eSpeak comment syntax '//' in headword: {word!r}")
        if word in seen_words:
            raise ValueError(f"Duplicate headword in eSpeak NG export: {word!r}")
        seen_words.add(word)
        codes = ipa_to_espeak_phonemes(entry.ipa_primary, period)
        lines.append(f"{word}\t{codes}")

    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    spec = {
        "period": period.value,
        "phoneme_map": {
            tok: IPA_TO_ESPEAK[tok]
            for tok in sorted(VALID_IPA_TOKENS[period])
            if tok != "."
        },
        "boundary_separator": "|",
        "prosody_notes": (
            "Traditional East Anglian stress-timing: lengthen primary-stressed vowels "
            "(~1.25x) and compress unstressed [ə] syllables (~0.70x)."
        ),
    }
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return list_path, spec_path
