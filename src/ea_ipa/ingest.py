"""Pinned open base lexicon loaders (Britfone, ipa-dict en_UK, CMUdict, and optional Unisyn)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from ea_ipa.tables import DEFAULT_DATA_DIR

RAW_DIR = DEFAULT_DATA_DIR / "raw"

# Longest-match UK IPA tokenizer for raw ipa_dict_en_UK.txt strings
_UK_RAW_IPA_TOKENS: tuple[str, ...] = tuple(
    sorted(
        {
            # Long monophthongs & diphthongs
            "iː", "ɑː", "ɔː", "uː", "ɜː", "eɪ", "aɪ", "ɔɪ", "aʊ", "əʊ",
            "ɪə", "iə", "ɛə", "eə", "ʊə", "uə", "oʊ", "ɛː", "æː",
            # Nasalized French loan vowels (normalized deterministically during lift)
            "ɑ̃", "ɔ̃", "ɛ̃", "æ̃", "œ̃",
            # Short vowels
            "ɪ", "ɛ", "e", "æ", "a", "ʌ", "ɐ", "ɒ", "ʊ", "ə", "i", "u", "ɔ", "ɑ",
            # Affricates & consonants
            "tʃ", "dʒ", "p", "b", "t", "d", "k", "ɡ", "g", "f", "v",
            "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ", "l",
            "ɹ", "r", "w", "j", "x", "ɬ",
            # Modifiers & stress
            "ˈ", "ˌ", "ː", "ʲ", "̃",
        },
        key=lambda s: (-len(s), s),
    )
)

_VARIANT_SUFFIX_RE = re.compile(r"\(\d+\)$")
_CMU_VALID_PHONE_RE = re.compile(r"^[A-Z]{1,2}[012]?$")


@dataclass(frozen=True, slots=True)
class RawLexiconRecord:
    """Aligned raw pronunciation record for a single lowercase headword."""

    word: str
    uk_source: str  # "britfone" | "ipa_dict_en_uk" | "unisyn"
    uk_tokens: tuple[str, ...]  # Stress-attached or standalone UK IPA tokens
    uk_all_prons: tuple[tuple[str, ...], ...]
    cmu_phones: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class BaseLexicon:
    """Merged open British English base lexicon cross-referenced with rhotic CMUdict."""

    records: dict[str, RawLexiconRecord]
    britfone_count: int
    ipa_dict_count: int
    cmu_count: int
    skipped_rows: int


def verify_raw_checksums(raw_dir: Path | None = None) -> dict[str, bool]:
    """Verify SHA-256 checksums of downloaded raw lexicons against ``manifest.json``."""
    base = raw_dir or RAW_DIR
    manifest_path = base / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    results: dict[str, bool] = {}
    for src in data["sources"]:
        fpath = base / src["file"]
        if not fpath.is_file():
            results[src["name"]] = False
            continue
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        results[src["name"]] = digest == src["sha256"]
    return results


# Hiatus triples where a centering-diphthong prefix would greedily steal 'ə' from 'əʊ'
# e.g. /vˈɪdɪəʊɪŋ/ = ɪ + əʊ (NOT ɪə + ʊ!)
_HIATUS_BEFORE_GOAT: frozenset[str] = frozenset({"ɪəʊ", "iəʊ", "eəʊ", "ɛəʊ", "ʊəʊ", "uəʊ"})


def tokenize_raw_uk_ipa(raw: str) -> tuple[str, ...]:
    """Tokenize a raw unspaced UK IPA string (e.g. ``/mˈeɪd/``) into tokens.

    Preserves stress markers attached ahead of vowels as separate ``ˈ`` / ``ˌ`` tokens
    so downstream lifting handles both Britfone and ipa-dict uniformly. Guards against
    greedy ``ɪəʊ`` -> ``(ɪə, ʊ)`` mis-tokenization by splitting as ``(ɪ, əʊ)``.
    """
    cleaned = unicodedata.normalize("NFC", raw.strip().strip("/").strip())
    tokens: list[str] = []
    idx = 0
    length = len(cleaned)
    while idx < length:
        ch = cleaned[idx]
        if ch in {" ", "\u200b", "."}:
            idx += 1
            continue
        if cleaned[idx : idx + 3] in _HIATUS_BEFORE_GOAT:
            tokens.append(ch)
            idx += 1
            continue
        matched = False
        for tok in _UK_RAW_IPA_TOKENS:
            if cleaned.startswith(tok, idx):
                tokens.append(tok)
                idx += len(tok)
                matched = True
                break
        if not matched:
            raise ValueError(
                f"Unhandled raw UK IPA character {ch!r} (U+{ord(ch):04X}) in {raw!r}"
            )
    return tuple(tokens)


def _split_britfone_tokens(raw_phones: str) -> tuple[str, ...]:
    """Split Britfone space-separated tokens, separating leading ˈ/ˌ onto their own tokens."""
    out: list[str] = []
    for tok in raw_phones.strip().split():
        norm = unicodedata.normalize("NFC", tok)
        if norm.startswith(("ˈ", "ˌ")) and len(norm) > 1:
            out.append(norm[0])
            out.append(norm[1:])
        else:
            out.append(norm)
    return tuple(out)


_UK_VOWEL_CHARS = frozenset("iɑɔuɜeaɪɛæʌɐɒʊəo")

# Suffixes where preferring an explicit UK 'ʊə' variant preserves genuine CURE
# (avoiding false preference for 'ʊə' on *tournament, fuel, cruel, gradual, february*)
_CURE_PREF_SUFFIXES: tuple[str, ...] = (
    "ure",
    "ures",
    "ured",
    "uring",
    "urer",
    "urers",
    "urity",
    "urious",
    "uriously",
    "ureau",
    "ureaux",
    "oor",
    "oors",
    "tour",
    "tours",
)


_NON_TSH_SPLIT_WORDS: frozenset[str] = frozenset(
    {"whatshername", "whatshisname", "hartshorn"}
)


def _split_ipa_dict_tsh_compound(word: str, toks: tuple[str, ...]) -> tuple[str, ...]:
    """Repair greedy ``tʃ`` tokenization in ``ipa_dict`` on orthographic ``tsh`` / ``t-sh``
    compounds (*sweatshirt, sweat-shirt, hot-shot, sweet-shop, night-shirt, pot-shot,
    courtship, lightship, outshine, nutshell*), excluding ``ts|h`` contractions/compounds
    (*whatshername, whatshisname, hartshorn*) (P13-L2/P33-M2).
    """
    if (
        ("tsh" not in word and "t-sh" not in word)
        or "tʃ" not in toks
        or word in _NON_TSH_SPLIT_WORDS
    ):
        return toks
    tsh_positions = [
        (m.start() + m.end()) / (2.0 * max(1, len(word)))
        for m in re.finditer(r"t-?sh", word)
    ]
    ch_indices = [i for i, t in enumerate(toks) if t == "tʃ"]
    n = max(1, len(toks))
    to_split: set[int] = set()
    for tsh_pos in tsh_positions:
        best_idx = min(ch_indices, key=lambda idx: abs((idx + 0.5) / n - tsh_pos))
        if abs((best_idx + 0.5) / n - tsh_pos) <= 0.35:
            to_split.add(best_idx)
    if not to_split:
        return toks
    out: list[str] = []
    for idx, t in enumerate(toks):
        if idx in to_split:
            out.extend(("t", "ʃ"))
        else:
            out.append(t)
    return tuple(out)


def _select_best_uk_pron(
    word: str, candidates: list[tuple[str, ...]]
) -> tuple[str, ...]:
    """Deterministically choose the best strong citation pronunciation from UK variants.

    Selection preferences:
    1. Prefer pronunciations containing at least one vowel (picks ``ə d`` over bare ``d`` on 'd).
    2. Prefer pronunciations carrying primary stress (avoids weak forms like *have* ``h ə v``).
    3. For ``-ing`` words, prefer uncompressed ``ɪ ŋ`` over reduced ``ŋ`` (*trying* ``tɹaɪɪŋ``).
    4. For genuine ``-ure`` / ``-oor`` / ``-tour`` words, prefer ``ʊə`` over merged ``ɔː``.
    """
    if len(candidates) == 1:
        return candidates[0]

    def _score(item: tuple[int, tuple[str, ...]]) -> tuple[int, int, int, int, int]:
        idx, toks = item
        has_vowel = 1 if any(any(c in _UK_VOWEL_CHARS for c in t) for t in toks) else 0
        has_stress = 1 if "ˈ" in toks else 0
        has_full_ing = (
            1
            if (word.endswith("ing") and len(toks) >= 2 and toks[-2:] == ("ɪ", "ŋ"))
            else 0
        )
        has_cure = 1 if ("ʊə" in toks and word.endswith(_CURE_PREF_SUFFIXES)) else 0
        # Prefer earliest listed variant on ties
        return (has_vowel, has_stress, has_full_ing, has_cure, -idx)

    return max(enumerate(candidates), key=_score)[1]


def load_britfone(path: Path) -> dict[str, list[tuple[str, ...]]]:
    """Load Britfone CSV into ``word -> list[token_tuple]``."""
    entries: dict[str, list[tuple[str, ...]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or "," not in line:
                continue
            raw_word, raw_phones = line.split(",", 1)
            # Skip multi-word underscored entries in single-word dictionary pass
            if "_" in raw_word:
                continue
            word = _VARIANT_SUFFIX_RE.sub("", raw_word.strip()).lower()
            if not word:
                continue
            toks = _split_britfone_tokens(raw_phones)
            if toks:
                entries.setdefault(word, []).append(toks)
    return entries


def load_ipa_dict_en_uk(path: Path) -> dict[str, list[tuple[str, ...]]]:
    """Load ``open-dict-data/ipa-dict`` ``en_UK.txt`` into ``word -> list[token_tuple]``."""
    entries: dict[str, list[tuple[str, ...]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            raw_word, raw_prons = line.split("\t", 1)
            word = raw_word.strip().lower()
            if not word or " " in word:
                continue
            for pron in raw_prons.split(","):
                pron = pron.strip()
                if not pron:
                    continue
                toks = _split_ipa_dict_tsh_compound(word, tokenize_raw_uk_ipa(pron))
                if toks:
                    entries.setdefault(word, []).append(toks)
    return entries


def load_cmudict(path: Path) -> dict[str, list[tuple[str, ...]]]:
    """Load CMUdict ARPABET entries (stripping inline ``#`` comments)."""
    entries: dict[str, list[tuple[str, ...]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith(";;;"):
                continue
            # Strip inline comments
            if "#" in line:
                line = line.split("#", 1)[0].strip()
            parts = line.split()
            if len(parts) < 2:
                continue
            word = _VARIANT_SUFFIX_RE.sub("", parts[0]).lower()
            phones = tuple(p for p in parts[1:] if _CMU_VALID_PHONE_RE.match(p))
            if word and phones:
                entries.setdefault(word, []).append(phones)
    return entries


def load_unisyn_optional(path: Path) -> dict[str, tuple[str, ...]]:
    """Optional parser for University of Edinburgh CSTR Unisyn lexicon files.

    Parses colon-delimited Unisyn records (``word:pos:keysymbols:...``) if a locally
    licensed Unisyn file is provided by the user.
    """
    entries: dict[str, tuple[str, ...]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(":")
            if len(parts) < 3:
                continue
            word = parts[0].strip().lower()
            keysymbols = tuple(tok for tok in parts[2].strip().split() if tok)
            if word and keysymbols and word not in entries:
                entries[word] = keysymbols
    return entries


def load_base_lexicon(raw_dir: Path | None = None) -> BaseLexicon:
    """Load and merge Britfone (primary UK), ipa-dict en_UK (fallback UK), and CMUdict."""
    base = raw_dir or RAW_DIR
    britfone = load_britfone(base / "britfone.main.3.0.1.csv")
    ipa_dict = load_ipa_dict_en_uk(base / "ipa_dict_en_UK.txt")
    cmu = load_cmudict(base / "cmudict.dict")

    records: dict[str, RawLexiconRecord] = {}
    skipped = 0

    all_uk_words = sorted(set(britfone.keys()) | set(ipa_dict.keys()))
    for word in all_uk_words:
        # Skip non-alphabetic garbage tokens (keep apostrophes and hyphens inside words)
        if not any(ch.isalpha() for ch in word):
            skipped += 1
            continue

        if word in britfone:
            src = "britfone"
            all_prons = tuple(britfone[word])
            best = _select_best_uk_pron(word, britfone[word])
        else:
            src = "ipa_dict_en_uk"
            all_prons = tuple(ipa_dict[word])
            best = _select_best_uk_pron(word, ipa_dict[word])

        cmu_list = cmu.get(word)
        cmu_best = cmu_list[0] if cmu_list else None

        records[word] = RawLexiconRecord(
            word=word,
            uk_source=src,
            uk_tokens=best,
            uk_all_prons=all_prons,
            cmu_phones=cmu_best,
        )

    return BaseLexicon(
        records=records,
        britfone_count=len(britfone),
        ipa_dict_count=len(ipa_dict),
        cmu_count=len(cmu),
        skipped_rows=skipped,
    )
