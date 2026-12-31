"""Core schema, closed EA-IR metaphonemes, and period-scoped IPA token inventories.

Two cleanly separated chronological periods of Traditional East Anglian are modeled:
- ``tea_early19``: Early 19th-century Traditional East Anglian (Forby 1830; late 18th /
  early 19th c., cross-referenced with Trudgill's historical reconstructions).
- ``tea_late19_early20``: Late 19th / Early 20th-century Traditional East Anglian
  (Trudgill 1974/2001/2004/2021; Ellis 1889; Survey of English Dialects Vol. 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Period(StrEnum):
    """Chronological layer of Traditional East Anglian (never combined)."""

    EARLY19 = "tea_early19"
    LATE19_EARLY20 = "tea_late19_early20"


# ---------------------------------------------------------------------------
# Closed East Anglian Metaphonemic Intermediate Representation (EA-IR)
# ---------------------------------------------------------------------------

EAIR_SHORT_VOWELS: frozenset[str] = frozenset(
    {
        "KIT",           # stressed KIT -> [ɪ]
        "DRESS",         # stressed DRESS -> [ɛ]
        "TRAP",          # stressed TRAP -> [æ]
        "NURSE_CHK",     # 7th checked short vowel: closed ME ir/ur/or -> [ɐ]
        "STRUT",         # stressed STRUT -> [ʌ]
        "LOT",           # stressed LOT -> [ɑ] (unrounded)
        "FOOT",          # stressed FOOT -> [ʊ]
        "DRESS_RAISED",  # traditional DRESS-raised (get, yet, yes, head, again) -> [ɪ]
        "TRAP_RAISED",   # traditional TRAP-raised (catch, have, that, apple) -> [ɛ]
        "SHORT_U",       # East Anglian Short /ʊ/ in curated GOAT/GOOSE closed syllables -> [ʊ]
    }
)

EAIR_FREE_VOWELS: frozenset[str] = frozenset(
    {
        "FLEECE",        # -> [ɪi]
        "GOOSE",         # -> [ʉː]
        "FACE_I",        # ME /aː/ (made, daze, face, gate) -> [eː]
        "FACE_II",       # ME /ai/ (maid, days, rain, tail) -> [æɪ]
        "GOAT_I",        # ME /ɔː/ (moan, nose, road, boat) -> [ʊu]
        "GOAT_II",       # ME /ɔu/ (mown, knows, rowed, snow) -> [ʌʊ]
        "START",         # -> [aː] (front open long)
        "PALM",          # -> [aː]
        "BATH",          # -> [aː]
        "CLOTH",         # traditional long CLOTH -> [ɔː]
        "THOUGHT",       # -> [ɔː]
        "NORTH",         # -> [ɔː]
        "FORCE",         # -> [ɔː]
        "NURSE_OPEN",    # open syllable / ME er (fur, fern, heard, earth) -> [ɜː]
        "PRICE",         # -> [ɒɪ] (backed open onset, distinct from CHOICE [ɔɪ])
        "CHOICE",        # -> [ɔɪ]
        "MOUTH",         # -> [ɛʉ] (fronted/raised onset)
        "NEAR",          # -> [ɪə] (early19 & primary late19_early20; variant [ɛː] in late)
        "SQUARE",        # -> [ɛə] (early19 & primary late19_early20; variant [ɛː] in late)
        "CURE",          # -> [ɜː] after total yod-drop (pure, cure)
        "CURE_THOUGHT",  # CURE words patterning with THOUGHT (poor, moor, tour, your) -> [ɔː]
    }
)

EAIR_UNSTRESSED_VOWELS: frozenset[str] = frozenset(
    {
        "COMMA",          # unstressed schwa -> [ə]
        "LETTER",         # unstressed r-colored schwa -> [ə] (+ underlying R_CODA if linking)
        "HAPPY",          # final unstressed -y/-ie/-ey -> [ə] (NO HAPPY-tensing in TEA!)
        "WEAK_KIT",       # unstressed /ɪ/ (-ed, -es, -et, -it, -id, -age, -ing) -> [ə]
        "WEAK_U",         # unstressed historical /juː/ (*regular, accumulate*) -> [ə] (feeds yod)
        "UNSTRESSED_IA",  # unstressed hiatus -ia/-ion/-ious/-ier -> [ɪə] (NOT NEAR; never merges)
    }
)

EAIR_VOWELS: frozenset[str] = EAIR_SHORT_VOWELS | EAIR_FREE_VOWELS | EAIR_UNSTRESSED_VOWELS

EAIR_CONSONANTS: frozenset[str] = frozenset(
    {
        "P",
        "B",
        "T",
        "D",
        "K",
        "G",
        "F",
        "V",
        "TH",
        "DH",
        "S",
        "Z",
        "SH",
        "ZH",
        "H",
        "CH",
        "JH",
        "M",
        "N",
        "NG",             # stressed/lexical velar nasal (sing, long) -> [ŋ]
        "NG_UNSTRESSED",  # unstressed -ing/-ings/-ingly -> [n]
        "L",              # clear [l] in all positions
        "L_OLD",          # historical /l/-loss before /d/ (old, cold, told) -> deleted + GOAT_II
        "R",              # onset / intervocalic [ɹ]
        "R_CODA",         # underlying post-vocalic /r/ (deleted non-rhotically; links in postlex)
        "W",              # labial-velar glide [w]
        "W_DROP",         # traditional /w/-loss target (woman, wood, wool, always, forward)
        "Y",              # palatal glide [j] (dropped before GOOSE/CURE/FOOT/WEAK_U after C)
    }
)

EAIR_PROSODY: frozenset[str] = frozenset({"STRESS1", "STRESS2", "SYL"})

EAIR_ALL_SYMBOLS: frozenset[str] = EAIR_VOWELS | EAIR_CONSONANTS | EAIR_PROSODY

# Single source of truth for consonants that take a syllabic clear [l̩] in coda position
SYLLABIC_L_PRECEDERS: frozenset[str] = frozenset(
    {"P", "B", "T", "D", "K", "G", "F", "V", "S", "Z", "SH", "ZH", "TH", "DH"}
)


# ---------------------------------------------------------------------------
# Closed Output IPA Inventories (Strict Unicode NFC, Prefix-Collision-Safe)
# ---------------------------------------------------------------------------

IPA_SHORT_MONOPHTHONGS: frozenset[str] = frozenset({"ɪ", "ɛ", "æ", "ɐ", "ʌ", "ɑ", "ʊ", "ə"})

# Note: RP/back 'uː' is intentionally excluded — TEA GOOSE is fronted [ʉː].
# Late-19th/Early-20th-only long monophthongs: merged NEAR/SQUARE [ɛː] and smoothed [æː] (P11-H2).
IPA_EARLY_LONG_MONOPHTHONGS: frozenset[str] = frozenset({"eː", "aː", "ɔː", "ɜː", "ʉː"})
IPA_LATE_LONG_MONOPHTHONGS: frozenset[str] = frozenset({"ɛː", "æː"})
IPA_LONG_MONOPHTHONGS: frozenset[str] = IPA_EARLY_LONG_MONOPHTHONGS | IPA_LATE_LONG_MONOPHTHONGS

IPA_DIPHTHONGS: frozenset[str] = frozenset(
    {
        "ɪi",  # FLEECE
        "æɪ",  # FACE II (maid, days)
        "ʊu",  # GOAT I (moan, nose)
        "ʌʊ",  # GOAT II (mown, knows) & L_OLD (old, cold)
        "ɒɪ",  # PRICE (backed onset; standalone ɒ is FORBIDDEN!)
        "ɔɪ",  # CHOICE
        "ɛʉ",  # MOUTH
        "ɪə",  # NEAR & UNSTRESSED_IA
        "ɛə",  # SQUARE
    }
)

IPA_EARLY_VOWEL_TOKENS: frozenset[str] = (
    IPA_SHORT_MONOPHTHONGS | IPA_EARLY_LONG_MONOPHTHONGS | IPA_DIPHTHONGS
)
IPA_VOWEL_TOKENS: frozenset[str] = IPA_SHORT_MONOPHTHONGS | IPA_LONG_MONOPHTHONGS | IPA_DIPHTHONGS

IPA_BASE_CONSONANTS: frozenset[str] = frozenset(
    {
        "p",
        "b",
        "t",
        "d",
        "k",
        "ɡ",   # U+0261 LATIN SMALL LETTER SCRIPT G (never ASCII 'g')
        "f",
        "v",
        "θ",
        "ð",
        "s",
        "z",
        "ʃ",
        "ʒ",
        "h",
        "tʃ",
        "dʒ",
        "m",
        "n",
        "ŋ",
        "l",   # clear [l] everywhere (never dark [ɫ])
        "ɹ",   # alveolar approximant (never ASCII 'r' or modern Norwich [ʋ])
        "w",
        "j",
        "n̩",   # syllabic alveolar nasal (e.g., button, cotton, kitten)
        "l̩",   # syllabic clear lateral (e.g., bottle, little)
    }
)

# Glottal replacement uses U+0294 'ʔ'; glottal reinforcement uses U+02C0 'ˀ' + stop
# ('ˀp', 'ˀt', 'ˀk') so ('ʔ', 'p') in *footpath* NEVER collides with ('ˀp',) in *paper*!
IPA_LATE_GLOTTAL_CONSONANTS: frozenset[str] = frozenset({"ʔ", "ˀp", "ˀt", "ˀk"})

IPA_PROSODY_TOKENS: frozenset[str] = frozenset({"ˈ", "ˌ", "."})

VALID_IPA_TOKENS: dict[Period, frozenset[str]] = {
    Period.EARLY19: IPA_EARLY_VOWEL_TOKENS | IPA_BASE_CONSONANTS | IPA_PROSODY_TOKENS,
    Period.LATE19_EARLY20: (
        IPA_VOWEL_TOKENS | IPA_BASE_CONSONANTS | IPA_LATE_GLOTTAL_CONSONANTS | IPA_PROSODY_TOKENS
    ),
}

# Explicit modern urban/Estuary/RP/ASCII contaminants that must NEVER appear
FORBIDDEN_MODERN_TOKENS: frozenset[str] = frozenset(
    {
        "ʋ",   # late-20th urban Norwich labiodental r
        "ɫ",   # velarized dark l (RP / modern urban)
        "g",   # ASCII U+0067 (must be IPA script ɡ U+0261)
        "r",   # ASCII U+0072 alveolar trill (must be ɹ U+0279)
        "iː",  # RP monophthong FLEECE / HAPPY-tensing
        "uː",  # RP back GOOSE (TEA uses fronted [ʉː])
        "ɑː",  # RP/London back START/BATH (TEA uses front [aː])
        "eɪ",  # RP merged FACE (TEA uses [eː] / [æɪ])
        "əʊ",  # RP merged GOAT (TEA uses [ʊu] / [ʌʊ])
        "aɪ",  # RP PRICE (TEA uses [ɒɪ])
        "aʊ",  # RP MOUTH (TEA uses [ɛʉ])
        "ʊə",  # RP CURE (TEA uses [ɜː] / [ɔː])
    }
)

PERIOD_FORBIDDEN_TOKENS: dict[Period, frozenset[str]] = {
    Period.EARLY19: (
        IPA_LATE_GLOTTAL_CONSONANTS | IPA_LATE_LONG_MONOPHTHONGS | frozenset({"ˀ"})
    ),
    Period.LATE19_EARLY20: frozenset(),
}


# ---------------------------------------------------------------------------
# Structured Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DerivationStep:
    """Single auditable rule application inside the phonological compiler."""

    rule_id: str
    before: tuple[str, ...]
    after: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Outcome of strict IPA validation."""

    valid: bool
    tokens: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LexiconEntry:
    """Canonical dictionary entry for a single word in a single Period."""

    word: str
    period: Period
    ipa_primary: str
    ipa_variants: tuple[str, ...] = ()
    ipa_tokens: tuple[str, ...] = ()
    ea_ir: tuple[str, ...] = ()
    lexical_sets: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    source: str = ""
    derivation: tuple[DerivationStep, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class GoldRecord:
    """Hand-verified linguistic benchmark entry cited to Trudgill / Forby / Ellis / SED."""

    word: str
    period: Period
    ea_ir: tuple[str, ...]
    expected_primary: str
    expected_variants: tuple[str, ...]
    feature_tags: tuple[str, ...]
    citation: str
    notes: str = ""
