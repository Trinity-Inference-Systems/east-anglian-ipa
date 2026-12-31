"""Post-lexical phrase phonology for Traditional East Anglian connected speech.

Handles cross-word phenomena that cannot live inside an isolated-word dictionary:
1. Weak-form reduction of unstressed non-phrase-final function words
2. Linking /r/ (restoring underlying word-final R_CODA before a following vowel)
3. Intrusive /r/ (epenthetic [ɹ] after non-high vowel [aː, ɔː, ə, ɪə, ɛə, ɛː] before a vowel,
   excluding indefinite article ``a`` and HAPPY-final words)
4. Cross-word smoothing in ``tea_late19_early20`` (*do it* -> [dɜːʔ], *go on* -> [ɡɔːn])
"""

from __future__ import annotations

from dataclasses import dataclass

from ea_ipa.ipa_validate import tokenize_ipa, validate_ipa
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import IPA_VOWEL_TOKENS, Period
from ea_ipa.tables import CuratedTables

_INTRUSIVE_R_VOWELS: frozenset[str] = frozenset({"aː", "ɔː", "ə", "ɪə", "ɛə", "ɛː", "æː", "ɜː"})
_NO_INTRUSIVE_R_WORDS: frozenset[str] = frozenset({"a", "the", "to", "of"})

_WEAK_FORMS_EARLY19: dict[str, tuple[str, str]] = {
    "of": ("ə", "əv"),
    "and": ("ən", "ənd"),
    "to": ("tə", "tʉː"),
    "the": ("ðə", "ðɪi"),
    "a": ("ə", "ə"),
    "an": ("ən", "ən"),
    "for": ("fə", "fə"),
    "in": ("ən", "ən"),
    "it": ("ət", "ət"),
    "at": ("ət", "ət"),
    "as": ("əz", "əz"),
}

_WEAK_FORMS_LATE: dict[str, tuple[str, str]] = {
    "of": ("ə", "əv"),
    "and": ("ən", "ənd"),
    "to": ("tə", "tʉː"),
    "the": ("ðə", "ðɪi"),
    "a": ("ə", "ə"),
    "an": ("ən", "ən"),
    "for": ("fə", "fə"),
    "in": ("ən", "ən"),
    "it": ("əʔ", "əʔ"),
    "at": ("əʔ", "əʔ"),
    "as": ("əz", "əz"),
}


@dataclass(frozen=True, slots=True)
class PhraseToken:
    """Input word with its EA-IR metaphoneme sequence, stress flag, and optional flags."""

    word: str
    ea_ir: tuple[str, ...]
    stressed: bool = True
    flags: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class PhraseResult:
    """Post-lexical compiled phrase output with applied cross-word rules."""

    period: Period
    ipa: str
    words: tuple[str, ...]
    applied_postlex_rules: tuple[str, ...]


def _starts_with_vowel(ipa: str, period: Period) -> bool:
    toks = tokenize_ipa(ipa, period)
    for tok in toks:
        if tok in {"ˈ", "ˌ", "."}:
            continue
        return tok in IPA_VOWEL_TOKENS
    return False


def _ends_with_token(ipa: str, period: Period) -> str:
    toks = tokenize_ipa(ipa, period)
    return toks[-1]


def compile_phrase(
    phrase_tokens: list[PhraseToken] | tuple[PhraseToken, ...],
    period: Period,
    tables: CuratedTables,
    *,
    apply_weak_forms: bool = True,
    apply_r_sandhi: bool = True,
    apply_cross_word_smoothing: bool = True,
) -> PhraseResult:
    """Compile a sequence of ``PhraseToken`` items with Traditional East Anglian sandhi rules."""
    if not phrase_tokens:
        return PhraseResult(period=period, ipa="", words=(), applied_postlex_rules=())

    compiler = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    weak_table = _WEAK_FORMS_EARLY19 if period == Period.EARLY19 else _WEAK_FORMS_LATE

    # Step 1: Compile each word in isolation (passing through vowelless/clitic flags)
    compiled_words: list[str] = [
        compiler(pt.word, pt.ea_ir, tables, flags=pt.flags).primary for pt in phrase_tokens
    ]
    applied: list[str] = []

    # Step 2: Weak-form function-word reduction (unstressed AND NOT phrase-final!)
    # Exception: pronoun 'it' can still reduce phrase-finally (*saw it* -> sɔːɹ ət).
    if apply_weak_forms:
        last_idx = len(phrase_tokens) - 1
        for i, pt in enumerate(phrase_tokens):
            lw = pt.word.lower()
            if not pt.stressed and lw in weak_table:
                if i == last_idx and lw not in {"it"}:
                    continue
                next_is_vowel = (
                    i + 1 < len(compiled_words)
                    and _starts_with_vowel(compiled_words[i + 1], period)
                )
                pre_c, pre_v = weak_table[lw]
                reduced = pre_v if next_is_vowel else pre_c
                if reduced != compiled_words[i]:
                    compiled_words[i] = reduced
                    applied.append(f"P01_weak_form:{lw}")

    # Step 3: Cross-word smoothing (tea_late19_early20 only)
    merged_words: list[str] = []
    merged_ir: list[tuple[str, ...]] = []
    merged_text: list[str] = []
    merged_flags: list[frozenset[str]] = []
    i = 0
    n = len(phrase_tokens)
    while i < n:
        if (
            apply_cross_word_smoothing
            and apply_weak_forms
            and period == Period.LATE19_EARLY20
            and i + 1 < n
            and phrase_tokens[i].stressed
            and not phrase_tokens[i + 1].stressed
        ):
            w1 = phrase_tokens[i].word.lower()
            w2 = phrase_tokens[i + 1].word.lower()
            ir1 = phrase_tokens[i].ea_ir
            ir2 = phrase_tokens[i + 1].ea_ir
            seg1 = tuple(t for t in ir1 if t not in {"STRESS1", "STRESS2", "SYL"})
            seg2 = tuple(t for t in ir2 if t not in {"STRESS1", "STRESS2", "SYL"})
            if w1 == "do" and w2 == "it" and seg1 == ("D", "GOOSE") and seg2 == ("KIT", "T"):
                merged_words.append("dɜːʔ")
                merged_ir.append((*ir1, *ir2))
                merged_text.append("do it")
                merged_flags.append(frozenset())
                applied.append("P02_cross_word_smoothing:do_it")
                i += 2
                continue
            if (
                w1 == "go"
                and w2 == "on"
                and seg1 in {("G", "GOAT_I"), ("G", "GOAT_II")}
                and seg2 in {("LOT", "N"), ("CLOTH", "N")}
            ):
                merged_words.append("ɡɔːn")
                merged_ir.append((*ir1, *ir2))
                merged_text.append("go on")
                merged_flags.append(frozenset())
                applied.append("P02_cross_word_smoothing:go_on")
                i += 2
                continue
            if w1 == "see" and w2 == "it" and seg1 == ("S", "FLEECE") and seg2 == ("KIT", "T"):
                merged_words.append("sɪəʔ")
                merged_ir.append((*ir1, *ir2))
                merged_text.append("see it")
                merged_flags.append(frozenset())
                applied.append("P02_cross_word_smoothing:see_it")
                i += 2
                continue
        merged_words.append(compiled_words[i])
        merged_ir.append(phrase_tokens[i].ea_ir)
        merged_text.append(phrase_tokens[i].word.lower())
        merged_flags.append(phrase_tokens[i].flags)
        i += 1

    # Step 4: Linking /r/ (underlying R_CODA) and Intrusive /r/ before vowel-initial next word
    if apply_r_sandhi:
        for idx in range(len(merged_words) - 1):
            curr_ipa = merged_words[idx]
            next_ipa = merged_words[idx + 1]
            if not _starts_with_vowel(next_ipa, period):
                continue
            if curr_ipa.endswith("ɹ"):
                continue
            ir = merged_ir[idx]
            has_underlying_r = bool(ir) and ir[-1] in {"R_CODA", "LETTER"}
            ends_in_happy = bool(ir) and ir[-1] == "HAPPY"
            last_tok = _ends_with_token(curr_ipa, period)
            can_link_r = last_tok in _INTRUSIVE_R_VOWELS
            if has_underlying_r and can_link_r:
                merged_words[idx] = curr_ipa + "ɹ"
                applied.append(f"P03_linking_r:{idx}")
            elif (
                last_tok in _INTRUSIVE_R_VOWELS
                and not ends_in_happy
                and merged_text[idx] not in _NO_INTRUSIVE_R_WORDS
            ):
                merged_words[idx] = curr_ipa + "ɹ"
                applied.append(f"P04_intrusive_r:{idx}")

    phrase_ipa = " ".join(merged_words)
    any_vowelless = any("vowelless_interjection" in fl for fl in merged_flags)
    res = validate_ipa(
        phrase_ipa,
        period,
        allow_multiword=True,
        require_nucleus=not any_vowelless,
    )
    if not res.valid:
        raise RuntimeError(
            f"Post-lexical phrase IPA {phrase_ipa!r} ({period.value}) failed validation: "
            f"{res.errors}"
        )

    return PhraseResult(
        period=period,
        ipa=phrase_ipa,
        words=tuple(merged_words),
        applied_postlex_rules=tuple(applied),
    )
