"""Strict Unicode NFC, closed-alphabet IPA tokenizer, and anti-contamination validator."""

from __future__ import annotations

import unicodedata

from ea_ipa.schema import (
    EAIR_ALL_SYMBOLS,
    FORBIDDEN_MODERN_TOKENS,
    IPA_VOWEL_TOKENS,
    PERIOD_FORBIDDEN_TOKENS,
    VALID_IPA_TOKENS,
    LexiconEntry,
    Period,
    ValidationResult,
)

# Pre-sorted token lookup tables per period (longest-match first)
_SORTED_TOKENS: dict[Period, tuple[str, ...]] = {
    period: tuple(sorted(tokens, key=lambda s: (-len(s), s)))
    for period, tokens in VALID_IPA_TOKENS.items()
}

# Single-character forbidden contaminants derived directly from FORBIDDEN_MODERN_TOKENS
_FORBIDDEN_SINGLE_CHARS: frozenset[str] = frozenset(
    tok for tok in FORBIDDEN_MODERN_TOKENS if len(tok) == 1
)

# Forbidden adjacent token pairs (checked POST-tokenization so hiatus like ('ʌʊ', 'ə')
# never false-positives as RP ('ʊ', 'ə'), while checking both adjacent and dot-separated pairs).
_FORBIDDEN_TOKEN_PAIRS: dict[tuple[str, str], str] = {
    ("ə", "ʊ"): "RP merged GOAT 'əʊ'",
    ("ʊ", "ə"): "RP CURE 'ʊə'",
    ("ə", "ə"): "adjacent double schwa 'əə'",
    ("ʔ", "ʔ"): "adjacent double glottal stop 'ʔʔ'",
    ("ɐ", "ɹ"): "checked 7th short vowel [ɐ] before prevocalic [ɹ]",
}

_STRESS_MARKS: frozenset[str] = frozenset({"ˈ", "ˌ"})
_PROSODY_TOKENS: frozenset[str] = frozenset({"ˈ", "ˌ", "."})
_NUCLEUS_TOKENS: frozenset[str] = IPA_VOWEL_TOKENS | frozenset({"n̩", "l̩"})
_SYLLABIC_SONORANTS: frozenset[str] = frozenset({"n̩", "l̩"})
_CHECKED_SHORT_VOWELS: frozenset[str] = frozenset({"ɪ", "ɛ", "æ", "ɐ", "ʌ", "ɑ", "ʊ"})
# Non-high vowels that legally take non-rhotic linking / intrusive [ɹ] across word boundaries
# (matching postlex._INTRUSIVE_R_VOWELS + all 4,699 word-final R_CODA base entries) (P13-M3)
_LINKING_R_VOWELS: frozenset[str] = frozenset({"ə", "ɪə", "ɛə", "ɛː", "æː", "ɔː", "aː", "ɜː"})
_GLOTTAL_TOKENS: frozenset[str] = frozenset({"ʔ", "ˀp", "ˀt", "ˀk"})
_GLOTTAL_DIRECT_WEAK_VOWELS: frozenset[str] = frozenset({"ə", "ɪə"})
_CONSONANT_TOKENS: dict[Period, frozenset[str]] = {
    period: frozenset(
        tok
        for tok in tokens
        if tok not in _NUCLEUS_TOKENS and tok not in _STRESS_MARKS and tok != "."
    )
    for period, tokens in VALID_IPA_TOKENS.items()
}
# Syllabic sonorants [l̩, n̩] cannot follow glides [j, w], [h], [ɹ], or an identical sonorant (P12-M4)
_SYLLABIC_L_VALID_PRECEDERS: dict[Period, frozenset[str]] = {
    period: cons - {"j", "w", "h", "ɹ", "l"} for period, cons in _CONSONANT_TOKENS.items()
}
_SYLLABIC_N_VALID_PRECEDERS: dict[Period, frozenset[str]] = {
    period: cons - {"j", "w", "h", "ɹ", "n"} for period, cons in _CONSONANT_TOKENS.items()
}
_CHECKED_A_CLOSERS: dict[Period, frozenset[str]] = {
    period: frozenset(
        tok
        for tok in tokens
        if tok not in _NUCLEUS_TOKENS
        and tok not in _STRESS_MARKS
        and tok not in {".", "ɹ", "h", "j"}
    )
    for period, tokens in VALID_IPA_TOKENS.items()
}


class InvalidIPATokenError(ValueError):
    """Raised when an IPA string contains characters outside the closed inventory."""


def normalize_ipa(ipa: str) -> str:
    """Normalize an IPA string to Unicode NFC and strip surrounding whitespace."""
    return unicodedata.normalize("NFC", ipa.strip())


def tokenize_ipa(ipa: str, period: Period) -> tuple[str, ...]:
    """Greedy longest-match tokenization against the closed IPA inventory for ``period``.

    Raises:
        InvalidIPATokenError: If any character or cluster is outside ``VALID_IPA_TOKENS[period]``.
    """
    norm = normalize_ipa(ipa)
    if not norm:
        raise InvalidIPATokenError("Empty IPA string.")

    candidates = _SORTED_TOKENS[period]
    tokens: list[str] = []
    idx = 0
    length = len(norm)

    while idx < length:
        if norm[idx] == " ":
            tokens.append(" ")
            idx += 1
            continue

        matched = False
        for tok in candidates:
            if norm.startswith(tok, idx):
                tokens.append(tok)
                idx += len(tok)
                matched = True
                break
        if not matched:
            ch = norm[idx]
            raise InvalidIPATokenError(
                f"Illegal IPA character {ch!r} (U+{ord(ch):04X}) at index {idx} in {norm!r} "
                f"for period {period.value}."
            )

    return tuple(tokens)


def join_ipa_tokens_safely(tokens: tuple[str, ...], period: Period) -> str:
    """Join IPA tokens into a canonical string, inserting '.' ONLY where greedy re-tokenization
    would otherwise merge adjacent tokens across a syllable boundary (e.g. ``('t', 'ʃ') -> 't.ʃ'``
    in *sweatshirt* or ``('ɪ', 'ə') -> 'ɪ.ə'`` in *dryish*).

    When a word contains nuclei but a colliding consonant pair ``('t', 'ʃ')`` or ``('d', 'ʒ')``
    has no nucleus on one side within that same word (tautosyllabic onset/coda), it affricates
    rather than emitting an invalid vowelless dot-delimited syllable.
    """
    if not tokens:
        return ""
    out: list[str] = [tokens[0]]
    for idx in range(1, len(tokens)):
        tok = tokens[idx]
        prev = out[-1]
        if prev not in {".", " ", "ˈ", "ˌ"} and tok not in {".", " ", "ˈ", "ˌ"}:
            pair_str = prev + tok
            needs_dot = False
            try:
                reparsed = tokenize_ipa(pair_str, period)
                if reparsed != (prev, tok):
                    needs_dot = True
            except InvalidIPATokenError:
                needs_dot = True
            if needs_dot:
                if (prev, tok) in {("t", "ʃ"), ("d", "ʒ")}:
                    # Scan ONLY within the current syllable/foot (stop at ' ', '.', 'ˈ', 'ˌ')
                    # so coda/onset affricates next to stress marks never emit ˈt.ʃ / t.ʃˈ (P19-H1)
                    left_word: list[str] = []
                    for t in reversed(out):
                        if t in {" ", ".", "ˈ", "ˌ"}:
                            break
                        left_word.append(t)
                    right_word: list[str] = []
                    for t in tokens[idx:]:
                        if t in {" ", ".", "ˈ", "ˌ"}:
                            break
                        right_word.append(t)
                    left_has_nuc = any(t in _NUCLEUS_TOKENS for t in left_word)
                    right_has_nuc = any(t in _NUCLEUS_TOKENS for t in right_word)
                    # Fold tautosyllabic affricates inside multi-token inputs while preserving
                    # lossless pairwise bijection on 2-token inputs like ('t', 'ʃ') -> 't.ʃ'.
                    if len(tokens) > 2 and not (left_has_nuc and right_has_nuc):
                        out[-1] = prev + tok
                        continue
                out.append(".")
        out.append(tok)
    return normalize_ipa("".join(out))


def validate_eair(symbols: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Validate a sequence of EA-IR metaphonemes, returning a tuple of error strings."""
    errors: list[str] = []
    if not symbols:
        return ("Empty EA-IR sequence.",)
    for pos, sym in enumerate(symbols):
        if sym not in EAIR_ALL_SYMBOLS:
            errors.append(f"Unknown EA-IR symbol {sym!r} at position {pos}.")
    return tuple(errors)


def _nuclei_with_stress(word_tokens: tuple[str, ...]) -> list[tuple[str, bool]]:
    """Return ``(nucleus_token, is_stressed)`` pairs for each syllable nucleus in a word."""
    nuclei_indices = [i for i, tok in enumerate(word_tokens) if tok in _NUCLEUS_TOKENS]
    has_stress_mark = any(tok in _STRESS_MARKS for tok in word_tokens)
    if not has_stress_mark and len(nuclei_indices) == 1:
        return [(word_tokens[nuclei_indices[0]], True)]

    result: list[tuple[str, bool]] = []
    next_stressed = False
    for tok in word_tokens:
        if tok in _STRESS_MARKS:
            next_stressed = True
        elif tok in _NUCLEUS_TOKENS:
            result.append((tok, next_stressed))
            next_stressed = False
    return result


def validate_ipa(
    ipa: str,
    period: Period,
    *,
    allow_multiword: bool = False,
    check_anti_contamination: bool = True,
    require_nucleus: bool = True,
) -> ValidationResult:
    """Validate an IPA string against closed inventory, structure, and period invariants."""
    errors: list[str] = []

    if not ipa or not ipa.strip():
        return ValidationResult(valid=False, errors=("Empty IPA string.",))

    # Reject raw leading/trailing whitespace, tabs, newlines, carriage returns, or double spaces
    if ipa != ipa.strip():
        errors.append(f"Leading or trailing whitespace in IPA: {ipa!r}")
    if any(ch in ipa for ch in ("\t", "\n", "\r")):
        errors.append(f"Illegal control whitespace in IPA: {ipa!r}")
    if "  " in ipa:
        errors.append(f"Consecutive spaces in IPA: {ipa!r}")

    if ipa != unicodedata.normalize("NFC", ipa):
        errors.append(f"IPA string is not Unicode NFC normalized: {ipa!r}")

    norm = normalize_ipa(ipa)

    if not allow_multiword and " " in norm:
        errors.append(f"Unexpected whitespace in single-word IPA: {norm!r}")

    # Explicit structural malformations
    if "ːː" in norm:
        errors.append(f"Double length mark 'ːː' in {norm!r}")
    for bad_seq in ("ˈˈ", "ˌˌ", "ˈˌ", "ˌˈ", "ˈ.", "ˌ.", ".ˈ", ".ˌ", ".."):
        if bad_seq in norm:
            errors.append(f"Malformed stress/syllable sequence {bad_seq!r} in {norm!r}")
    if norm.startswith(".") or norm.endswith("."):
        errors.append(f"Malformed leading/trailing syllable boundary '.' in {norm!r}")
    if norm[-1] in _STRESS_MARKS:
        errors.append(f"Trailing stress mark at end of {norm!r}")

    # Explicit anti-contamination diagnostics before generic tokenization
    if check_anti_contamination:
        for ch in _FORBIDDEN_SINGLE_CHARS:
            if ch in norm:
                errors.append(f"Forbidden modern/ASCII IPA character {ch!r} in {norm!r}")
        for tok in PERIOD_FORBIDDEN_TOKENS[period]:
            if tok in norm:
                errors.append(
                    f"Period-forbidden token {tok!r} in {norm!r} for {period.value}"
                )

    try:
        tokens = tokenize_ipa(norm, period)
    except InvalidIPATokenError as exc:
        errors.append(str(exc))
        return ValidationResult(valid=False, tokens=(), errors=tuple(errors))

    # Post-tokenization anti-contamination checks (ignoring prosody/boundary marks '.', 'ˈ', 'ˌ')
    if check_anti_contamination:
        no_prosody = tuple(t for t in tokens if t not in {".", "ˈ", "ˌ"})
        for t1, t2 in zip(no_prosody, no_prosody[1:], strict=False):
            pair_desc = _FORBIDDEN_TOKEN_PAIRS.get((t1, t2))
            if pair_desc is not None:
                errors.append(f"Forbidden token pair ({pair_desc}) in {norm!r}")

        # Strict non-rhoticity check (single-word AND multiword connected speech): [ɹ] must be
        # prevocalic (across a space in connected speech ONLY if the next word starts with a vowel
        # AND word-final linking/intrusive [ɹ] itself follows a vowel, never a coda consonant!)
        skip_after_r = {"ˈ", "ˌ", ".", " "} if allow_multiword else {"ˈ", "ˌ", "."}
        for r_idx, tok in enumerate(tokens):
            if tok == "ɹ":
                nxt_idx = r_idx + 1
                crossed_space = False
                while nxt_idx < len(tokens) and tokens[nxt_idx] in skip_after_r:
                    if tokens[nxt_idx] == " ":
                        crossed_space = True
                    nxt_idx += 1
                nxt_tok = tokens[nxt_idx] if nxt_idx < len(tokens) else None
                if nxt_tok not in IPA_VOWEL_TOKENS:
                    errors.append(
                        f"Non-prevocalic [ɹ] violates non-rhoticity in {norm!r}"
                    )
                elif crossed_space and (
                    r_idx == 0 or tokens[r_idx - 1] not in _LINKING_R_VOWELS
                ):
                    errors.append(
                        f"Linking [ɹ] after non-linking vowel or consonant violates "
                        f"non-rhoticity in {norm!r}"
                    )

    if "ɒ" in tokens:
        errors.append(
            f"Standalone rounded LOT 'ɒ' is forbidden in Traditional East Anglian: {norm!r}"
        )

    # Split into per-word token tuples for word-level phonotactic invariants
    words: list[tuple[str, ...]] = []
    buf: list[str] = []
    for tok in tokens:
        if tok == " ":
            if buf:
                words.append(tuple(buf))
                buf = []
        else:
            buf.append(tok)
    if buf:
        words.append(tuple(buf))

    for word_tokens in words:
        w_str = "".join(word_tokens)
        if word_tokens[-1] in _STRESS_MARKS:
            errors.append(f"Word ends with floating stress mark: {w_str!r}")
        if word_tokens[0] == "." or word_tokens[-1] == ".":
            errors.append(f"Word has leading/trailing syllable boundary: {w_str!r}")

        # At most ONE primary stress per word
        primary_count = sum(1 for t in word_tokens if t == "ˈ")
        if primary_count > 1:
            errors.append(f"Multiple primary stresses ({primary_count}) in word: {w_str!r}")

        # Every stress mark MUST precede a vocalic/syllabic nucleus before end or next boundary;
        # consonant(s) without a preceding nucleus in the current dot-delimited chunk cannot
        # precede 'ˈ'/'ˌ' (rejects both 'kˈæt' AND post-dot 'kə.tˈæ' / 'ˈkæ.pˌʊt') (P13-M3/P14-M1)
        if check_anti_contamination:
            for s_idx, tok in enumerate(word_tokens):
                if tok in _STRESS_MARKS and s_idx > 0:
                    chunk_start = s_idx - 1
                    while chunk_start >= 0 and word_tokens[chunk_start] != ".":
                        chunk_start -= 1
                    prev_slice = word_tokens[chunk_start + 1 : s_idx]
                    if prev_slice and not any(t in _NUCLEUS_TOKENS for t in prev_slice):
                        errors.append(
                            f"Onset-unanchored consonant(s) before stress mark in {w_str!r}"
                        )
                        break
        for idx, tok in enumerate(word_tokens):
            if tok in _STRESS_MARKS:
                found_nuc = False
                for nxt in word_tokens[idx + 1 :]:
                    if nxt in _STRESS_MARKS or nxt == ".":
                        break
                    if nxt in _NUCLEUS_TOKENS:
                        found_nuc = True
                        break
                if not found_nuc:
                    errors.append(
                        f"Floating stress mark {tok!r} without following nucleus in {w_str!r}"
                    )

        # Every dot-delimited syllable must contain a nucleus if dots are present
        # (for require_nucleus=False vowelless sequences, allow '.' ONLY as a necessary
        # greedy-affricate disambiguator 't.ʃ'/'d.ʒ', never spurious 'ʃ.ʃ'!) (P5-L3/P15-L2)
        if "." in word_tokens:
            syl_chunks: list[list[str]] = [[]]
            for tok in word_tokens:
                if tok == ".":
                    syl_chunks.append([])
                else:
                    syl_chunks[-1].append(tok)
            has_any_nuc = any(t in _NUCLEUS_TOKENS for t in word_tokens)
            if require_nucleus or has_any_nuc:
                for chunk in syl_chunks:
                    if not any(t in _NUCLEUS_TOKENS for t in chunk):
                        errors.append(f"Vowelless syllable {''.join(chunk)!r} in {w_str!r}")
            else:
                for dot_idx, tok in enumerate(word_tokens):
                    if tok == ".":
                        prev_t = word_tokens[dot_idx - 1] if dot_idx > 0 else ""
                        nxt_t = (
                            word_tokens[dot_idx + 1] if dot_idx + 1 < len(word_tokens) else ""
                        )
                        if (prev_t, nxt_t) not in {("t", "ʃ"), ("d", "ʒ")}:
                            errors.append(
                                f"Vowelless syllable boundary '.' in {w_str!r}"
                            )
                            break

        nuclei = _nuclei_with_stress(word_tokens)
        if require_nucleus and not nuclei:
            errors.append(f"Word has no vocalic/syllabic nucleus: {w_str!r}")

        has_explicit_stress = any(t in _STRESS_MARKS for t in word_tokens)

        # Any word with secondary stress MUST have primary stress; polysyllables MUST have ˈ (L1)
        if check_anti_contamination and (
            (len(nuclei) > 1 and primary_count == 0)
            or (has_explicit_stress and primary_count == 0)
        ):
            errors.append(f"Word missing primary stress 'ˈ': {w_str!r}")

        # Explicit stress mark on schwa or syllabic sonorants [ˈə, ˌə, ˈn̩, ˈl̩] is forbidden (L1)
        if check_anti_contamination and has_explicit_stress:
            for nuc, is_stressed in nuclei:
                if is_stressed and nuc in {"ə", "n̩", "l̩"}:
                    errors.append(
                        f"Explicitly stressed weak nucleus [{nuc}] is forbidden: {norm!r}"
                    )

        # Checked 7th short vowel [ɐ] must be closed by a following non-{.,ɹ,h,j} consonant
        # (with [w] allowed ONLY when prevocalic, e.g. early19 *curvature* ˈkɐwətʃə);
        # glottals [ʔ, ˀp, ˀt, ˀk] must immediately follow a vowel token and never precede ˈ+V;
        # syllabic sonorants [l̩, n̩] must follow a valid non-glide/non-identical consonant (P12-M4).
        if check_anti_contamination:
            a_closers = _CHECKED_A_CLOSERS[period]
            syl_l_pre = _SYLLABIC_L_VALID_PRECEDERS[period]
            syl_n_pre = _SYLLABIC_N_VALID_PRECEDERS[period]
            for idx, tok in enumerate(word_tokens):
                if tok == "ɐ":
                    # Peek past ˈ/ˌ (NOT '.') so *surname, thirteen, usurpation* stay valid
                    # while open/dot-final/pre-vocalic/pre-ɹ [ɐ] is strictly rejected (H3)
                    nxt_idx = idx + 1
                    while nxt_idx < len(word_tokens) and word_tokens[nxt_idx] in _STRESS_MARKS:
                        nxt_idx += 1
                    nxt_tok = word_tokens[nxt_idx] if nxt_idx < len(word_tokens) else None
                    w_prevocalic_ok = True
                    if nxt_tok == "w":
                        after_w = nxt_idx + 1
                        while after_w < len(word_tokens) and word_tokens[after_w] in _STRESS_MARKS:
                            after_w += 1
                        w_prevocalic_ok = (
                            after_w < len(word_tokens)
                            and word_tokens[after_w] in IPA_VOWEL_TOKENS
                        )
                    if nxt_tok is None or nxt_tok not in a_closers or not w_prevocalic_ok:
                        errors.append(
                            f"Open-syllable checked 7th vowel [ɐ] is forbidden: {w_str!r}"
                        )
                elif tok in _GLOTTAL_TOKENS:
                    if idx == 0 or word_tokens[idx - 1] not in IPA_VOWEL_TOKENS:
                        errors.append(
                            f"Non-post-vocalic glottal {tok!r} is forbidden: {w_str!r}"
                        )
                    elif (
                        idx + 2 < len(word_tokens)
                        and word_tokens[idx + 1] == "ˈ"
                        and word_tokens[idx + 2] in IPA_VOWEL_TOKENS
                    ):
                        errors.append(
                            f"Foot-initial glottal {tok!r} before primary-stressed vowel "
                            f"is forbidden: {w_str!r}"
                        )
                    elif idx + 1 < len(word_tokens):
                        # Glottals cannot directly precede onset [ɹ, j] or unreduced non-final
                        # vowels (only weak [ə, ɪə] or word-final trochaic [ʊu]/[ʊuz]) (P13-M3)
                        g_nxt_idx = idx + 1
                        saw_dot = False
                        while g_nxt_idx < len(word_tokens) and word_tokens[g_nxt_idx] == ".":
                            saw_dot = True
                            g_nxt_idx += 1
                        g_nxt = word_tokens[g_nxt_idx] if g_nxt_idx < len(word_tokens) else None
                        if g_nxt in {"ɹ", "j"} or (g_nxt == "w" and tok != "ˀp"):
                            errors.append(
                                f"Glottal {tok!r} directly before onset [{g_nxt}] is forbidden: "
                                f"{w_str!r}"
                            )
                        elif g_nxt in _STRESS_MARKS and g_nxt_idx + 1 < len(word_tokens):
                            s_nxt = word_tokens[g_nxt_idx + 1]
                            if (s_nxt in {"ɹ", "j"} or (s_nxt == "w" and tok != "ˀp")) and not (
                                g_nxt_idx + 2 < len(word_tokens)
                                and word_tokens[g_nxt_idx + 2] in IPA_VOWEL_TOKENS
                            ):
                                errors.append(
                                    f"Glottal {tok!r} before non-prevocalic [{s_nxt}] "
                                    f"is forbidden: {w_str!r}"
                                )
                        elif g_nxt in IPA_VOWEL_TOKENS and g_nxt not in _GLOTTAL_DIRECT_WEAK_VOWELS:
                            is_final_trochee_o = (
                                not saw_dot
                                and g_nxt == "ʊu"
                                and (
                                    g_nxt_idx == len(word_tokens) - 1
                                    or (
                                        g_nxt_idx == len(word_tokens) - 2
                                        and word_tokens[g_nxt_idx + 1] == "z"
                                    )
                                )
                            )
                            if not is_final_trochee_o:
                                errors.append(
                                    f"Glottal {tok!r} before full vowel [{g_nxt}] is forbidden: "
                                    f"{w_str!r}"
                                )
                elif tok == "l̩" and (idx == 0 or word_tokens[idx - 1] not in syl_l_pre):
                    errors.append(
                        f"Illegal syllabic lateral [l̩] preceder in {w_str!r}"
                    )
                elif tok == "n̩" and (idx == 0 or word_tokens[idx - 1] not in syl_n_pre):
                    errors.append(
                        f"Illegal syllabic nasal [n̩] preceder in {w_str!r}"
                    )

        # Unstressed nuclei in polysyllabic words must not retain weak [ɪ] or checked [ɐ]
        if check_anti_contamination and len(nuclei) > 1:
            for nuc, is_stressed in nuclei:
                if not is_stressed and nuc == "ɪ":
                    errors.append(
                        "Unstressed syllable contains weak [ɪ] (must neutralize to [ə] in "
                        f"Traditional East Anglian): {norm!r}"
                    )
                if not is_stressed and nuc == "ɐ":
                    errors.append(
                        "Unstressed syllable contains checked 7th vowel [ɐ] "
                        f"(stressed-only in Traditional East Anglian): {norm!r}"
                    )

    return ValidationResult(
        valid=len(errors) == 0,
        tokens=tokens,
        errors=tuple(errors),
    )


def is_ctrl_char(ch: str) -> bool:
    """Return True for C0/DEL, C1 (0x80-0x9F), Unicode line separators, and Cf format chars."""
    code = ord(ch)
    if code < 32 or 127 <= code <= 159:
        return True
    if code < 127:
        return False
    return code in (0x2028, 0x2029) or unicodedata.category(ch) == "Cf"


_is_ctrl_char = is_ctrl_char


def validate_lexicon_entry(
    entry: LexiconEntry,
    context: str,
    *,
    check_ipa: bool = True,
    check_ipa_tokens: bool = True,
) -> None:
    """Shared structural, hygiene, EA-IR, IPA, and ipa_tokens validation for all adapters/audit."""
    if any(_is_ctrl_char(ch) for ch in entry.word):
        if any(ch.isspace() for ch in entry.word):
            raise ValueError(
                f"Illegal control character / Illegal whitespace in headword "
                f"{entry.word!r} ({context})"
            )
        raise ValueError(f"Illegal control character in headword {entry.word!r} ({context})")
    if not entry.word or any(ch.isspace() for ch in entry.word):
        raise ValueError(
            f"Illegal whitespace or empty/whitespace-padded headword {entry.word!r} ({context})"
        )
    if any(_is_ctrl_char(ch) for ch in entry.source):
        raise ValueError(
            f"Illegal control character in source {entry.source!r} ({context})"
        )
    if entry.source and (not entry.source.strip() or entry.source != entry.source.strip()):
        raise ValueError(
            f"Illegal whitespace in source {entry.source!r} for {entry.word!r} ({context})"
        )
    for item in (*entry.flags, *entry.lexical_sets):
        if item == "":
            raise ValueError(
                f"Empty metadata item in flags/lexical_sets for {entry.word!r} ({context})"
            )
        if "," in item:
            raise ValueError(
                f"Illegal delimiter ',' inside flags/lexical_sets item {item!r} "
                f"for {entry.word!r} ({context})"
            )
        if any(_is_ctrl_char(ch) for ch in item):
            raise ValueError(
                f"Illegal control character in metadata item {item!r} ({context})"
            )
        if any(ch.isspace() for ch in item):
            raise ValueError(
                f"Illegal whitespace in metadata item {item!r} for {entry.word!r} ({context})"
            )
    if len(set(entry.flags)) != len(entry.flags):
        raise ValueError(
            f"Duplicate metadata item in flags {entry.flags!r} for {entry.word!r} ({context})"
        )
    if len(set(entry.lexical_sets)) != len(entry.lexical_sets):
        raise ValueError(
            f"Duplicate metadata item in lexical_sets {entry.lexical_sets!r} "
            f"for {entry.word!r} ({context})"
        )
    for var_item in entry.ipa_variants:
        if "|" in var_item:
            raise ValueError(
                f"Illegal delimiter '|' inside ipa_variants item {var_item!r} "
                f"for {entry.word!r} ({context})"
            )
    if len(set(entry.ipa_variants)) != len(entry.ipa_variants):
        raise ValueError(
            f"Duplicate variant in ipa_variants {entry.ipa_variants!r} for "
            f"{entry.word!r} ({context})"
        )
    if entry.ipa_primary in entry.ipa_variants:
        raise ValueError(
            f"Variant duplicates ipa_primary {entry.ipa_primary!r} for {entry.word!r} ({context})"
        )
    for step in entry.derivation:
        if (
            any(_is_ctrl_char(ch) for ch in step.rule_id)
            or any(_is_ctrl_char(ch) for ch in step.note)
            or any(any(_is_ctrl_char(ch) for ch in tok) for tok in step.before)
            or any(any(_is_ctrl_char(ch) for ch in tok) for tok in step.after)
        ):
            raise ValueError(
                f"Illegal control character in derivation metadata for {entry.word!r} ({context})"
            )
        if not step.rule_id or any(ch.isspace() for ch in step.rule_id):
            raise ValueError(
                f"Invalid derivation step rule_id {step.rule_id!r} for {entry.word!r} ({context})"
            )
        if not step.before or not step.after:
            raise ValueError(
                f"Empty derivation step 'before'/'after' sequence in {step.rule_id!r} "
                f"for {entry.word!r} ({context})"
            )
        if any(
            not tok or any(ch.isspace() for ch in tok) for tok in (*step.before, *step.after)
        ):
            raise ValueError(
                f"Invalid empty or whitespace token in derivation step {step.rule_id!r} "
                f"for {entry.word!r} ({context})"
            )
        if step.note and (not step.note.strip() or step.note != step.note.strip()):
            raise ValueError(
                f"Illegal whitespace in derivation step note {step.note!r} "
                f"for {entry.word!r} ({context})"
            )
    if entry.ea_ir:
        ir_errs = validate_eair(entry.ea_ir)
        if ir_errs:
            raise ValueError(f"Invalid EA-IR for {entry.word!r} ({context}): {ir_errs}")
    if check_ipa:
        req_nuc = "vowelless_interjection" not in entry.flags
        res = validate_ipa(entry.ipa_primary, entry.period, require_nucleus=req_nuc)
        if not res.valid:
            raise ValueError(f"Invalid IPA for {entry.word!r} ({context}): {res.errors}")
        for v in entry.ipa_variants:
            vres = validate_ipa(v, entry.period, require_nucleus=req_nuc)
            if not vres.valid:
                raise ValueError(
                    f"Invalid variant IPA {v!r} for {entry.word!r} ({context}): {vres.errors}"
                )
    if check_ipa_tokens and entry.ipa_tokens:
        allowed = VALID_IPA_TOKENS[entry.period]
        bad_toks = [t for t in entry.ipa_tokens if t not in allowed]
        if bad_toks:
            raise ValueError(
                f"Invalid ipa_tokens {bad_toks!r} for {entry.word!r} ({context})"
            )
        raw_toks = tokenize_ipa(entry.ipa_primary, entry.period)
        seg_toks = tuple(t for t in raw_toks if t != ".")
        if entry.ipa_tokens not in {raw_toks, seg_toks}:
            raise ValueError(
                f"ipa_tokens mismatch for {entry.word!r} ({context}): "
                f"{entry.ipa_tokens!r} != {raw_toks!r}"
            )


def validate_mfa_phone_sequence(
    phones: tuple[str, ...],
    period: Period,
    context: str,
) -> None:
    """Enforce TEA phonotactic, prosody/stress, and anti-contamination invariants on MFA phones."""
    allowed = VALID_IPA_TOKENS[period]
    bad_phones = [p for p in phones if p not in allowed]
    if bad_phones:
        raise ValueError(f"Invalid MFA phone token(s) {bad_phones!r} ({context})")
    if not any(p not in _PROSODY_TOKENS for p in phones):
        raise ValueError(f"Prosody-only MFA phone list {phones!r} ({context})")

    # If any prosody/stress marks are present (strip_stress=False), enforce full prosody structure
    has_prosody = any(p in _PROSODY_TOKENS for p in phones)
    if has_prosody:
        if phones[0] == "." or phones[-1] == ".":
            raise ValueError(f"Leading/trailing syllable boundary '.' in MFA phones ({context})")
        if phones[-1] in _STRESS_MARKS:
            raise ValueError(f"Trailing stress mark in MFA phones ({context})")
        for p1, p2 in zip(phones, phones[1:], strict=False):
            if p1 in _PROSODY_TOKENS and p2 in _PROSODY_TOKENS:
                raise ValueError(
                    f"Malformed adjacent prosody tokens ({p1!r}, {p2!r}) in MFA phones ({context})"
                )
        primary_count = sum(1 for p in phones if p == "ˈ")
        has_stress = any(p in _STRESS_MARKS for p in phones)
        if primary_count > 1:
            raise ValueError(f"Multiple primary stresses in MFA phones ({context})")
        nuclei = _nuclei_with_stress(phones)
        if (has_stress or len(nuclei) > 1) and primary_count == 0:
            raise ValueError(f"Missing primary stress 'ˈ' in prosody-marked MFA phones ({context})")
        for s_idx, p in enumerate(phones):
            if p in _STRESS_MARKS and s_idx > 0:
                chunk_start = s_idx - 1
                while chunk_start >= 0 and phones[chunk_start] != ".":
                    chunk_start -= 1
                prev_slice = phones[chunk_start + 1 : s_idx]
                if prev_slice and not any(t in _NUCLEUS_TOKENS for t in prev_slice):
                    raise ValueError(
                        f"Onset-unanchored consonant(s) before stress mark in MFA phones "
                        f"({context})"
                    )
        for idx, p in enumerate(phones):
            if p in _STRESS_MARKS:
                found_nuc = False
                for nxt in phones[idx + 1 :]:
                    if nxt in _PROSODY_TOKENS:
                        break
                    if nxt in _NUCLEUS_TOKENS:
                        found_nuc = True
                        break
                if not found_nuc:
                    raise ValueError(
                        f"Floating stress mark {p!r} without following nucleus ({context})"
                    )
        if "." in phones:
            chunks: list[list[str]] = [[]]
            for p in phones:
                if p == ".":
                    chunks.append([])
                else:
                    chunks[-1].append(p)
            has_any_nuc = any(t in _NUCLEUS_TOKENS for t in phones)
            if has_any_nuc:
                for chunk in chunks:
                    if not any(t in _NUCLEUS_TOKENS for t in chunk):
                        raise ValueError(
                            f"Vowelless syllable chunk {chunk!r} in MFA phones ({context})"
                        )
            else:
                for dot_idx, p in enumerate(phones):
                    if p == ".":
                        prev_t = phones[dot_idx - 1] if dot_idx > 0 else ""
                        nxt_t = phones[dot_idx + 1] if dot_idx + 1 < len(phones) else ""
                        if (prev_t, nxt_t) not in {("t", "ʃ"), ("d", "ʒ")}:
                            raise ValueError(
                                f"Vowelless syllable boundary '.' in MFA phones ({context})"
                            )
        for nuc, is_stressed in nuclei:
            if has_stress and is_stressed and nuc in {"ə", "n̩", "l̩"}:
                raise ValueError(
                    f"Explicitly stressed weak nucleus [{nuc}] in MFA phones ({context})"
                )
            if len(nuclei) > 1 and not is_stressed and nuc in {"ɪ", "ɐ"}:
                raise ValueError(
                    f"Unstressed [{nuc}] in prosody-marked MFA polysyllable ({context})"
                )

    no_prosody = tuple(p for p in phones if p not in _PROSODY_TOKENS)
    for t1, t2 in zip(no_prosody, no_prosody[1:], strict=False):
        pair_desc = _FORBIDDEN_TOKEN_PAIRS.get((t1, t2))
        if pair_desc is not None:
            raise ValueError(f"Forbidden token pair ({pair_desc}) in MFA phones ({context})")

    a_closers = _CHECKED_A_CLOSERS[period]
    syl_l_pre = _SYLLABIC_L_VALID_PRECEDERS[period]
    syl_n_pre = _SYLLABIC_N_VALID_PRECEDERS[period]
    for idx, ph in enumerate(phones):
        if ph == "ɹ":
            nxt_idx = idx + 1
            while nxt_idx < len(phones) and phones[nxt_idx] in _PROSODY_TOKENS:
                nxt_idx += 1
            nxt_ph = phones[nxt_idx] if nxt_idx < len(phones) else None
            if nxt_ph not in IPA_VOWEL_TOKENS:
                raise ValueError(f"Non-prevocalic [ɹ] violates non-rhoticity ({context})")
        elif ph == "ɐ":
            nxt_idx = idx + 1
            while nxt_idx < len(phones) and phones[nxt_idx] in _STRESS_MARKS:
                nxt_idx += 1
            nxt_ph = phones[nxt_idx] if nxt_idx < len(phones) else None
            w_prevocalic_ok = True
            if nxt_ph == "w":
                after_w = nxt_idx + 1
                while after_w < len(phones) and phones[after_w] in _STRESS_MARKS:
                    after_w += 1
                w_prevocalic_ok = (
                    after_w < len(phones) and phones[after_w] in IPA_VOWEL_TOKENS
                )
            if nxt_ph is None or nxt_ph not in a_closers or not w_prevocalic_ok:
                raise ValueError(f"Open-syllable checked 7th vowel [ɐ] in MFA phones ({context})")
        elif ph in _GLOTTAL_TOKENS:
            if idx == 0 or phones[idx - 1] not in IPA_VOWEL_TOKENS:
                raise ValueError(f"Non-post-vocalic glottal {ph!r} in MFA phones ({context})")
            if (
                idx + 2 < len(phones)
                and phones[idx + 1] == "ˈ"
                and phones[idx + 2] in IPA_VOWEL_TOKENS
            ):
                raise ValueError(
                    f"Foot-initial glottal {ph!r} before primary-stressed vowel ({context})"
                )
            # Only enforce compound-boundary glottal-follower checks when prosody/stress marks
            # are preserved (strip_stress=False); when strip_stress=True removes 'ˈ'/'ˌ',
            # legitimate compound glottals (*backroom, boatyard, setup*) sit directly before
            # [ɹ, j] or stressed vowels! (P14-C1)
            if has_prosody and idx + 1 < len(phones):
                g_nxt_idx = idx + 1
                saw_dot = False
                while g_nxt_idx < len(phones) and phones[g_nxt_idx] == ".":
                    saw_dot = True
                    g_nxt_idx += 1
                g_nxt = phones[g_nxt_idx] if g_nxt_idx < len(phones) else None
                if g_nxt in {"ɹ", "j"} or (g_nxt == "w" and ph != "ˀp"):
                    raise ValueError(
                        f"Glottal {ph!r} directly before onset [{g_nxt}] in MFA phones ({context})"
                    )
                if g_nxt in _STRESS_MARKS and g_nxt_idx + 1 < len(phones):
                    s_nxt = phones[g_nxt_idx + 1]
                    if (s_nxt in {"ɹ", "j"} or (s_nxt == "w" and ph != "ˀp")) and not (
                        g_nxt_idx + 2 < len(phones) and phones[g_nxt_idx + 2] in IPA_VOWEL_TOKENS
                    ):
                        raise ValueError(
                            f"Glottal {ph!r} before non-prevocalic [{s_nxt}] "
                            f"in MFA phones ({context})"
                        )
                if g_nxt in IPA_VOWEL_TOKENS and g_nxt not in _GLOTTAL_DIRECT_WEAK_VOWELS:
                    is_final_trochee_o = (
                        not saw_dot
                        and g_nxt == "ʊu"
                        and (
                            g_nxt_idx == len(phones) - 1
                            or (g_nxt_idx == len(phones) - 2 and phones[g_nxt_idx + 1] == "z")
                        )
                    )
                    if not is_final_trochee_o:
                        raise ValueError(
                            f"Glottal {ph!r} before full vowel [{g_nxt}] in MFA phones ({context})"
                        )
            elif not has_prosody and idx + 1 < len(phones):
                # Stripped compounds (*backroom, boatyard, footway*) allow glottal+[ɹ,j,w]
                # ONLY when immediately followed by a vocalic nucleus (P18-L1)
                g_nxt = phones[idx + 1]
                if (g_nxt in {"ɹ", "j"} or (g_nxt == "w" and ph != "ˀp")) and not (
                    idx + 2 < len(phones) and phones[idx + 2] in IPA_VOWEL_TOKENS
                ):
                    raise ValueError(
                        f"Glottal {ph!r} before non-prevocalic [{g_nxt}] in MFA phones ({context})"
                    )
        elif ph == "l̩" and (idx == 0 or phones[idx - 1] not in syl_l_pre):
            raise ValueError(f"Illegal syllabic lateral [l̩] preceder in MFA phones ({context})")
        elif ph == "n̩" and (idx == 0 or phones[idx - 1] not in syl_n_pre):
            raise ValueError(f"Illegal syllabic nasal [n̩] preceder in MFA phones ({context})")
