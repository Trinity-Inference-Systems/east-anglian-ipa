"""Declarative ordered phonological rule engine with full per-word derivation traces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ea_ipa.ipa_validate import join_ipa_tokens_safely, validate_eair, validate_ipa
from ea_ipa.schema import (
    EAIR_CONSONANTS,
    EAIR_VOWELS,
    IPA_VOWEL_TOKENS,
    SYLLABIC_L_PRECEDERS,
    DerivationStep,
    Period,
)
from ea_ipa.tables import CuratedTables

RuleFn = Callable[[tuple[str, ...], "RuleContext"], tuple[str, ...]]

MAX_PIPELINE_RULES = 64

# Consonants that trigger glottalization when following a post-vocalic voiceless stop
# (obstruents, nasals, and glottal fricative /h/ — NOT valid onset liquids/glides ɹ, w, j, l)
_GLOTTAL_FOLLOWING_CONSONANTS: frozenset[str] = frozenset(
    {
        "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð",
        "s", "z", "ʃ", "ʒ", "tʃ", "dʒ", "m", "n", "ŋ", "h",
    }
)

_GLOTTAL_FOLLOWING_SYLLABICS: frozenset[str] = frozenset({"l̩", "n̩"})
_GLOTTAL_WEAK_VOWELS: frozenset[str] = frozenset({"ə", "ɪə"})
_NON_TROCHEE_TO_COMPOUNDS: frozenset[str] = frozenset({"whereto", "hereto", "thereto"})
_MORPHEME_L_SUFFIXES: tuple[str, ...] = (
    "less", "lessness", "lessly", "land", "lands", "lander", "landers",
    "let", "lets", "like", "ling", "lings", "liness", "lihood", "lihoods",
    "lier", "liest", "lies", "ally", "ly",
)
_MORPHEME_L_2CHAR_STEMS: frozenset[str] = frozenset({"up", "in", "on", "un", "re", "by"})
# True Germanic -ling(s) stems after post-vocalic /p, k/ (prevents slicing -le + -ing verbs
# like *tripling, coupling, cycling, buckling, sparkling* as fake *stem + -ling) (P23-M2)
_MORPHEME_LING_STEMS: frozenset[str] = frozenset(
    {
        "dark", "duck", "sap", "strip", "suck", "weak",
        "chick", "oak", "rock", "hawk", "book", "brook", "creek",
    }
)
# -le + -y/-ier/-iest/-iness/-ies stems whose 'l' belongs to the -le root rather than -ly (P23-M2)
_MORPHEME_LE_Y_STEMS: frozenset[str] = frozenset(
    {
        "buck", "cack", "chuck", "crack", "freck", "heck", "knuck",
        "pick", "prick", "shack", "spark", "speck", "tack", "tick",
        "treac", "trick", "trip", "quadrup", "quintup", "sextup",
        "coup", "peop", "stap", "scrup", "circ", "cyc",
    }
)
_MORPHEME_LY_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "panoply", "triply",
        "quadruplet", "quadruplets", "quintuplet", "quintuplets", "sextuplet", "sextuplets",
        "triplet", "triplets", "couplet", "couplets", "chaplet", "chaplets",
        "circlet", "circlets",
    }
)

# Deterministic 1-to-1 EA-IR -> Narrow Traditional East Anglian IPA realization map
EAIR_TO_IPA: dict[str, str] = {
    # Short checked vowels (7-vowel system + traditional raised + short /ʊ/)
    "KIT": "ɪ",
    "DRESS": "ɛ",
    "TRAP": "æ",
    "NURSE_CHK": "ɐ",
    "STRUT": "ʌ",
    "LOT": "ɑ",
    "FOOT": "ʊ",
    "DRESS_RAISED": "ɪ",
    "TRAP_RAISED": "ɛ",
    "SHORT_U": "ʊ",
    # Free vowels & diphthongs
    "FLEECE": "ɪi",
    "GOOSE": "ʉː",
    "FACE_I": "eː",
    "FACE_II": "æɪ",
    "GOAT_I": "ʊu",
    "GOAT_II": "ʌʊ",
    "START": "aː",
    "PALM": "aː",
    "BATH": "aː",
    "CLOTH": "ɔː",
    "THOUGHT": "ɔː",
    "NORTH": "ɔː",
    "FORCE": "ɔː",
    "NURSE_OPEN": "ɜː",
    "PRICE": "ɒɪ",
    "CHOICE": "ɔɪ",
    "MOUTH": "ɛʉ",
    "NEAR": "ɪə",
    "SQUARE": "ɛə",
    "CURE": "ɜː",
    "CURE_THOUGHT": "ɔː",
    # Unstressed vowels (strict schwa-only inventory + non-merging unstressed hiatus)
    "COMMA": "ə",
    "LETTER": "ə",
    "HAPPY": "ə",
    "WEAK_KIT": "ə",
    "WEAK_U": "ə",
    "UNSTRESSED_IA": "ɪə",
    # Consonants
    "P": "p",
    "B": "b",
    "T": "t",
    "D": "d",
    "K": "k",
    "G": "ɡ",
    "F": "f",
    "V": "v",
    "TH": "θ",
    "DH": "ð",
    "S": "s",
    "Z": "z",
    "SH": "ʃ",
    "ZH": "ʒ",
    "H": "h",
    "CH": "tʃ",
    "JH": "dʒ",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "NG_UNSTRESSED": "n",
    "L": "l",
    "L_OLD": "",
    "R": "ɹ",
    "R_CODA": "",
    "W": "w",
    "W_DROP": "",
    "Y": "j",
    # Syllabic markers emitted by pre-realization rules
    "L_SYL": "l̩",
    "N_SYL": "n̩",
    # Prosody
    "STRESS1": "ˈ",
    "STRESS2": "ˌ",
    "SYL": ".",
}


@dataclass(frozen=True, slots=True)
class RuleContext:
    """Immutable metadata passed into every rule evaluation."""

    word: str
    period: Period
    tables: CuratedTables
    flags: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class PhonologicalRule:
    """Single named, deterministic contextual rewrite rule."""

    rule_id: str
    description: str
    apply: RuleFn


@dataclass(frozen=True, slots=True)
class CompilationResult:
    """Output of compiling a single word's EA-IR under a Period profile."""

    word: str
    period: Period
    primary: str
    primary_tokens: tuple[str, ...]
    variants: tuple[str, ...]
    derivation: tuple[DerivationStep, ...]
    applied_rules: tuple[str, ...]


class RulePipelineError(RuntimeError):
    """Raised when a rule pipeline violates structural or IPA validation invariants."""


# ---------------------------------------------------------------------------
# Reusable Phonological Rules (EA-IR Level & Surface IPA Level)
# ---------------------------------------------------------------------------


# Valid 2- and 3-consonant onsets for MOP walkback inside R01_w_loss stress promotion (M8/L1)
_R01_VALID_ONSET_3: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("S", "T", "R"), ("S", "P", "R"), ("S", "K", "R"),
        ("S", "P", "L"), ("S", "K", "L"), ("S", "K", "W"),
    }
)
_R01_VALID_ONSET_2: frozenset[tuple[str, str]] = frozenset(
    {
        ("P", "R"), ("B", "R"), ("T", "R"), ("D", "R"), ("K", "R"), ("G", "R"),
        ("F", "R"), ("TH", "R"), ("SH", "R"),
        ("P", "L"), ("B", "L"), ("K", "L"), ("G", "L"), ("F", "L"), ("S", "L"),
        ("T", "W"), ("D", "W"), ("K", "W"), ("G", "W"), ("S", "W"), ("TH", "W"),
        ("S", "P"), ("S", "T"), ("S", "K"), ("S", "M"), ("S", "N"),
    }
)


_R01_NURSE_CHK_CLOSERS: frozenset[str] = EAIR_CONSONANTS - {
    "R", "R_CODA", "H", "Y", "W_DROP", "L_OLD",
}


def rule_w_loss(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R01: Delete traditional W_DROP; reduce unstressed following vowels in medial W_DROP.

    Runs strictly BEFORE R03 (v -> w merger) so newly merged [w] in words like
    *vote* or *vow* never feeds /w/-loss (counterfeeding order). Retains ``W``
    whenever deleting ``W_DROP`` would create a phonotactically illegal adjacency
    (``əʊ``, ``ʊə``, ``əə``, open-syllable ``ɐ``, stranded ``R``, or broken prosody).
    """
    if "W_DROP" not in tokens:
        return tokens
    out: list[str] = []
    idx = 0
    n = len(tokens)
    schwas = {"COMMA", "LETTER", "HAPPY", "WEAK_KIT", "WEAK_U"}
    meta_skip = {"R_CODA", "L_OLD", "SYL", "STRESS1", "STRESS2"}
    forbidden_adj = schwas | {"FOOT", "SHORT_U"}
    total_v = sum(1 for t in tokens if t in EAIR_VOWELS)

    def _is_syllabic_l_at(seq: list[str], k: int) -> bool:
        """Return True if seq[k] is 'L' in R07a syllabic [l̩] environment (skipping R_CODA/L_OLD)."""
        if k < 0 or k >= len(seq) or seq[k] != "L":
            return False
        prev_k = k - 1
        while prev_k >= 0 and seq[prev_k] in {"R_CODA", "L_OLD"}:
            prev_k -= 1
        if prev_k < 0 or seq[prev_k] not in SYLLABIC_L_PRECEDERS:
            return False
        nxt_k = k + 1
        while nxt_k < len(seq) and seq[nxt_k] in meta_skip:
            nxt_k += 1
        nxt_t = seq[nxt_k] if nxt_k < len(seq) else None
        return nxt_t is None or (nxt_t in EAIR_CONSONANTS and nxt_t not in {"Y", "R"})

    def _has_implicit_affric_dot(seq: list[str]) -> bool:
        """Return True if surviving non-R_CODA/L_OLD tokens contain adjacent T+SH or D+ZH."""
        surv = [t for t in seq if t not in {"R_CODA", "L_OLD"}]
        return any(
            (a, b) in {("T", "SH"), ("D", "ZH")}
            for a, b in zip(surv, surv[1:], strict=False)
        )

    def _prev_l_is_syllabic() -> bool:
        k = len(out) - 1
        while k >= 0 and out[k] in meta_skip:
            k -= 1
        if k < 0 or out[k] != "L":
            return False
        prev_k = k - 1
        while prev_k >= 0 and out[prev_k] in {"R_CODA", "L_OLD"}:
            prev_k -= 1
        return prev_k >= 0 and out[prev_k] in SYLLABIC_L_PRECEDERS

    def _forbids_adj(prev_seg: str | None, next_seg: str | None) -> bool:
        if prev_seg in schwas and next_seg in forbidden_adj:
            return True
        if prev_seg in {"FOOT", "SHORT_U"} and next_seg in schwas:
            return True
        if prev_seg == "NURSE_CHK" and next_seg not in _R01_NURSE_CHK_CLOSERS:
            return True
        if prev_seg in SYLLABIC_L_PRECEDERS and next_seg == "L":
            # Dropping W_DROP between obstruent and L would feed R07a_syllabic_lateral
            # and synthesize a brand-new syllable nucleus [l̩] on stressless words (P10-H3)
            return True
        if prev_seg == "L" and (
            next_seg in {"Y", "R"}
            or (next_seg in EAIR_VOWELS and _prev_l_is_syllabic())
        ):
            # Dropping W_DROP between syllabic-context L and Y/R/V would bleed [l̩] (P10-H3/P15-H1)
            return True
        if (prev_seg, next_seg) in {("T", "SH"), ("D", "ZH")}:
            # Dropping W_DROP between T+SH or D+ZH forces a greedy-affricate disambiguator '.'
            return True
        return prev_seg == "R" and next_seg not in EAIR_VOWELS

    def _next_non_meta_with_idx(start: int) -> tuple[int, str | None]:
        k = start
        while k < n and tokens[k] in meta_skip:
            k += 1
        return (k, tokens[k]) if k < n else (n, None)

    def _next_non_meta(start: int) -> str | None:
        return _next_non_meta_with_idx(start)[1]

    def _last_surviving_out_idx() -> int:
        k = len(out) - 1
        while k >= 0 and out[k] in {"R_CODA", "L_OLD"}:
            k -= 1
        return k

    def _next_surviving(start: int) -> str | None:
        k = start
        while k < n and tokens[k] in {"R_CODA", "L_OLD"}:
            k += 1
        return tokens[k] if k < n else None

    def _drop_only_w_unsafe(w_idx: int) -> bool:
        prev_seg = next((t for t in reversed(out) if t not in meta_skip), None)
        next_seg = _next_non_meta(w_idx + 1)
        # Never delete the sole surviving segment of a vowelless sequence (P17-H1.4)
        if prev_seg is None and next_seg is None:
            return True
        if _forbids_adj(prev_seg, next_seg):
            return True
        prev_surv = next((t for t in reversed(out) if t not in {"R_CODA", "L_OLD"}), None)
        nxt_surv = _next_surviving(w_idx + 1)
        if prev_surv == "SYL" and (nxt_surv is None or nxt_surv in {"SYL", "STRESS1", "STRESS2"}):
            return True
        return bool(
            prev_surv in {"STRESS1", "STRESS2"}
            and (nxt_surv is None or nxt_surv in {"SYL", "STRESS1", "STRESS2"})
        )

    while idx < n:
        tok = tokens[idx]
        if tok == "W_DROP":
            # Treat any W_DROP with no preceding surviving segment (incl. consecutive initial
            # W_DROPs or doomed leading R_CODA/L_OLD) as initial onset W-drop (P19-H2)
            is_initial_or_primary = not any(
                t not in {"STRESS1", "STRESS2", "R_CODA", "L_OLD"} for t in out
            )
            # Detect stressed onset cluster (e.g. STRESS1/STRESS2 + C+ + W_DROP) or
            # monosyllabic onset so R01 drops ONLY W_DROP without reducing the stressed V (H3)
            in_stressed_onset_cluster = total_v <= 1
            if not in_stressed_onset_cluster and out and out[-1] in EAIR_CONSONANTS:
                k_on = len(out) - 1
                while k_on >= 0 and out[k_on] in EAIR_CONSONANTS:
                    k_on -= 1
                if k_on >= 0 and out[k_on] in {"STRESS1", "STRESS2"}:
                    in_stressed_onset_cluster = True
            if (
                not is_initial_or_primary
                and not in_stressed_onset_cluster
                and idx + 1 < n
                and tokens[idx + 1] in EAIR_VOWELS
            ):
                prev_seg = next((t for t in reversed(out) if t not in meta_skip), None)
                next_after_wv_idx, next_after_wv = _next_non_meta_with_idx(idx + 2)
                # Guard: if reducing W_DROP+V would open NURSE_CHK, strand R, leave forbidden
                # schwa/FOOT adjacency on BOTH sides (COMMA+W_DROP+V+STRESS1+FOOT), or bleed
                # R09_smoothing leaving schwa before FOOT/schwa (P10-H3/P15-H1), retain 'W'!
                will_suppress_comma = (
                    prev_seg in forbidden_adj or next_after_wv in forbidden_adj
                )
                smoothing_bleed_unsafe = (
                    will_suppress_comma
                    and next_after_wv in schwas
                    and _forbids_adj(
                        next_after_wv, _next_non_meta(next_after_wv_idx + 1)
                    )
                )
                if prev_seg == "NURSE_CHK" or smoothing_bleed_unsafe or (
                    will_suppress_comma and _forbids_adj(prev_seg, next_after_wv)
                ) or (
                    not will_suppress_comma
                    and (
                        _forbids_adj(prev_seg, "COMMA")
                        or _forbids_adj("COMMA", next_after_wv)
                    )
                ):
                    out.append("W")
                    idx += 1
                    continue
                # Guard (P14-H1/P17-H1.3): when suppressing COMMA (deleting W_DROP+V), never
                # leave a consonant-only chunk (since word start, last SYL, or implicit t.ʃ/d.ʒ
                # dot in trailing consonants) stranded before a surviving STRESS1/STRESS2/SYL/end!
                if will_suppress_comma:
                    last_syl_idx = (
                        len(out) - 1 - out[::-1].index("SYL") if "SYL" in out else -1
                    )
                    cur_chunk = out[last_syl_idx + 1 :]
                    cur_chunk_has_nuc = any(
                        t in EAIR_VOWELS or t in {"L_SYL", "N_SYL"} for t in cur_chunk
                    )
                    # Trailing consonants after last vowel/L_SYL/N_SYL/SYL
                    tail_c_start = len(out)
                    while tail_c_start > 0 and out[tail_c_start - 1] in (
                        EAIR_CONSONANTS | {"STRESS1", "STRESS2"}
                    ):
                        tail_c_start -= 1
                    tail_cons = [t for t in out[tail_c_start:] if t in EAIR_CONSONANTS]
                    nxt_surv_after = _next_surviving(idx + 2)
                    if nxt_surv_after in {"STRESS1", "STRESS2", "SYL", None} and (
                        (cur_chunk and not cur_chunk_has_nuc)
                        or _has_implicit_affric_dot(tail_cons)
                    ):
                        out.append("W")
                        idx += 1
                        continue
                # Guard: suppressing COMMA inside a dot-delimited syllable must not leave a
                # vowelless syllable chunk or illegal '.ˈ'/'.ˌ'/trailing '.' boundary.
                # Peek past doomed R_CODA/L_OLD when detecting trailing SYL (P15-H1).
                k_last_surv = _last_surviving_out_idx()
                if (
                    will_suppress_comma
                    and prev_seg not in forbidden_adj
                    and k_last_surv >= 0
                    and out[k_last_surv] == "SYL"
                ):
                    nxt_after = _next_surviving(idx + 2)
                    if nxt_after is None or nxt_after in {"SYL", "STRESS1", "STRESS2"}:
                        out.append("W")
                        idx += 1
                        continue
                    chunk_has_v = False
                    k_chk = idx + 2
                    while k_chk < n and tokens[k_chk] != "SYL":
                        if tokens[k_chk] in EAIR_VOWELS:
                            chunk_has_v = True
                            break
                        k_chk += 1
                    if not chunk_has_v:
                        out.append("W")
                        idx += 1
                        continue
                if out and out[-1] == "STRESS2":
                    out.pop()
                elif out and out[-1] == "STRESS1":
                    # Do not leave primary stress on a reduced schwa syllable (*somewhat*):
                    # promote an earlier STRESS2, or MOP-anchor STRESS1 on the last earlier full
                    # vowel; if NO earlier full vowel exists, keep STRESS1 + vowel (drop only W,
                    # retaining W if dropping W creates a forbidden pair like əˈʊ!).
                    if "STRESS2" in out:
                        out.pop()
                        s2_idx = len(out) - 1 - out[::-1].index("STRESS2")
                        out[s2_idx] = "STRESS1"
                        if s2_idx > 0 and out[s2_idx - 1] == "SYL":
                            del out[s2_idx - 1]
                    else:
                        full_v_idx = next(
                            (
                                k
                                for k in range(len(out) - 2, -1, -1)
                                if out[k] in EAIR_VOWELS and out[k] not in schwas
                            ),
                            None,
                        )
                        if full_v_idx is None:
                            if _drop_only_w_unsafe(idx):
                                out.append("W")
                            idx += 1
                            continue
                        # Compute STRESS1 promotion site BEFORE popping STRESS1 so we can safely
                        # retain 'W' if implicit t.ʃ/d.ʒ dots make placement impossible (P17-H1.1/2)
                        cand_out = out[:-1]
                        cons_start = full_v_idx
                        while cons_start > 0 and cand_out[cons_start - 1] in EAIR_CONSONANTS:
                            # Stop right after a syllabic-context L (prevents stressed ˈ...l̩!)
                            if _is_syllabic_l_at(cand_out, cons_start - 1):
                                break
                            cons_start -= 1
                        cons_span = cand_out[cons_start:full_v_idx]
                        surv_c_indices = [
                            cons_start + j
                            for j, c in enumerate(cons_span)
                            if c not in {"R_CODA", "L_OLD"}
                        ]
                        surv_c = [cand_out[j] for j in surv_c_indices]
                        if cons_start == 0 or cand_out[cons_start - 1] == "SYL":
                            # Never split a word-initial or post-SYL consonant span (prevents .CˈV)
                            ins_pos = cons_start
                        elif (
                            len(surv_c) >= 3
                            and (
                                (surv_c[-3], surv_c[-2], surv_c[-1]) in _R01_VALID_ONSET_3
                                or (
                                    surv_c[-1] == "Y"
                                    and cand_out[full_v_idx]
                                    in {
                                        "GOOSE", "CURE", "CURE_THOUGHT",
                                        "FOOT", "SHORT_U", "WEAK_U",
                                    }
                                    and (surv_c[-3], surv_c[-2]) in _R01_VALID_ONSET_2
                                )
                            )
                        ):
                            ins_pos = surv_c_indices[-3]
                        elif (
                            len(surv_c) >= 2
                            and (
                                (surv_c[-2], surv_c[-1]) in _R01_VALID_ONSET_2
                                or (
                                    surv_c[-1] == "Y"
                                    and cand_out[full_v_idx]
                                    in {
                                        "GOOSE", "CURE", "CURE_THOUGHT",
                                        "FOOT", "SHORT_U", "WEAK_U",
                                    }
                                    and surv_c[-2]
                                    not in {"Y", "W", "H", "NG", "NG_UNSTRESSED"}
                                )
                            )
                        ):
                            ins_pos = surv_c_indices[-2]
                        elif surv_c:
                            ins_pos = surv_c_indices[-1]
                        else:
                            ins_pos = full_v_idx
                        # Avoid leaving implicit t.ʃ/d.ʒ dot on the left of STRESS1 (stranding ʃ/ʒ)
                        left_surv_idx = [j for j in surv_c_indices if j < ins_pos]
                        for p_i in range(len(left_surv_idx) - 1):
                            pair = (cand_out[left_surv_idx[p_i]], cand_out[left_surv_idx[p_i + 1]])
                            if pair in {("T", "SH"), ("D", "ZH")}:
                                ins_pos = left_surv_idx[p_i + 1]
                                break
                        # If implicit t.ʃ/d.ʒ dot remains on EITHER side of ins_pos, retain 'W'
                        if _has_implicit_affric_dot(
                            cand_out[cons_start:ins_pos]
                        ) or _has_implicit_affric_dot(cand_out[ins_pos:full_v_idx]):
                            out.append("W")
                            idx += 1
                            continue
                        out.pop()
                        if ins_pos > 0 and out[ins_pos - 1] == "SYL":
                            del out[ins_pos - 1]
                            ins_pos -= 1
                        out.insert(ins_pos, "STRESS1")
                if prev_seg in forbidden_adj:
                    # Delete dangling SYL even when doomed R_CODA/L_OLD sits after it (P15-H1)
                    k_syl = _last_surviving_out_idx()
                    if k_syl >= 0 and out[k_syl] == "SYL":
                        del out[k_syl]
                elif next_after_wv in forbidden_adj:
                    # Peek past doomed R_CODA/L_OLD before checking trailing SYL (P19-H2)
                    k_nsyl = idx + 2
                    while k_nsyl < n and tokens[k_nsyl] in {"R_CODA", "L_OLD"}:
                        k_nsyl += 1
                    if k_nsyl < n and tokens[k_nsyl] == "SYL":
                        idx = k_nsyl + 1
                        continue
                else:
                    out.append("COMMA")
                idx += 2
                continue
            if _drop_only_w_unsafe(idx):
                out.append("W")
            idx += 1
            continue
        out.append(tok)
        idx += 1
    # Strip redundant leading STRESS1 ONLY when W_DROP left a single full (non-schwa)
    # vowel nucleus and no syllabic sonorant remains (L1/P15-H1/P28-M1)
    surviving_vowels = [t for t in out if t in EAIR_VOWELS]
    if (
        len(surviving_vowels) == 1
        and surviving_vowels[0] not in schwas
        and out
        and out[0] == "STRESS1"
    ):
        has_syl_l = False
        for k, t in enumerate(out):
            if t in {"L_SYL", "N_SYL"}:
                has_syl_l = True
                break
            if t == "L":
                prev_k = k - 1
                while prev_k >= 0 and out[prev_k] in {"R_CODA", "L_OLD"}:
                    prev_k -= 1
                if prev_k >= 0 and out[prev_k] in SYLLABIC_L_PRECEDERS:
                    nxt_k = k + 1
                    while nxt_k < len(out) and out[nxt_k] in meta_skip:
                        nxt_k += 1
                    nxt_t = out[nxt_k] if nxt_k < len(out) else None
                    if nxt_t is None or (nxt_t in EAIR_CONSONANTS and nxt_t not in {"Y", "R"}):
                        has_syl_l = True
                        break
        if not has_syl_l:
            out = out[1:]
    return tuple(out)


def rule_total_yod_drop(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R02: Traditional East Anglian total yod-dropping after ALL consonants before
    GOOSE, CURE, FOOT, or WEAK_U (*music, few, view, pure, curious, regular, assures, abjure*).

    Peeks past any intervening prosody markers (STRESS1/STRESS2/SYL) when checking for a
    preceding consonant so stress-separated C+j (*assures, abjure, luxurious*) never escapes.
    Never feeds on doomed non-rhotic ``R_CODA`` (M1).
    Word-initial /j/ (*yet, yow, use*) and palatal /j/ before COMMA/LETTER (*million, onion,
    opinion, canyon, genius, senior, behaviour*) are NEVER dropped!
    """
    out: list[str] = []
    n = len(tokens)
    for idx, tok in enumerate(tokens):
        if (
            tok == "Y"
            and idx + 1 < n
            and tokens[idx + 1] in {"GOOSE", "CURE", "CURE_THOUGHT", "FOOT", "SHORT_U", "WEAK_U"}
        ):
            prev_idx = idx - 1
            while prev_idx >= 0 and tokens[prev_idx] in {"STRESS1", "STRESS2", "SYL"}:
                prev_idx -= 1
            if (
                prev_idx >= 0
                and tokens[prev_idx] in EAIR_CONSONANTS
                and tokens[prev_idx] not in {"R_CODA", "L_OLD"}
            ):
                continue
        out.append(tok)
    return tuple(out)


def rule_vw_merger(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R03: Traditional East Anglian prevocalic /v/ -> /w/ merger (onset before vowel/syllabic).

    Coda /v/ (e.g., *have, five, love, bravely, cleveland*) is not prevocalic and remains [v].
    Syllable-onset /v/ before a syllabic lateral or nasal nucleus (*navelwort*, direct EA-IR
    ``V L`` in R07a context / ``V L_SYL`` / ``V N_SYL``) expands to ``W COMMA L/N``
    (``[wəl, wən]``) because ``[wl̩, wn̩]`` are phonotactically illegal (P29-M1).

    Runs strictly AFTER R01 (w-loss) and R02 (total yod-drop) so:
    - *view* (V Y GOOSE -> V GOOSE -> W GOOSE -> wʉː) IS fed by yod-dropping;
    - *vote* / *vow* do NOT feed /w/-loss.
    """
    out: list[str] = []
    n = len(tokens)
    idx = 0
    while idx < n:
        tok = tokens[idx]
        if tok == "V":
            # Peek past doomed R_CODA/L_OLD (deleted in R04/R05) so direct EA-IR never
            # leaks prevocalic [v] in tea_early19 (P27-L1)
            nxt_idx = idx + 1
            while nxt_idx < n and tokens[nxt_idx] in {"R_CODA", "L_OLD"}:
                nxt_idx += 1
            if nxt_idx < n:
                nxt_tok = tokens[nxt_idx]
                if nxt_tok in EAIR_VOWELS:
                    out.append("W")
                    idx += 1
                    continue
                if nxt_tok in {"L_SYL", "N_SYL"}:
                    out.extend(("W", "COMMA", "L" if nxt_tok == "L_SYL" else "N"))
                    idx = nxt_idx + 1
                    continue
                if nxt_tok == "L" and "vowelless_interjection" not in ctx.flags:
                    after_l = nxt_idx + 1
                    while after_l < n and tokens[after_l] in {
                        "STRESS1", "STRESS2", "SYL", "R_CODA", "L_OLD"
                    }:
                        after_l += 1
                    after_tok = tokens[after_l] if after_l < n else None
                    if after_tok is None or (
                        after_tok in EAIR_CONSONANTS and after_tok not in {"Y", "R"}
                    ):
                        out.extend(("W", "COMMA", "L"))
                        idx = nxt_idx + 1
                        continue
        out.append(tok)
        idx += 1
    return tuple(out)


def rule_l_loss_old(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R04: Delete historical L_OLD before /d/ (*old* -> [ʌʊd], *cold* -> [kʌʊd])."""
    return tuple(tok for tok in tokens if tok != "L_OLD")


def rule_non_rhotic_coda_r(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R05: Non-rhotic deletion of underlying post-vocalic R_CODA in citation forms."""
    return tuple(tok for tok in tokens if tok != "R_CODA")


def rule_alveolar_ing(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R06: Realize unstressed -ing/-ings/-ingly (NG_UNSTRESSED) as alveolar N."""
    return tuple("N" if tok == "NG_UNSTRESSED" else tok for tok in tokens)


def rule_syllabic_lateral(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R07a: Convert post-obstruent coda/pre-consonantal L to syllabic clear L_SYL (M2)."""
    if "vowelless_interjection" in ctx.flags:
        return tokens
    out: list[str] = []
    n = len(tokens)
    for idx, tok in enumerate(tokens):
        if tok == "L" and idx > 0 and tokens[idx - 1] in SYLLABIC_L_PRECEDERS:
            nxt_idx = idx + 1
            while nxt_idx < n and tokens[nxt_idx] in {"STRESS1", "STRESS2", "SYL"}:
                nxt_idx += 1
            nxt_tok = tokens[nxt_idx] if nxt_idx < n else None
            if nxt_tok is None or (
                nxt_tok in EAIR_CONSONANTS and nxt_tok not in {"Y", "R"}
            ):
                out.append("L_SYL")
                continue
        out.append(tok)
    return tuple(out)


def rule_syllabic_nasal(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R07b: Convert post-vocalic coronal-stop unstressed COMMA + N at word-end on -en/-on words
    (*button, cotton, kitten, mutton, bitten, rotten, hidden, sudden, garden*) to syllabic [n̩].

    Requires a preceding vowel before T/D so post-consonantal stops (*hunstanton, boston,
    london, clinton, milton*) retain [ən].
    """
    if not ctx.word.endswith(("ton", "ten", "den", "don", "tons", "tens", "dens", "dons")):
        return tokens
    out: list[str] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        if (
            idx >= 2
            and tokens[idx - 2] in EAIR_VOWELS
            and tokens[idx - 1] in {"T", "D"}
            and tokens[idx] == "COMMA"
            and idx + 1 < n
            and tokens[idx + 1] == "N"
            and (idx + 2 == n or (idx + 3 == n and tokens[idx + 2] == "Z"))
        ):
            out.append("N_SYL")
            idx += 2
            continue
        out.append(tokens[idx])
        idx += 1
    return tuple(out)


def rule_realize_segments(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R08: Realize remaining EA-IR metaphonemes into narrow Traditional East Anglian IPA.

    Enforces the Traditional East Anglian checked-vowel phonotactic constraint:
    ``NURSE_CHK`` realizes as checked ``[ɐ]`` ONLY when stressed AND closed by a following
    non-/r/ consonant; unstressed, open-syllable, or pre-/r/ ``NURSE_CHK`` realizes as ``[ɜː]``.
    """
    has_stress_mark = any(t in {"STRESS1", "STRESS2"} for t in tokens)
    next_nuc_stressed = not has_stress_mark
    out: list[str] = []
    n = len(tokens)
    for idx, tok in enumerate(tokens):
        if tok in {"STRESS1", "STRESS2"}:
            next_nuc_stressed = True
        elif tok in EAIR_VOWELS or tok in {"L_SYL", "N_SYL"}:
            cur_stressed = next_nuc_stressed
            next_nuc_stressed = False
            if tok == "NURSE_CHK":
                # Peek past stress boundaries (STRESS1/STRESS2, NOT SYL) so *surname,
                # thirteen, usurpation, survey* retain checked [ɐ] before closing C (H3).
                # Mirror validator P12-M4/P13-H3: 'W' closes [ɐ] ONLY when prevocalic!
                nxt_idx = idx + 1
                while nxt_idx < n and tokens[nxt_idx] in {"STRESS1", "STRESS2"}:
                    nxt_idx += 1
                nxt_tok = tokens[nxt_idx] if nxt_idx < n else None
                w_prevocalic_ok = True
                if nxt_tok == "W":
                    after_w = nxt_idx + 1
                    while after_w < n and tokens[after_w] in {"STRESS1", "STRESS2"}:
                        after_w += 1
                    w_prevocalic_ok = after_w < n and tokens[after_w] in EAIR_VOWELS
                if (
                    not cur_stressed
                    or nxt_tok is None
                    or nxt_tok not in EAIR_CONSONANTS
                    or nxt_tok in {"R", "H", "Y"}
                    or not w_prevocalic_ok
                ):
                    out.append("ɜː")
                    continue
        mapped = EAIR_TO_IPA.get(tok)
        if mapped is None:
            raise RulePipelineError(
                f"Unmapped EA-IR token {tok!r} in word {ctx.word!r} ({ctx.period.value})"
            )
        if mapped:
            out.append(mapped)
    return tuple(out)


def _strip_redundant_monosyllabic_stress(tokens: list[str]) -> list[str]:
    """Drop leading 'ˈ' if smoothing collapsed a word to a single vocalic/syllabic nucleus."""
    nuclei = [t for t in tokens if t in IPA_VOWEL_TOKENS or t in {"l̩", "n̩"}]
    if len(nuclei) == 1 and tokens and tokens[0] == "ˈ":
        return tokens[1:]
    return tokens


def is_going_lexeme(word: str) -> bool:
    """Return True if ``word`` contains the lexical *going(s/ly/ness)* morpheme (P32/P33/P34).

    Matches standalone *going(s)*, suffixed compounds (*outgoing, easygoing, boa-going,
    thoroughgoingly, outgoingness, easygoingness*), and prefixed/medial hyphenated compounds
    (*going-over, going-concern, goings-on, slow-going-man*), excluding *-tangoing/-embargoing*.
    """
    return any(
        part in {"going", "goings", "goingly", "goingness", "goingnesses"}
        or (
            part.endswith(("going", "goings", "goingly", "goingness", "goingnesses"))
            and not part.endswith(
                (
                    "tangoing", "tangoings", "tangoingly", "tangoingness",
                    "embargoing", "embargoings", "embargoingly", "embargoingness",
                    "cargoing", "cargoings", "cargoingly", "cargoingness",
                )
            )
        )
        for part in word.split("-")
    )


def rule_smoothing(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R09: Late-19th/Early-20th East Anglian triphthong & hiatus smoothing before [ə].

    Applies ONLY when the first vowel carries stress (monosyllabic or preceded by ˈ/ˌ),
    preventing false smoothing of unstressed syllables like *actual* [ˈæˀktʃʉːəl] or
    *ambiguous* [æmˈbɪɡʉːəs].

    Systematic contractions (Trudgill 1974, 2004, 2021):
    - æɪ + ə -> æː  (*player* -> plæː, *playing* -> plæːn)
    - ɒɪ + ə -> aː  (*fire* -> faː, *trying* -> tɹaːn)
    - ɛʉ + ə -> aː  (*tower* -> taː, *power* -> paː)
    - ɔɪ + ə -> ɔː  (*royal* -> ɹɔːl, *annoying* -> əˈnɔːn)
    - ɪi + ə -> ɪə  (*seeing* -> sɪən, *being* -> bɪən)
    - ʉː + ə -> ɜː  (*doing* -> dɜːn)
    - ʌʊ + ə -> ɜː  (*lower* -> lɜː, *knowing* -> nɜːn)
    - ʊu + ə -> ɔː  (on local *going(s)* ``ɡ + ʊu + ə + n``; else ɜː)
    """
    smooth_map: dict[str, str] = {
        "æɪ": "æː",
        "ɒɪ": "aː",
        "ɛʉ": "aː",
        "ɔɪ": "ɔː",
        "ɪi": "ɪə",
        "ʉː": "ɜː",
        "ʌʊ": "ɜː",
    }
    has_stress_mark = any(t in {"ˈ", "ˌ"} for t in tokens)
    out: list[str] = []
    idx = 0
    n = len(tokens)
    smoothed = False
    next_nucleus_stressed = not has_stress_mark
    is_going_word = is_going_lexeme(ctx.word)

    while idx < n:
        tok = tokens[idx]
        if tok in {"ˈ", "ˌ"}:
            next_nucleus_stressed = True
            out.append(tok)
            idx += 1
            continue

        is_vowel = tok in IPA_VOWEL_TOKENS or tok in {"l̩", "n̩"}
        if is_vowel:
            cur_stressed = next_nucleus_stressed
            next_nucleus_stressed = False
            if cur_stressed and idx + 1 < n and tokens[idx + 1] == "ə":
                if tok in smooth_map:
                    out.append(smooth_map[tok])
                    idx += 2
                    smoothed = True
                    continue
                if tok == "ʊu":
                    prev_c = (
                        tokens[idx - 2]
                        if idx >= 2 and tokens[idx - 1] in {"ˈ", "ˌ"}
                        else (tokens[idx - 1] if idx >= 1 else None)
                    )
                    next_c = tokens[idx + 2] if idx + 2 < n else None
                    if (
                        is_going_word
                        and prev_c == "ɡ"
                        and next_c == "n"
                        and "going_er_variant" not in ctx.flags
                    ):
                        out.append("ɔː")
                    else:
                        out.append("ɜː")
                    idx += 2
                    smoothed = True
                    continue

        out.append(tok)
        idx += 1

    if smoothed:
        out = _strip_redundant_monosyllabic_stress(out)
    return tuple(out)


def rule_glottalization(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """R10: Late-19th/Early-20th East Anglian /t/-glottaling & /p, k/ glottal reinforcement.

    Uses non-colliding glottal reinforcement symbols ``ˀp, ˀk`` (U+02C0) vs full glottal
    replacement ``ʔ`` (U+0294) so ``('ʔ', 'p')`` (*footpath, hatpin*) never merges with ``ˀp``.

    Applies to post-vocalic non-foot-initial voiceless stops (C1 & H1):
    - Word-final (`next is None`)
    - Foot-internal before reduced/weak vowels (`ə`, unstressed `ɪə`) or word-final trochaic
      `-o(s)` (`ʊu` / `ʊuz`), NEVER on foot-initial onsets before full unreduced vowels!
    - Coda stop before a secondary-stressed vowel-initial phrasal particle (`ˌ` + vowel,
      e.g. *setup, pickup, checkout, takeover*), NEVER before primary stress `ˈ`!
    - Before syllabic sonorant [l̩, n̩]
    - Before any non-onset consonant cluster: obstruents, nasals, `/h/` (111 words), `t+l`
      (285 words), `p+w` (24+ words), or any liquid/glide across an explicit stress boundary
      (`saw_stress`: *footway, artwork, bricklaying, nightlife, courtyard*).
    Post-nasal (*wanted*, *think*) and post-obstruent (*first*, *most*) stops stay oral.
    """
    out: list[str] = []
    n = len(tokens)
    for idx, tok in enumerate(tokens):
        if tok in {"t", "p", "k"} and idx > 0 and tokens[idx - 1] in IPA_VOWEL_TOKENS:
            next_tok = tokens[idx + 1] if idx + 1 < n else None
            # Peek past prosody boundary (ˈ/ˌ/.) to inspect following segment
            peek_idx = idx + 1
            saw_stress = False
            while peek_idx < n and tokens[peek_idx] in {"ˈ", "ˌ", "."}:
                if tokens[peek_idx] in {"ˈ", "ˌ"}:
                    saw_stress = True
                peek_idx += 1
            peek_tok = tokens[peek_idx] if peek_idx < n else None

            is_final_trochee_o = (
                not saw_stress
                and next_tok == "ʊu"
                and (idx + 2 == n or (idx + 3 == n and tokens[idx + 2] == "z"))
                and ctx.word not in _NON_TROCHEE_TO_COMPOUNDS
            )
            is_phrasal_particle_v = (
                next_tok == "ˌ" and peek_tok in IPA_VOWEL_TOKENS
            )
            is_impossible_onset_cluster = (
                (tok == "t" and peek_tok == "l")
                or (tok == "p" and peek_tok == "w")
            )
            # Morpheme-boundary -less/-land/-let/-like/-ling/-liness/-ly after coda /p, k/
            # (*dockland, upland, backless, hopeless, booklet, likely, quickly, deeply, basically*)
            # reinforces [ˀp, ˀk] while keeping the weak suffix unstressed (H2/M3/H4).
            # Check base hyphen head & productive prefixes on exclusions (P33-M5).
            _exc_pfxs = (
                "un", "non", "re", "pre", "semi", "super", "mini", "sub",
                "anti", "over", "under", "double", "micro", "pseudo", "ultra",
            )
            base_w = ctx.word.rsplit("-", 1)[-1]
            is_ly_excluded = base_w in _MORPHEME_LY_EXCLUSIONS or any(
                base_w.endswith(ex)
                and len(base_w) > len(ex)
                and base_w[: -len(ex)] in _exc_pfxs
                for ex in _MORPHEME_LY_EXCLUSIONS
            )
            is_morpheme_l_coda = False
            if (
                not saw_stress
                and tok in {"p", "k"}
                and peek_tok == "l"
                and not is_ly_excluded
            ):
                after_l = tokens[peek_idx + 1] if peek_idx + 1 < n else None
                later_l_count = tokens[peek_idx + 1 :].count("l")
                next_stress_i = next(
                    (j for j in range(peek_idx + 1, n) if tokens[j] in {"ˈ", "ˌ"}),
                    n,
                )
                local_later_l = tokens[peek_idx + 1 : next_stress_i].count("l")
                # Check full word AND aligned hyphen components (*deeply-held, quickly-made,
                # likely-looking, back-less, book-let*) (P34-M2)
                cand_targets: list[tuple[str, int]] = [(ctx.word, later_l_count)]
                if "-" in ctx.word:
                    tok_rel = idx / max(1, n)
                    wlen_g = max(1, len(ctx.word))
                    h_off = 0
                    for hp in ctx.word.split("-"):
                        h_end = h_off + len(hp)
                        if abs((h_off + h_end) / (2.0 * wlen_g) - tok_rel) <= 0.35:
                            cand_targets.append((hp, local_later_l))
                        h_off = h_end + 1
                for target_w, eff_later_l in cand_targets:
                    if target_w in _MORPHEME_LY_EXCLUSIONS or any(
                        target_w.endswith(ex)
                        and len(target_w) > len(ex)
                        and target_w[: -len(ex)] in _exc_pfxs
                        for ex in _MORPHEME_LY_EXCLUSIONS
                    ):
                        continue
                    for suf in _MORPHEME_L_SUFFIXES:
                        # Positional guard: only fire on the suffix's own 'l' (never an earlier
                        # onset cluster like the first 'kl' in *cyclically*) (M2)
                        if eff_later_l > (1 if suf == "lessly" else 0):
                            continue
                        if suf in {"ly", "ally", "lies", "lihood", "lihoods"} and after_l != "ə":
                            continue
                        if suf in {"lier", "liest"} and after_l not in {"ɪə", "ə"}:
                            continue
                        if not target_w.endswith(suf):
                            continue
                        stem = target_w[: -len(suf)].rstrip("-")
                        if len(stem) < 3 and stem not in _MORPHEME_L_2CHAR_STEMS:
                            continue
                        # Restrict -ling(s) to verified Germanic -ling stems (not -le + -ing verbs),
                        # block -le + -y/-ier/-iest/-iness/-ies stems (incl. double-pp *ripply* and
                        # prefixed/hyphenated *unprickly, non-prickly, super-sparkly*), and
                        # restrict -ally to -ic/-ac + -ally (not -pal + -ly *principally*)
                        # (P23-M2/P33-M5/P34-M2).
                        if suf in {"ling", "lings"} and stem not in _MORPHEME_LING_STEMS:
                            continue
                        base_stem = stem.rsplit("-", 1)[-1]
                        is_le_y_stem = (
                            base_stem.endswith("pp")
                            or base_stem in _MORPHEME_LE_Y_STEMS
                            or any(
                                base_stem.endswith(es)
                                and len(base_stem) > len(es)
                                and base_stem[: -len(es)] in _exc_pfxs
                                for es in _MORPHEME_LE_Y_STEMS
                            )
                        )
                        if suf in {"ly", "lier", "liest", "liness", "lies"} and is_le_y_stem:
                            continue
                        if suf == "ally" and not (
                            tok == "k" and (stem.endswith("ic") or stem.endswith("ac"))
                        ):
                            continue
                        prev_ch = (
                            stem[-2] if stem.endswith("e") and len(stem) >= 2 else stem[-1]
                        )
                        if (tok == "p" and prev_ch == "p") or (
                            tok == "k" and (prev_ch in {"k", "c"} or stem.endswith("que"))
                        ):
                            is_morpheme_l_coda = True
                            break
                    if is_morpheme_l_coda:
                        break
            # Compound-boundary glottal before stress + [ɹ, w, j] requires prevocalic vowel
            # (matching validate_ipa & stripped MFA round-trip symmetry; p+w stays allowed) (P21-H1)
            is_stress_compound_sonorant = saw_stress and (
                peek_tok == "l"
                or (
                    peek_tok in {"ɹ", "w", "j"}
                    and (
                        (tok == "p" and peek_tok == "w")
                        or (peek_idx + 1 < n and tokens[peek_idx + 1] in IPA_VOWEL_TOKENS)
                    )
                )
            )
            is_target_env = (
                next_tok is None
                or (not saw_stress and peek_tok in _GLOTTAL_WEAK_VOWELS)
                or is_final_trochee_o
                or is_phrasal_particle_v
                or (not saw_stress and peek_tok in _GLOTTAL_FOLLOWING_SYLLABICS)
                or (peek_tok in _GLOTTAL_FOLLOWING_CONSONANTS)
                or is_impossible_onset_cluster
                or is_morpheme_l_coda
                or is_stress_compound_sonorant
            )
            if is_target_env:
                if tok == "t":
                    out.append("ʔ")
                elif tok == "p":
                    out.append("ˀp")
                else:
                    out.append("ˀk")
                continue
        out.append(tok)
    return tuple(out)


def rule_nurse_chk_level(tokens: tuple[str, ...], ctx: RuleContext) -> tuple[str, ...]:
    """Variant rule (late19_early20): Early-20th levelling of checked [ɐ] -> [ɜː]."""
    return tuple("NURSE_OPEN" if tok == "NURSE_CHK" else tok for tok in tokens)


# ---------------------------------------------------------------------------
# Pipeline Execution Engine
# ---------------------------------------------------------------------------


def run_rule_sequence(
    ea_ir: tuple[str, ...],
    rules: tuple[PhonologicalRule, ...],
    ctx: RuleContext,
) -> tuple[str, tuple[str, ...], tuple[DerivationStep, ...], tuple[str, ...]]:
    """Execute an ordered rule pipeline on ``ea_ir`` with strict validation & tracing."""
    if len(rules) > MAX_PIPELINE_RULES:
        raise RulePipelineError(f"Rule pipeline exceeds maximum length {MAX_PIPELINE_RULES}")

    ir_errs = validate_eair(ea_ir)
    if ir_errs:
        raise RulePipelineError(f"Invalid input EA-IR for {ctx.word!r}: {ir_errs}")

    current = ea_ir
    steps: list[DerivationStep] = []
    applied: list[str] = []

    for rule in rules:
        after = rule.apply(current, ctx)
        if after != current:
            steps.append(
                DerivationStep(
                    rule_id=rule.rule_id,
                    before=current,
                    after=after,
                    note=rule.description,
                )
            )
            applied.append(rule.rule_id)
            current = after

    surface = join_ipa_tokens_safely(current, ctx.period)
    require_nuc = "vowelless_interjection" not in ctx.flags
    validation = validate_ipa(surface, ctx.period, require_nucleus=require_nuc)
    if not validation.valid:
        raise RulePipelineError(
            f"Compiled IPA {surface!r} for {ctx.word!r} ({ctx.period.value}) failed validation: "
            f"{validation.errors}"
        )

    # Return post-join validated tokens so tautosyllabic affrication ('t','ʃ')->'tʃ'
    # stays 100% consistent with `surface` for downstream canonical exporters (H3)
    final_tokens = (
        validation.tokens
        if "." in current
        else tuple(t for t in validation.tokens if t != ".")
    )
    return surface, final_tokens, tuple(steps), tuple(applied)


def append_paragoge_variant(
    ea_ir: tuple[str, ...],
    rules: tuple[PhonologicalRule, ...],
    ctx: RuleContext,
) -> str | None:
    """If ``ctx.word`` has an attested Forby paragoge form, compile it via the same rules."""
    entry = ctx.tables.forby_paragoge.get(ctx.word)
    if entry is None:
        return None
    _paragoge_word, added_eair, override_ir = entry
    paragoge_ir = override_ir if override_ir else (*ea_ir, added_eair)
    surface, _toks, _steps, _applied = run_rule_sequence(paragoge_ir, rules, ctx)
    return surface
