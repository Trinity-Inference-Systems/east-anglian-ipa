"""Late 19th / Early 20th-century Traditional East Anglian profile (Trudgill / Ellis / SED).

Key distinguishing rules of ``tea_late19_early20`` relative to ``tea_early19``:
- Retains Traditional East Anglian core: 7-vowel short system ([ɐ]), schwa-only unstressed
  inventory (incl. HAPPY -> [ə]), unmerged FACE I/II and GOAT I/II, East Anglian Short /ʊ/,
  full /h/-retention, clear [l] everywhere, total yod-dropping, historical *old/cold* [ʌʊd],
  /w/-loss, alveolar -ing [ən], NO TH-fronting, NO labiodental [ʋ].
- Active stressed triphthong & hiatus smoothing (*player* [plæː], *doing* [dɜːn])
- Active East Anglian glottaling (/t/ -> [ʔ]) and glottal reinforcement (/p, k/ -> [ˀp, ˀk])
- Prevocalic /v/ -> [w] emitted as a recessive conservative alternate variant (primary [v])
- Emerging early-20th NEAR/SQUARE merged [ɛː] emitted as a systematic variant
- Emerging early-20th checked NURSE [ɐ] -> [ɜː] levelling emitted as a systematic variant
- Forby paragoge emitted as an archaic alternate variant
"""

from __future__ import annotations

from ea_ipa.rules import (
    CompilationResult,
    PhonologicalRule,
    RuleContext,
    append_paragoge_variant,
    is_going_lexeme,
    rule_alveolar_ing,
    rule_glottalization,
    rule_l_loss_old,
    rule_non_rhotic_coda_r,
    rule_nurse_chk_level,
    rule_realize_segments,
    rule_smoothing,
    rule_syllabic_lateral,
    rule_syllabic_nasal,
    rule_total_yod_drop,
    rule_vw_merger,
    rule_w_loss,
    run_rule_sequence,
)
from ea_ipa.schema import Period
from ea_ipa.tables import CuratedTables

LATE19_EARLY20_PRIMARY_RULES: tuple[PhonologicalRule, ...] = (
    PhonologicalRule(
        "R01_w_loss",
        "Delete W_DROP (initial before [ʊ] & medial unstressed with vowel reduction)",
        rule_w_loss,
    ),
    PhonologicalRule(
        "R02_total_yod_drop",
        "Drop Y after any consonant before GOOSE, CURE, FOOT, or WEAK_U",
        rule_total_yod_drop,
    ),
    PhonologicalRule(
        "R04_l_loss_old",
        "Delete historical L_OLD before /d/ (old, cold, told -> ʌʊd)",
        rule_l_loss_old,
    ),
    PhonologicalRule(
        "R05_non_rhotic_coda_r",
        "Delete post-vocalic R_CODA in citation forms",
        rule_non_rhotic_coda_r,
    ),
    PhonologicalRule(
        "R06_alveolar_ing",
        "Realize unstressed -ing/-ings/-ingly (NG_UNSTRESSED) as alveolar /n/",
        rule_alveolar_ing,
    ),
    PhonologicalRule(
        "R07a_syllabic_lateral",
        "Realize post-obstruent coda L as syllabic clear [l̩]",
        rule_syllabic_lateral,
    ),
    PhonologicalRule(
        "R07b_syllabic_nasal",
        "Realize post-coronal-stop unstressed -en/-on as syllabic [n̩]",
        rule_syllabic_nasal,
    ),
    PhonologicalRule(
        "R08_realize_segments",
        "Realize EA-IR metaphonemes into Late-19th/Early-20th Traditional East Anglian IPA",
        rule_realize_segments,
    ),
    PhonologicalRule(
        "R09_smoothing",
        "Contract stressed diphthongs/long vowels before [ə] (player, fire, doing, going)",
        rule_smoothing,
    ),
    PhonologicalRule(
        "R10_glottalization",
        "Post-vocalic /t/ -> [ʔ] and /p, k/ -> [ˀp, ˀk] glottal reinforcement",
        rule_glottalization,
    ),
)

# Variant pipeline: conservative recessive /v/ -> [w]
_LATE_VW_VARIANT_RULES: tuple[PhonologicalRule, ...] = (
    LATE19_EARLY20_PRIMARY_RULES[0],  # R01_w_loss
    LATE19_EARLY20_PRIMARY_RULES[1],  # R02_total_yod_drop
    PhonologicalRule(
        "R03_vw_merger_recessive",
        "Recessive conservative prevocalic /v/ -> /w/ variant",
        rule_vw_merger,
    ),
    *LATE19_EARLY20_PRIMARY_RULES[2:],
)


def _rule_realize_with_near_square_merge(
    tokens: tuple[str, ...], ctx: RuleContext
) -> tuple[str, ...]:
    """Realize segments while merging genuine NEAR/SQUARE to [ɛː] (leaving UNSTRESSED_IA [ɪə])."""
    realized = rule_realize_segments(tokens, ctx)
    return tuple(
        "ɛː" if orig in {"NEAR", "SQUARE"} else ipa
        for orig, ipa in zip(tokens, realized, strict=True)
    )


_LATE_NEAR_SQUARE_VARIANT_RULES: tuple[PhonologicalRule, ...] = (
    *LATE19_EARLY20_PRIMARY_RULES[:7],
    PhonologicalRule(
        "R08_realize_with_near_square_merge",
        "Realize segments with emerging early-20th NEAR/SQUARE merger -> [ɛː]",
        _rule_realize_with_near_square_merge,
    ),
    *LATE19_EARLY20_PRIMARY_RULES[8:],
)

_LATE_NURSE_LEVEL_VARIANT_RULES: tuple[PhonologicalRule, ...] = (
    PhonologicalRule(
        "R00_nurse_chk_level",
        "Emerging early-20th levelling of checked NURSE [ɐ] -> [ɜː]",
        rule_nurse_chk_level,
    ),
    *LATE19_EARLY20_PRIMARY_RULES,
)


def compile_late19_early20(
    word: str,
    ea_ir: tuple[str, ...],
    tables: CuratedTables,
    flags: frozenset[str] = frozenset(),
) -> CompilationResult:
    """Compile a word's EA-IR into Late 19th / Early 20th Traditional East Anglian IPA."""
    ctx = RuleContext(
        word=word.lower(),
        period=Period.LATE19_EARLY20,
        tables=tables,
        flags=flags,
    )
    primary, primary_tokens, derivation, applied_rules = run_rule_sequence(
        ea_ir, LATE19_EARLY20_PRIMARY_RULES, ctx
    )

    variants: list[str] = []

    def _add_variant(cand: str | None) -> None:
        if cand is not None and cand != primary and cand not in variants:
            variants.append(cand)

    if "V" in ea_ir:
        vw_surface, _t, _s, _a = run_rule_sequence(ea_ir, _LATE_VW_VARIANT_RULES, ctx)
        _add_variant(vw_surface)

    if "NEAR" in ea_ir or "SQUARE" in ea_ir:
        ns_surface, _t, _s, _a = run_rule_sequence(ea_ir, _LATE_NEAR_SQUARE_VARIANT_RULES, ctx)
        _add_variant(ns_surface)

    if "NURSE_CHK" in ea_ir:
        nl_surface, _t, _s, _a = run_rule_sequence(ea_ir, _LATE_NURSE_LEVEL_VARIANT_RULES, ctx)
        _add_variant(nl_surface)

    if is_going_lexeme(ctx.word) and "GOAT_I" in ea_ir:
        alt_ctx = RuleContext(
            word=ctx.word,
            period=ctx.period,
            tables=tables,
            flags=flags | {"going_er_variant"},
        )
        alt_going, _t, _s, _a = run_rule_sequence(ea_ir, LATE19_EARLY20_PRIMARY_RULES, alt_ctx)
        _add_variant(alt_going)

    _add_variant(append_paragoge_variant(ea_ir, LATE19_EARLY20_PRIMARY_RULES, ctx))

    return CompilationResult(
        word=ctx.word,
        period=Period.LATE19_EARLY20,
        primary=primary,
        primary_tokens=primary_tokens,
        variants=tuple(variants),
        derivation=derivation,
        applied_rules=applied_rules,
    )
