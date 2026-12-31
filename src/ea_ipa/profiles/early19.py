"""Early 19th-century Traditional East Anglian profile (Forby ~1780-1830).

Key distinguishing rules of ``tea_early19``:
- Primary prevocalic /v/ -> [w] merger (runs AFTER /w/-loss so it never counterfeeds it)
- 7-vowel checked short system with [ɐ] in closed ME ir/ur/or NURSE
- Strict [ə]-only unstressed inventory (including HAPPY -> [ə])
- Unmerged FACE I ([eː]) vs FACE II ([æɪ]) and GOAT I ([ʊu]) vs GOAT II ([ʌʊ])
- Unmerged NEAR ([ɪə]) vs SQUARE ([ɛə])
- Conservative unsmoothed hiatus (no late-19th/early-20th smoothing)
- NO glottal stops or glottal reinforcement (pre-1850 oral stops)
- Forby (1830) paragoge alternates active
"""

from __future__ import annotations

from ea_ipa.rules import (
    CompilationResult,
    PhonologicalRule,
    RuleContext,
    append_paragoge_variant,
    rule_alveolar_ing,
    rule_l_loss_old,
    rule_non_rhotic_coda_r,
    rule_realize_segments,
    rule_syllabic_lateral,
    rule_syllabic_nasal,
    rule_total_yod_drop,
    rule_vw_merger,
    rule_w_loss,
    run_rule_sequence,
)
from ea_ipa.schema import Period
from ea_ipa.tables import CuratedTables

EARLY19_RULES: tuple[PhonologicalRule, ...] = (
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
        "R03_vw_merger",
        "Early-19th primary prevocalic /v/ -> /w/ merger (after w-loss & yod-drop)",
        rule_vw_merger,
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
        "Realize EA-IR metaphonemes into Early-19th Traditional East Anglian IPA",
        rule_realize_segments,
    ),
)


def compile_early19(
    word: str,
    ea_ir: tuple[str, ...],
    tables: CuratedTables,
    flags: frozenset[str] = frozenset(),
) -> CompilationResult:
    """Compile a word's EA-IR into Early 19th-century Traditional East Anglian IPA."""
    ctx = RuleContext(
        word=word.lower(),
        period=Period.EARLY19,
        tables=tables,
        flags=flags,
    )
    primary, primary_tokens, derivation, applied_rules = run_rule_sequence(
        ea_ir, EARLY19_RULES, ctx
    )

    variants: list[str] = []
    paragoge = append_paragoge_variant(ea_ir, EARLY19_RULES, ctx)
    if paragoge is not None and paragoge != primary:
        variants.append(paragoge)

    return CompilationResult(
        word=ctx.word,
        period=Period.EARLY19,
        primary=primary,
        primary_tokens=primary_tokens,
        variants=tuple(variants),
        derivation=derivation,
        applied_rules=applied_rules,
    )
