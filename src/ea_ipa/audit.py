"""Corpus-scale LSA (Lexical-Set & Statistical Audit), stratified sampling, and period diffing."""

from __future__ import annotations

import collections
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ea_ipa.ipa_validate import tokenize_ipa, validate_ipa, validate_lexicon_entry
from ea_ipa.schema import LexiconEntry, Period


def _validate_entry_structure(
    entry: LexiconEntry,
    context: str,
    *,
    check_ipa_tokens: bool = True,
) -> None:
    """Enforce headword/metadata hygiene, EA-IR validity, and ipa_tokens consistency (M3/L1)."""
    validate_lexicon_entry(
        entry,
        context,
        check_ipa=False,
        check_ipa_tokens=check_ipa_tokens,
    )


@dataclass(frozen=True, slots=True)
class CorpusAuditReport:
    """Comprehensive statistical, lexical-set, invariant, and anomaly audit for one Period."""

    period: Period
    total_entries: int
    validation_failures: int
    phoneme_histogram: dict[str, int]
    lexical_set_counts: dict[str, int]
    split_ratios: dict[str, float]
    variant_entry_count: int
    outlier_words: tuple[str, ...]
    stratified_sample: tuple[dict[str, Any], ...]


def audit_corpus(
    entries: Sequence[LexiconEntry],
    period: Period,
    *,
    sample_size: int = 200,
    seed: int = 42,
) -> CorpusAuditReport:
    """Run full invariant, phoneme-histogram, lexical-set, and outlier audit on a lexicon."""
    phonemes: collections.Counter[str] = collections.Counter()
    lex_sets: collections.Counter[str] = collections.Counter()
    failures = 0
    variant_entries = 0
    outliers: list[str] = []
    seen_words: set[str] = set()

    for entry in entries:
        if entry.period != period:
            raise ValueError(
                f"Period mismatch in audit_corpus: {entry.word!r} has "
                f"{entry.period.value}, expected {period.value}"
            )
        if entry.word in seen_words:
            raise ValueError(f"Duplicate headword {entry.word!r} in audit_corpus")
        seen_words.add(entry.word)
        _validate_entry_structure(entry, "audit_corpus", check_ipa_tokens=False)
        req_nuc = "vowelless_interjection" not in entry.flags
        res = validate_ipa(entry.ipa_primary, period, require_nucleus=req_nuc)
        if not res.valid:
            failures += 1
            outliers.append(f"invalid:{entry.word}:{res.errors}")
            continue
        _validate_entry_structure(entry, "audit_corpus", check_ipa_tokens=True)
        toks = tokenize_ipa(entry.ipa_primary, period)
        for tok in toks:
            phonemes[tok] += 1
        for ls in entry.lexical_sets:
            lex_sets[ls] += 1
        if entry.ipa_variants:
            variant_entries += 1
            for v in entry.ipa_variants:
                if not validate_ipa(v, period, require_nucleus=req_nuc).valid:
                    failures += 1
                    outliers.append(f"invalid_variant:{entry.word}:{v}")

        # Flag extreme length anomalies (phoneme count > 28 or empty)
        if len(toks) > 28:
            outliers.append(f"very_long({len(toks)}):{entry.word}")

    def _ratio(a: int, b: int) -> float:
        denom = a + b
        return round(a / denom, 4) if denom > 0 else 0.0

    split_ratios = {
        "face_i_share": _ratio(lex_sets["FACE_I"], lex_sets["FACE_II"]),
        "goat_i_share": _ratio(lex_sets["GOAT_I"], lex_sets["GOAT_II"]),
        "nurse_chk_share": _ratio(lex_sets["NURSE_CHK"], lex_sets["NURSE_OPEN"]),
        "cloth_over_lot_cloth": _ratio(lex_sets["CLOTH"], lex_sets["LOT"]),
    }

    # Stratified deterministic random sample across sources (britfone, ipa_dict, dialect)
    rng = random.Random(seed)
    by_source: dict[str, list[LexiconEntry]] = collections.defaultdict(list)
    for e in entries:
        by_source[e.source or "unknown"].append(e)

    sampled: list[LexiconEntry] = []
    if entries and sample_size > 0:
        for src in sorted(by_source.keys()):
            pool = sorted(by_source[src], key=lambda e: e.word)
            quota = max(1, round(sample_size * len(pool) / len(entries)))
            k = min(len(pool), quota)
            sampled.extend(rng.sample(pool, k))
        rng.shuffle(sampled)
        sampled = sampled[:sample_size]

    sample_dicts = tuple(
        {
            "word": e.word,
            "ipa_primary": e.ipa_primary,
            "ipa_variants": list(e.ipa_variants),
            "ea_ir": list(e.ea_ir),
            "source": e.source,
            "rules": [step.rule_id for step in e.derivation],
        }
        for e in sorted(sampled, key=lambda item: item.word)
    )

    return CorpusAuditReport(
        period=period,
        total_entries=len(entries),
        validation_failures=failures,
        phoneme_histogram=dict(phonemes.most_common()),
        lexical_set_counts=dict(lex_sets.most_common()),
        split_ratios=split_ratios,
        variant_entry_count=variant_entries,
        outlier_words=tuple(outliers[:50]),
        stratified_sample=sample_dicts,
    )


def diff_periods(
    early_entries: Sequence[LexiconEntry],
    late_entries: Sequence[LexiconEntry],
) -> dict[str, Any]:
    """Summarize phonological differences between ``tea_early19`` and ``tea_late19_early20``."""
    e_map: dict[str, LexiconEntry] = {}
    for entry in early_entries:
        if entry.period != Period.EARLY19:
            raise ValueError(
                f"Expected tea_early19 in early_entries, got {entry.period.value} "
                f"for {entry.word!r}"
            )
        if entry.word in e_map:
            raise ValueError(f"Duplicate headword {entry.word!r} in early_entries")
        req_nuc = "vowelless_interjection" not in entry.flags
        vres = validate_ipa(entry.ipa_primary, Period.EARLY19, require_nucleus=req_nuc)
        if not vres.valid:
            raise ValueError(f"Invalid tea_early19 IPA for {entry.word!r}: {vres.errors}")
        _validate_entry_structure(entry, "diff_periods:early")
        for v in entry.ipa_variants:
            vv = validate_ipa(v, Period.EARLY19, require_nucleus=req_nuc)
            if not vv.valid:
                raise ValueError(
                    f"Invalid tea_early19 variant IPA {v!r} for {entry.word!r}: {vv.errors}"
                )
        e_map[entry.word] = entry

    l_map: dict[str, LexiconEntry] = {}
    for entry in late_entries:
        if entry.period != Period.LATE19_EARLY20:
            raise ValueError(
                f"Expected tea_late19_early20 in late_entries, got {entry.period.value} "
                f"for {entry.word!r}"
            )
        if entry.word in l_map:
            raise ValueError(f"Duplicate headword {entry.word!r} in late_entries")
        req_nuc = "vowelless_interjection" not in entry.flags
        vres = validate_ipa(entry.ipa_primary, Period.LATE19_EARLY20, require_nucleus=req_nuc)
        if not vres.valid:
            raise ValueError(
                f"Invalid tea_late19_early20 IPA for {entry.word!r}: {vres.errors}"
            )
        _validate_entry_structure(entry, "diff_periods:late")
        for v in entry.ipa_variants:
            vv = validate_ipa(v, Period.LATE19_EARLY20, require_nucleus=req_nuc)
            if not vv.valid:
                raise ValueError(
                    f"Invalid tea_late19_early20 variant IPA {v!r} for {entry.word!r}: "
                    f"{vv.errors}"
                )
        l_map[entry.word] = entry
    shared = sorted(set(e_map.keys()) & set(l_map.keys()))

    identical = 0
    changed_primary = 0
    delta_reasons: collections.Counter[str] = collections.Counter()
    samples: list[dict[str, Any]] = []

    for w in shared:
        ep = e_map[w].ipa_primary
        lp = l_map[w].ipa_primary
        if ep == lp:
            identical += 1
            continue
        changed_primary += 1
        ep_toks = tokenize_ipa(ep, Period.EARLY19)
        lp_toks = tokenize_ipa(lp, Period.LATE19_EARLY20)
        reasons: list[str] = []
        if any(g in lp for g in ("ʔ", "ˀ")) and not any(g in ep for g in ("ʔ", "ˀ")):
            reasons.append("glottalization")
        if ep.count("v") < lp.count("v") and ep.count("w") > lp.count("w"):
            reasons.append("vw_shift")
        if ep_toks.count("ə") > lp_toks.count("ə") and any(
            lp_toks.count(s) > ep_toks.count(s) for s in ("æː", "aː", "ɜː", "ɔː", "ɪə")
        ):
            reasons.append("smoothing")
        if not reasons:
            reasons.append("other")
        for r in reasons:
            delta_reasons[r] += 1
        if len(samples) < 30:
            samples.append(
                {
                    "word": w,
                    "early19": ep,
                    "late19_early20": lp,
                    "late_variants": list(l_map[w].ipa_variants),
                    "reasons": reasons,
                }
            )

    return {
        "shared_words": len(shared),
        "only_early19": len(set(e_map.keys()) - set(l_map.keys())),
        "only_late19_early20": len(set(l_map.keys()) - set(e_map.keys())),
        "identical_primary": identical,
        "changed_primary": changed_primary,
        "changed_pct": round(100.0 * changed_primary / max(1, len(shared)), 2),
        "delta_reasons": dict(delta_reasons.most_common()),
        "samples": samples,
    }


def write_audit_report(report: CorpusAuditReport, path: Path) -> None:
    """Serialize a ``CorpusAuditReport`` as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "period": report.period.value,
        "total_entries": report.total_entries,
        "validation_failures": report.validation_failures,
        "variant_entry_count": report.variant_entry_count,
        "split_ratios": report.split_ratios,
        "lexical_set_counts": report.lexical_set_counts,
        "phoneme_histogram": report.phoneme_histogram,
        "outlier_words": list(report.outlier_words),
        "stratified_sample": list(report.stratified_sample),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
