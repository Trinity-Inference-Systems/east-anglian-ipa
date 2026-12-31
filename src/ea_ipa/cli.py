"""Command-line interface for the Traditional East Anglian IPA lexicon toolchain."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ea_ipa.audit import audit_corpus, diff_periods, write_audit_report
from ea_ipa.export.canonical import (
    write_canonical_json,
    write_canonical_jsonl,
    write_canonical_tsv,
)
from ea_ipa.export.coqui_vits import export_coqui_vits
from ea_ipa.export.espeak_ng import export_espeak_ng
from ea_ipa.export.magpie_nemo import export_magpie_nemo
from ea_ipa.export.mfa import export_mfa_dictionary
from ea_ipa.export.neural_tts import export_neural_native, export_neural_projected
from ea_ipa.ingest import BaseLexicon, load_base_lexicon
from ea_ipa.lift import lift_all_variants
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import CuratedTables, load_curated_tables


def build_period_entries(
    period: Period,
    lexicon: BaseLexicon,
    tables: CuratedTables,
    *,
    limit: int | None = None,
) -> tuple[LexiconEntry, ...]:
    """Deterministically lift and compile a period lexicon (base + homographs + curated dialect)."""
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit}")

    compiler = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    entries_by_word: dict[str, LexiconEntry] = {}

    all_base_words = sorted(lexicon.records.keys())
    if limit is None:
        dialect_rows = tables.dialect_entries
        words = all_base_words
    else:
        # L1: Preserve A-Z stratification AND curated dialect entries for every positive limit!
        if limit <= len(tables.dialect_entries):
            dialect_quota = max(1, limit // 5)
            d_step = max(1, len(tables.dialect_entries) // dialect_quota)
            dialect_rows = tables.dialect_entries[::d_step][:dialect_quota]
        else:
            dialect_rows = tables.dialect_entries
        dialect_word_set = {r.word for r in dialect_rows}
        non_dialect_base = [w for w in all_base_words if w not in dialect_word_set]
        base_quota = max(0, limit - len(dialect_rows))
        if base_quota >= len(non_dialect_base):
            words = non_dialect_base
        elif base_quota > 0:
            step = max(1, len(non_dialect_base) // base_quota)
            words = non_dialect_base[::step][:base_quota]
        else:
            words = []

    for w in words:
        raw = lexicon.records[w]
        lifted_variants = lift_all_variants(raw, tables)
        lifted = lifted_variants[0]
        primary_is_vowelless = "vowelless_interjection" in lifted.flags
        compiled = compiler(w, lifted.ea_ir, tables, flags=lifted.flags)

        merged_variants: list[str] = list(compiled.variants)
        seen_ipas: set[str] = {compiled.primary, *merged_variants}
        merged_sets: list[str] = list(lifted.lexical_sets)
        merged_flags: set[str] = set(lifted.flags) | set(lifted.ambiguities)

        for alt_lifted in lifted_variants[1:]:
            # Never mix a vowelless clitic alt onto a vowel-bearing primary entry
            if not primary_is_vowelless and "vowelless_interjection" in alt_lifted.flags:
                continue
            alt_compiled = compiler(w, alt_lifted.ea_ir, tables, flags=alt_lifted.flags)
            for cand in (alt_compiled.primary, *alt_compiled.variants):
                if cand not in seen_ipas:
                    seen_ipas.add(cand)
                    merged_variants.append(cand)
            for ls in alt_lifted.lexical_sets:
                if ls not in merged_sets:
                    merged_sets.append(ls)
            merged_flags.update(alt_lifted.ambiguities)

        entries_by_word[w] = LexiconEntry(
            word=w,
            period=period,
            ipa_primary=compiled.primary,
            ipa_variants=tuple(merged_variants),
            ipa_tokens=compiled.primary_tokens,
            ea_ir=lifted.ea_ir,
            lexical_sets=tuple(merged_sets),
            flags=tuple(sorted(merged_flags)),
            source=lifted.source,
            derivation=compiled.derivation,
        )

    # Overlay authoritative curated Traditional East Anglian dialect lexis, contractions & toponyms
    for row in dialect_rows:
        compiled = compiler(row.word, row.ea_ir, tables)
        entries_by_word[row.word] = LexiconEntry(
            word=row.word,
            period=period,
            ipa_primary=compiled.primary,
            ipa_variants=compiled.variants,
            ipa_tokens=compiled.primary_tokens,
            ea_ir=row.ea_ir,
            lexical_sets=(f"dialect_{row.category}",),
            flags=(f"curated_{row.category}",),
            source=f"curated:{row.citation}",
            derivation=compiled.derivation,
        )

    return tuple(entries_by_word[w] for w in sorted(entries_by_word.keys()))


def _cmd_trace(word: str) -> int:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    w = word.lower()
    dialect_map = {r.word: r for r in tables.dialect_entries}

    if w in dialect_map:
        lifted_list = [
            (
                dialect_map[w].ea_ir,
                frozenset({f"curated_{dialect_map[w].category}"}),
                dialect_map[w].citation,
            )
        ]
    elif w in lex.records:
        raw_lifted = lift_all_variants(lex.records[w], tables)
        lifted_list = [(r.ea_ir, r.flags, r.source) for r in raw_lifted]
    else:
        print(f"Word not found in base or dialect lexicon: {word!r}", file=sys.stderr)
        return 1

    primary_ir, primary_flags, src = lifted_list[0]
    out: dict[str, object] = {
        "word": w,
        "source": src,
        "ea_ir": list(primary_ir),
        "alternate_ea_irs": [list(ir) for ir, _fl, _s in lifted_list[1:]],
    }
    for period, fn in (
        (Period.EARLY19, compile_early19),
        (Period.LATE19_EARLY20, compile_late19_early20),
    ):
        res = fn(w, primary_ir, tables, flags=primary_flags)
        all_vars: list[str] = list(res.variants)
        seen = {res.primary, *all_vars}
        for alt_ir, alt_fl, _s in lifted_list[1:]:
            if "vowelless_interjection" not in primary_flags and "vowelless_interjection" in alt_fl:
                continue
            alt_res = fn(w, alt_ir, tables, flags=alt_fl)
            for cand in (alt_res.primary, *alt_res.variants):
                if cand not in seen:
                    seen.add(cand)
                    all_vars.append(cand)
        out[period.value] = {
            "primary": res.primary,
            "variants": all_vars,
            "rules": list(res.applied_rules),
            "derivation": [
                {"rule": s.rule_id, "before": list(s.before), "after": list(s.after)}
                for s in res.derivation
            ],
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _cmd_build(out_dir: Path, limit: int | None, with_adapters: bool) -> int:
    if limit is not None and limit <= 0:
        print(f"ERROR: --limit must be a positive integer, got {limit}", file=sys.stderr)
        return 2
    tables = load_curated_tables()
    lex = load_base_lexicon()
    period_entries: dict[Period, tuple[LexiconEntry, ...]] = {}

    for period in (Period.EARLY19, Period.LATE19_EARLY20):
        entries = build_period_entries(period, lex, tables, limit=limit)
        period_entries[period] = entries

        canon_dir = out_dir / "canonical"
        write_canonical_tsv(entries, canon_dir / f"{period.value}.tsv")
        write_canonical_json(entries, canon_dir / f"{period.value}.json")
        write_canonical_jsonl(entries, canon_dir / f"{period.value}.jsonl")

        report = audit_corpus(entries, period)
        write_audit_report(report, out_dir / "audit" / f"{period.value}_audit.json")
        if report.validation_failures > 0:
            print(
                f"ERROR: {report.validation_failures} validation failures in {period.value}",
                file=sys.stderr,
            )
            return 2

        if with_adapters:
            export_neural_native(entries, period, out_dir / "adapters" / "neural_tts" / "native")
            for target in ("kokoro_gb", "kokoro_82m_gb", "piper_en_gb"):
                export_neural_projected(
                    entries, period, target, out_dir / "adapters" / "neural_tts" / target
                )
            export_coqui_vits(entries, period, out_dir / "adapters" / "coqui_vits")
            export_magpie_nemo(entries, period, out_dir / "adapters" / "magpie_nemo")
            export_mfa_dictionary(entries, period, out_dir / "adapters" / "mfa")
            export_espeak_ng(entries, period, out_dir / "adapters" / "espeak_ng")

    diff = diff_periods(period_entries[Period.EARLY19], period_entries[Period.LATE19_EARLY20])
    diff_path = out_dir / "audit" / "period_diff.json"
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    diff_path.write_text(json.dumps(diff, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Built {len(period_entries[Period.EARLY19])} entries per period into {out_dir} "
        f"(changed across periods: {diff['changed_primary']} / {diff['shared_words']} "
        f"[{diff['changed_pct']}%])"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ea-ipa",
        description="Traditional East Anglian deterministic IPA lexicon compiler & adapters",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_trace = sub.add_parser("trace", help="Show full EA-IR & rule derivation trace for a word")
    p_trace.add_argument("word", help="English or East Anglian word to trace")

    p_build = sub.add_parser("build", help="Compile period lexicons, audit reports, and adapters")
    p_build.add_argument("--out", type=Path, default=Path("dist"), help="Output directory")
    p_build.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional positive stratified word limit (e.g. 5000 for pilot build)",
    )
    p_build.add_argument(
        "--adapters",
        action="store_true",
        help="Also emit neural_tts, MFA, and eSpeak NG export adapters",
    )

    args = parser.parse_args(argv)
    if args.cmd == "trace":
        return _cmd_trace(args.word)
    if args.cmd == "build":
        return _cmd_build(args.out, args.limit, args.adapters)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
