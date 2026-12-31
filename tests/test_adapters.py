"""Tier 3 Fuzzer & Unit Tests: Canonical writers, neural TTS, MFA, eSpeak NG, audit & CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ea_ipa.audit import audit_corpus, diff_periods, write_audit_report
from ea_ipa.cli import build_period_entries
from ea_ipa.cli import main as cli_main
from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_jsonl,
    read_canonical_tsv,
    write_canonical_json,
    write_canonical_jsonl,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import (
    espeak_to_ipa_tokens,
    export_espeak_ng,
    ipa_to_espeak_phonemes,
)
from ea_ipa.export.mfa import export_mfa_dictionary, read_mfa_dictionary
from ea_ipa.export.neural_tts import (
    build_phoneme_id_map,
    export_neural_native,
    export_neural_projected,
)
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import tokenize_ipa
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import load_curated_tables, load_gold_benchmarks

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _gold_entries(period: Period) -> tuple[LexiconEntry, ...]:
    compiler = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    out: list[LexiconEntry] = []
    for rec in load_gold_benchmarks(period):
        res = compiler(rec.word, rec.ea_ir, _TABLES)
        out.append(
            LexiconEntry(
                word=rec.word,
                period=period,
                ipa_primary=res.primary,
                ipa_variants=res.variants,
                ipa_tokens=res.primary_tokens,
                ea_ir=rec.ea_ir,
                lexical_sets=rec.feature_tags,
                flags=(),
                source=rec.citation,
                derivation=res.derivation,
            )
        )
    return tuple(out)


class TestCanonicalWritersAndRoundTrip:
    @pytest.mark.parametrize("period", [Period.EARLY19, Period.LATE19_EARLY20])
    def test_tsv_json_jsonl_roundtrip(self, period: Period, tmp_path: Path) -> None:
        entries = _gold_entries(period)

        tsv_path = tmp_path / f"{period.value}.tsv"
        json_path = tmp_path / f"{period.value}.json"
        jsonl_path = tmp_path / f"{period.value}.jsonl"

        assert write_canonical_tsv(entries, tsv_path) == len(entries)
        assert write_canonical_json(entries, json_path, include_derivation=True) == len(entries)
        assert write_canonical_jsonl(entries, jsonl_path, include_derivation=True) == len(entries)

        rt_tsv = read_canonical_tsv(tsv_path)
        rt_json = read_canonical_json(json_path)
        rt_jsonl = read_canonical_jsonl(jsonl_path)

        assert len(rt_tsv) == len(entries)
        assert len(rt_json) == len(entries)
        assert len(rt_jsonl) == len(entries)

        expected = sorted(entries, key=lambda e: e.word)
        for orig, a, b, c in zip(expected, rt_tsv, rt_json, rt_jsonl, strict=True):
            assert (a.word, a.ipa_primary, a.ipa_variants, a.period) == (
                orig.word,
                orig.ipa_primary,
                orig.ipa_variants,
                orig.period,
            )
            assert b == orig
            assert c == orig

    def test_refuses_to_mix_periods_in_single_output(self, tmp_path: Path) -> None:
        mixed = (_gold_entries(Period.EARLY19)[0], _gold_entries(Period.LATE19_EARLY20)[0])
        with pytest.raises(ValueError, match="Refusing to mix periods"):
            write_canonical_tsv(mixed, tmp_path / "bad.tsv")
        with pytest.raises(ValueError, match="Refusing to mix periods"):
            write_canonical_json(mixed, tmp_path / "bad.json")
        with pytest.raises(ValueError, match="Refusing to mix periods"):
            write_canonical_jsonl(mixed, tmp_path / "bad.jsonl")

    def test_tsv_rejects_injection_control_chars(self, tmp_path: Path) -> None:
        bad = (
            LexiconEntry(
                word="bad\tword",
                period=Period.EARLY19,
                ipa_primary="bæd",
            ),
        )
        with pytest.raises(ValueError, match="Illegal control character"):
            write_canonical_tsv(bad, tmp_path / "inject.tsv")


class TestModernSpeechExportAdapters:
    @pytest.mark.parametrize("period", [Period.EARLY19, Period.LATE19_EARLY20])
    def test_neural_tts_native_and_projected_adapters(
        self, period: Period, tmp_path: Path
    ) -> None:
        entries = _gold_entries(period)

        lex_path, map_path = export_neural_native(entries, period, tmp_path / "native")
        id_map: dict[str, int] = json.loads(map_path.read_text(encoding="utf-8"))
        inv_map = {v: k for k, v in id_map.items()}
        lex_data = json.loads(lex_path.read_text(encoding="utf-8"))
        assert id_map == build_phoneme_id_map(period)
        assert lex_data["entry_count"] == len(entries)

        # Decode every word's integer token IDs back to exact canonical IPA (zero loss!)
        for e in entries:
            rec = lex_data["lexicon"][e.word]
            decoded = "".join(inv_map[i] for i in rec["token_ids"])
            assert decoded == e.ipa_primary

        # Stock projection targets + quantified loss report
        for target in ("kokoro_gb", "piper_en_gb"):
            p_lex, p_rep, report = export_neural_projected(
                entries, period, target, tmp_path / target
            )
            assert p_lex.is_file() and p_rep.is_file()
            assert report.total_entries == len(entries)
            assert report.modified_entries > 0
            assert sum(report.token_collapses.values()) >= report.modified_entries

    @pytest.mark.parametrize("period", [Period.EARLY19, Period.LATE19_EARLY20])
    def test_mfa_export_and_roundtrip(self, period: Period, tmp_path: Path) -> None:
        entries = _gold_entries(period)
        dict_path, phones_path = export_mfa_dictionary(entries, period, tmp_path / "mfa")
        parsed = read_mfa_dictionary(dict_path)
        manifest_phones = set(phones_path.read_text(encoding="utf-8").splitlines())

        assert len(parsed) == len(entries)
        for phones_list in parsed.values():
            for phones in phones_list:
                for p in phones:
                    assert p in manifest_phones

    @pytest.mark.parametrize("period", [Period.EARLY19, Period.LATE19_EARLY20])
    def test_espeak_ng_export_and_bijective_roundtrip(
        self, period: Period, tmp_path: Path
    ) -> None:
        entries = _gold_entries(period)
        list_path, spec_path = export_espeak_ng(entries, period, tmp_path / "espeak")
        assert list_path.is_file() and spec_path.is_file()

        for e in entries:
            codes = ipa_to_espeak_phonemes(e.ipa_primary, period)
            back = espeak_to_ipa_tokens(codes)
            orig_no_dots = tuple(t for t in tokenize_ipa(e.ipa_primary, period) if t != ".")
            assert back == orig_no_dots


class TestAuditDiffAndCLI:
    def test_audit_diff_and_pilot_cli_build(self, tmp_path: Path) -> None:
        early = build_period_entries(Period.EARLY19, _LEX, _TABLES, limit=250)
        late = build_period_entries(Period.LATE19_EARLY20, _LEX, _TABLES, limit=250)

        rep_e = audit_corpus(early, Period.EARLY19, sample_size=50)
        rep_l = audit_corpus(late, Period.LATE19_EARLY20, sample_size=50)
        assert rep_e.validation_failures == 0
        assert rep_l.validation_failures == 0
        assert len(rep_e.stratified_sample) == 50

        write_audit_report(rep_e, tmp_path / "early_audit.json")
        assert (tmp_path / "early_audit.json").is_file()

        diff = diff_periods(early, late)
        assert diff["shared_words"] == len(early)
        assert diff["changed_primary"] > 0
        assert "glottalization" in diff["delta_reasons"]

        # End-to-end CLI subcommands
        assert cli_main(["trace", "village"]) == 0
        assert cli_main(["trace", "nonexistent_zzzz_word"]) == 1
        rc = cli_main(
            ["build", "--out", str(tmp_path / "out"), "--limit", "100", "--adapters"]
        )
        assert rc == 0
        assert (tmp_path / "out" / "canonical" / "tea_early19.tsv").is_file()
        assert (tmp_path / "out" / "canonical" / "tea_late19_early20.tsv").is_file()
        assert (tmp_path / "out" / "audit" / "period_diff.json").is_file()
