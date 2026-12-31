"""Regression tests proving EVERY ONE of the 9 Red-Team Pass 10 findings (H1-L1) is fixed."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from ea_ipa.audit import audit_corpus, diff_periods
from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_tsv,
    write_canonical_json,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import export_espeak_ng
from ea_ipa.export.mfa import export_mfa_dictionary, read_mfa_dictionary
from ea_ipa.export.neural_tts import export_neural_native, export_neural_projected
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.rules import RulePipelineError
from ea_ipa.schema import DerivationStep, LexiconEntry, Period
from ea_ipa.tables import load_curated_tables

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _compile(word: str, period: Period) -> tuple[str, tuple[str, ...]]:
    raw = _LEX.records[word]
    lifted = lift_word(raw, _TABLES)
    fn = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    res = fn(word, lifted.ea_ir, _TABLES, flags=lifted.flags)
    return res.primary, res.variants


class TestPass10HighFixes:
    def test_h1_no_ering_kit_ng_hybrids_and_no_f_ish_fish_false_positives(self) -> None:
        # Participle -ering/-ouring must NEVER produce stressed KIT + NG_UNSTRESSED ('ˌɹɪn')
        for w in ("colouring", "splattering", "staggering"):
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert "ˌɹɪn" not in got, f"H1 participle hybrid in {w!r}: {got!r}"
            assert got.endswith("ɹən"), f"H1 {w!r} expected -ɹən, got {got!r}"
        # Non-fish '-f + -ish' adjectives must NOT inject 'ˌfɪʃ'
        for w in (
            "dwarfish",
            "oafish",
            "offish",
            "standoffish",
            "stiffish",
            "unselfish",
            "wolfish",
        ):
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert "ˌfɪʃ" not in got, f"H1 false -fish compound on {w!r}: {got!r}"
            assert got.endswith("fəʃ"), f"H1 {w!r} expected weak -fəʃ, got {got!r}"
        # standoffish keeps CLOTH [ɔː]
        got_standoffish, _ = _compile("standoffish", Period.LATE19_EARLY20)
        assert got_standoffish == "ˈstændɔːfəʃ"
        # Genuine fish compounds still keep secondary stress 'ˌfɪʃ'
        for w in ("goldfish", "codfish", "wolffish", "catfish"):
            if w in _LEX.records:
                got, _ = _compile(w, Period.LATE19_EARLY20)
                assert got.endswith("ˌfɪʃ"), f"H1 genuine fish {w!r} lost stress: {got!r}"

    def test_h2_phantom_weak_suffix_stress_and_ism_ship_cleanup(self) -> None:
        expected_late = {
            # ipa_dict -ies plurals with ("ɪ", 2)
            "embassies": "ˈɛmbəsəz",
            "epiphanies": "əˈpɪfənəz",
            "miseries": "ˈmɪzəɹəz",
            "refineries": "ɹəˈfɒɪnəɹəz",
            "commentaries": "ˈkɑməntɹəz",
            "halfpennies": "ˈhaːfpənəz",
            "granddaddies": "ˈɡɹændədəz",
            "soliloquies": "səˈlɪləkwəz",
            # weak -ice(s)/-ises, -ited/-iting/-iter/-ite, -ed/-edly, -ine(s), -ic(s)
            "metropolises": "məˈtɹɑˀpələsəz",
            "chrysalises": "ˈkɹɪsələsəz",
            "precipice": "ˈpɹɛsəˀpəs",
            "precipices": "ˈpɹɛsəˀpəsəz",
            "benefited": "ˈbɛnəfəʔəd",
            "benefiting": "ˈbɛnəfəʔən",
            "counterfeited": "ˈkɛʉntəfəʔəd",
            "counterfeiting": "ˈkɛʉntəfəʔən",
            "counterfeiter": "ˈkɛʉntəfəʔə",
            "composites": "ˈkɑmpəsəʔs",
            "hypocrite": "ˈhɪˀpəkɹəʔ",
            "consummated": "kənˈsʌmeːʔəd",
            "determinedly": "dəˈtɜːmənədlə",
            "lightheartedly": "ˈlɒɪʔhaːʔədlə",
            "shamefacedly": "ˈʃeːmfeːsədlə",
            "unprecedentedly": "ʌnpɹəˈsɛdəntədlə",
            "wholeheartedly": "ˈhʊlhaːʔədlə",
            "adrenaline": "əˈdɹɛnələn",
            "masculine": "ˈmæskələn",
            "heroine": "ˈhɛɹʊuən",
            "peregrine": "ˈpɛɹəɡɹən",
            "heretic": "ˈhɛɹəʔəˀk",
            "bishopric": "ˈbɪʃəpɹəˀk",
            "politic": "ˈpɑləʔəˀk",
            # -ism(s) across BOTH britfone and ipa_dict
            "socialism": "ˈsʊuʃələzəm",
            "capitalism": "ˈkæˀpəʔələzəm",
            "organism": "ˈɔːɡənəzəm",
            "organisms": "ˈɔːɡənəzəmz",
            "optimism": "ˈɑˀptəməzəm",
            "pessimism": "ˈpɛsəməzəm",
            "communism": "ˈkɑmənəzəm",
            # Abstract -ship(s) across BOTH britfone and ipa_dict
            "authorship": "ˈɔːθəʃəˀp",
            "leadership": "ˈlɪidəʃəˀp",
            "membership": "ˈmɛmbəʃəˀp",
            "ownership": "ˈʌʊnəʃəˀp",
            "citizenship": "ˈsɪʔəzənʃəˀp",
            "apprenticeship": "əˈpɹɛntəsʃəˀp",
            "championship": "ˈtʃæmpɪənʃəˀp",
            # Genuine vessel -ship(s) compounds stay stressed 'ˌʃɪˀp(s)'
            "warship": "ˈwɔːˌʃɪˀp",
            "airship": "ˈɛəˌʃɪˀp",
            "steamship": "ˈstɪimˌʃɪˀp",
            "steamships": "ˈstɪimˌʃɪˀps",
            "spaceship": "ˈspeːsˌʃɪˀp",
            "flagship": "ˈflæɡˌʃɪˀp",
            "battleship": "ˈbæʔəlˌʃɪˀp",
            "gunship": "ˈɡʌnˌʃɪˀp",
            "longship": "ˈlɔːŋˌʃɪˀp",
            "troopship": "ˈtɹʉːˀpˌʃɪˀp",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H2 {w!r}: got {got!r}, expected {exp!r}"

    def test_h3_rule_w_loss_boundary_safety(self) -> None:
        adversarial = [
            ("B", "COMMA", "W_DROP", "TRAP", "STRESS1", "FOOT", "T"),
            ("D", "COMMA", "STRESS1", "W_DROP", "FOOT", "D"),
            ("STRESS1", "B", "NURSE_CHK", "W_DROP", "TRAP", "T"),
            ("STRESS1", "B", "TRAP", "STRESS2", "W_DROP", "TRAP", "T"),
            ("B", "FOOT", "W_DROP", "COMMA", "STRESS1", "KIT", "T"),
            ("B", "COMMA", "W_DROP", "COMMA", "T", "STRESS1", "FOOT", "T"),
        ]
        for period, fn in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            for seq in adversarial:
                res = fn("synthw", seq, _TABLES)
                assert validate_ipa(res.primary, period).valid, (
                    f"H3 {period.value} {seq} -> {res.primary!r}"
                )

    def test_h3_rule_w_loss_fuzz_valid_with_w(self) -> None:
        rng = random.Random(20260410)
        vowels = ("TRAP", "DRESS", "KIT", "LOT", "STRUT", "FOOT", "SHORT_U", "NURSE_CHK", "COMMA")
        cons = ("B", "D", "T", "K", "P", "N", "M", "L", "S", "F", "R")
        tested = 0
        for _ in range(5000):
            length = rng.randint(4, 9)
            seq: list[str] = []
            for _j in range(length):
                r = rng.random()
                if r < 0.25:
                    seq.append("W_DROP")
                elif r < 0.55:
                    seq.append(rng.choice(vowels))
                elif r < 0.85:
                    seq.append(rng.choice(cons))
                else:
                    seq.append(rng.choice(("STRESS1", "STRESS2", "SYL", "R_CODA")))
            if "W_DROP" not in seq:
                continue
            as_w = tuple("W" if t == "W_DROP" else t for t in seq)
            try:
                base_res = compile_late19_early20("fuzzw", as_w, _TABLES)
            except (ValueError, RulePipelineError):
                continue
            if not validate_ipa(base_res.primary, Period.LATE19_EARLY20).valid:
                continue
            tested += 1
            for period, fn in (
                (Period.EARLY19, compile_early19),
                (Period.LATE19_EARLY20, compile_late19_early20),
            ):
                res = fn("fuzzw", tuple(seq), _TABLES)
                assert validate_ipa(res.primary, period).valid, (
                    f"H3 fuzz crash {period.value} {seq} -> {res.primary!r}"
                )
        assert tested >= 50

    def test_h4_marrowbones_preserves_short_u_compound_head(self) -> None:
        got, _ = _compile("marrowbones", Period.LATE19_EARLY20)
        assert got == "ˈmæɹəˌbʊnz", f"H4 marrowbones got {got!r}"
        # Right-compounded unstressed -ow stems still reduce the first -ow to [ə]
        for w, prefix in (("pillowcase", "ˈpɪlə"), ("arrowhead", "ˈæɹə"), ("marrowbone", "ˈmæɹə")):
            if w in _LEX.records:
                g, _ = _compile(w, Period.LATE19_EARLY20)
                assert g.startswith(prefix), f"H4 {w!r}: got {g!r}"

    def test_h5_compound_and_onset_boundaries(self) -> None:
        expected_late = {
            "restringing": "ɹəˈstɹɪŋən",
            "postcard": "ˈpʊsˌkaːd",
            "postcards": "ˈpʊsˌkaːdz",
            "posterior": "pɑˈstɪəɹɪə",
            "posteriorly": "pɑˈstɪəɹɪələ",
            "posteriors": "pɑˈstɪəɹɪəz",
            "posterity": "pɑˈstɛɹəʔə",
            "postillion": "pʊuˈstɪlɪən",
            "gastrectomy": "ɡaːˈstɹɛˀktəmə",
            "gastritis": "ɡaːˈstɹɒɪʔəs",
            "gastronomy": "ɡæˈstɹɑnəmə",
            "gastrostomy": "ɡæˈstɹɑstəmə",
            "gasworks": "ˈɡæsˌwɐˀks",
            "bedridden": "ˈbɛdˌɹɪdn̩",
            "breadwinner": "ˈbɹɛdˌwɪnə",
            "breadwinners": "ˈbɹɛdˌwɪnəz",
            "saucepan": "ˈsɔːsˌpæn",
            "eastenders": "ˈɪistˌɛndəz",
            "nitwit": "ˈnɪʔˌwɪʔ",
            "nitwits": "ˈnɪʔˌwɪʔs",
            "transcontinental": "tɹænsˌkɑntəˈnɛntəl",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H5 {w!r}: got {got!r}, expected {exp!r}"


class TestPass10MediumAndLowFixes:
    def test_m1_validator_checked_a_and_foot_initial_glottal_guards(self) -> None:
        for period in (Period.EARLY19, Period.LATE19_EARLY20):
            assert not validate_ipa("ˈbɐhæʔ", period).valid
            assert not validate_ipa("ˈbɐjæʔ", period).valid
            # Early-19th curvature -> ˈkɐwətʃə stays valid (w is a legal closer)
            assert validate_ipa("ˈkɐwətʃə", period).valid
        for bad in ("əʔˈæˀk", "əˀpˈɪə", "əˀkˈʌm", "əˀtˈæˀk"):
            res = validate_ipa(bad, Period.LATE19_EARLY20)
            assert not res.valid, f"M1 expected invalid foot-initial glottal: {bad!r}"

    def test_m2_near_compounds_and_boer_cure_thought(self) -> None:
        got_boer, _ = _compile("boer", Period.LATE19_EARLY20)
        assert got_boer == "bɔː", f"M2 boer got {got_boer!r}"
        for w, exp_var in (
            ("greybeard", "ˈɡɹæɪbɛːd"),
            ("wheatear", "ˈwɪiʔˌɛː"),
            ("wheatears", "ˈwɪiʔˌɛːz"),
            ("cashmere", "ˈkæʃmɛː"),
        ):
            _, variants = _compile(w, Period.LATE19_EARLY20)
            assert exp_var in variants, (
                f"M2 {w!r} missing merged NEAR variant {exp_var!r}: {variants}"
            )

    def test_m3_l1_unified_entry_hygiene_and_reader_hardening(self, tmp_path: Path) -> None:
        bad_ir_entry = LexiconEntry(
            word="cat",
            period=Period.LATE19_EARLY20,
            ipa_primary="kæʔ",
            ea_ir=("K", "BOGUS_IR"),
            source="test",
        )
        bad_tok_entry = LexiconEntry(
            word="cat",
            period=Period.LATE19_EARLY20,
            ipa_primary="kæʔ",
            ipa_tokens=("d", "ɑ", "ɡ"),
            source="test",
        )
        bad_meta_entry = LexiconEntry(
            word="cat",
            period=Period.LATE19_EARLY20,
            ipa_primary="kæʔ",
            source="brit\x00fone",
            derivation=(DerivationStep("R01", ("K",), ("K",), "ok"),),
        )
        bad_deriv_entry = LexiconEntry(
            word="cat",
            period=Period.LATE19_EARLY20,
            ipa_primary="kæʔ",
            source="test",
            derivation=(DerivationStep("R01", ("K",), ("K",), "bad\x1fnote"),),
        )
        for bad in (bad_ir_entry, bad_tok_entry, bad_meta_entry, bad_deriv_entry):
            with pytest.raises(ValueError):
                write_canonical_tsv([bad], tmp_path / "c.tsv")
            with pytest.raises(ValueError):
                export_mfa_dictionary([bad], Period.LATE19_EARLY20, tmp_path / "mfa")
            with pytest.raises(ValueError):
                export_espeak_ng([bad], Period.LATE19_EARLY20, tmp_path / "espeak")
            with pytest.raises(ValueError):
                export_neural_native([bad], Period.LATE19_EARLY20, tmp_path / "nat")
            with pytest.raises(ValueError):
                export_neural_projected([bad], Period.LATE19_EARLY20, "kokoro_gb", tmp_path / "prj")
            with pytest.raises(ValueError):
                audit_corpus([bad], Period.LATE19_EARLY20)
            with pytest.raises(ValueError):
                diff_periods([], [bad])

        # JSON entry_count mismatch
        good = LexiconEntry(
            word="cat", period=Period.LATE19_EARLY20, ipa_primary="kæʔ", source="test"
        )
        jp = tmp_path / "lex.json"
        write_canonical_json([good], jp)
        raw_j = json.loads(jp.read_text(encoding="utf-8"))
        raw_j["entry_count"] = 999
        jp.write_text(json.dumps(raw_j), encoding="utf-8")
        with pytest.raises(ValueError, match="entry_count mismatch"):
            read_canonical_json(jp)

        # TSV empty '||' variant slot & duplicate variant
        tp_empty = tmp_path / "empty_var.tsv"
        tp_empty.write_text(
            "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
            "cat\tkæʔ\tkæʔ||kæt\ttea_late19_early20\tTRAP\t\ttest\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Empty variant slot"):
            read_canonical_tsv(tp_empty)

        tp_dup = tmp_path / "dup_var.tsv"
        tp_dup.write_text(
            "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
            "cat\tkæʔ\tkæt|kæt\ttea_late19_early20\tTRAP\t\ttest\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Duplicate variant"):
            read_canonical_tsv(tp_dup)

        # MFA reader: extra tab / control char, prosody-only line, non-prevocalic [ɹ]
        mfa_tab = tmp_path / "tab.dict"
        mfa_tab.write_text("cat\tk æ ʔ\textra\n", encoding="utf-8")
        with pytest.raises(ValueError, match="control character or extra tab"):
            read_mfa_dictionary(mfa_tab, period=Period.LATE19_EARLY20)

        mfa_pros = tmp_path / "pros.dict"
        mfa_pros.write_text("cat\tˈ\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Prosody-only"):
            read_mfa_dictionary(mfa_pros, period=Period.LATE19_EARLY20)

        mfa_rhot = tmp_path / "rhot.dict"
        mfa_rhot.write_text("cat\tk æ ɹ\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Non-prevocalic"):
            read_mfa_dictionary(mfa_rhot, period=Period.LATE19_EARLY20)
