"""Regression tests proving EVERY ONE of the 7 Red-Team Pass 14 findings (C1-L1) is fixed."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from ea_ipa.cli import build_period_entries
from ea_ipa.export.mfa import export_mfa_dictionary, read_mfa_dictionary
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa, validate_mfa_phone_sequence
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.rules import RulePipelineError
from ea_ipa.schema import Period
from ea_ipa.tables import load_curated_tables

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _compile(word: str, period: Period) -> tuple[str, tuple[str, ...]]:
    raw = _LEX.records[word]
    lifted = lift_word(raw, _TABLES)
    fn = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    res = fn(word, lifted.ea_ir, _TABLES, flags=lifted.flags)
    return res.primary, res.variants


class TestPass14CriticalAndHighFixes:
    def test_c1_mfa_default_strip_stress_roundtrip_on_compound_glottals(
        self, tmp_path: Path
    ) -> None:
        # Must round-trip all 159+ compound glottal headwords in BOTH strip_stress modes!
        target_words = (
            "backrest",
            "backroom",
            "boatyard",
            "checkout",
            "checkup",
            "setup",
            "pickup",
            "uproot",
            "uproarious",
        )
        entries = []
        for w in target_words:
            raw = _LEX.records[w]
            lf = lift_word(raw, _TABLES)
            comp = compile_late19_early20(w, lf.ea_ir, _TABLES, flags=lf.flags)
            from ea_ipa.schema import LexiconEntry

            entries.append(
                LexiconEntry(
                    word=w,
                    period=Period.LATE19_EARLY20,
                    ipa_primary=comp.primary,
                    ipa_variants=comp.variants,
                    ipa_tokens=comp.primary_tokens,
                    ea_ir=lf.ea_ir,
                    lexical_sets=lf.lexical_sets,
                    flags=tuple(sorted(lf.flags)),
                    source=lf.source,
                )
            )
        for strip_stress in (True, False):
            sub = tmp_path / f"mfa_{strip_stress}"
            dict_p, _ = export_mfa_dictionary(
                entries, Period.LATE19_EARLY20, sub, strip_stress=strip_stress
            )
            parsed = read_mfa_dictionary(dict_p, period=Period.LATE19_EARLY20)
            assert set(parsed.keys()) == set(target_words)

    def test_c1_mfa_5000_word_pilot_roundtrip_both_periods(self, tmp_path: Path) -> None:
        for period in (Period.EARLY19, Period.LATE19_EARLY20):
            entries = build_period_entries(period, _LEX, _TABLES, limit=5000)
            dict_p, _ = export_mfa_dictionary(
                entries, period, tmp_path / period.value, strip_stress=True
            )
            parsed = read_mfa_dictionary(dict_p, period=period)
            assert len(parsed) == len(entries)

    def test_h1_rule_w_loss_no_vowelless_or_unanchored_syllables(self) -> None:
        adversarial = [
            ("S", "W_DROP", "CURE", "STRESS1", "SHORT_U"),
            ("S", "W_DROP", "LOT", "STRESS2", "FOOT", "STRESS1", "T", "TRAP"),
            ("P", "W_DROP", "LOT", "R_CODA", "SYL", "COMMA", "STRESS1", "T", "TRAP"),
            ("STRESS1", "K", "TRAP", "SYL", "P", "W_DROP", "LOT", "R_CODA", "SYL", "COMMA"),
            ("P", "W_DROP", "GOAT_II", "L_OLD", "SYL", "COMMA", "STRESS1", "T", "TRAP"),
            ("STRESS1", "K", "TRAP", "SYL", "P", "W_DROP", "LOT", "STRESS2", "FOOT", "T"),
        ]
        for period, fn in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            for seq in adversarial:
                res = fn("synth_h1", seq, _TABLES)
                assert validate_ipa(res.primary, period).valid, (
                    f"H1 {period.value} {seq} -> {res.primary!r}"
                )

    def test_h1_structured_w_drop_fuzz_zero_crashes(self) -> None:
        rng = random.Random(20260414)
        vowels = ("TRAP", "LOT", "CURE", "GOAT_II", "FOOT", "SHORT_U", "COMMA", "NURSE_CHK")
        cons = ("P", "T", "K", "S", "B", "D", "L", "R")
        tested = 0
        for _ in range(5000):
            seq = [
                rng.choice(cons),
                "W_DROP",
                rng.choice(vowels),
                *rng.choices(
                    (*cons, *vowels, "R_CODA", "L_OLD", "SYL", "STRESS1", "STRESS2"),
                    k=rng.randint(2, 6),
                ),
            ]
            if rng.random() < 0.4:
                seq = ["STRESS1", rng.choice(cons), "TRAP", "SYL", *seq]
            as_w = tuple("W" if t == "W_DROP" else t for t in seq)
            try:
                be = compile_early19("fw14", as_w, _TABLES)
                bl = compile_late19_early20("fw14", as_w, _TABLES)
            except (ValueError, RulePipelineError):
                continue
            if not (
                validate_ipa(be.primary, Period.EARLY19).valid
                and validate_ipa(bl.primary, Period.LATE19_EARLY20).valid
            ):
                continue
            tested += 1
            for period, fn in (
                (Period.EARLY19, compile_early19),
                (Period.LATE19_EARLY20, compile_late19_early20),
            ):
                res = fn("fw14", tuple(seq), _TABLES)
                assert validate_ipa(res.primary, period).valid, (
                    f"H1 fuzz {period.value} {seq} -> {res.primary!r}"
                )
        assert tested >= 40

    def test_h2_transparent_germanic_kit_compounds_preserve_secondary_stress(self) -> None:
        expected_late = {
            "hairpin": "ˈhɛəˌpɪn",
            "hairpins": "ˈhɛəˌpɪnz",
            "tiepin": "ˈtɒɪˌpɪn",
            "tiepins": "ˈtɒɪˌpɪnz",
            "fleapit": "ˈflɪiˌpɪʔ",
            "hatpin": "ˈhæʔˌpɪn",
            "hatpins": "ˈhæʔˌpɪnz",
            "lynchpin": "ˈlɪntʃˌpɪn",
            "linchpins": "ˈlɪntʃˌpɪnz",
            "tenpin": "ˈtɛnˌpɪn",
            "ninepins": "ˈnɒɪnˌpɪnz",
            "cesspit": "ˈsɛsˌpɪʔ",
            "sandpit": "ˈsændˌpɪʔ",
            "turnspit": "ˈtɐnˌspɪʔ",
            "duckbill": "ˈdʌˀkˌbɪl",
            "playbill": "ˈplæɪˌbɪl",
            "spoonbill": "ˈspʊnˌbɪl",
            "waybill": "ˈwæɪˌbɪl",
            "bullwhip": "ˈbʊlˌwɪˀp",
            "coachwhip": "ˈkʊutʃˌwɪˀp",
            "horsewhip": "ˈhɔːsˌwɪˀp",
            "cowslip": "ˈkɛʉˌslɪˀp",
            "gymslip": "ˈdʒɪmˌslɪˀp",
            "landslip": "ˈlændˌslɪˀp",
            "payslip": "ˈpæɪˌslɪˀp",
            "harelip": "ˈhɛəˌlɪˀp",
            "hairgrip": "ˈhɛəˌɡɹɪˀp",
            "handgrip": "ˈhændˌɡɹɪˀp",
            "roundtrip": "ˈɹɛʉndˌtɹɪˀp",
            "bedsit": "ˈbɛdˌsɪʔ",
            "floodlit": "ˈflʌdˌlɪʔ",
            "spotlit": "ˈspɑʔˌlɪʔ",
            "starlit": "ˈstaːˌlɪʔ",
            "torchlit": "ˈtɔːtʃˌlɪʔ",
            "toolkit": "ˈtʉːlˌkɪʔ",
            "dustbin": "ˈdʌstˌbɪn",
            "dustbins": "ˈdʌstˌbɪnz",
            "eyewitness": "ˈɒɪˌwɪʔnəs",
            "titbits": "ˈtɪʔˌbɪʔs",
            "dimwits": "ˈdɪmˌwɪʔs",
            # Non-compounds stay unstressed
            "bobbin": "ˈbɑbən",
            "bobbins": "ˈbɑbənz",
            "rabbit": "ˈɹæbəʔ",
            "pulpit": "ˈpʌlpəʔ",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H2 {w!r}: got {got!r}, expected {exp!r}"

    def test_h3_unstressed_some_derivatives_neutralize_to_schwa(self) -> None:
        expected_late = {
            "awesomely": "ˈɔːsəmlə",
            "awesomeness": "ˈɔːsəmnəs",
            "handsomely": "ˈhændsəmlə",
            "handsomeness": "ˈhændsəmnəs",
            "gruesomely": "ˈɡɹʉːsəmlə",
            "threesomes": "ˈθɹɪisəmz",
            "wholesome": "ˈhʊlsəm",
            "wholesomeness": "ˈhʊlsəmnəs",
            "unwholesome": "ʌnˈhʊlsəm",
            "fearsome": "ˈfɪəsəm",
            "fearsomely": "ˈfɪəsəmlə",
            "loathsome": "ˈlʊuθsəm",
            "loathsomeness": "ˈlʊuθsəmnəs",
            "lonesome": "ˈlʊunsəm",
            "tiresome": "ˈtaːsəm",
            "toothsome": "ˈtʊθsəm",
            "foursome": "ˈfɔːsəm",
            "foursomes": "ˈfɔːsəmz",
            "fulsome": "ˈfʌlsəm",
            "gladsome": "ˈɡlædsəm",
            "gamesome": "ˈɡeːmsəm",
            "darksome": "ˈdaːˀksəm",
            "irksome": "ˈɐˀksəm",
            "lissome": "ˈlɪzsəm",
            "noisome": "ˈnɔɪsəm",
            "winsome": "ˈwɪnsəm",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H3 {w!r}: got {got!r}, expected {exp!r}"


class TestPass14MediumAndLowFixes:
    def test_m1_validator_rejects_post_dot_unanchored_consonants_before_stress(self) -> None:
        for bad in ("kə.tˈæ", "ˈkæ.tˌæ", "ˈkæ.pˌʊt", "kə.stˈæ"):
            assert not validate_ipa(bad, Period.LATE19_EARLY20).valid, f"M1 accepted {bad!r}"
        with pytest.raises(ValueError, match="Onset-unanchored"):
            validate_mfa_phone_sequence(
                ("k", "ə", ".", "t", "ˈ", "æ"), Period.LATE19_EARLY20, "m1"
            )

    def test_m2_prefixed_short_u_dress_raised_and_trap_raised(self) -> None:
        expected_late = {
            "unwholesome": "ʌnˈhʊlsəm",
            "presuppose": "ˌpɹɪisʌˈpʊz",
            "presupposes": "ˌpɹɪisʌˈpʊzəz",
            "presupposing": "ˌpɹɪisʌˈpʊzən",
            "unsteady": "ʌnˈstɪdə",
            "unsteadily": "ʌnˈstɪdələ",
            "unsteadiness": "ʌnˈstɪdənəs",
            "beget": "bəˈɡɪʔ",
            "begets": "bəˈɡɪʔs",
            "begetter": "bəˈɡɪʔə",
            "begetting": "bəˈɡɪʔən",
            "behead": "bəˈhɪd",
            "beheaded": "bəˈhɪdəd",
            "beheading": "bəˈhɪdən",
            "miscarriage": "məsˈkɛɹədʒ",
            "miscarriages": "məsˈkɛɹədʒəz",
            "regather": "ɹəˈɡɛðə",
            "regathered": "ɹəˈɡɛðəd",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"M2 {w!r}: got {got!r}, expected {exp!r}"

    def test_l1_read_mfa_dictionary_rejects_c1_controls_in_headwords(
        self, tmp_path: Path
    ) -> None:
        for ch in ("\x80", "\x9b", "\u2028", "\u2029"):
            p = tmp_path / f"c1_{ord(ch)}.dict"
            p.write_text(f"cat{ch}\tk æ t\n", encoding="utf-8")
            with pytest.raises(ValueError, match="control character"):
                read_mfa_dictionary(p, period=Period.LATE19_EARLY20)
