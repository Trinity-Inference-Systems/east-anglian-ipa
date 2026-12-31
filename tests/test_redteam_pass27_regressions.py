"""Regression tests for all 6 Red-Team Pass 27 findings (P27-H1, M1..M4, L1)."""

from __future__ import annotations

import pytest

from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon, tokenize_raw_uk_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# P27-H1: Hyphenated vowel-letter glide onsets (-u*/-eu* -> Y, -one* -> W) & linking R
# ---------------------------------------------------------------------------
def test_p27_h1_hyphenated_glide_and_linking_r_onsets(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("over-use", "ˌəʊvəɹjˈuːz", "ˌʊuwəˈɹʉːz", "ˌʊuvəˈɹʉːz"),
        ("under-use", "ˌʌndəɹjˈuːz", "ˌʌndəˈɹʉːz", "ˌʌndəˈɹʉːz"),
        ("bar-unit", "bˈɑːɹjˌuːnɪt", "ˈbaːˌɹʉːnət", "ˈbaːˌɹʉːnəʔ"),
        ("over-eat", "ˌəʊvəɹˈiːt", "ˌʊuwəˈɹɪit", "ˌʊuvəˈɹɪiʔ"),
        ("re-use", "ɹˌiːjˈuːz", "ˌɹɪiˈjʉːz", "ˌɹɪiˈjʉːz"),
        ("multi-user", "mˌʌltɪjˈuːzə", "ˌmʌltəˈjʉːzə", "ˌmʌltəˈjʉːzə"),
        ("non-union", "nˌɒnjˈuːnjən", "ˌnɑnˈʉːnjən", "ˌnɑnˈʉːnjən"),
        ("sub-unit", "sˈʌbjˌuːnɪt", "ˈsʌbˌʉːnət", "ˈsʌbˌʉːnəʔ"),
        ("no-one", "nˈəʊwˌʌn", "ˈnʊuˌwʌn", "ˈnʊuˌwʌn"),
        ("one-on-one", "wˈʌnɒnwˌʌn", "ˈwʌnɑnˌwʌn", "ˈwʌnɑnˌwʌn"),
        ("re-fuel", "ɹˌiːfjˈuːəl", "ˌɹɪiˈfʉːəl", "ˌɹɪiˈfɜːl"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P27-M1: Unstressed -ee HAPPY schwa on yankee, milwaukee, ayscoughfee
# ---------------------------------------------------------------------------
def test_p27_m1_unstressed_ee_happy_schwa(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "yankee": ("ˈjæŋkə", "ˈjæŋkə"),
        "milwaukee": ("məlˈwɔːkə", "məlˈwɔːˀkə"),
        "ayscoughfee": ("ˈæskəfə", "ˈæskəfə"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P27-M2: Non-NEAR Greek hiatus diarrhoeal & podiatry (no NEAR, no R_CODA, no [ɛː])
# ---------------------------------------------------------------------------
def test_p27_m2_diarrhoeal_and_podiatry_non_near(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "diarrhoeal": "ˌdaːˈɹɪəl",
        "podiatry": "ˌpʊuˈdɪətɹə",
    }
    for word, exp_l19 in expected.items():
        lr = lift_word(records[word], tables)
        assert "NEAR" not in lr.ea_ir, f"{word} lifted to NEAR: {lr.ea_ir}"
        assert "R_CODA" not in lr.ea_ir, f"{word} got bogus R_CODA: {lr.ea_ir}"
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c2.primary == exp_l19, f"{word}: {c2.primary!r} != {exp_l19!r}"
        assert c2.variants == (), f"{word} leaked variants: {c2.variants!r}"


# ---------------------------------------------------------------------------
# P27-M3: Transparent compounds lukewarm, muckraker, muckraking, jurisprudence
# ---------------------------------------------------------------------------
def test_p27_m3_lukewarm_muckraker_jurisprudence_boundaries(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "lukewarm": ("ˈlʉːkˌwɔːm", "ˈlʉːˀkˌwɔːm"),
        "muckraker": ("ˈmʌkˌɹeːkə", "ˈmʌˀkˌɹeːˀkə"),
        "muckraking": ("ˈmʌkˌɹeːkən", "ˈmʌˀkˌɹeːˀkən"),
        "jurisprudence": ("ˈdʒɜːɹəsˌpɹʉːdəns", "ˈdʒɜːɹəsˌpɹʉːdəns"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P27-M4: Phrasal-particle branch never strands non-rhotic R in coda (*coverup*)
# ---------------------------------------------------------------------------
def test_p27_m4_coverup_and_r_final_phrasal_stems_keep_r_in_onset(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    lr = lift_word(records["coverup"], tables)
    c1 = compile_early19("coverup", lr.ea_ir, tables, flags=lr.flags)
    c2 = compile_late19_early20("coverup", lr.ea_ir, tables, flags=lr.flags)
    assert c1.primary == "ˈkʌwəˌɹʌp"
    assert c2.primary == "ˈkʌvəˌɹʌˀp"

    # Out-of-seed r-final phrasal compounds
    for word, uk, exp_l19 in (
        ("farout", "fˈɑːɹˌaʊt", "ˈfaːˌɹɛʉʔ"),
        ("tearup", "tˈɛəɹˌʌp", "ˈtɛəˌɹʌˀp"),
    ):
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr_oov = lift_word(rec, tables)
        c2_oov = compile_late19_early20(word, lr_oov.ea_ir, tables, flags=lr_oov.flags)
        assert c2_oov.primary == exp_l19, f"{word}: {c2_oov.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P27-L1: R01 (C, Y) onset promotion & R03 peeking past R_CODA/L_OLD
# ---------------------------------------------------------------------------
def test_p27_l1_r01_cy_onset_promotion_and_r03_doomed_peek(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    ir1 = ("B", "TRAP", "V", "Y", "GOOSE", "STRESS1", "W_DROP", "LOT")
    assert compile_early19("synth", ir1, tables).primary == "bæˈwʉːə"
    assert compile_late19_early20("synth", ir1, tables).primary == "bæˈvɜː"

    for ir_doomed in (("V", "R_CODA", "GOOSE"), ("V", "L_OLD", "GOOSE")):
        assert compile_early19("synth", ir_doomed, tables).primary == "wʉː"

    # Positive guard: coda /v/ before STRESS2 + vowel (*drive-in*) stays [v] in tea_early19!
    ir_drivein = ("STRESS1", "D", "R", "PRICE", "V", "STRESS2", "KIT", "N")
    assert compile_early19("drive-in", ir_drivein, tables).primary == "ˈdɹɒɪvˌɪn"
