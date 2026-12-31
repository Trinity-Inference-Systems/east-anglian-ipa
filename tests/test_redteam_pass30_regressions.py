"""Regression tests for all 6 Red-Team Pass 30 findings (P30-H1, M1..M3, L1..L2)."""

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
# P30-H1: Syllable-aligned hyphen branch never hijacks later medial syllables
# ---------------------------------------------------------------------------
def test_p30_h1_hyphen_branch_does_not_hijack_later_medial_stresses(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("non-retaliatory", "nˌɒnɹɪtˌælɪˈeɪtəɹi", "ˌnɑnɹəˌtæləˈeːtəɹə", "ˌnɑnɹəˌtæləˈeːʔəɹə"),
        ("non-repeatability", "nˌɒnɹɪpˌiːtəˈbɪlɪti", "ˌnɑnɹəˌpɪitəˈbɪlətə", "ˌnɑnɹəˌpɪiʔəˈbɪləʔə"),
        ("non-recoverable", "nˌɒnɹɪkˌʌvəˈɹəbl", "ˌnɑnɹəˌkʌwəˈɹɜːbl̩", "ˌnɑnɹəˌkʌvəˈɹɜːbl̩"),
        ("non-event", "nˌɒnɪvˈɛnt", "ˌnɑnəˈwɛnt", "ˌnɑnəˈvɛnt"),
        ("ill-advised", "ˌɪlədvˈaɪzd", "ˌɪlədˈwɒɪzd", "ˌɪlədˈvɒɪzd"),
        ("non-electric", "nˌɒnɪlˈɛktɹɪk", "ˌnɑnəˈlɛktɹək", "ˌnɑnəˈlɛˀktɹəˀk"),
        ("un-american", "ˌʌnəmˈɛɹɪkən", "ˌʌnəˈmɛɹəkən", "ˌʌnəˈmɛɹəˀkən"),
        ("co-dependency", "kˌəʊdɪpˈɛndənsi", "ˌkʊudəˈpɛndənsə", "ˌkʊudəˈpɛndənsə"),
        ("non-returnable", "nˌɒnɹɪtˈɜːnəbl", "ˌnɑnɹəˈtɐnəbl̩", "ˌnɑnɹəˈtɐnəbl̩"),
        ("non-abrasive", "nˌɒnəbɹˈeɪsɪv", "ˌnɑnəˈbɹeːsəv", "ˌnɑnəˈbɹeːsəv"),
        ("re-establish", "ɹˌiːɪstˈæblɪʃ", "ˌɹɪiəˈstæbləʃ", "ˌɹɪəˈstæbləʃ"),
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
# P30-M1: Multi-hyphen AAA-X-YYYY picks hyphen 1 via syllable count (no float tie-break)
# ---------------------------------------------------------------------------
def test_p30_m1_multi_hyphen_single_letter_middle_head(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("cat-v-neck", "kˈætvˌiːnɛk", "ˈkætˌwɪinɛk", "ˈkæʔˌvɪinɛˀk"),
        ("cat-b-movie", "kˈætbˌiːmuːvi", "ˈkætˌbɪimʉːwə", "ˈkæʔˌbɪimʉːvə"),
        ("non-b-movie", "nˌɒnbˈiːmuːvi", "ˌnɑnˈbɪimʉːwə", "ˌnɑnˈbɪimʉːvə"),
        ("cat-g-force", "kˈætdʒˌiːfɔːs", "ˈkætˌdʒɪifɔːs", "ˈkæʔˌdʒɪifɔːs"),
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
# P30-M2 & P30-M3: Phoneme-verified initialisms, fjord/svengali/sri/mrs, c/w/tsar
# ---------------------------------------------------------------------------
def test_p30_m2_m3_initialisms_loan_onsets_and_c_w_tsar_matching(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        # P30-M2 consonant-initial heads
        ("non-fjord", "nˌɒnfjˈɔːd", "ˌnɑnˈfjɔːd", "ˌnɑnˈfjɔːd"),
        ("cat-fjord", "kˈætfjˌɔːd", "ˈkætˌfjɔːd", "ˈkæʔˌfjɔːd"),
        ("non-svengali", "nˌɒnsvˈɛŋɡɑːli", "ˌnɑnˈswɛŋɡaːlə", "ˌnɑnˈsvɛŋɡaːlə"),
        ("anti-sri", "ˌæntɪsɹˈiː", "ˌæntəˈsɹɪi", "ˌæntəˈsɹɪi"),
        ("ex-mrs", "ˌɛksmˈɪsɪz", "ˌɛksˈmɪsəz", "ˌɛˀksˈmɪsəz"),
        # P30-M2 vowelless & vowel-bearing digraph initialisms
        ("bus-sms", "bˈʌsˌɛsɛmɛs", "ˈbʌsˌɛsɛmɛs", "ˈbʌsˌɛsɛmɛs"),
        ("bus-std", "bˈʌsˌɛstiːdiː", "ˈbʌsˌɛstɪidɪi", "ˈbʌsˌɛstɪidɪi"),
        ("bus-sql", "bˈʌsˌɛskjuːɛl", "ˈbʌsˌɛskʉːɛl", "ˈbʌsˌɛskʉːɛl"),
        ("gas-spca", "ɡˈæsˌɛspiːsiːeɪ", "ˈɡæsˌɛspɪisɪieː", "ˈɡæsˌɛspɪisɪieː"),
        ("half-flc", "hˈɑːfˌɛfɛlsiː", "ˈhaːfˌɛfɛlsɪi", "ˈhaːfˌɛfɛlsɪi"),
        ("well-llc", "wˈɛlˌɛlɛlsiː", "ˈwɛlˌɛlɛlsɪi", "ˈwɛlˌɛlɛlsɪi"),
        # P30-M3 c-/w- initialisms and tsar
        ("cat-c-section", "kˈætsˌiːsɛkʃən", "ˈkætˌsɪisɛkʃən", "ˈkæʔˌsɪisɛˀkʃən"),
        ("non-c-section", "nˌɒnsˈiːsɛkʃən", "ˌnɑnˈsɪisɛkʃən", "ˌnɑnˈsɪisɛˀkʃən"),
        ("vitamin-c", "vˈaɪtəmɪnsˌiː", "ˈwɒɪtəmənˌsɪi", "ˈvɒɪʔəmənˌsɪi"),
        ("cat-cd", "kˈætsˌiːdiː", "ˈkætˌsɪidɪi", "ˈkæʔˌsɪidɪi"),
        ("non-cnn", "nˌɒnsˌiːɛnˈɛn", "ˌnɑnˌsɪiɛnˈɛn", "ˌnɑnˌsɪiɛnˈɛn"),
        ("cat-wto", "kˈætdˌʌbəljuːtiːəʊ", "ˈkætˌdʌbəlʉːtɪiʊu", "ˈkæʔˌdʌbəlʉːtɪiʊu"),
        ("cat-wc", "kˈætdˌʌbəljuːsiː", "ˈkætˌdʌbəlʉːsɪi", "ˈkæʔˌdʌbəlʉːsɪi"),
        ("cat-tsar", "kˈætzˌɑː", "ˈkætˌzaː", "ˈkæʔˌzaː"),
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
# P30-L1: Strip phantom post-primary ˌəʊ on radioing & cardioid
# ---------------------------------------------------------------------------
def test_p30_l1_radioing_and_cardioid_no_spurious_smoothing(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "radioing": ("ˈɹeːdəʊuən", "ˈɹeːdəʊuən"),
        "cardioid": ("ˈkaːdəʊuəd", "ˈkaːdəʊuəd"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"

    # Positive guard: genuine -going compounds still smooth in tea_late19_early20
    for word, exp_l19 in (("ongoing", "ˈɑnˌɡɔːn"), ("thoroughgoing", "ˈθʌɹəˌɡɔːn")):
        lr = lift_word(records[word], tables)
        assert compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags).primary == exp_l19


# ---------------------------------------------------------------------------
# P30-L2: Hyphenated compounds of _UNSTRESSED_EE_HAPPY keep HAPPY schwa
# ---------------------------------------------------------------------------
def test_p30_l2_hyphenated_unstressed_ee_compounds_happy_schwa(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("sub-committee", "sˌʌbkəmˈɪti", "ˌsʌbkəˈmɪtə", "ˌsʌbkəˈmɪʔə"),
        ("sub-committees", "sˌʌbkəmˈɪtiz", "ˌsʌbkəˈmɪtəz", "ˌsʌbkəˈmɪʔəz"),
        ("iced-coffee", "ˌaɪstkˈɒfi", "ˌɒɪstˈkɔːfə", "ˌɒɪstˈkɔːfə"),
        ("ex-yankee", "ˌɛksjˈæŋki", "ˌɛksˈjæŋkə", "ˌɛˀksˈjæŋkə"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
