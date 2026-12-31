"""Regression tests for all 5 Red-Team Pass 31 findings (P31-H1, M1..M2, L1..L2)."""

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
# P31-H1: Silent-es, derivational silent-e, internal hiatus, and cafe left parts
# ---------------------------------------------------------------------------
def test_p31_h1_hyphen_syllable_estimator_silent_es_deriv_hiatus(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        # Silent-e plural -es left parts
        ("states-owned", "stˌeɪtsˈəʊnd", "ˌsteːtsˈʌʊnd", "ˌsteːʔsˈʌʊnd"),
        ("rates-cap", "ɹˈeɪtskˌæp", "ˈɹeːtsˌkæp", "ˈɹeːʔsˌkæˀp"),
        ("pipes-clean", "pˈaɪpsklˌiːn", "ˈpɒɪpsˌklɪin", "ˈpɒɪˀpsˌklɪin"),
        ("times-up", "tˈaɪmzˌʌp", "ˈtɒɪmzˌʌp", "ˈtɒɪmzˌʌˀp"),
        ("gates-open", "ɡˈeɪtsˌəʊpən", "ˈɡeːtsˌʊupən", "ˈɡeːʔsˌʊuˀpən"),
        # Medial silent-e derivational left parts
        ("pavement-art", "pˈeɪvməntˌɑːt", "ˈpeːvməntˌaːt", "ˈpeːvməntˌaːʔ"),
        ("statement-end", "stˈeɪtməntˌɛnd", "ˈsteːtməntˌɛnd", "ˈsteːʔməntˌɛnd"),
        ("homeless-aid", "hˈəʊmləsˌeɪd", "ˈhʊmləsˌæɪd", "ˈhʊmləsˌæɪd"),
        ("useful-item", "jˈuːsfəlˌaɪtəm", "ˈjʉːsfəlˌɒɪtəm", "ˈjʉːsfəlˌɒɪʔəm"),
        # Disyllabic internal vowel hiatus left parts
        ("diet-aid", "dˈaɪətˌeɪd", "ˈdɒɪətˌæɪd", "ˈdaːʔˌæɪd"),
        ("quiet-area", "kwˈaɪətˌɛəɹɪə", "ˈkwɒɪətˌɛəɹɪə", "ˈkwaːʔˌɛəɹɪə"),
        ("client-access", "klˈaɪəntˌæksɛs", "ˈklɒɪəntˌæksɛs", "ˈklaːntˌæˀksɛs"),
        ("poem-ending", "pˈəʊɪmˌɛndɪŋ", "ˈpʊuəmˌɛndən", "ˈpɜːmˌɛndən"),
        ("fuel-oil", "fjˈuːəlˌɔɪl", "ˈfʉːəlˌɔɪl", "ˈfɜːlˌɔɪl"),
        # Pronounced final -e loan left parts
        ("cafe-owner", "kˈæfeɪˌəʊnə", "ˈkæfeːˌʌʊnə", "ˈkæfeːˌʌʊnə"),
        ("cafe-table", "kˈæfeɪtˌeɪbəl", "ˈkæfeːˌteːbl̩", "ˈkæfeːˌteːbl̩"),
        ("recipe-book", "ɹˈɛsəpibˌʊk", "ˈɹɛsəpəˌbʊk", "ˈɹɛsəˀpəˌbʊˀk"),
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
# P31-M1: Preserve hyphenated compound heads (-in, -it, -dish, lexical -ing)
# ---------------------------------------------------------------------------
def test_p31_m1_hyphenated_heads_preserved_in_ipa_dict_and_britfone(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("cave-in", "ipa_dict_en_uk", "kˈeɪvˌɪn", "ˈkeːvˌɪn", "ˈkeːvˌɪn"),
        ("move-in", "ipa_dict_en_uk", "mˈuːvˌɪn", "ˈmʉːvˌɪn", "ˈmʉːvˌɪn"),
        ("love-in", "ipa_dict_en_uk", "lˈʌvˌɪn", "ˈlʌvˌɪn", "ˈlʌvˌɪn"),
        ("phone-in", "ipa_dict_en_uk", "fˈəʊnˌɪn", "ˈfʊunˌɪn", "ˈfʊunˌɪn"),
        ("built-in", "ipa_dict_en_uk", "bˈɪltˌɪn", "ˈbɪltˌɪn", "ˈbɪltˌɪn"),
        ("post-it", "ipa_dict_en_uk", "pˈəʊstˌɪt", "ˈpʊustˌɪt", "ˈpʊustˌɪʔ"),
        ("deep-dish", "ipa_dict_en_uk", "dˈiːpdˌɪʃ", "ˈdɪipˌdɪʃ", "ˈdɪiˀpˌdɪʃ"),
        ("soap-dish", "ipa_dict_en_uk", "sˈəʊpdˌɪʃ", "ˈsʊupˌdɪʃ", "ˈsʊuˀpˌdɪʃ"),
        ("x-wing", "ipa_dict_en_uk", "ˈɛkswˌɪŋ", "ˈɛksˌwɪŋ", "ˈɛˀksˌwɪŋ"),
        ("x-wing", "britfone", "ˈɛkswɪŋ", "ˈɛksˌwɪŋ", "ˈɛˀksˌwɪŋ"),
        ("o-ring", "ipa_dict_en_uk", "ˈəʊɹˌɪŋ", "ˈʊuˌɹɪŋ", "ˈʊuˌɹɪŋ"),
        ("o-ring", "britfone", "ˈəʊɹɪŋ", "ˈʊuˌɹɪŋ", "ˈʊuˌɹɪŋ"),
        ("key-ring", "ipa_dict_en_uk", "kˈiːɹˌɪŋ", "ˈkɪiˌɹɪŋ", "ˈkɪiˌɹɪŋ"),
        ("key-ring", "britfone", "kˈiːɹɪŋ", "ˈkɪiˌɹɪŋ", "ˈkɪiˌɹɪŋ"),
        ("g-string", "ipa_dict_en_uk", "dʒˈiːstɹˌɪŋ", "ˈdʒɪiˌstɹɪŋ", "ˈdʒɪiˌstɹɪŋ"),
        ("left-wing", "ipa_dict_en_uk", "lˈɛftwˌɪŋ", "ˈlɛftˌwɪŋ", "ˈlɛftˌwɪŋ"),
        ("well-spring", "ipa_dict_en_uk", "wˈɛlspɹˌɪŋ", "ˈwɛlˌspɹɪŋ", "ˈwɛlˌspɹɪŋ"),
        ("sea-king", "ipa_dict_en_uk", "sˈiːkˌɪŋ", "ˈsɪiˌkɪŋ", "ˈsɪiˌkɪŋ"),
    ]
    for word, src, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, src, toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} ({src}) e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} ({src}) l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P31-M2: Vowel-2nd-char letter initialisms (RAF, SAS, SOS, MA, FA, SUV, LAN, RAM, SED)
# ---------------------------------------------------------------------------
def test_p31_m2_vowel_second_char_letter_initialisms(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("ex-raf", "ˌɛksˌɑːeɪˈɛf", "ˌɛksˌaːeːˈɛf", "ˌɛˀksˌaːeːˈɛf"),
        ("cat-raf", "kˈætˌɑːeɪɛf", "ˈkætˌaːeːɛf", "ˈkæʔˌaːeːɛf"),
        ("cat-sas", "kˈætˌɛseɪɛs", "ˈkætˌɛseːɛs", "ˈkæʔˌɛseːɛs"),
        ("bus-sas", "bˈʌsˌɛseɪɛs", "ˈbʌsˌɛseːɛs", "ˈbʌsˌɛseːɛs"),
        ("cat-sos", "kˈætˌɛsəʊɛs", "ˈkætˌɛsʊuɛs", "ˈkæʔˌɛsʊuɛs"),
        ("cat-ma", "kˈætˌɛmeɪ", "ˈkætˌɛmeː", "ˈkæʔˌɛmeː"),
        ("cat-fa", "kˈætˌɛfeɪ", "ˈkætˌɛfeː", "ˈkæʔˌɛfeː"),
        ("cat-suv", "kˈætˌɛsjuːviː", "ˈkætˌɛsʉːwɪi", "ˈkæʔˌɛsʉːvɪi"),
        ("non-lan", "nˌɒnˌɛleɪˈɛn", "ˌnɑnˌɛleːˈɛn", "ˌnɑnˌɛleːˈɛn"),
        ("sub-ram", "sˌʌbˌɑːeɪˈɛm", "ˌsʌbˌaːeːˈɛm", "ˌsʌbˌaːeːˈɛm"),
        ("non-sed", "nˌɒnˌɛsiːˈdiː", "ˌnɑnˌɛsɪiˈdɪi", "ˌnɑnˌɛsɪiˈdɪi"),
        # Positive guard: consonant-initial *ram-member* still anchors M in onset
        ("ram-member", "ɹˈæmˌmɛmbə", "ˈɹæmˌmɛmbə", "ˈɹæmˌmɛmbə"),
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
# P31-L1: Seed-corpus kiwis neutralizes final unstressed iːz -> əz
# ---------------------------------------------------------------------------
def test_p31_l1_kiwis_happy_schwa_plural(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    lr = lift_word(records["kiwis"], tables)
    assert compile_early19("kiwis", lr.ea_ir, tables, flags=lr.flags).primary == "ˈkɪiwəz"
    assert compile_late19_early20("kiwis", lr.ea_ir, tables, flags=lr.flags).primary == "ˈkɪiwəz"
    # Positive guards: stressed *skis* and *enuresis* keep FLEECE [ɪi]
    for word, exp in (("skis", "skɪiz"), ("enuresis", "ənəˈɹɪisəs")):
        lr_g = lift_word(records[word], tables)
        assert compile_late19_early20(word, lr_g.ea_ir, tables, flags=lr_g.flags).primary == exp


# ---------------------------------------------------------------------------
# P31-L2: /ts/ loanword onset (ts-/cz-/tz-) preserved across hyphen boundaries
# ---------------------------------------------------------------------------
def test_p31_l2_ts_loanword_onset_across_hyphens(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("anti-tsar", "ˌæntɪtsˈɑː", "ˌæntəˈtsaː", "ˌæntəˈtsaː"),
        ("non-tsar", "nˌɒntsˈɑː", "ˌnɑnˈtsaː", "ˌnɑnˈtsaː"),
        ("non-czar", "nˌɒntsˈɑː", "ˌnɑnˈtsaː", "ˌnɑnˈtsaː"),
        ("non-tzar", "nˌɒntsˈɑː", "ˌnɑnˈtsaː", "ˌnɑnˈtsaː"),
        ("cat-tsetse", "kˈættsˌɛtsi", "ˈkætˌtsɛtsə", "ˈkæʔˌtsɛʔsə"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
