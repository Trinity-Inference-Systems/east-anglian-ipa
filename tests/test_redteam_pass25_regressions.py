"""Regression tests for all 4 Red-Team Pass 25 findings (P25-M1..M3, P25-L1)."""

from __future__ import annotations

import pytest

from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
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
# P25-M1: Prefixed trans-/dis-/mis- compounds preserve coda /s/ (14 words)
# ---------------------------------------------------------------------------
def test_p25_m1_prefixed_trans_dis_mis_preserve_coda_s(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "mistranslation": ("məstɹænsˈleːʃən", "məstɹænsˈleːʃən"),
        "nondisclosure": ("ˌnɑndəsˈklʊuʒə", "ˌnɑndəsˈklʊuʒə"),
        "undisclosed": ("ʌndəsˈklʊuzd", "ʌndəsˈklʊuzd"),
        "rediscover": ("ˌɹɪidəsˈkʌwə", "ˌɹɪidəsˈkʌvə"),
        "rediscovered": ("ˌɹɪidəsˈkʌwəd", "ˌɹɪidəsˈkʌvəd"),
        "rediscovering": ("ˌɹɪidəsˈkʌwəɹən", "ˌɹɪidəsˈkʌvəɹən"),
        "rediscovers": ("ˌɹɪidəsˈkʌwəz", "ˌɹɪidəsˈkʌvəz"),
        "rediscovery": ("ˌɹɪidəsˈkʌwəɹə", "ˌɹɪidəsˈkʌvəɹə"),
        "undiscovered": ("ʌndəsˈkʌwəd", "ʌndəsˈkʌvəd"),
        "undismayed": ("ʌndəsˈmæɪd", "ʌndəsˈmæɪd"),
        "unmistakable": ("ʌnməsˈteːkəbl̩", "ʌnməsˈteːˀkəbl̩"),
        "unmistakably": ("ʌnməsˈteːkəblə", "ʌnməsˈteːˀkəblə"),
        "unmistakeable": ("ʌnməsˈteːkəbl̩", "ʌnməsˈteːˀkəbl̩"),
        "unmistakeably": ("ʌnməsˈteːkəblə", "ʌnməsˈteːˀkəblə"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"

    # Opaque prefixed Latinate dis+C stems must KEEP MOP onset sC
    for word in ("indiscreet", "indispensable", "predispose", "redistribute", "undisturbed"):
        if word in records:
            lr = lift_word(records[word], tables)
            c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
            assert "ˈs" in c2.primary, f"Opaque {word} lost MOP ˈsC onset: {c2.primary!r}"


# ---------------------------------------------------------------------------
# P25-M2: folklore derivative family (folklorist, folklorists, folkloric)
# ---------------------------------------------------------------------------
def test_p25_m2_folklorist_and_folkloric_compound_boundary(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "folklore": ("ˈfʊkˌlɔː", "ˈfʊˀkˌlɔː"),
        "folklorist": ("ˈfʊkˌlɔːɹəst", "ˈfʊˀkˌlɔːɹəst"),
        "folklorists": ("ˈfʊkˌlɔːɹəsts", "ˈfʊˀkˌlɔːɹəsts"),
        "folkloric": ("fʊukˈlɑɹək", "fʊuˀkˈlɑɹəˀk"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P25-M3: outrage family (7 words) preserves coda /t/ and glottalizes to [ʔ]
# ---------------------------------------------------------------------------
def test_p25_m3_outrage_family_preserves_coda_t_glottal(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "outrage": ("ˈɛʉtˌɹeːdʒ", "ˈɛʉʔˌɹeːdʒ"),
        "outraged": ("ˈɛʉtˌɹeːdʒd", "ˈɛʉʔˌɹeːdʒd"),
        "outrages": ("ˈɛʉtˌɹeːdʒəz", "ˈɛʉʔˌɹeːdʒəz"),
        "outraging": ("ˈɛʉtˌɹeːdʒən", "ˈɛʉʔˌɹeːdʒən"),
        "outrageous": ("ˌɛʉtˈɹeːdʒəs", "ˌɛʉʔˈɹeːdʒəs"),
        "outrageously": ("ɛʉtˈɹeːdʒəslə", "ɛʉʔˈɹeːdʒəslə"),
        "outrageousness": ("ɛʉtˈɹeːdʒəsnəs", "ɛʉʔˈɹeːdʒəsnəs"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P25-L1: Anchored twenty-* DRESS_RAISED and carriage* TRAP_RAISED
# ---------------------------------------------------------------------------
def test_p25_l1_anchored_twenty_and_carriage_raising(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env

    # Out-of-seed compounds must raise ONLY the first element, NEVER the second!
    oov_cases = [
        (
            "twenty-seven",
            ("t", "w", "ˌ", "ɛ", "n", "t", "ɪ", "s", "ˈ", "ɛ", "v", "ə", "n"),
            "ˌtwɪntəˈsɛwən",
            "ˌtwɪntəˈsɛvən",
        ),
        (
            "twenty-second",
            ("t", "w", "ˌ", "ɛ", "n", "t", "ɪ", "s", "ˈ", "ɛ", "k", "ə", "n", "d"),
            "ˌtwɪntəˈsɛkənd",
            "ˌtwɪntəˈsɛˀkənd",
        ),
        (
            "twenty-ten",
            ("t", "w", "ˌ", "ɛ", "n", "t", "ɪ", "t", "ˈ", "ɛ", "n"),
            "ˌtwɪntəˈtɛn",
            "ˌtwɪntəˈtɛn",
        ),
        (
            "carriage-lamp",
            ("k", "ˈ", "æ", "ɹ", "ɪ", "dʒ", "l", "ˌ", "æ", "m", "p"),
            "ˈkɛɹədʒˌlæmp",
            "ˈkɛɹədʒˌlæmp",
        ),
        (
            "carriageman",
            ("k", "ˈ", "æ", "ɹ", "ɪ", "dʒ", "m", "ˌ", "æ", "n"),
            "ˈkɛɹədʒˌmæn",
            "ˈkɛɹədʒˌmæn",
        ),
    ]
    for word, uk_toks, exp_e19, exp_l19 in oov_cases:
        rec = RawLexiconRecord(word, "britfone", uk_toks, (uk_toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"

    # Positive guards: in-seed twenty-five, carriageway(s), undercarriage stay raised
    for word, exp_l19 in (
        ("twenty-five", "ˌtwɪntəˈfɒɪv"),
        ("carriageway", "ˈkɛɹədʒˌwæɪ"),
        ("undercarriage", "ˈʌndəˌkɛɹədʒ"),
    ):
        lr = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c2.primary == exp_l19, f"{word}: {c2.primary!r} != {exp_l19!r}"
