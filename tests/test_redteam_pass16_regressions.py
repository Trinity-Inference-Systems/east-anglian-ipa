"""Regression tests for all 7 Red-Team Pass 16 findings (H1, M1-M4, L1-L2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.export.mfa import export_mfa_dictionary, read_mfa_dictionary
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa, validate_mfa_phone_sequence
from ea_ipa.lift import lift_all_variants, lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# H1: MFA strip_stress=False round-trip on valid vowelless t.ʃ / d.ʒ entries
# ---------------------------------------------------------------------------
def test_h1_mfa_vowelless_affricate_disambiguator_roundtrip(tmp_path: Path) -> None:
    for word, ipa, period, phones in (
        ("tsh", "t.ʃ", Period.EARLY19, ("t", ".", "ʃ")),
        ("dzh", "d.ʒ", Period.LATE19_EARLY20, ("d", ".", "ʒ")),
    ):
        assert validate_ipa(ipa, period, require_nucleus=False).valid
        validate_mfa_phone_sequence(phones, period, context="test")
        entry = LexiconEntry(
            word=word,
            period=period,
            ipa_primary=ipa,
            flags=("vowelless_interjection",),
        )
        sub = tmp_path / word
        sub.mkdir()
        dict_path, _phones_path = export_mfa_dictionary(
            [entry], period, sub, strip_stress=False
        )
        loaded = read_mfa_dictionary(dict_path, period=period)
        assert loaded == {word: [phones]}

    # Spurious vowelless dots must STILL be rejected in both validators
    for bad_ipa, bad_phones in (
        ("ʃ.ʃ", ("ʃ", ".", "ʃ")),
        ("p.f", ("p", ".", "f")),
        ("t.ʃ.ʃ", ("t", ".", "ʃ", ".", "ʃ")),
    ):
        assert not validate_ipa(bad_ipa, Period.LATE19_EARLY20, require_nucleus=False).valid
        with pytest.raises(ValueError, match="Vowelless syllable"):
            validate_mfa_phone_sequence(bad_phones, Period.LATE19_EARLY20, context="test")


# ---------------------------------------------------------------------------
# M1: Vowel-initial compound boundaries & phrasal stems
# ---------------------------------------------------------------------------
def test_m1_vowel_initial_compounds_and_phrasal_stems(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected: dict[str, tuple[str, str]] = {
        "weekend": ("ˈwɪikˌɛnd", "ˈwɪiˀkˌɛnd"),
        "weekends": ("ˈwɪikˌɛndz", "ˈwɪiˀkˌɛndz"),
        "weekender": ("ˈwɪikˌɛndə", "ˈwɪiˀkˌɛndə"),
        "weekenders": ("ˈwɪikˌɛndəz", "ˈwɪiˀkˌɛndəz"),
        "stomachache": ("ˈstʌməkˌeːk", "ˈstʌməˀkˌeːˀk"),
        "backache": ("ˈbækˌeːk", "ˈbæˀkˌeːˀk"),
        "backaches": ("ˈbækˌeːks", "ˈbæˀkˌeːˀks"),
        "heartache": ("ˈhaːtˌeːk", "ˈhaːʔˌeːˀk"),
        "heartaches": ("ˈhaːtˌeːks", "ˈhaːʔˌeːˀks"),
        "headache": ("ˈhɛdˌeːk", "ˈhɛdˌeːˀk"),
        "headaches": ("ˈhɛdˌeːks", "ˈhɛdˌeːˀks"),
        "toothache": ("ˈtʊθˌeːk", "ˈtʊθˌeːˀk"),
        "earache": ("ˈɪəˌɹeːk", "ˈɪəˌɹeːˀk"),
        "bookend": ("ˈbʊkˌɛnd", "ˈbʊˀkˌɛnd"),
        "bookends": ("ˈbʊkˌɛndz", "ˈbʊˀkˌɛndz"),
        "shuteye": ("ˈʃʌtˌɒɪ", "ˈʃʌʔˌɒɪ"),
        "flatiron": ("ˈflætˌɒɪən", "ˈflæʔˌaːn"),
        "gridiron": ("ˈɡɹɪdˌɒɪən", "ˈɡɹɪdˌaːn"),
        "stakeout": ("ˈsteːkˌɛʉt", "ˈsteːˀkˌɛʉʔ"),
        "stakeouts": ("ˈsteːkˌɛʉts", "ˈsteːˀkˌɛʉʔs"),
        "linkup": ("ˈlɪŋkˌʌp", "ˈlɪŋkˌʌˀp"),
        "printout": ("ˈpɹɪntˌɛʉt", "ˈpɹɪntˌɛʉʔ"),
        "printouts": ("ˈpɹɪntˌɛʉts", "ˈpɹɪntˌɛʉʔs"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lifted = lift_word(records[word], tables)
        c1 = compile_early19(word, lifted.ea_ir, tables)
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"

    # Non-compounds must NOT falsely split
    for non_comp in ("legend", "legends", "offend", "offender"):
        lifted = lift_word(records[non_comp], tables)
        c2 = compile_late19_early20(non_comp, lifted.ea_ir, tables)
        assert "ˌ" not in c2.primary, f"{non_comp} falsely split: {c2.primary!r}"


# ---------------------------------------------------------------------------
# M2: DRESS_RAISED & TRAP_RAISED morphological consistency
# ---------------------------------------------------------------------------
def test_m2_dress_and_trap_raised_consistency(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_late: dict[str, str] = {
        "forget": "fəˈɡɪʔ",
        "forgets": "fəˈɡɪʔs",
        "forgetting": "fəˈɡɪʔən",
        "forgettable": "fəˈɡɪʔəbl̩",
        "forgetful": "fəˈɡɪʔfəl",
        "forgetfulness": "fəˈɡɪʔfəlnəs",
        "unforgettable": "ʌnfəˈɡɪʔəbl̩",
        "unforgettably": "ʌnfəˈɡɪʔəblə",
        "altogether": "ˌɔːltəˈɡɪðə",
        "ahead": "əˈhɪd",
        "twenty-five": "ˌtwɪntəˈfɒɪv",
        "getaway": "ˈɡɪʔəˌwæɪ",
        "getaways": "ˈɡɪʔəˌwæɪz",
        "getup": "ˈɡɪʔˌʌˀp",
        "undercarriage": "ˈʌndəˌkɛɹədʒ",
        "carriageway": "ˈkɛɹədʒˌwæɪ",
        "carriageways": "ˈkɛɹədʒˌwæɪz",
        "foregather": "ˈfɔːɡɛðə",
    }
    for word, exp_l19 in expected_late.items():
        lifted = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        c1 = compile_early19(word, lifted.ea_ir, tables)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
        assert validate_ipa(c1.primary, Period.EARLY19).valid

    # Unstressed forehead stays unraised
    fh = compile_late19_early20("forehead", lift_word(records["forehead"], tables).ea_ir, tables)
    assert fh.primary == "ˈfɔːhɛd"


# ---------------------------------------------------------------------------
# M3: picnic* inflections and freewill / dabchick / bowfin KIT compounds
# ---------------------------------------------------------------------------
def test_m3_picnic_inflections_and_kit_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_late = {
        "picnic": "ˈpɪˀkˌnɪˀk",
        "picnics": "ˈpɪˀkˌnɪˀks",
        "picnicked": "ˈpɪˀkˌnɪˀkt",
        "picnicking": "ˈpɪˀkˌnɪˀkən",
        "picnickers": "ˈpɪˀkˌnɪˀkəz",
        "freewill": "ˈfɹɪiˌwɪl",
        "dabchick": "ˈdæbˌtʃɪˀk",
        "bowfin": "ˈbʌʊˌfɪn",
    }
    for word, exp_l19 in expected_late.items():
        lifted = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        c1 = compile_early19(word, lifted.ea_ir, tables)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
        assert "ˌ" in c1.primary and "ɪ" in c1.primary.split("ˌ", 1)[1]


# ---------------------------------------------------------------------------
# M4: SHORT_U marylebone exclusion + postmistress, goosegog, spoke* compounds
# ---------------------------------------------------------------------------
def test_m4_short_u_marylebone_and_missing_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    # London toponym Marylebone must NEVER receive SHORT_U in any homograph variant
    for variant_lift in lift_all_variants(records["marylebone"], tables):
        assert "SHORT_U" not in variant_lift.ea_ir, f"marylebone got SHORT_U: {variant_lift.ea_ir}"

    expected_short_u = {
        "postmistress": "ˈpʊstməstɹəs",
        "goosegog": "ˈɡʊsɡɑɡ",
        "spokesman": "ˈspʊˀksmən",
        "spokesmen": "ˈspʊˀksmən",
        "spokespeople": "ˈspʊˀkspɪiˀpl̩",
        "spokesperson": "ˈspʊˀkspəsən",
        "spokespersons": "ˈspʊˀkspəsənz",
        "spokeswoman": "ˈspʊˀksˌwʊmən",
        "spokeswomen": "ˈspʊˀksˌwɪmən",
        "spokeshave": "ˈspʊˀkʃeːv",
    }
    for word, exp_l19 in expected_short_u.items():
        lifted = lift_word(records[word], tables)
        assert "SHORT_U" in lifted.ea_ir, f"{word} missing SHORT_U: {lifted.ea_ir}"
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# L1: -lihood(s) / -lier / -liest coda reinforcement (without multiplier/supplier)
# ---------------------------------------------------------------------------
def test_l1_morpheme_l_lihood_lier_liest_glottalization(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_late = {
        "likelihood": "ˈlɒɪˀkləˌhʊd",
        "likelihoods": "ˈlɒɪˀkləˌhʊdz",
        "unlikelihood": "ʌnˈlɒɪˀkləˌhʊd",
        "likelier": "ˈlɒɪˀklɪə",
        "likeliest": "ˈlɒɪˀklɪəst",
        "unlikeliest": "ʌnˈlɒɪˀklɪəst",
        # P23-M2: prickle + -iest has tautosyllabic onset kl (not *prick + -liest)
        "prickliest": "ˈpɹɪklɪəst",
        # Guard: -ply + -er must NEVER glottalize onset pl!
        "multiplier": "ˈmʌltəˌplaː",
        "supplier": "səˈplaː",
    }
    for word, exp_l19 in expected_late.items():
        lifted = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# L2: CLOTH stroganoff exclusion + crosshead/crosspatch/frogfish/froghopper(s)
# ---------------------------------------------------------------------------
def test_l2_cloth_stroganoff_and_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    strog = compile_late19_early20(
        "stroganoff", lift_word(records["stroganoff"], tables).ea_ir, tables
    )
    assert strog.primary == "ˈstɹɑɡəˌnɑf"

    expected_cloth = {
        "crosshead": "ˈkɹɔːshɛd",
        "crosspatch": "ˈkɹɔːspætʃ",
        "frogfish": "ˈfɹɔːɡˌfɪʃ",
        "froghopper": "ˈfɹɔːɡhɑˀpə",
        "froghoppers": "ˈfɹɔːɡhɑˀpəz",
    }
    for word, exp_l19 in expected_cloth.items():
        lifted = lift_word(records[word], tables)
        assert "CLOTH" in lifted.ea_ir, f"{word} missing CLOTH: {lifted.ea_ir}"
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
