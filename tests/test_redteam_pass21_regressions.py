"""Regression tests for all 5 Red-Team Pass 21 findings (H1-H2, M1-M2, L1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.export.mfa import export_mfa_dictionary, read_mfa_dictionary
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa, validate_mfa_phone_sequence
from ea_ipa.lift import lift_word
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import CuratedTables, _read_tsv, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# H1: Compiler/validator/MFA round-trip symmetry on glottal + stress + non-prevocalic [j, w]
# ---------------------------------------------------------------------------
def test_h1_glottal_stress_non_prevocalic_glide_symmetry(tmp_path: Path) -> None:
    tables = load_curated_tables()

    # 1. Direct compiler cases must stay oral and round-trip through MFA strip_stress=True
    for word, ir, exp_ipa in (
        ("twk", ("STRESS1", "B", "LOT", "T", "STRESS2", "W", "K", "TRAP"), "ˈbɑtˌwkæ"),
        ("kwl", ("STRESS1", "B", "LOT", "K", "STRESS2", "W", "L", "TRAP"), "ˈbɑkˌwlæ"),
        ("pyk", ("STRESS1", "B", "LOT", "P", "STRESS2", "Y", "K", "TRAP"), "ˈbɑpˌjkæ"),
    ):
        res = compile_late19_early20(word, ir, tables)
        assert res.primary == exp_ipa
        assert validate_ipa(res.primary, Period.LATE19_EARLY20).valid
        entry = LexiconEntry(word=word, period=Period.LATE19_EARLY20, ipa_primary=res.primary)
        for strip in (True, False):
            sub = tmp_path / f"{word}_{strip}"
            sub.mkdir()
            dp, _ = export_mfa_dictionary([entry], Period.LATE19_EARLY20, sub, strip_stress=strip)
            read_mfa_dictionary(dp, period=Period.LATE19_EARLY20)

    # 2. Full lift_word -> compile_late19_early20 -> MFA strip_stress=True round-trip
    rec = RawLexiconRecord(
        "aaa-twka",
        "britfone",
        ("ˈ", "æ", "t", "w", "k", "ˌ", "æ"),
        (("ˈ", "æ", "t", "w", "k", "ˌ", "æ"),),
    )
    lifted = lift_word(rec, tables)
    compiled = compile_late19_early20(rec.word, lifted.ea_ir, tables, flags=lifted.flags)
    entry2 = LexiconEntry(
        word=rec.word, period=Period.LATE19_EARLY20, ipa_primary=compiled.primary
    )
    sub2 = tmp_path / "lifted_twka"
    sub2.mkdir()
    dp2, _ = export_mfa_dictionary([entry2], Period.LATE19_EARLY20, sub2, strip_stress=True)
    read_mfa_dictionary(dp2, period=Period.LATE19_EARLY20)

    # 3. All 3 validators strictly reject illegal glottal + stress + non-prevocalic [j, w]
    for bad_ipa, bad_phones in (
        ("ˈbɑʔˌwkæ", ("ˈ", "b", "ɑ", "ʔ", "ˌ", "w", "k", "æ")),
        ("ˈbɑˀkˌwlæ", ("ˈ", "b", "ɑ", "ˀk", "ˌ", "w", "l", "æ")),
        ("ˈbɑˀpˌjkæ", ("ˈ", "b", "ɑ", "ˀp", "ˌ", "j", "k", "æ")),
    ):
        assert not validate_ipa(bad_ipa, Period.LATE19_EARLY20).valid
        with pytest.raises(ValueError, match="non-prevocalic"):
            validate_mfa_phone_sequence(bad_phones, Period.LATE19_EARLY20, context="test")


# ---------------------------------------------------------------------------
# H2: tables._read_tsv QUOTE_NONE & headword whitespace rejection
# ---------------------------------------------------------------------------
def test_h2_tables_read_tsv_quote_none_and_whitespace_rejection(tmp_path: Path) -> None:
    cols = ("word", "citation", "notes")

    # 1. Embedded tab injection via CSV double-quoting must fail column-count validation
    p_tab = tmp_path / "tab_inject.tsv"
    p_tab.write_text('word\tcitation\tnotes\n"tab\tword"\tForby 1830\tnote\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed column count"):
        _read_tsv(p_tab, cols)

    # 2. Multiline row smuggling across newline must fail column-count validation
    p_multi = tmp_path / "multiline.tsv"
    p_multi.write_text('word\tcitation\tnotes\n"row1\nrow2"\tForby 1830\tnote\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed column count"):
        _read_tsv(p_multi, cols)

    # 3. Unquoted space inside headword must be rejected
    p_space = tmp_path / "space_word.tsv"
    p_space.write_text("word\tcitation\tnotes\nbad word\tForby 1830\tnote\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Illegal whitespace"):
        _read_tsv(p_space, cols)


# ---------------------------------------------------------------------------
# M1: Smoothable -ing / -ier compound heads in tea_late19_early20
# ---------------------------------------------------------------------------
def test_m1_smoothable_ing_and_ier_compound_heads(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_late = {
        "taxpaying": "ˈtæˀksˌpæːn",
        "glassblowing": "ˈɡlaːsˌblɜːn",
        "ingrowing": "ˈɪŋˌɡɹɜːn",
        "highflier": "ˈhɒɪˌflaː",
        "previewing": "ˈpɹɪiˌvɜːn",
        "tiptoeing": "ˈtɪˀpˌtɜːn",
        "corkscrewing": "ˈkɔːˀkˌskɹɜːn",
    }
    for word, exp_l19 in expected_late.items():
        lifted = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c2.primary == exp_l19, f"{word}: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# M2: Residual non-NEAR loanword/hiatus words must not emit [ɛː] variants
# ---------------------------------------------------------------------------
def test_m2_residual_non_near_loanwords_no_square_merger(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    for word in ("wiener", "wieners", "ripieno", "indium", "christiania"):
        lifted = lift_word(records[word], tables)
        assert "NEAR" not in lifted.ea_ir, f"{word} lifted to NEAR: {lifted.ea_ir}"
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert not any("ɛː" in v for v in c2.variants), f"{word} emitted [ɛː]: {c2.variants}"


# ---------------------------------------------------------------------------
# L1: headless DRESS_RAISED consistency (-less suffix in _lookup_stem)
# ---------------------------------------------------------------------------
def test_l1_headless_dress_raised(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    lifted = lift_word(records["headless"], tables)
    assert "DRESS_RAISED" in lifted.ea_ir
    c2 = compile_late19_early20("headless", lifted.ea_ir, tables)
    assert c2.primary == "ˈhɪdləs"
