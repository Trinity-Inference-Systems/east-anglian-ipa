"""Regression tests for all 4 Red-Team Pass 20 findings (H1, M1-M2, L1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.export.canonical import read_canonical_json, read_canonical_jsonl, read_canonical_tsv
from ea_ipa.export.mfa import read_mfa_dictionary
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.ipa_validate import is_ctrl_char, validate_ipa, validate_lexicon_entry
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import CuratedTables, _read_tsv, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# H1: Vowelless r/ɹ non-rhoticity & empty/modifier-only rejection in lift_word
# ---------------------------------------------------------------------------
def test_h1_vowelless_non_rhoticity_and_empty_rejection() -> None:
    tables = load_curated_tables()
    for word, toks, exp_ipa in (
        ("brr", ("b", "r"), "b"),
        ("grr", ("ɡ", "ɹ"), "ɡ"),
    ):
        lifted = lift_word(RawLexiconRecord(word, "britfone", toks, (toks,)), tables)
        for period, comp in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            res = comp(word, lifted.ea_ir, tables, flags=lifted.flags)
            assert res.primary == exp_ipa
            assert validate_ipa(res.primary, period, require_nucleus=False).valid

    # Empty, modifier-only, and r/ɹ-only inputs must raise ValueError inside lift_word
    for bad_toks in ((), ("ˈ",), ("ˌ",), ("ː",), ("ʲ",), ("r",), ("ɹ",), ("r", "ɹ")):
        with pytest.raises(ValueError, match="No surviving segments"):
            lift_word(RawLexiconRecord("x", "britfone", bad_toks, (bad_toks,)), tables)


# ---------------------------------------------------------------------------
# M1: UTF-8 BOM / U+FEFF rejected across MFA, canonical readers, & validator
# ---------------------------------------------------------------------------
def test_m1_bom_zwnbsp_rejected_everywhere(tmp_path: Path) -> None:
    assert is_ctrl_char("\ufeff")

    # 1. Leading BOM in MFA dict
    p_mfa = tmp_path / "bom.dict"
    p_mfa.write_bytes(b"\xef\xbb\xbfcat\tk \xc3\xa6 t\n")
    with pytest.raises(ValueError, match="control character"):
        read_mfa_dictionary(p_mfa, period=Period.EARLY19)

    # 2. Embedded U+FEFF on row 2 of canonical TSV
    p_tsv = tmp_path / "mid_bom.tsv"
    p_tsv.write_text(
        "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
        "\ufeffcat\tkæt\t\ttea_early19\tTRAP\t\tsrc\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="control character"):
        read_canonical_tsv(p_tsv)

    # 3. BOM in canonical JSON / JSONL
    p_json = tmp_path / "bom.json"
    p_json.write_bytes(b'\xef\xbb\xbf{"period":"empty","entry_count":0,"entries":[]}\n')
    with pytest.raises(ValueError, match="control character"):
        read_canonical_json(p_json)

    p_jsonl = tmp_path / "bom.jsonl"
    p_jsonl.write_bytes(b"\xef\xbb\xbf{}\n")
    with pytest.raises(ValueError, match="control character"):
        read_canonical_jsonl(p_jsonl)

    # 4. Direct validate_lexicon_entry rejects U+FEFF in word / source / metadata
    bad_entry = LexiconEntry(
        word="\ufeffcat", period=Period.EARLY19, ipa_primary="kæt", source="src"
    )
    with pytest.raises(ValueError, match="control character"):
        validate_lexicon_entry(bad_entry, "test")


# ---------------------------------------------------------------------------
# M2: tables._read_tsv rejects bare CR and C0/C1/Unicode line separators/BOM
# ---------------------------------------------------------------------------
def test_m2_curated_tsv_reader_rejects_bare_cr_and_control_chars(tmp_path: Path) -> None:
    cols = ("word", "citation", "notes")

    p_cr = tmp_path / "cr.tsv"
    p_cr.write_bytes(b"word\tcitation\tnotes\nold\tcit\tn\rcold\tcit\tn\n")
    with pytest.raises(ValueError, match="carriage-return"):
        _read_tsv(p_cr, cols)

    ctrl_chars = ("\x00", "\x0b", "\x0c", "\x1c", "\x85", "\u2028", "\u2029", "\ufeff")
    for idx, ch in enumerate(ctrl_chars):
        p_ctl = tmp_path / f"ctl_{idx}.tsv"
        p_ctl.write_text(f"word\tcitation\tnotes\nold{ch}\tcit\tn\n", encoding="utf-8")
        with pytest.raises(ValueError, match="control character"):
            _read_tsv(p_ctl, cols)

    # Valid CRLF curated TSV still loads cleanly
    p_ok = tmp_path / "ok.tsv"
    p_ok.write_bytes(b"word\tcitation\tnotes\r\nold\tcit\tn\r\n")
    assert _read_tsv(p_ok, cols) == [{"word": "old", "citation": "cit", "notes": "n"}]


# ---------------------------------------------------------------------------
# L1: CLOTH consistency on tong/tonged, uncrossable, offal, pronghorn, bogbean, cofferdam
# ---------------------------------------------------------------------------
def test_l1_cloth_tong_uncrossable_and_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_early = {
        "tong": "tɔːŋ",
        "tongs": "tɔːŋz",
        "tonged": "tɔːŋd",
        "uncrossed": "ʌnˈkɹɔːst",
        "uncrossable": "ʌnˈkɹɔːsəbl̩",
        "offal": "ˈɔːfəl",
        "pronghorn": "ˈpɹɔːŋhɔːn",
        "bogbean": "ˈbɔːɡbɪin",
        "cofferdam": "ˈkɔːfəˌdæm",
    }
    for word, exp_e19 in expected_early.items():
        lifted = lift_word(records[word], tables)
        assert "CLOTH" in lifted.ea_ir, f"{word} missing CLOTH: {lifted.ea_ir}"
        c1 = compile_early19(word, lifted.ea_ir, tables)
        assert c1.primary == exp_e19, f"{word}: {c1.primary!r} != {exp_e19!r}"
