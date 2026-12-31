"""Regression tests for all 5 Red-Team Pass 19 findings (H1-H3, M1, L1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.export.canonical import read_canonical_json, read_canonical_tsv
from ea_ipa.ingest import RawLexiconRecord
from ea_ipa.ipa_validate import join_ipa_tokens_safely, validate_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import Period
from ea_ipa.tables import load_curated_tables


# ---------------------------------------------------------------------------
# H1: Stress-boundary-aware ('t', 'ʃ') / ('d', 'ʒ') in join_ipa_tokens_safely
# ---------------------------------------------------------------------------
def test_h1_join_ipa_tokens_safely_and_w_loss_stress_boundary_affricates() -> None:
    tables = load_curated_tables()

    # Direct join_ipa_tokens_safely cases (must stop syllable scan at ˈ / ˌ)
    assert join_ipa_tokens_safely(("p", "ɑ", "ˈ", "t", "ʃ", "æ"), Period.EARLY19) == "pɑˈtʃæ"
    assert join_ipa_tokens_safely(("æ", "t", "ʃ", "ˈ", "p", "ɑ"), Period.EARLY19) == "ætʃˈpɑ"
    assert join_ipa_tokens_safely(("æ", "d", "ʒ", "ˈ", "p", "ɑ"), Period.EARLY19) == "ædʒˈpɑ"
    # Preserve pairwise bijection on 2-token vowelless & cross-syllable compound
    assert join_ipa_tokens_safely(("t", "ʃ"), Period.EARLY19) == "t.ʃ"
    assert join_ipa_tokens_safely(("ˈ", "f", "ʊ", "t", "ʃ", "ɑ", "p"), Period.EARLY19) == "ˈfʊt.ʃɑp"

    # Compiler + rule_w_loss cases across both periods
    ir_cases = [
        ("TRAP", "T", "SH", "SYL", "P", "LOT", "STRESS1", "W_DROP", "LOT"),
        ("TRAP", "D", "ZH", "SYL", "P", "LOT", "STRESS1", "W_DROP", "LOT"),
        ("TRAP", "D", "ZH", "STRESS1", "P", "LOT"),
    ]
    for ir in ir_cases:
        for period, comp in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            res = comp("test", ir, tables)
            v = validate_ipa(res.primary, period)
            assert v.valid, f"{period.value} {ir} -> {res.primary!r}: {v.errors}"


# ---------------------------------------------------------------------------
# H2: Consecutive initial W_DROP + doomed R_CODA/L_OLD before SYL
# ---------------------------------------------------------------------------
def test_h2_consecutive_initial_w_drop_before_rcoda_syl() -> None:
    tables = load_curated_tables()
    cases = [
        ("W_DROP", "W_DROP", "TRAP", "R_CODA", "SYL", "FOOT", "STRESS1", "LOT"),
        ("W_DROP", "W_DROP", "TRAP", "L_OLD", "SYL", "SHORT_U", "STRESS1", "LOT"),
        ("W_DROP", "W_DROP", "TRAP", "R_CODA", "SYL", "COMMA", "STRESS1", "LOT"),
        ("STRESS1", "W_DROP", "W_DROP", "TRAP", "R_CODA", "SYL", "FOOT", "LOT"),
    ]
    for ir in cases:
        ir_w = tuple("W" if t == "W_DROP" else t for t in ir)
        for period, comp in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            comp("test", ir_w, tables)
            res = comp("test", ir, tables)
            v = validate_ipa(res.primary, period)
            assert v.valid, f"{period.value} {ir} -> {res.primary!r}: {v.errors}"
            assert not res.primary.startswith(".")


# ---------------------------------------------------------------------------
# H3: Step 2.5 peeking past R_CODA on _LOCAL_EWAR_HIATUS_RE (steward/brewery)
# ---------------------------------------------------------------------------
def test_h3_step25_peeks_past_rcoda_on_ewar_hiatus() -> None:
    tables = load_curated_tables()
    records = [
        RawLexiconRecord(
            "steward", "ipa_dict_en_uk", ("s", "t", "ˈ", "ʊə", "ə"), (("s", "t", "ˈ", "ʊə", "ə"),)
        ),
        RawLexiconRecord(
            "stewart", "ipa_dict_en_uk", ("s", "t", "ˈ", "ʊə", "ɪ"), (("s", "t", "ˈ", "ʊə", "ɪ"),)
        ),
        RawLexiconRecord(
            "brewery", "britfone", ("b", "r", "ˈ", "ʊə", "ʊ"), (("b", "r", "ˈ", "ʊə", "ʊ"),)
        ),
        RawLexiconRecord(
            "steward", "britfone", ("s", "t", "ˈ", "ʊə", "ʊ"), (("s", "t", "ˈ", "ʊə", "ʊ"),)
        ),
    ]
    for rec in records:
        lifted = lift_word(rec, tables)
        for period, comp in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            res = comp(rec.word, lifted.ea_ir, tables, flags=lifted.flags)
            v = validate_ipa(res.primary, period)
            assert v.valid, f"{rec.word} ({period.value}) -> {res.primary!r}: {v.errors}"


# ---------------------------------------------------------------------------
# M1: Bare CR (\r) rejection in read_canonical_tsv and read_canonical_json
# ---------------------------------------------------------------------------
def test_m1_bare_cr_rejected_in_canonical_tsv_and_json(tmp_path: Path) -> None:
    hdr = b"word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
    row1 = b"cat\tk\xc3\xa6t\t\ttea_early19\tTRAP\t\tsrc"
    row2 = b"dog\td\xc9\x94\xcb\x90\xc9\xa1\t\ttea_early19\tCLOTH\t\tsrc\n"

    # 1. Trailing bare CR at EOF
    p_eof = tmp_path / "eof_cr.tsv"
    p_eof.write_bytes(hdr + row1 + b"\r")
    with pytest.raises(ValueError, match="carriage-return"):
        read_canonical_tsv(p_eof)

    # 2. Embedded bare CR splitting a single line into two rows
    p_mid = tmp_path / "mid_cr.tsv"
    p_mid.write_bytes(hdr + row1 + b"\r" + row2)
    with pytest.raises(ValueError, match="carriage-return"):
        read_canonical_tsv(p_mid)

    # 3. Pure CR-delimited TSV
    p_pure = tmp_path / "pure_cr.tsv"
    p_pure.write_bytes(hdr[:-1] + b"\r" + row1 + b"\r")
    with pytest.raises(ValueError, match="carriage-return"):
        read_canonical_tsv(p_pure)

    # 4. Valid CRLF TSV still passes cleanly
    p_crlf = tmp_path / "valid_crlf.tsv"
    p_crlf.write_bytes(hdr[:-1] + b"\r\n" + row1 + b"\r\n")
    assert len(read_canonical_tsv(p_crlf)) == 1

    # 5. Bare CR in canonical JSON rejected
    p_json = tmp_path / "bare_cr.json"
    p_json.write_bytes(b'{"period": "empty", "entry_count": 0, "entries": []}\r')
    with pytest.raises(ValueError, match="carriage-return"):
        read_canonical_json(p_json)


# ---------------------------------------------------------------------------
# L1: Vowelless multi-L interjection ('p', 'l', 't', 'l') compiles cleanly
# ---------------------------------------------------------------------------
def test_l1_vowelless_multi_l_interjection_compiles_cleanly() -> None:
    tables = load_curated_tables()
    rec = RawLexiconRecord("pltl", "britfone", ("p", "l", "t", "l"), (("p", "l", "t", "l"),))
    lifted = lift_word(rec, tables)
    assert "vowelless_interjection" in lifted.flags
    for period, comp in (
        (Period.EARLY19, compile_early19),
        (Period.LATE19_EARLY20, compile_late19_early20),
    ):
        res = comp("pltl", lifted.ea_ir, tables, flags=lifted.flags)
        assert res.primary == "pltl"
        assert validate_ipa(res.primary, period, require_nucleus=False).valid
