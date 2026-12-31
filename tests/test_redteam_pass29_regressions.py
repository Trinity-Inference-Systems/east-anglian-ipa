"""Regression tests for all 4 Red-Team Pass 29 findings (P29-M1..M2, P29-L1..L2)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ea_ipa.export.canonical import (
    read_canonical_tsv,
    write_canonical_json,
    write_canonical_jsonl,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import export_espeak_ng
from ea_ipa.export.mfa import export_mfa_dictionary
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon, tokenize_raw_uk_ipa
from ea_ipa.ipa_validate import is_ctrl_char, validate_lexicon_entry
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import DEFAULT_DATA_DIR, CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# P29-M1: R03_vw_merger merges syllable-onset V before syllabic L/N -> W COMMA L/N
# ---------------------------------------------------------------------------
def test_p29_m1_vw_merger_before_syllabic_lateral_and_nasal(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env

    # Real seed-corpus entry: navelwort
    lr = lift_word(records["navelwort"], tables)
    c1 = compile_early19("navelwort", lr.ea_ir, tables, flags=lr.flags)
    c2 = compile_late19_early20("navelwort", lr.ea_ir, tables, flags=lr.flags)
    assert c1.primary == "ˈneːwəlwɔːt"
    assert c2.primary == "ˈneːvl̩wɔːʔ"
    assert "ˈneːwəlwɔːʔ" in c2.variants

    # Direct EA-IR with syllabic-context L (and doomed R_CODA before L)
    direct_cases = [
        ("devil", ("STRESS1", "D", "DRESS", "V", "L"), "ˈdɛwəl", "ˈdɛvl̩", "ˈdɛwəl"),
        ("shovel", ("STRESS1", "SH", "STRUT", "V", "L"), "ˈʃʌwəl", "ˈʃʌvl̩", "ˈʃʌwəl"),
        ("navel", ("STRESS1", "N", "FACE_I", "V", "L"), "ˈneːwəl", "ˈneːvl̩", "ˈneːwəl"),
        ("navel", ("STRESS1", "N", "FACE_I", "V", "R_CODA", "L"), "ˈneːwəl", "ˈneːvl̩", "ˈneːwəl"),
    ]
    for word, ir, exp_e19, exp_l19, exp_var in direct_cases:
        ce = compile_early19(word, ir, tables)
        cl = compile_late19_early20(word, ir, tables)
        assert ce.primary == exp_e19, f"{word} e19: {ce.primary!r} != {exp_e19!r}"
        assert cl.primary == exp_l19, f"{word} l19: {cl.primary!r} != {exp_l19!r}"
        assert exp_var in cl.variants, f"{word} missing recessive [w] variant: {cl.variants!r}"

    # Positive guards: coda /v/ before non-syllabic L+V stays [v] in both periods
    for word, exp in (("bravely", "ˈbɹeːvlə"), ("cleveland", "ˈklɪivlənd")):
        if word in records:
            lr_g = lift_word(records[word], tables)
            assert compile_early19(word, lr_g.ea_ir, tables).primary == exp


# ---------------------------------------------------------------------------
# P29-M2: Hyphenated consonant-letter vowel-initial heads preserve left coda
# ---------------------------------------------------------------------------
def test_p29_m2_hyphenated_vowel_initial_initialisms_yttrium_and_homage(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("cat-x-ray", "kˈætˌɛksɹˌeɪ", "ˈkætˌɛksˌɹæɪ", "ˈkæʔˌɛˀksˌɹæɪ"),
        ("non-x-ray", "nˌɒnˈɛksɹˌeɪ", "ˌnɑnˈɛksˌɹæɪ", "ˌnɑnˈɛˀksˌɹæɪ"),
        ("sub-x-ray", "sˌʌbˈɛksɹˌeɪ", "ˌsʌbˈɛksˌɹæɪ", "ˌsʌbˈɛˀksˌɹæɪ"),
        ("over-x-ray", "ˌəʊvəɹˈɛksɹˌeɪ", "ˌʊuwəˈɹɛksˌɹæɪ", "ˌʊuvəˈɹɛˀksˌɹæɪ"),
        ("cat-yttrium", "kˈætˌɪtɹɪəm", "ˈkætˌɪtɹɪəm", "ˈkæʔˌɪtɹɪəm"),
        ("non-yttrium", "nˌɒnˈɪtɹɪəm", "ˌnɑnˈɪtɹɪəm", "ˌnɑnˈɪtɹɪəm"),
        ("cat-h-bomb", "kˈætˌeɪtʃbɒm", "ˈkætˌeːtʃbɑm", "ˈkæʔˌeːtʃbɑm"),
        ("cat-s-curve", "kˈætˌɛskɜːv", "ˈkætˌɛsˌkɐv", "ˈkæʔˌɛsˌkɐv"),
        ("bus-s-curve", "bˈʌsˌɛskɜːv", "ˈbʌsˌɛsˌkɐv", "ˈbʌsˌɛsˌkɐv"),
        ("cat-mri", "kˈætˌɛmɑːɹaɪ", "ˈkætˌɛmaːɹɒɪ", "ˈkæʔˌɛmaːɹɒɪ"),
        ("ram-mri", "ɹˈæmˌɛmɑːɹaɪ", "ˈɹæmˌɛmaːɹɒɪ", "ˈɹæmˌɛmaːɹɒɪ"),
        ("non-fbi", "nˌɒnˌɛfbiːˈaɪ", "ˌnɑnˌɛfbɪiˈɒɪ", "ˌnɑnˌɛfbɪiˈɒɪ"),
        ("half-fbi", "hˌɑːfˌɛfbiːˈaɪ", "ˌhaːfˌɛfbɪiˈɒɪ", "ˌhaːfˌɛfbɪiˈɒɪ"),
        ("cat-homage", "kˈætˌɒmɪdʒ", "ˈkætˌɑmədʒ", "ˈkæʔˌɑmədʒ"),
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
# P29-L1: Unicode Cf format/bidi-spoofing characters rejected everywhere
# ---------------------------------------------------------------------------
def test_p29_l1_unicode_cf_format_chars_rejected_everywhere(tmp_path: Path) -> None:
    cf_chars = ("\u200b", "\u200c", "\u200d", "\u2060", "\u00ad", "\u202e", "\u2066", "\ufeff")
    for ch in cf_chars:
        assert is_ctrl_char(ch), f"is_ctrl_char missed U+{ord(ch):04X}"

    for idx, ch in enumerate(("\u200b", "\u202e", "\u00ad")):
        bad = LexiconEntry(f"ma{ch}de", Period.EARLY19, "meːd")
        with pytest.raises(ValueError, match="Illegal control character"):
            validate_lexicon_entry(bad, f"cf_{idx}")
        with pytest.raises(ValueError, match="Illegal control character"):
            write_canonical_tsv([bad], tmp_path / f"cf_{idx}.tsv")
        with pytest.raises(ValueError, match="Illegal control character"):
            write_canonical_json([bad], tmp_path / f"cf_{idx}.json")
        with pytest.raises(ValueError, match="Illegal control character"):
            write_canonical_jsonl([bad], tmp_path / f"cf_{idx}.jsonl")
        with pytest.raises(ValueError, match="Illegal control character"):
            export_mfa_dictionary([bad], Period.EARLY19, tmp_path / f"mfa_{idx}")
        with pytest.raises(ValueError, match="Illegal control character"):
            export_espeak_ng([bad], Period.EARLY19, tmp_path / f"espeak_{idx}")

    # Tampered TSV with embedded ZWSP must fail read_canonical_tsv
    p_tsv = tmp_path / "zwsp.tsv"
    p_tsv.write_text(
        "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
        "ma\u200bde\tmeːd\t\ttea_early19\tFACE_I\t\tbritfone\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Illegal control character"):
        read_canonical_tsv(p_tsv)


# ---------------------------------------------------------------------------
# P29-L2: short_u_goat_goose.tsv validates historical_set enum strictly
# ---------------------------------------------------------------------------
def test_p29_l2_short_u_table_validates_historical_set_enum(tmp_path: Path) -> None:
    cur = tmp_path / "tables_bad_hist"
    shutil.copytree(DEFAULT_DATA_DIR / "tables", cur)
    p = cur / "short_u_goat_goose.tsv"
    txt = p.read_text(encoding="utf-8")
    assert "\tGOAT_I\t" in txt
    p.write_text(txt.replace("\tGOAT_I\t", "\tBOGUS_SET\t", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid historical_set"):
        load_curated_tables(cur)
