"""Regression tests for all 4 Red-Team Pass 24 findings (P24-M1..M3, P24-L1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_jsonl,
    read_canonical_tsv,
    write_canonical_json,
    write_canonical_jsonl,
    write_canonical_tsv,
)
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.ipa_validate import validate_lexicon_entry
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import DerivationStep, LexiconEntry, Period
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# P24-M1: DerivationStep write/read symmetry + metadata whitespace/duplicate checks
# ---------------------------------------------------------------------------
def test_p24_m1_derivation_and_metadata_validation_symmetry(tmp_path: Path) -> None:
    bad_entries = [
        # Empty / whitespace / padded rule_id
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            derivation=(DerivationStep("", ("M",), ("m",), ""),),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            derivation=(DerivationStep(" R08 ", ("M",), ("m",), ""),),
        ),
        # Empty / whitespace / NBSP before/after tokens
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            derivation=(DerivationStep("R08", ("",), ("m",), ""),),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            derivation=(DerivationStep("R08", ("   ",), ("m",), ""),),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            derivation=(DerivationStep("R08", ("M",), ("\u00a0",), ""),),
        ),
        # Whitespace-only / padded derivation note
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            derivation=(DerivationStep("R08", ("M",), ("m",), "   "),),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            derivation=(DerivationStep("R08", ("M",), ("m",), " note "),),
        ),
        # Whitespace-only / padded / duplicate flags, lexical_sets, source
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            lexical_sets=("   ",),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            lexical_sets=("\u00a0",),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            lexical_sets=("FACE_I", "FACE_I"),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            flags=(" foo ",),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            flags=("dup", "dup"),
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            source="   ",
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            source="\u00a0",
        ),
        LexiconEntry(
            word="made",
            period=Period.EARLY19,
            ipa_primary="meːd",
            source=" britfone ",
        ),
    ]
    for idx, entry in enumerate(bad_entries):
        with pytest.raises(ValueError):
            validate_lexicon_entry(entry, f"bad_{idx}")
        with pytest.raises(ValueError):
            write_canonical_tsv([entry], tmp_path / f"bad_{idx}.tsv")
        with pytest.raises(ValueError):
            write_canonical_json([entry], tmp_path / f"bad_{idx}.json", include_derivation=True)
        with pytest.raises(ValueError):
            write_canonical_jsonl([entry], tmp_path / f"bad_{idx}.jsonl", include_derivation=True)

    # Tampered canonical TSV with NBSP/space-padded/duplicate metadata must fail on read
    tsv_header = "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
    for idx, row in enumerate(
        (
            "made\tmeːd\t\ttea_early19\t   \t\tbritfone\n",
            "made\tmeːd\t\ttea_early19\tFACE_I,FACE_I\t\tbritfone\n",
            "made\tmeːd\t\ttea_early19\tFACE_I\t foo \tbritfone\n",
            "made\tmeːd\t\ttea_early19\tFACE_I\t\t\u00a0\n",
        )
    ):
        p = tmp_path / f"tamper_{idx}.tsv"
        p.write_text(tsv_header + row, encoding="utf-8")
        with pytest.raises(ValueError):
            read_canonical_tsv(p)

    # Tampered canonical JSON & JSONL with padded derivation/metadata must fail on read
    bad_obj = {
        "word": "made",
        "period": "tea_early19",
        "ipa_primary": "meːd",
        "ipa_variants": [],
        "ipa_tokens": [],
        "ea_ir": [],
        "lexical_sets": ["FACE_I"],
        "flags": [],
        "source": "britfone",
        "derivation": [{"rule_id": " R08 ", "before": ["M"], "after": ["m"], "note": ""}],
    }
    p_json = tmp_path / "tamper.json"
    p_json.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "dialect": "Traditional East Anglian",
                "period": "tea_early19",
                "entry_count": 1,
                "entries": [bad_obj],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        read_canonical_json(p_json)

    p_jsonl = tmp_path / "tamper.jsonl"
    p_jsonl.write_text(json.dumps(bad_obj) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_canonical_jsonl(p_jsonl)


# ---------------------------------------------------------------------------
# P24-M2: Latinate nitrate* keeps tautosyllabic onset /tɹ/ (no *nit+rate split)
# ---------------------------------------------------------------------------
def test_p24_m2_nitrate_keeps_onset_tr_without_bogus_glottal(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "nitrate": ("ˈnɒɪtɹeːt", "ˈnɒɪtɹeːʔ"),
        "nitrates": ("ˈnɒɪtɹeːts", "ˈnɒɪtɹeːʔs"),
        "nitrating": ("ˈnɒɪtɹeːtən", "ˈnɒɪtɹeːʔən"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        assert "STRESS2" not in lr.ea_ir, f"{word} injected bogus STRESS2: {lr.ea_ir}"
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"

    # Positive guards: genuine *nitwit*, *birthrate*, *uprate* stay compounds
    for word, exp_l19 in (
        ("birthrate", "ˈbɐθˌɹeːʔ"),
        ("uprate", "ˈʌˀpˌɹeːʔ"),
    ):
        lr = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c2.primary == exp_l19, f"{word}: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P24-M3: puffin(s) and politicking neutralize weak syllables to schwa
# ---------------------------------------------------------------------------
def test_p24_m3_puffin_and_politicking_no_false_kit_compound_stress(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "puffin": ("ˈpʌfən", "ˈpʌfən"),
        "puffins": ("ˈpʌfənz", "ˈpʌfənz"),
        "politicking": ("ˈpɑlətəkən", "ˈpɑləʔəˀkən"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        assert "STRESS2" not in lr.ea_ir, f"{word} injected bogus STRESS2: {lr.ea_ir}"
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"

    # Positive guards: genuine *bowfin*, *uptick*, *lipstick* keep secondary KIT stress
    for word, exp_l19 in (
        ("bowfin", "ˈbʌʊˌfɪn"),
        ("uptick", "ˈʌˀpˌtɪˀk"),
        ("lipstick", "ˈlɪˀpˌstɪˀk"),
    ):
        lr = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c2.primary == exp_l19, f"{word}: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P24-L1: Distant vowel-following prefix dis-/ex-/trans- must not split later /st/ onset
# ---------------------------------------------------------------------------
def test_p24_l1_distant_prefix_preserves_later_st_onset(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_early = {
        "disestablish": "ˌdɪsəˈstæbləʃ",
        "disestablished": "ˌdɪsəˈstæbləʃt",
        "disestablishment": "ˌdɪsəˈstæbləʃmənt",
        "existentialism": "ɛɡzəˈstɛnʃɪələzəm",
        "existentialist": "ɛɡzəˈstɛnʃɪələst",
        "transubstantiation": "tɹænsəbˌstænʃəˈeːʃən",
    }
    for word, exp_e19 in expected_early.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word}: {c1.primary!r} != {exp_e19!r}"

    # Positive guards: genuine dis-/mis-/ex-/trans- + C or /juː/ boundaries preserved
    for word, exp_e19 in (
        ("disuse", "dəsˈʉːs"),
        ("misused", "məsˈʉːzd"),
        ("excuse", "əksˈkʉːs"),
        ("mistranslated", "məstɹænsˈleːtəd"),
    ):
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word}: {c1.primary!r} != {exp_e19!r}"
