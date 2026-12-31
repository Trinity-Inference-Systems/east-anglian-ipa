"""Regression tests for all 5 Red-Team Pass 26 findings (P26-M1..M3, P26-L1..L2)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_jsonl,
    write_canonical_json,
    write_canonical_jsonl,
)
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.ipa_validate import validate_lexicon_entry
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import DerivationStep, LexiconEntry, Period
from ea_ipa.tables import DEFAULT_DATA_DIR, CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# P26-M1: dys- coda /s/ preservation & restricted Greek sph- onset clusters
# ---------------------------------------------------------------------------
def test_p26_m1_dys_and_cross_morpheme_sph_preserve_coda_s(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        # 13 dys- + C words
        "dyslexia": ("dəsˈlɛksɪə", "dəsˈlɛˀksɪə"),
        "dyslexic": ("dəsˈlɛksək", "dəsˈlɛˀksəˀk"),
        "dyslexics": ("dəsˈlɛksəks", "dəsˈlɛˀksəˀks"),
        "dyspepsia": ("dəsˈpɛpsɪə", "dəsˈpɛˀpsɪə"),
        "dyspeptic": ("dəsˈpɛptək", "dəsˈpɛˀptəˀk"),
        "dysphasia": ("dəsˈfeːzɪə", "dəsˈfeːzɪə"),
        "dysphonia": ("dəsˈfʊunɪə", "dəsˈfʊunɪə"),
        "dysphoria": ("dəsˈfɔːɹɪə", "dəsˈfɔːɹɪə"),
        "dysplasia": ("dəsˈpleːzɪə", "dəsˈpleːzɪə"),
        "dysprosium": ("dəsˈpɹʊusɪəm", "dəsˈpɹʊusɪəm"),
        "dystopia": ("dəsˈtʊupɪə", "dəsˈtʊuˀpɪə"),
        "dystopian": ("dəsˈtʊupɪən", "dəsˈtʊuˀpɪən"),
        "dystrophic": ("dəsˈtɹɑfək", "dəsˈtɹɑfəˀk"),
        # 7 cross-morpheme s|ph words
        "phosphoric": ("fəsˈfɑɹək", "fəsˈfɑɹəˀk"),
        "blaspheme": ("blaːsˈfɪim", "blaːsˈfɪim"),
        "blasphemed": ("blaːsˈfɪimd", "blaːsˈfɪimd"),
        "blasphemer": ("blaːsˈfɪimə", "blaːsˈfɪimə"),
        "blasphemers": ("blaːsˈfɪiməz", "blaːsˈfɪiməz"),
        "blasphemes": ("blaːsˈfɪimz", "blaːsˈfɪimz"),
        "blaspheming": ("blaːsˈfɪimən", "blaːsˈfɪimən"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"

    # Positive guards: genuine Greek sph- roots retain ˈsf / ˌsf
    for word in ("atmosphere", "atmospheric", "biosphere", "asphyxia", "hemisphere"):
        lr = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert "ˈsf" in c2.primary or "ˌsf" in c2.primary, f"{word} lost sf onset: {c2.primary!r}"


# ---------------------------------------------------------------------------
# P26-M2: Non-NEAR FLEECE & FLEECE+schwa hiatus (mien + 25 learned hiatus words)
# ---------------------------------------------------------------------------
def test_p26_m2_non_near_fleece_and_learned_hiatus_no_merged_variant(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env

    # Outright FLEECE mis-transcription: mien -> mɪin (both periods, no variants)
    lr_mien = lift_word(records["mien"], tables)
    assert lr_mien.ea_ir == ("M", "FLEECE", "N")
    assert compile_early19("mien", lr_mien.ea_ir, tables).primary == "mɪin"
    cl_mien = compile_late19_early20("mien", lr_mien.ea_ir, tables)
    assert cl_mien.primary == "mɪin"
    assert cl_mien.variants == ()

    # All 20 Pass 26 M2 learned hiatus words + 5 bonus cousins (diarrhoea, gonorrhoea,
    # trachea, urea, colosseum) must NOT emit NEAR/SQUARE-merged [ɛː] variants
    non_near_words = (
        "paean", "paeans", "pean", "peans", "antipodean", "antipodeans",
        "euclidean", "protean",
        "apnoea", "dyspnoea", "ipomoea", "diarrhoea", "gonorrhoea",
        "nymphaea", "spiraea", "chorea", "barathea", "trachea", "urea", "colosseum",
        "pizzeria", "pizzerias", "galleria", "nicosia", "tanzania",
    )
    for word in non_near_words:
        lr = lift_word(records[word], tables)
        assert "NEAR" not in lr.ea_ir, f"{word} lifted to NEAR: {lr.ea_ir}"
        cl = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert not any("ɛː" in v for v in cl.variants), (
            f"{word} leaked spurious NEAR/SQUARE [ɛː] variant: {cl.variants!r}"
        )

    # Positive guards: Wells NEAR words *idea(s)*, *museum(s)*, *bacteria*, *nigeria* KEEP [ɛː]
    for word in ("idea", "ideas", "museum", "museums", "bacteria", "nigeria"):
        lr = lift_word(records[word], tables)
        assert "NEAR" in lr.ea_ir, f"{word} lost NEAR: {lr.ea_ir}"
        cl = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert any("ɛː" in v for v in cl.variants), f"{word} lost [ɛː] variant: {cl.variants!r}"


# ---------------------------------------------------------------------------
# P26-M3: Reject empty DerivationStep.before=() and after=() symmetrically
# ---------------------------------------------------------------------------
def test_p26_m3_reject_empty_derivation_before_or_after_sequences(tmp_path: Path) -> None:
    bad_before = LexiconEntry(
        word="made",
        period=Period.EARLY19,
        ipa_primary="meːd",
        ipa_tokens=("m", "eː", "d"),
        ea_ir=("M", "FACE_I", "D"),
        lexical_sets=("FACE_I",),
        source="britfone",
        derivation=(DerivationStep("R08", (), ("m",), ""),),
    )
    bad_after = LexiconEntry(
        word="made",
        period=Period.EARLY19,
        ipa_primary="meːd",
        ipa_tokens=("m", "eː", "d"),
        ea_ir=("M", "FACE_I", "D"),
        lexical_sets=("FACE_I",),
        source="britfone",
        derivation=(DerivationStep("R08", ("M",), (), ""),),
    )
    for idx, entry in enumerate((bad_before, bad_after)):
        with pytest.raises(ValueError, match="Empty derivation step"):
            validate_lexicon_entry(entry, f"bad_{idx}")
        with pytest.raises(ValueError, match="Empty derivation step"):
            write_canonical_json([entry], tmp_path / f"b_{idx}.json", include_derivation=True)
        with pytest.raises(ValueError, match="Empty derivation step"):
            write_canonical_jsonl([entry], tmp_path / f"b_{idx}.jsonl", include_derivation=True)

    # Also verify tampered JSON & JSONL files with before=[] or after=[] fail on read
    for idx, (bef, aft) in enumerate((([], ["m"]), (["M"], []))):
        rec_obj = {
            "word": "made",
            "period": "tea_early19",
            "ipa_primary": "meːd",
            "ipa_variants": [],
            "ipa_tokens": ["m", "eː", "d"],
            "ea_ir": ["M", "FACE_I", "D"],
            "lexical_sets": ["FACE_I"],
            "flags": [],
            "source": "britfone",
            "derivation": [{"rule_id": "R08", "before": bef, "after": aft, "note": ""}],
        }
        p_j = tmp_path / f"read_{idx}.json"
        p_j.write_text(
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "dialect": "Traditional East Anglian",
                    "period": "tea_early19",
                    "entry_count": 1,
                    "entries": [rec_obj],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Empty sequence in derivation"):
            read_canonical_json(p_j)

        p_jl = tmp_path / f"read_{idx}.jsonl"
        p_jl.write_text(json.dumps(rec_obj) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Empty sequence in derivation"):
            read_canonical_jsonl(p_jl)


# ---------------------------------------------------------------------------
# P26-L1: load_curated_tables compile-validates forby_paragoge.tsv override_ir
# ---------------------------------------------------------------------------
def test_p26_l1_load_curated_tables_rejects_uncompilable_paragoge_override_ir(
    tmp_path: Path,
) -> None:
    src_tables = DEFAULT_DATA_DIR / "tables"
    for idx, bad_ir in enumerate(("STRESS1 B COMMA M STRUT", "B")):
        cur = tmp_path / f"tables_{idx}"
        shutil.copytree(src_tables, cur)
        p = cur / "forby_paragoge.tsv"
        txt = p.read_text(encoding="utf-8")
        assert "STRESS1 V START R_CODA M COMMA N T" in txt
        p.write_text(
            txt.replace("STRESS1 V START R_CODA M COMMA N T", bad_ir, 1),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Uncompilable override_ir"):
            load_curated_tables(cur)


# ---------------------------------------------------------------------------
# P26-L2: Residual compounds elsewhere, voiceprint, fundraising, volkswagen
# ---------------------------------------------------------------------------
def test_p26_l2_elsewhere_voiceprint_fundraising_and_volkswagen_boundaries(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "elsewhere": ("ˈɛlsˌwɛə", "ˈɛlsˌwɛə"),
        "voiceprint": ("ˈwɔɪsˌpɹɪnt", "ˈvɔɪsˌpɹɪnt"),
        "fundraising": ("ˈfʌndˌɹæɪzən", "ˈfʌndˌɹæɪzən"),
        "volkswagen": ("ˈwʊulksˌwæɡən", "ˈvʊulksˌwæɡən"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
