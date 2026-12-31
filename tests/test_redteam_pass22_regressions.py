"""Regression tests for all 4 Red-Team Pass 22 findings (M1-M2, L1-L2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import EAIR_VOWELS, Period
from ea_ipa.tables import CuratedTables, _read_tsv, load_curated_tables, load_gold_benchmarks


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# M1: tables._read_tsv rejects empty headwords, padded headwords/IPA, & blank lines
# ---------------------------------------------------------------------------
def test_m1_curated_tsv_rejects_empty_padded_and_blank_rows(tmp_path: Path) -> None:
    cols = ("word", "citation", "notes")

    # 1. Corrupt row with empty headword must raise (never silently drop!)
    g_empty = tmp_path / "empty_w"
    g_empty.mkdir()
    (g_empty / "tea_early19_gold.tsv").write_text(
        "word\tea_ir\texpected_primary\texpected_variants\tfeature_tags\tcitation\tnotes\n"
        "\tBOGUS_SYM\tINVALID_ʋɫ\t\ttag\tForby 1830\tcorrupt row\n"
        "cat\tK TRAP T\tkæt\t\ttrap\tForby 1830\tvalid\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Illegal whitespace or empty headword"):
        load_gold_benchmarks(Period.EARLY19, gold_dir=g_empty)

    # 2. Space-padded and NBSP-padded headwords must raise
    for idx, padded_w in enumerate((" cat ", "\u00a0dog\u00a0", " #comment")):
        p_ws = tmp_path / f"ws_{idx}.tsv"
        p_ws.write_text(f"word\tcitation\tnotes\n{padded_w}\tForby 1830\tn\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Illegal whitespace or empty headword"):
            _read_tsv(p_ws, cols)

    # 3. Space-padded / NBSP-padded IPA in gold benchmarks must be rejected by validate_ipa
    g_ipa = tmp_path / "ws_ipa"
    g_ipa.mkdir()
    (g_ipa / "tea_early19_gold.tsv").write_text(
        "word\tea_ir\texpected_primary\texpected_variants\tfeature_tags\tcitation\tnotes\n"
        "cat\tK TRAP T\t kæt \t\ttrap\tForby 1830\tspace padded\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid gold primary IPA"):
        load_gold_benchmarks(Period.EARLY19, gold_dir=g_ipa)

    # 4. Mid-file blank line must raise (and preserve accurate physical line numbers!)
    p_blank = tmp_path / "blank.tsv"
    p_blank.write_text(
        "word\tcitation\tnotes\nold\tForby 1830\tn\n\nbad word\tForby 1830\tn\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Blank line.*:3"):
        _read_tsv(p_blank, cols)


# ---------------------------------------------------------------------------
# M2: fluor* CURE paradigm consistency (including chlorofluorocarbons)
# ---------------------------------------------------------------------------
def test_m2_fluor_cure_paradigm_consistency(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_early = {
        "fluoresce": "ˈflɜːɹɛs",
        "fluorescing": "ˈflɜːɹɛsən",
        "fluorescence": "flɜːˈɹɛsəns",
        "fluorescein": "ˈflɜːɹəˌsɪin",
        "fluoridation": "ˌflɜːɹəˈdeːʃən",
        "fluoridated": "ˈflɜːɹəˌdeːtəd",
        "fluoride": "ˈflɜːɹɒɪd",
        "hydrofluoric": "ˌhɒɪdɹəˈflɜːɹək",
        "fluorocarbons": "ˈflɜːɹəˌkaːbənz",
        "chlorofluorocarbons": "ˌklɔːɹʊuˈflɜːɹəˌkaːbənz",
    }
    for word, exp_e19 in expected_early.items():
        lifted = lift_word(records[word], tables)
        assert "CURE" in lifted.ea_ir, f"{word} missing CURE: {lifted.ea_ir}"
        c1 = compile_early19(word, lifted.ea_ir, tables)
        assert c1.primary == exp_e19, f"{word}: {c1.primary!r} != {exp_e19!r}"

    # Non-fluor quor* words must remain NORTH [ɔː]
    for keep_north in ("quorum", "quorate"):
        if keep_north in records:
            lifted = lift_word(records[keep_north], tables)
            assert "CURE" not in lifted.ea_ir


# ---------------------------------------------------------------------------
# L1: Latinate/French -ple/-cle + -et/-y stems keep oral onset pl/kl
# ---------------------------------------------------------------------------
def test_l1_latinate_plet_clet_triply_keep_oral_onset(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_late = {
        "quadruplets": "ˈkwɑdɹʉːpləʔs",
        "quintuplets": "ˈkwɪntʉːpləʔs",
        "sextuplets": "ˈsɛˀkstʉːpləʔs",
        "triplet": "ˈtɹɪpləʔ",
        "triplets": "ˈtɹɪpləʔs",
        "couplet": "ˈkʌpləʔ",
        "couplets": "ˈkʌpləʔs",
        "chaplet": "ˈtʃæpləʔ",
        "circlet": "ˈsɐkləʔ",
        "triply": "ˈtɹɪplə",
        # True Germanic coda + -let/-ly remain glottal-reinforced
        "booklet": "ˈbʊˀkləʔ",
        "droplet": "ˈdɹɑˀpləʔ",
        "deeply": "ˈdɪiˀplə",
    }
    for word, exp_l19 in expected_late.items():
        lifted = lift_word(records[word], tables)
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c2.primary == exp_l19, f"{word}: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# L2: lexical_sets always matches actual vowel metaphonemes in final ea_ir
# ---------------------------------------------------------------------------
def test_l2_lexical_sets_synced_with_final_ea_ir(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    for word, exp_sets in (
        ("apple", ("TRAP_RAISED",)),
        ("bottle", ("LOT",)),
        ("little", ("KIT",)),
        ("able", ("FACE_I",)),
    ):
        lifted = lift_word(records[word], tables)
        assert lifted.lexical_sets == exp_sets
        assert lifted.lexical_sets == tuple(
            dict.fromkeys(t for t in lifted.ea_ir if t in EAIR_VOWELS)
        )

    # Synthetic Step 2.5 rewrite (FOOT -> GOOSE after LETTER+R_CODA)
    syn = lift_word(
        RawLexiconRecord(
            "steward", "britfone", ("s", "t", "ˈ", "ʊə", "ʊ"), (("s", "t", "ˈ", "ʊə", "ʊ"),)
        ),
        tables,
    )
    assert syn.lexical_sets == ("GOOSE", "LETTER")
    assert "FOOT" not in syn.lexical_sets
