"""Regression tests for both Red-Team Pass 28 findings (P28-M1 and P28-M2)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ea_ipa.ingest import RawLexiconRecord, tokenize_raw_uk_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.rules import RulePipelineError
from ea_ipa.tables import DEFAULT_DATA_DIR, CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def tables() -> CuratedTables:
    return load_curated_tables()


# ---------------------------------------------------------------------------
# P28-M1: R01_w_loss is a no-op without W_DROP & never strips STRESS1 from schwa
# ---------------------------------------------------------------------------
def test_p28_m1_w_loss_noop_without_w_drop_and_rejects_stressed_schwa(
    tables: CuratedTables, tmp_path: Path
) -> None:
    # 1. Explicitly stressed weak schwa MUST fail validation (with or without W_DROP)
    for bad_ir in (
        ("STRESS1", "COMMA"),
        ("STRESS1", "P", "COMMA"),
        ("STRESS1", "HAPPY"),
        ("STRESS1", "W_DROP", "COMMA"),
        ("STRESS1", "K", "COMMA", "W_DROP", "LOT"),
    ):
        with pytest.raises(RulePipelineError, match="stressed weak nucleus"):
            compile_early19("bad", bad_ir, tables)
        with pytest.raises(RulePipelineError, match="stressed weak nucleus"):
            compile_late19_early20("bad", bad_ir, tables)

    # 2. Tampering forby_paragoge.tsv override_ir to STRESS1 COMMA fails load_curated_tables
    cur = tmp_path / "tables_bad_schwa"
    shutil.copytree(DEFAULT_DATA_DIR / "tables", cur)
    p = cur / "forby_paragoge.tsv"
    txt = p.read_text(encoding="utf-8")
    p.write_text(
        txt.replace("STRESS1 V START R_CODA M COMMA N T", "STRESS1 COMMA", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Uncompilable override_ir"):
        load_curated_tables(cur)

    # 3. No spurious R01_w_loss firing on inputs without W_DROP
    res = compile_early19("cat", ("STRESS1", "K", "TRAP", "T"), tables)
    assert "R01_w_loss" not in res.applied_rules
    assert res.primary == "ˈkæt"

    # 4. Positive guard: genuine W_DROP leaving 1 full vowel STILL strips redundant leading STRESS1
    res_w = compile_early19("wood", ("STRESS1", "W_DROP", "FOOT", "D"), tables)
    assert "R01_w_loss" in res_w.applied_rules
    assert res_w.primary == "ʊd"


# ---------------------------------------------------------------------------
# P28-M2: Phoneme-driven hyphenated compound onset anchoring
# ---------------------------------------------------------------------------
def test_p28_m2_phoneme_driven_hyphenated_onsets(tables: CuratedTables) -> None:
    cases = [
        # Single-phoneme digraphs must NOT steal left coda consonant across hyphen
        ("non-science", "nˌɒnsˈaɪəns", "ˌnɑnˈsɒɪəns", "ˌnɑnˈsaːns"),
        ("on-schedule", "ˌɒnʃˈɛdjuːl", "ˌɑnˈʃɛdʉːl", "ˌɑnˈʃɛdʉːl"),
        ("non-scythe", "nˌɒnsˈaɪð", "ˌnɑnˈsɒɪð", "ˌnɑnˈsɒɪð"),
        ("non-quiche", "nˌɒnkˈiːʃ", "ˌnɑnˈkɪiʃ", "ˌnɑnˈkɪiʃ"),
        ("non-queue", "nˌɒnkjˈuː", "ˌnɑnˈkʉː", "ˌnɑnˈkʉː"),
        ("non-sword", "nˌɒnsˈɔːd", "ˌnɑnˈsɔːd", "ˌnɑnˈsɔːd"),
        ("non-two", "nˌɒntˈuː", "ˌnɑnˈtʉː", "ˌnɑnˈtʉː"),
        # Valid Greek/English 2- and 3-consonant clusters stay intact in onset
        ("anti-christ", "ˈæntikɹˌaɪst", "ˈæntəˌkɹɒɪst", "ˈæntəˌkɹɒɪst"),
        ("re-phrase", "ɹˌiːfɹˈeɪz", "ˌɹɪiˈfɹeːz", "ˌɹɪiˈfɹeːz"),
        ("non-sclerosis", "nˌɒnsklˈəɹəʊsɪs", "ˌnɑnˈsklʌɹʊusəs", "ˌnɑnˈsklʌɹʊusəs"),
        ("anti-thwart", "ˌæntiθwˈɔːt", "ˌæntəˈθwɔːt", "ˌæntəˈθwɔːʔ"),
        # Silent-h vowel-initial heads keep left coda consonant & feed glottaling
        ("half-hour", "hˈɑːfˌaʊə", "ˈhaːfˌɛʉə", "ˈhaːfˌaː"),
        ("out-hour", "ˈaʊtˌaʊə", "ˈɛʉtˌɛʉə", "ˈɛʉʔˌaː"),
        ("cat-heir", "ˈkætˌɛə", "ˈkætˌɛə", "ˈkæʔˌɛə"),
        ("over-hour", "ˈəʊvəɹˌaʊə", "ˈʊuwəˌɹɛʉə", "ˈʊuvəˌɹaː"),
        # Positive guards: cross-hyphen false clusters still split cleanly
        ("ice-cream", "ˈaɪskɹˌiːm", "ˈɒɪsˌkɹɪim", "ˈɒɪsˌkɹɪim"),
        ("post-war", "pˈəʊstwˌɔː", "ˈpʊustˌwɔː", "ˈpʊustˌwɔː"),
        ("vice-president", "vˌaɪspɹˈɛzɪdənt", "ˌwɒɪsˈpɹɛzədənt", "ˌvɒɪsˈpɹɛzədənt"),
        ("cat-race", "kˈætɹˌeɪs", "ˈkætˌɹeːs", "ˈkæʔˌɹeːs"),
        ("non-sphere", "nˌɒnsfˈɪə", "ˌnɑnˈsfɪə", "ˌnɑnˈsfɪə"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
