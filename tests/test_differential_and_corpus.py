"""Tier 4 Corpus Gate: Differential Britfone vs ipa_dict & full 67,327-word dry-run invariants."""

from __future__ import annotations

from pathlib import Path

from ea_ipa.audit import audit_corpus, diff_periods
from ea_ipa.cli import build_period_entries
from ea_ipa.ingest import (
    RAW_DIR,
    RawLexiconRecord,
    _select_best_uk_pron,
    load_base_lexicon,
    load_britfone,
    load_cmudict,
    load_ipa_dict_en_uk,
)
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.schema import Period
from ea_ipa.tables import load_curated_tables

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def test_differential_britfone_vs_ipa_dict_overlap() -> None:
    """Differential oracle: compare Britfone vs ipa_dict on overlapping words."""
    bf = load_britfone(Path(RAW_DIR / "britfone.main.3.0.1.csv"))
    ipa = load_ipa_dict_en_uk(Path(RAW_DIR / "ipa_dict_en_UK.txt"))
    cmu = load_cmudict(Path(RAW_DIR / "cmudict.dict"))

    overlap = sorted(set(bf.keys()) & set(ipa.keys()))
    exact = 0
    errors = 0
    for w in overlap:
        b_toks = _select_best_uk_pron(w, bf[w])
        i_toks = _select_best_uk_pron(w, ipa[w])
        c_toks = cmu[w][0] if w in cmu else None
        try:
            lb = lift_word(RawLexiconRecord(w, "britfone", b_toks, tuple(bf[w]), c_toks), _TABLES)
            li = lift_word(
                RawLexiconRecord(w, "ipa_dict_en_uk", i_toks, tuple(ipa[w]), c_toks), _TABLES
            )
            eb = compile_early19(w, lb.ea_ir, _TABLES, flags=lb.flags).primary
            ei = compile_early19(w, li.ea_ir, _TABLES, flags=li.flags).primary
            if eb == ei:
                exact += 1
        except Exception:
            errors += 1

    assert errors == 0, f"Differential Britfone vs ipa_dict had {errors} crashes"
    # After fixing ipa_dict ɪəʊ, phantom ˌi, and unstressed ʊə, exact agreement must stay > 83%
    assert exact / len(overlap) > 0.83


def test_full_67k_corpus_dry_run_zero_validation_failures() -> None:
    """Compile ALL 67,327+ base + curated dialect words in BOTH periods and audit 100%."""
    early = build_period_entries(Period.EARLY19, _LEX, _TABLES)
    late = build_period_entries(Period.LATE19_EARLY20, _LEX, _TABLES)

    assert len(early) == len(late)
    assert len(early) >= 67350

    rep_e = audit_corpus(early, Period.EARLY19, sample_size=200)
    rep_l = audit_corpus(late, Period.LATE19_EARLY20, sample_size=200)

    assert rep_e.validation_failures == 0
    assert rep_l.validation_failures == 0

    # Statistical LSA sanity bounds across the full English lexicon
    assert 0.65 < rep_e.split_ratios["face_i_share"] < 0.88
    assert 0.75 < rep_e.split_ratios["goat_i_share"] < 0.95
    assert 0.35 < rep_e.split_ratios["nurse_chk_share"] < 0.70

    # Period-isolation statistical sanity
    assert "ʔ" not in rep_e.phoneme_histogram
    assert rep_l.phoneme_histogram["ʔ"] > 10000
    assert rep_e.phoneme_histogram["ɐ"] > 1000
    assert rep_l.phoneme_histogram["ɐ"] > 1000

    diff = diff_periods(early, late)
    assert diff["changed_primary"] > 20000
    assert diff["delta_reasons"]["glottalization"] > 15000
    assert diff["delta_reasons"]["vw_shift"] > 2000
