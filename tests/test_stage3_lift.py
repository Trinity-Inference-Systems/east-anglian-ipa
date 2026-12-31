"""Stage 3 Gate Tests: End-to-end raw-lexicon lifting -> compilation on Gold & 5k pilot."""

from __future__ import annotations

import collections

import pytest

from ea_ipa.ingest import load_base_lexicon, load_unisyn_optional, verify_raw_checksums
from ea_ipa.ipa_validate import validate_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import GoldRecord, Period
from ea_ipa.tables import CuratedTables, load_curated_tables, load_gold_benchmarks

_TABLES = load_curated_tables()
_LEXICON = load_base_lexicon()
_EARLY19_GOLD = load_gold_benchmarks(Period.EARLY19)
_LATE_GOLD = load_gold_benchmarks(Period.LATE19_EARLY20)


@pytest.fixture(scope="module")
def tables() -> CuratedTables:
    return _TABLES


def test_raw_manifest_checksums_all_verified() -> None:
    checks = verify_raw_checksums()
    assert checks == {
        "britfone": True,
        "ipa_dict_en_uk": True,
        "cmudict": True,
    }


def test_base_lexicon_coverage_and_counts() -> None:
    assert _LEXICON.britfone_count >= 15000
    assert _LEXICON.ipa_dict_count >= 65000
    assert _LEXICON.cmu_count >= 120000
    assert len(_LEXICON.records) >= 65000


def test_optional_unisyn_parser(tmp_path) -> None:  # type: ignore[no-untyped-def]
    sample = tmp_path / "unisyn_sample.txt"
    sample.write_text(
        "# sample unisyn entries\n"
        "church:NN:ch @@r ch:100\n"
        "moan:NN:m ou n:50\n",
        encoding="utf-8",
    )
    parsed = load_unisyn_optional(sample)
    assert parsed["church"] == ("ch", "@@r", "ch")
    assert parsed["moan"] == ("m", "ou", "n")


@pytest.mark.parametrize(
    "record",
    _EARLY19_GOLD,
    ids=[f"lift_early19:{r.word}" for r in _EARLY19_GOLD],
)
def test_end_to_end_lift_and_compile_early19_gold(
    record: GoldRecord, tables: CuratedTables
) -> None:
    """Lift directly from RAW Britfone/ipa_dict + CMUdict (NOT gold EA-IR) and verify match."""
    raw = _LEXICON.records[record.word]
    lifted = lift_word(raw, tables)
    compiled = compile_early19(record.word, lifted.ea_ir, tables)
    assert compiled.primary == record.expected_primary, (
        f"End-to-end early19 mismatch for {record.word!r}: "
        f"raw={raw.uk_tokens} ({raw.uk_source}) cmu={raw.cmu_phones} -> "
        f"lifted={lifted.ea_ir} -> got {compiled.primary!r}, expected {record.expected_primary!r}"
    )
    assert set(compiled.variants) == set(record.expected_variants)


@pytest.mark.parametrize(
    "record",
    _LATE_GOLD,
    ids=[f"lift_late:{r.word}" for r in _LATE_GOLD],
)
def test_end_to_end_lift_and_compile_late19_early20_gold(
    record: GoldRecord, tables: CuratedTables
) -> None:
    """Lift directly from RAW Britfone/ipa_dict + CMUdict and verify late19_early20 match."""
    raw = _LEXICON.records[record.word]
    lifted = lift_word(raw, tables)
    compiled = compile_late19_early20(record.word, lifted.ea_ir, tables)
    assert compiled.primary == record.expected_primary, (
        f"End-to-end late19_early20 mismatch for {record.word!r}: "
        f"raw={raw.uk_tokens} ({raw.uk_source}) cmu={raw.cmu_phones} -> "
        f"lifted={lifted.ea_ir} -> got {compiled.primary!r}, expected {record.expected_primary!r}"
    )
    assert set(compiled.variants) == set(record.expected_variants)


def test_5000_word_stratified_pilot_zero_errors(tables: CuratedTables) -> None:
    """Lift & compile 5,000 stratified real English words across BOTH periods with 0 failures."""
    all_words = sorted(_LEXICON.records.keys())
    # Deterministic stratified slice across alphabetical & source distribution
    step = max(1, len(all_words) // 5000)
    pilot_words = all_words[::step][:5000]
    assert len(pilot_words) == 5000

    ambiguity_counts: collections.Counter[str] = collections.Counter()
    for w in pilot_words:
        raw = _LEXICON.records[w]
        lifted = lift_word(raw, tables)
        for amb in lifted.ambiguities:
            ambiguity_counts[amb.split(":", 1)[0]] += 1

        early = compile_early19(w, lifted.ea_ir, tables)
        late = compile_late19_early20(w, lifted.ea_ir, tables)

        assert validate_ipa(early.primary, Period.EARLY19).valid
        assert validate_ipa(late.primary, Period.LATE19_EARLY20).valid
        for v in early.variants:
            assert validate_ipa(v, Period.EARLY19).valid
        for v in late.variants:
            assert validate_ipa(v, Period.LATE19_EARLY20).valid

    # Ensure no unexpected unhandled errors occurred; ambiguity types are logged cleanly
    assert sum(ambiguity_counts.values()) < 500
