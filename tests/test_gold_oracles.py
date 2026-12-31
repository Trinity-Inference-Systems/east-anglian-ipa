"""Stage 2 Gate Tests: 100% pass across all cited Gold Oracles and Dialect Lexis/Toponyms."""

from __future__ import annotations

import pytest

from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import GoldRecord, Period
from ea_ipa.tables import CuratedTables, DialectLexisRow, load_curated_tables, load_gold_benchmarks

_TABLES = load_curated_tables()
_EARLY19_GOLD = load_gold_benchmarks(Period.EARLY19)
_LATE_GOLD = load_gold_benchmarks(Period.LATE19_EARLY20)


@pytest.fixture(scope="module")
def tables() -> CuratedTables:
    return _TABLES


@pytest.mark.parametrize(
    "record",
    _EARLY19_GOLD,
    ids=[f"early19:{r.word}" for r in _EARLY19_GOLD],
)
def test_early19_gold_benchmark(record: GoldRecord, tables: CuratedTables) -> None:
    result = compile_early19(record.word, record.ea_ir, tables)
    assert result.period == Period.EARLY19
    assert result.primary == record.expected_primary, (
        f"tea_early19 primary mismatch for {record.word!r}: "
        f"got {result.primary!r}, expected {record.expected_primary!r}; "
        f"rules={result.applied_rules}"
    )
    assert set(result.variants) == set(record.expected_variants), (
        f"tea_early19 variants mismatch for {record.word!r}: "
        f"got {result.variants!r}, expected {record.expected_variants!r}"
    )


@pytest.mark.parametrize(
    "record",
    _LATE_GOLD,
    ids=[f"late19_early20:{r.word}" for r in _LATE_GOLD],
)
def test_late19_early20_gold_benchmark(record: GoldRecord, tables: CuratedTables) -> None:
    result = compile_late19_early20(record.word, record.ea_ir, tables)
    assert result.period == Period.LATE19_EARLY20
    assert result.primary == record.expected_primary, (
        f"tea_late19_early20 primary mismatch for {record.word!r}: "
        f"got {result.primary!r}, expected {record.expected_primary!r}; "
        f"rules={result.applied_rules}"
    )
    assert set(result.variants) == set(record.expected_variants), (
        f"tea_late19_early20 variants mismatch for {record.word!r}: "
        f"got {result.variants!r}, expected {record.expected_variants!r}"
    )


@pytest.mark.parametrize(
    "row",
    _TABLES.dialect_entries,
    ids=[f"dialect:{r.word}" for r in _TABLES.dialect_entries],
)
def test_dialect_lexis_and_toponyms_derive_cleanly(
    row: DialectLexisRow, tables: CuratedTables
) -> None:
    early = compile_early19(row.word, row.ea_ir, tables)
    late = compile_late19_early20(row.word, row.ea_ir, tables)

    assert early.primary == row.early19_ipa, (
        f"Dialect early19 mismatch for {row.word!r}: "
        f"got {early.primary!r}, expected {row.early19_ipa!r}"
    )
    assert late.primary == row.late19_early20_ipa, (
        f"Dialect late19_early20 mismatch for {row.word!r}: "
        f"got {late.primary!r}, expected {row.late19_early20_ipa!r}"
    )
    assert set(late.variants) == set(row.late19_early20_variants), (
        f"Dialect late19_early20 variants mismatch for {row.word!r}: "
        f"got {late.variants!r}, expected {row.late19_early20_variants!r}"
    )
