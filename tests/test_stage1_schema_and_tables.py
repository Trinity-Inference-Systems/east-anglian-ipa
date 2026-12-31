"""Stage 1 Gate Tests: Schema closure, IPA validator, anti-contamination guards, and tables."""

from __future__ import annotations

import unicodedata

import pytest

from ea_ipa.ipa_validate import (
    InvalidIPATokenError,
    normalize_ipa,
    tokenize_ipa,
    validate_eair,
    validate_ipa,
)
from ea_ipa.schema import (
    EAIR_ALL_SYMBOLS,
    EAIR_CONSONANTS,
    EAIR_PROSODY,
    EAIR_VOWELS,
    FORBIDDEN_MODERN_TOKENS,
    IPA_LATE_GLOTTAL_CONSONANTS,
    VALID_IPA_TOKENS,
    Period,
)
from ea_ipa.tables import load_curated_tables, load_gold_benchmarks


class TestSchemaClosure:
    def test_eair_partitions_are_disjoint(self) -> None:
        assert EAIR_VOWELS.isdisjoint(EAIR_CONSONANTS)
        assert EAIR_VOWELS.isdisjoint(EAIR_PROSODY)
        assert EAIR_CONSONANTS.isdisjoint(EAIR_PROSODY)
        assert EAIR_VOWELS | EAIR_CONSONANTS | EAIR_PROSODY == EAIR_ALL_SYMBOLS

    def test_early19_forbids_glottals_and_late_permits_them(self) -> None:
        for glottal in IPA_LATE_GLOTTAL_CONSONANTS:
            assert glottal not in VALID_IPA_TOKENS[Period.EARLY19]
            assert glottal in VALID_IPA_TOKENS[Period.LATE19_EARLY20]

    def test_no_forbidden_modern_token_in_valid_sets(self) -> None:
        for period in Period:
            overlap = VALID_IPA_TOKENS[period] & FORBIDDEN_MODERN_TOKENS
            assert not overlap, f"Forbidden tokens leaked into {period}: {overlap}"

    def test_all_valid_ipa_tokens_are_nfc(self) -> None:
        for period in Period:
            for tok in VALID_IPA_TOKENS[period]:
                assert tok == unicodedata.normalize("NFC", tok), f"Non-NFC token {tok!r}"


class TestIPAValidator:
    @pytest.mark.parametrize(
        ("ipa", "period", "expected_tokens"),
        [
            ("meːd", Period.EARLY19, ("m", "eː", "d")),
            ("mæɪd", Period.EARLY19, ("m", "æɪ", "d")),
            ("mʊun", Period.EARLY19, ("m", "ʊu", "n")),
            ("mʌʊn", Period.EARLY19, ("m", "ʌʊ", "n")),
            ("tʃɐtʃ", Period.EARLY19, ("tʃ", "ɐ", "tʃ")),
            ("ˈwɪlədʒ", Period.EARLY19, ("ˈ", "w", "ɪ", "l", "ə", "dʒ")),
            ("lɒɪn", Period.EARLY19, ("l", "ɒɪ", "n")),
            ("ˈwɔːʔə", Period.LATE19_EARLY20, ("ˈ", "w", "ɔː", "ʔ", "ə")),
            ("ˈpeːˀpə", Period.LATE19_EARLY20, ("ˈ", "p", "eː", "ˀp", "ə")),
            ("ˈlɪʔl̩", Period.LATE19_EARLY20, ("ˈ", "l", "ɪ", "ʔ", "l̩")),
        ],
    )
    def test_valid_canonical_ipa(
        self, ipa: str, period: Period, expected_tokens: tuple[str, ...]
    ) -> None:
        res = validate_ipa(ipa, period)
        assert res.valid, f"Expected valid for {ipa!r} ({period}): {res.errors}"
        assert res.tokens == expected_tokens
        assert tokenize_ipa(ipa, period) == expected_tokens

    @pytest.mark.parametrize(
        ("bad_ipa", "period", "reason"),
        [
            ("", Period.EARLY19, "empty"),
            ("ˈwɔːʔə", Period.EARLY19, "glottal stop forbidden in early19"),
            ("ˈpeːˀpə", Period.EARLY19, "glottal reinforcement forbidden in early19"),
            ("ʋɛɹə", Period.LATE19_EARLY20, "modern Norwich labiodental r"),
            ("bɛɫ", Period.EARLY19, "dark velarized l"),
            ("bɛɫ", Period.LATE19_EARLY20, "dark velarized l"),
            ("geːt", Period.EARLY19, "ASCII g instead of IPA ɡ"),
            ("rʊd", Period.EARLY19, "ASCII r instead of IPA ɹ"),
            ("lɒt", Period.EARLY19, "standalone rounded LOT ɒ"),
            ("ˈsɪtiː", Period.LATE19_EARLY20, "HAPPY-tensing iː"),
            ("ˈwɑntɪd", Period.EARLY19, "unstressed weak ɪ not neutralized to ə"),
            ("ˈɹæbɪt", Period.LATE19_EARLY20, "unstressed weak ɪ not neutralized to ə"),
            ("kaːː", Period.EARLY19, "double length mark"),
            ("ˈˈkaː", Period.EARLY19, "adjacent stress marks"),
            ("kaːˈ", Period.EARLY19, "trailing stress mark"),
            ("kɑː", Period.EARLY19, "RP back START ɑː"),
            ("meɪd", Period.EARLY19, "RP merged FACE eɪ"),
            ("mənəʊ", Period.EARLY19, "RP merged GOAT əʊ"),
            ("pstk", Period.EARLY19, "no vocalic nucleus"),
        ],
    )
    def test_rejects_contaminants_and_malformed_ipa(
        self, bad_ipa: str, period: Period, reason: str
    ) -> None:
        res = validate_ipa(bad_ipa, period)
        assert not res.valid, f"Validator failed to reject {bad_ipa!r} ({reason})"

    def test_nfd_non_nfc_rejected(self) -> None:
        # 'l' + combining vertical line below (U+0329) is already NFC; construct an NFD char
        nfd = unicodedata.normalize("NFD", "ˈwɪlədʒ") + "\u0301"
        res = validate_ipa(nfd, Period.EARLY19)
        assert not res.valid

    def test_tokenize_raises_on_unknown_char(self) -> None:
        with pytest.raises(InvalidIPATokenError):
            tokenize_ipa("b$t", Period.EARLY19)

    def test_validate_eair_checks_symbols(self) -> None:
        assert validate_eair(("M", "FACE_I", "D")) == ()
        assert validate_eair(()) != ()
        assert validate_eair(("M", "BOGUS_VOWEL")) != ()

    def test_normalize_ipa_idempotent(self) -> None:
        sample = "  ˈwɪlədʒ  "
        once = normalize_ipa(sample)
        assert normalize_ipa(once) == once == "ˈwɪlədʒ"


class TestCuratedTablesAndGoldOracles:
    def test_all_curated_tables_load_cleanly(self) -> None:
        tables = load_curated_tables()
        assert len(tables.short_u_include) >= 30
        assert len(tables.short_u_exclude) >= 15
        assert tables.short_u_include.isdisjoint(tables.short_u_exclude)

        assert len(tables.nurse_checked_include) >= 30
        assert len(tables.nurse_checked_exclude) >= 20
        assert tables.nurse_checked_include.isdisjoint(tables.nurse_checked_exclude)

        assert len(tables.dress_raised) >= 10
        assert len(tables.trap_raised) >= 10
        assert len(tables.face_goat_overrides) >= 40
        assert len(tables.l_loss_old) >= 10
        assert len(tables.w_loss_initial) >= 5
        assert len(tables.w_loss_unstressed) >= 10
        assert len(tables.forby_paragoge) >= 10
        assert len(tables.dialect_entries) >= 50

        # Canonical guard sanity checks
        assert "home" in tables.short_u_include
        assert "coal" in tables.short_u_exclude
        assert "church" in tables.nurse_checked_include
        assert "fern" in tables.nurse_checked_exclude
        assert "old" in tables.l_loss_old
        assert "woman" in tables.w_loss_initial
        assert "sermon" in tables.forby_paragoge

    def test_gold_benchmarks_load_and_validate_both_periods(self) -> None:
        early = load_gold_benchmarks(Period.EARLY19)
        late = load_gold_benchmarks(Period.LATE19_EARLY20)

        assert len(early) >= 100
        assert len(late) >= 100

        # Verify key period contrasts exist in gold sets
        early_map = {rec.word: rec for rec in early}
        late_map = {rec.word: rec for rec in late}

        # /v/->[w] primary in early19 vs recessive variant in late19_early20
        assert early_map["village"].expected_primary == "ˈwɪlədʒ"
        assert late_map["village"].expected_primary == "ˈvɪlədʒ"
        assert "ˈwɪlədʒ" in late_map["village"].expected_variants

        # Glottaling absent in early19 vs present in late19_early20
        assert early_map["water"].expected_primary == "ˈwɔːtə"
        assert late_map["water"].expected_primary == "ˈwɔːʔə"
        assert early_map["paper"].expected_primary == "ˈpeːpə"
        assert late_map["paper"].expected_primary == "ˈpeːˀpə"

        # Smoothing conservative in early19 vs active in late19_early20
        assert early_map["player"].expected_primary == "ˈplæɪə"
        assert late_map["player"].expected_primary == "plæː"
        assert early_map["doing"].expected_primary == "ˈdʉːən"
        assert late_map["doing"].expected_primary == "dɜːn"

        # NEAR/SQUARE distinct in early19; emerging merged variant in late19_early20
        assert early_map["beer"].expected_primary != early_map["bear"].expected_primary
        assert "bɛː" in late_map["beer"].expected_variants
        assert "bɛː" in late_map["bear"].expected_variants
