"""Regression tests for all 4 Red-Team Pass 18 findings (H1, M1-M2, L1)."""

from __future__ import annotations

import pytest

from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa, validate_mfa_phone_sequence
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import Period
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# H1: Non-rhoticity crash classes in lift_word -> compiler (silent rh & CURE_THOUGHT yod)
# ---------------------------------------------------------------------------
def test_h1_silent_rh_and_cure_thought_yod_drop() -> None:
    tables = load_curated_tables()
    synth_cases = [
        # H1.1: non-prevocalic silent Greek rh
        RawLexiconRecord(
            "rhythm",
            "ipa_dict_en_uk",
            ("ʊ", "w", "ɹ", "h", "ː", "ɡ", "ɪ"),
            (("ʊ", "w", "ɹ", "h", "ː", "ɡ", "ɪ"),),
        ),
        RawLexiconRecord("rhythm", "ipa_dict_en_uk", ("æ", "ɹ", "h"), (("æ", "ɹ", "h"),)),
        RawLexiconRecord(
            "myrrh",
            "britfone",
            ("m", "ɜː", "ɹ", "h", "t"),
            (("m", "ɜː", "ɹ", "h", "t"),),
        ),
        RawLexiconRecord(
            "rhythm",
            "britfone",
            ("ˈ", "æ", "r", "h", "j", "æ"),
            (("ˈ", "æ", "r", "h", "j", "æ"),),
        ),
        # H1.2: r/ɹ + j + ʊə/uə on CURE_THOUGHT words
        RawLexiconRecord("tour", "britfone", ("ɹ", "j", "ʊə"), (("ɹ", "j", "ʊə"),)),
        RawLexiconRecord("poor", "ipa_dict_en_uk", ("p", "r", "j", "uə"), (("p", "r", "j", "uə"),)),
        RawLexiconRecord(
            "detour",
            "britfone",
            ("d", "ɪ", "ˈ", "ɹ", "j", "ʊə"),
            (("d", "ɪ", "ˈ", "ɹ", "j", "ʊə"),),
        ),
    ]
    for rec in synth_cases:
        lifted = lift_word(rec, tables)
        for period, compiler in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            res = compiler(rec.word, lifted.ea_ir, tables, flags=lifted.flags)
            v = validate_ipa(res.primary, period)
            assert v.valid, f"{rec.word} {rec.uk_tokens} -> {res.primary!r}: {v.errors}"

    # Word-initial *your/yours* must still retain initial [j]
    your_res = compile_late19_early20("your", ("Y", "CURE_THOUGHT", "R_CODA"), tables)
    assert your_res.primary == "jɔː"


# ---------------------------------------------------------------------------
# M1: Phantom final ˌəʊ on unstressed trochaic -o(e)(s) stripped cleanly
# ---------------------------------------------------------------------------
def test_m1_final_trochee_o_phantom_stress_stripped(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_both: dict[str, tuple[str, str]] = {
        "potato": ("pəˈteːtʊu", "pəˈteːʔʊu"),
        "potatoes": ("pəˈteːtʊuz", "pəˈteːʔʊuz"),
        "tomato": ("təˈmaːtʊu", "təˈmaːʔʊu"),
        "tomatoes": ("təˈmaːtʊuz", "təˈmaːʔʊuz"),
        "tobacco": ("təˈbækʊu", "təˈbæˀkʊu"),
        "tobaccos": ("təˈbækʊuz", "təˈbæˀkʊuz"),
        "photo": ("ˈfʊutʊu", "ˈfʊuʔʊu"),
        "photos": ("ˈfʊutʊuz", "ˈfʊuʔʊuz"),
        "mexico": ("ˈmɛksəkʊu", "ˈmɛˀksəˀkʊu"),
        "monaco": ("ˈmɑnəkʊu", "ˈmɑnəˀkʊu"),
        "annatto": ("ˈænətʊu", "ˈænəʔʊu"),
        "calico": ("ˈkæləkʊu", "ˈkæləˀkʊu"),
        "calicoes": ("ˈkæləkʊuz", "ˈkæləˀkʊuz"),
        "medico": ("ˈmɛdəkʊu", "ˈmɛdəˀkʊu"),
        "medicos": ("ˈmɛdəkʊuz", "ˈmɛdəˀkʊuz"),
        "politico": ("pəˈlɪtəkʊu", "pəˈlɪʔəˀkʊu"),
        "politicos": ("pəˈlɪtəkʊuz", "pəˈlɪʔəˀkʊuz"),
        "portico": ("ˈpɔːtəkʊu", "ˈpɔːʔəˀkʊu"),
        "porticos": ("ˈpɔːtəkʊuz", "ˈpɔːʔəˀkʊuz"),
        "porticoes": ("ˈpɔːtəkʊuz", "ˈpɔːʔəˀkʊuz"),
        "simpatico": ("səmˈpætəkʊu", "səmˈpæʔəˀkʊu"),
        "magnifico": ("mæɡˈnɪfəkʊu", "mæɡˈnɪfəˀkʊu"),
        "beccafico": ("bɛˈkæfəkʊu", "bɛˈkæfəˀkʊu"),
        "cargo": ("ˈkaːɡʊu", "ˈkaːɡʊu"),
        "logos": ("ˈlʊuɡʊuz", "ˈlʊuɡʊuz"),
    }
    for word, (exp_e19, exp_l19) in expected_both.items():
        lifted = lift_word(records[word], tables)
        c1 = compile_early19(word, lifted.ea_ir, tables)
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"

    # Genuine -ose/-hose/-gnose words retain secondary stress
    for keep_s2 in ("adipose", "comatose", "glucose", "juxtapose", "pantyhose", "diagnose"):
        c2 = compile_late19_early20(keep_s2, lift_word(records[keep_s2], tables).ea_ir, tables)
        assert "ˌ" in c2.primary, f"{keep_s2} lost secondary stress: {c2.primary!r}"


# ---------------------------------------------------------------------------
# M2: Additional non-NEAR hiatus words must NOT emit [ɛː] variants
# ---------------------------------------------------------------------------
def test_m2_additional_non_near_hiatus_no_square_merger(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    non_near_words = (
        "vehement", "vehemence", "vehemently",
        "leotard", "leotards", "leonine",
        "peony", "peonies",
        "boliviano", "parmigiano",
        "pimiento", "pimientos",
        "iambic", "wienie", "wienies",
    )
    for word in non_near_words:
        lifted = lift_word(records[word], tables)
        assert "NEAR" not in lifted.ea_ir, f"{word} lifted to NEAR: {lifted.ea_ir}"
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert not any("ɛː" in v for v in c2.variants), f"{word} emitted [ɛː]: {c2.variants}"


# ---------------------------------------------------------------------------
# L1: Stripped MFA phone sequences reject non-prevocalic glottal + [j, w, ɹ]
# ---------------------------------------------------------------------------
def test_l1_mfa_stripped_rejects_non_prevocalic_glottal_glide() -> None:
    bad_seqs: list[tuple[str, ...]] = [
        ("æ", "ʔ", "j"),
        ("ʊ", "ʔ", "w"),
        ("t", "ɐ", "ˀk", "w"),
        ("ɛ", "ˀp", "j"),
        ("ʒ", "ɛ", "ˀp", "j", "d"),
        ("ɪ", "ˀt", "j"),
        ("æ", "ˀt", "w"),
    ]
    for seq in bad_seqs:
        with pytest.raises(ValueError, match="non-prevocalic"):
            validate_mfa_phone_sequence(seq, Period.LATE19_EARLY20, context="test")

    # Genuine stripped compounds (glottal + [ɹ, j, w] + vowel) remain valid
    good_seqs: list[tuple[str, ...]] = [
        ("b", "æ", "ˀk", "ɹ", "ʉː", "m"),
        ("b", "ʊu", "ʔ", "j", "aː", "d"),
        ("f", "ʊ", "ʔ", "w", "æɪ"),
        ("s", "æ", "ˀp", "w", "ʊ", "d"),
    ]
    for seq in good_seqs:
        validate_mfa_phone_sequence(seq, Period.LATE19_EARLY20, context="test")
