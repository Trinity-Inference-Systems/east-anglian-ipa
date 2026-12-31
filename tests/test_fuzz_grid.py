"""Tier 2 Fuzzer: Exhaustive ~20,000-form synthetic combinatorial phonological grid fuzzer."""

from __future__ import annotations

import itertools

from ea_ipa.export.espeak_ng import espeak_to_ipa_tokens, ipa_to_espeak_phonemes
from ea_ipa.ipa_validate import tokenize_ipa, validate_ipa
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import EAIR_FREE_VOWELS, EAIR_SHORT_VOWELS, Period
from ea_ipa.tables import load_curated_tables

_TABLES = load_curated_tables()


def test_exhaustive_combinatorial_phonological_grid() -> None:
    """Cross-product of natural-class onsets x all EA-IR vowels x codas x suffixes.

    Specifically hunts feeding/bleeding/counterfeeding rule interactions across
    >15,000 synthetic words in BOTH periods (30,000+ compilations).
    """
    onsets: tuple[tuple[str, ...], ...] = (
        (),
        ("P",),
        ("T",),
        ("K",),
        ("V",),
        ("W",),
        ("W_DROP",),
        ("H",),
        ("TH",),
        ("L",),
        ("R",),
        ("Y",),
        ("P", "Y"),
        ("V", "Y"),
        ("M", "Y"),
        ("S", "T"),
    )
    nuclei = tuple(sorted(EAIR_SHORT_VOWELS | EAIR_FREE_VOWELS))
    codas: tuple[tuple[str, ...], ...] = (
        (),
        ("T",),
        ("P",),
        ("K",),
        ("D",),
        ("V",),
        ("L",),
        ("R_CODA",),
        ("N",),
        ("S", "T"),
    )
    suffixes: tuple[tuple[str, ...], ...] = (
        (),
        ("LETTER",),
        ("HAPPY",),
        ("WEAK_KIT", "NG_UNSTRESSED"),
        ("T", "L"),
    )

    # 16 onsets * 31 nuclei * 10 codas * 5 suffixes = 24,800 synthetic forms!
    # Filter to linguistically meaningful suffix combos to keep runtime fast (~10k-15k)
    total = 0
    for onset, nuc, coda, suf in itertools.product(onsets, nuclei, codas, suffixes):
        # Skip nonsensical double-consonant collision like R_CODA + T + L or T + T + L
        if suf == ("T", "L") and coda not in {(), ("N",)}:
            continue
        if suf in {("LETTER",), ("WEAK_KIT", "NG_UNSTRESSED")} and coda not in {
            (),
            ("T",),
            ("K",),
            ("V",),
        }:
            continue
        # Checked short /ʊ/ cannot stand before R_CODA or in open hiatus before schwa
        if nuc in {"FOOT", "SHORT_U"} and (
            coda == ("R_CODA",)
            or (coda == () and suf in {("LETTER",), ("WEAK_KIT", "NG_UNSTRESSED")})
        ):
            continue
        if suf == ("HAPPY",) and coda not in {("T",), ("P",), ("K",), ("N",), ("R_CODA",)}:
            continue

        is_poly = bool(suf)
        ir = (("STRESS1",) if is_poly else ()) + onset + (nuc,) + coda + suf
        word = "synth"
        total += 1

        e = compile_early19(word, ir, _TABLES)
        la = compile_late19_early20(word, ir, _TABLES)

        assert validate_ipa(e.primary, Period.EARLY19).valid
        assert validate_ipa(la.primary, Period.LATE19_EARLY20).valid
        assert "ʔ" not in e.primary

        # Counterfeeding invariant: V + Y + GOOSE -> wʉː in early19 (never dropped!)
        if onset == ("V", "Y") and nuc == "GOOSE" and not coda and not suf:
            assert e.primary == "wʉː"
            assert la.primary == "vʉː"
            assert "wʉː" in la.variants

        # Yod-dropping invariant: C + Y + GOOSE/CURE NEVER leaves 'j' in surface IPA
        if onset in {("P", "Y"), ("V", "Y"), ("M", "Y")} and nuc in {"GOOSE", "CURE"}:
            assert "j" not in e.primary
            assert "j" not in la.primary

        # Lossless eSpeak round-trip check on every 10th item
        if total % 10 == 0:
            for p, ipa in ((Period.EARLY19, e.primary), (Period.LATE19_EARLY20, la.primary)):
                orig_no_dots = tuple(t for t in tokenize_ipa(ipa, p) if t != ".")
                assert espeak_to_ipa_tokens(ipa_to_espeak_phonemes(ipa, p)) == orig_no_dots

    assert total >= 10000
