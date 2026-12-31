"""Tier 1 Fuzzer: Hypothesis property-based fuzzing over arbitrary EA-IR, raw IPA, and phrases."""

from __future__ import annotations

import unicodedata

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ea_ipa.export.espeak_ng import espeak_to_ipa_tokens, ipa_to_espeak_phonemes
from ea_ipa.export.mfa import format_mfa_phones
from ea_ipa.export.neural_tts import build_phoneme_id_map, project_ipa_string
from ea_ipa.ingest import RawLexiconRecord
from ea_ipa.ipa_validate import normalize_ipa, tokenize_ipa, validate_ipa
from ea_ipa.lift import lift_word
from ea_ipa.postlex import PhraseToken, compile_phrase
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import (
    EAIR_FREE_VOWELS,
    EAIR_SHORT_VOWELS,
    EAIR_UNSTRESSED_VOWELS,
    IPA_LATE_GLOTTAL_CONSONANTS,
    Period,
)
from ea_ipa.tables import load_curated_tables

_TABLES = load_curated_tables()
_ID_MAPS = {p: build_phoneme_id_map(p) for p in Period}

_STRESSED_VOWELS = sorted(EAIR_SHORT_VOWELS | EAIR_FREE_VOWELS)
_UNSTRESSED_VOWELS = sorted(EAIR_UNSTRESSED_VOWELS)
_ONSET_CONSONANTS = [
    "P", "B", "T", "D", "K", "G", "F", "V", "TH", "DH", "S", "Z",
    "SH", "H", "CH", "JH", "M", "N", "L", "R", "W", "W_DROP", "Y",
]
_CODA_CONSONANTS = [
    "P", "B", "T", "D", "K", "G", "F", "V", "TH", "DH", "S", "Z",
    "SH", "CH", "JH", "M", "N", "NG", "L", "R_CODA",
]

# Raw UK IPA tokens for fuzzing the lifter directly
_RAW_UK_VOWELS = [
    "ɪ", "ɛ", "æ", "ʌ", "ɒ", "ʊ", "ə", "iː", "uː", "ɑː", "ɔː", "ɜː",
    "eɪ", "əʊ", "aɪ", "ɔɪ", "aʊ", "ɪə", "ɛə", "ʊə", "i",
]
_RAW_UK_CONSONANTS = [
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z",
    "ʃ", "h", "tʃ", "dʒ", "m", "n", "ŋ", "l", "ɹ", "w", "j",
]


@st.composite
def valid_eair_words(draw: st.DrawFn) -> tuple[str, tuple[str, ...]]:
    """Generate arbitrary 1-to-4 syllable phonotactically plausible EA-IR words."""
    n_syl = draw(st.integers(min_value=1, max_value=4))
    primary_idx = draw(st.integers(min_value=0, max_value=n_syl - 1))
    tokens: list[str] = []

    for s in range(n_syl):
        is_primary = s == primary_idx
        # Check previous syllable's tail BEFORE appending STRESS1 so STRESS1 doesn't mask
        # an open vowel or R_CODA (prevents 'əˈʊ' and 'COMMA STRESS1 W_DROP' collisions).
        prev_needs_onset = bool(
            tokens
            and (
                tokens[-1] in (EAIR_SHORT_VOWELS | EAIR_FREE_VOWELS | EAIR_UNSTRESSED_VOWELS)
                or tokens[-1] == "R_CODA"
            )
        )
        if n_syl > 1 and is_primary:
            tokens.append("STRESS1")

        min_onset = 1 if prev_needs_onset else 0
        onset_len = draw(st.integers(min_value=min_onset, max_value=2))
        if onset_len == 1:
            c = draw(st.sampled_from(_ONSET_CONSONANTS))
            # Avoid W_DROP on primary-stressed syllable or after open vowel/R_CODA
            if (prev_needs_onset or is_primary) and c == "W_DROP":
                c = "N"
            tokens.append(c)
        elif onset_len == 2:
            c1 = draw(st.sampled_from(["P", "B", "T", "D", "K", "G", "F", "V", "S", "H", "M"]))
            c2 = draw(st.sampled_from(["R", "L", "Y", "W"]))
            tokens.extend([c1, c2])

        # Nucleus: stressed syllable gets a full vowel; unstressed gets unstressed vowel
        if is_primary or n_syl == 1:
            nuc = draw(st.sampled_from(_STRESSED_VOWELS))
            tokens.append(nuc)
        else:
            nuc = draw(st.sampled_from(_UNSTRESSED_VOWELS))
            tokens.append(nuc)

        # Checked short vowels cannot stand in open hiatus before another vowel; require coda
        # if not the final syllable, or optional coda otherwise
        min_coda = 1 if (nuc in EAIR_SHORT_VOWELS and s < n_syl - 1) else 0
        coda_len = draw(st.integers(min_value=min_coda, max_value=2))
        if coda_len >= 1:
            if s == n_syl - 1 and not is_primary and tokens[-1] == "WEAK_KIT":
                tokens.append(draw(st.sampled_from(["D", "Z", "T", "N", "NG_UNSTRESSED"])))
            else:
                coda = draw(st.sampled_from(_CODA_CONSONANTS))
                if min_coda == 1 and coda == "R_CODA":
                    coda = "N"
                tokens.append(coda)
        if coda_len == 2:
            tokens.append(draw(st.sampled_from(["T", "D", "S", "Z"])))

    word = draw(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz",
            min_size=2,
            max_size=14,
        )
    )
    return word, tuple(tokens)


@st.composite
def raw_uk_lexicon_records(draw: st.DrawFn) -> RawLexiconRecord:
    """Generate arbitrary synthetic Britfone/ipa_dict UK records to fuzz ``lift_word``."""
    n_syl = draw(st.integers(min_value=1, max_value=4))
    primary_idx = draw(st.integers(min_value=0, max_value=n_syl - 1))
    toks: list[str] = []
    for s in range(n_syl):
        if draw(st.booleans()):
            toks.append(draw(st.sampled_from(_RAW_UK_CONSONANTS)))
        if s == primary_idx:
            toks.append("ˈ")
        toks.append(draw(st.sampled_from(_RAW_UK_VOWELS)))
        if draw(st.booleans()):
            toks.append(draw(st.sampled_from(_RAW_UK_CONSONANTS)))
    word = draw(st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=12))
    src = draw(st.sampled_from(["britfone", "ipa_dict_en_uk"]))
    return RawLexiconRecord(
        word=word,
        uk_source=src,
        uk_tokens=tuple(toks),
        uk_all_prons=(tuple(toks),),
        cmu_phones=None,
    )


@settings(
    max_examples=1000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(sample=valid_eair_words())
def test_fuzz_eair_compilation_invariants_and_adapters(
    sample: tuple[str, tuple[str, ...]],
) -> None:
    """Property fuzz: closed alphabet, anti-contamination, determinism, & adapter round-trips."""
    word, ea_ir = sample

    for period, compiler in (
        (Period.EARLY19, compile_early19),
        (Period.LATE19_EARLY20, compile_late19_early20),
    ):
        r1 = compiler(word, ea_ir, _TABLES)
        r2 = compiler(word, ea_ir, _TABLES)
        # 1. Pure determinism
        assert r1 == r2

        # 2. Derivation chain continuity
        for s_prev, s_next in zip(r1.derivation, r1.derivation[1:], strict=False):
            assert s_prev.after == s_next.before

        # 3. Validate primary & all variants strictly
        for ipa in (r1.primary, *r1.variants):
            assert ipa == unicodedata.normalize("NFC", ipa)
            assert normalize_ipa(normalize_ipa(ipa)) == normalize_ipa(ipa)
            val = validate_ipa(ipa, period)
            assert val.valid, f"Fuzz violation for {word!r} {ea_ir} ({period}): {val.errors}"

            # 4. Early19 NEVER emits glottals
            if period == Period.EARLY19:
                for g in IPA_LATE_GLOTTAL_CONSONANTS:
                    assert g not in ipa

            # 5. eSpeak NG bijective round-trip (zero data loss!)
            es = ipa_to_espeak_phonemes(ipa, period)
            back = espeak_to_ipa_tokens(es)
            orig_no_dots = tuple(t for t in tokenize_ipa(ipa, period) if t != ".")
            assert back == orig_no_dots, f"eSpeak round-trip mismatch: {ipa} -> {es} -> {back}"

            # 6. Neural TTS native ID map 100% coverage (zero <unk>)
            id_map = _ID_MAPS[period]
            for tok in tokenize_ipa(ipa, period):
                assert tok in id_map

            # 7. Stock projections never crash and return non-empty strings
            for target in ("piper_en_gb", "kokoro_gb"):
                proj, _collapsed = project_ipa_string(ipa, period, target)
                assert proj

            # 8. MFA phone list non-empty
            assert len(format_mfa_phones(ipa, period)) >= 1


@settings(
    max_examples=800,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rec=raw_uk_lexicon_records())
def test_fuzz_lifter_to_compiler_end_to_end(rec: RawLexiconRecord) -> None:
    """Property fuzz: any synthetic raw UK record lifts & compiles cleanly across both periods."""
    lifted = lift_word(rec, _TABLES)
    for period, compiler in (
        (Period.EARLY19, compile_early19),
        (Period.LATE19_EARLY20, compile_late19_early20),
    ):
        compiled = compiler(rec.word, lifted.ea_ir, _TABLES, flags=lifted.flags)
        assert validate_ipa(compiled.primary, period).valid
        for v in compiled.variants:
            assert validate_ipa(v, period).valid


@settings(
    max_examples=400,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    words=st.lists(valid_eair_words(), min_size=1, max_size=6),
    period=st.sampled_from([Period.EARLY19, Period.LATE19_EARLY20]),
)
def test_fuzz_postlex_phrases(
    words: list[tuple[str, tuple[str, ...]]],
    period: Period,
) -> None:
    """Property fuzz: arbitrary multi-word phrases pass post-lexical sandhi & validation."""
    pts = [PhraseToken(w, ir, stressed=(i % 2 == 0)) for i, (w, ir) in enumerate(words)]
    res = compile_phrase(pts, period, _TABLES)
    assert validate_ipa(res.ipa, period, allow_multiword=True).valid
    if period == Period.EARLY19:
        assert "ʔ" not in res.ipa
