"""Regression tests proving EVERY ONE of the 17 Red-Team Pass 5 findings (C1-L3) is fixed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_jsonl,
    write_canonical_json,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import export_espeak_ng
from ea_ipa.export.mfa import read_mfa_dictionary
from ea_ipa.export.neural_tts import export_neural_native, export_neural_projected
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import join_ipa_tokens_safely, tokenize_ipa, validate_ipa
from ea_ipa.lift import lift_all_variants, lift_word
from ea_ipa.postlex import PhraseToken, compile_phrase
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import load_curated_tables

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _compile(word: str, period: Period) -> tuple[str, tuple[str, ...]]:
    raw = _LEX.records[word]
    lifted = lift_word(raw, _TABLES)
    fn = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    res = fn(word, lifted.ea_ir, _TABLES, flags=lifted.flags)
    return res.primary, res.variants


class TestPass5CriticalAndHighFixes:
    def test_c1_no_foot_initial_glottaling_before_full_unreduced_vowels(self) -> None:
        # Foot-initial stops before full unreduced vowels stay oral [t, p, k]
        oral_expected = {
            "daytime": "ˈdæɪtɒɪm",
            "airtime": "ˈɛətɒɪm",
            "airtight": "ˈɛətɒɪʔ",
            "eyetooth": "ˈɒɪtʊθ",
            "eyeteeth": "ˈɒɪtɪiθ",
            "caretaker": "ˈkɛəteːˀkə",
            "bartender": "ˈbaːtɛndə",
            "blowtorch": "ˈblʌʊtɔːtʃ",
            "foretaste": "ˈfɔːteːst",
            "detail": "ˈdɪitæɪl",
            "detour": "ˈdɪitɔː",
            "futile": "ˈfʉːtɒɪl",
            "avatar": "ˈævətaː",
            "accountability": "əkɛʉntəˈbɪləʔə",
            "carpark": "ˈkaːpaːˀk",
            "carpool": "ˈkaːpʉːl",
            "carport": "ˈkaːpɔːʔ",
            "beekeeper": "ˈbɪikɪiˀpə",
            "daycare": "ˈdæɪkɛə",
        }
        for w, exp in oral_expected.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"C1 {w!r}: got {got!r}, expected {exp!r}"

        # Direct pre-primary-stress synthetic input stays oral (never 'əʔˈæˀk')
        syn = compile_late19_early20(
            "attack", ("COMMA", "T", "STRESS1", "TRAP", "K"), _TABLES
        )
        assert syn.primary == "ətˈæˀk"

        # Weak syllables, word-final trochaic -o(s), and phrasal ˌV still glottalize
        assert _compile("butter", Period.LATE19_EARLY20)[0] == "ˈbʌʔə"
        assert _compile("ghetto", Period.LATE19_EARLY20)[0] == "ˈɡɛʔʊu"
        assert _compile("tomatoes", Period.LATE19_EARLY20)[0] == "təˈmaːʔʊuz"
        assert _compile("setup", Period.LATE19_EARLY20)[0] == "ˈsɛʔˌʌˀp"
        assert _compile("pickup", Period.LATE19_EARLY20)[0] == "ˈpɪˀkˌʌˀp"

    def test_c2_lexical_fleece_preserved_in_es_nouns_greek_plurals_and_series(self) -> None:
        fleece_words = (
            "shirtsleeves", "colleagues", "phonemes", "fanzines", "gametes",
            "aesthetes", "laureates", "crises", "theses", "diagnoses",
            "diabetes", "mercedes", "maldives", "series", "turnkey", "turnkeys",
        )
        for w in fleece_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɪi" in tokenize_ipa(ipa, Period.EARLY19), (
                f"C2 lexical FLEECE destroyed on {w!r}: {ipa!r}"
            )
        # Actual HAPPY-tensing leaks remain neutralized to schwa
        for w in ("toffees", "obituaries", "yeses", "twenty-five"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɪi" not in tokenize_ipa(ipa, Period.EARLY19), f"C2 leak on {w!r}: {ipa!r}"

    def test_h1_coda_glottalization_before_h_tl_and_pw(self) -> None:
        # {t, p, k} + h
        for w, expected_sym in (
            ("boathouse", "ʔ"),
            ("courthouse", "ʔ"),
            ("lighthouse", "ʔ"),
            ("foothold", "ʔ"),
            ("backhand", "ˀk"),
            ("blackhead", "ˀk"),
            ("loophole", "ˀp"),
            ("dickhead", "ˀk"),
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.LATE19_EARLY20)
            assert expected_sym in tokenize_ipa(ipa, Period.LATE19_EARLY20), (
                f"H1 {w!r} missing {expected_sym!r}: {ipa!r}"
            )
        # t + l
        for w in ("butler", "atlas", "completely", "absolutely", "brightly", "bottling", "battler"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.LATE19_EARLY20)
            assert "ʔ" in tokenize_ipa(ipa, Period.LATE19_EARLY20), f"H1 t+l {w!r}: {ipa!r}"
        # p + w
        for w in ("sleepwalk", "sleepwalking", "lapwing", "sapwood"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.LATE19_EARLY20)
            assert "ˀp" in tokenize_ipa(ipa, Period.LATE19_EARLY20), f"H1 p+w {w!r}: {ipa!r}"

    def test_h2_stress_reanchoring_excuse_prefixed_ex_and_theta_s_w_compounds(self) -> None:
        assert _compile("excuse", Period.EARLY19)[0] == "əksˈkʉːs"
        assert _compile("excuse", Period.LATE19_EARLY20)[0] == "əˀksˈkʉːs"
        assert _compile("exquisite", Period.LATE19_EARLY20)[0] == "ɛˀksˈkwɪsəʔ"
        assert _compile("inexpensive", Period.LATE19_EARLY20)[0] == "ˌɪnəˀksˈpɛnsəv"
        assert _compile("unexplainable", Period.LATE19_EARLY20)[0] == "ˌʌnɛˀksˈplæɪnəbl̩"
        assert _compile("worthwhile", Period.LATE19_EARLY20)[0] == "ˌwɐθˈwɒɪl"
        assert _compile("northwestern", Period.LATE19_EARLY20)[0] == "nɔːθˈwɛstən"
        assert _compile("southwestern", Period.LATE19_EARLY20)[0] == "sɛʉθˈwɛstən"
        assert _compile("guesswork", Period.LATE19_EARLY20)[0] == "ˈɡɛsˌwɐˀk"
        assert _compile("jobsworth", Period.LATE19_EARLY20)[0] == "ˈdʒɑbsˌwɐθ"

    def test_h3_validator_rejects_open_checked_a_and_non_postvocalic_glottals(self) -> None:
        for bad_a in ("fɐ", "bəˈfɐ", "ˈfɐə", "ˈfɐ.tə", "ˌfɐˈæp"):
            res = validate_ipa(bad_a, Period.EARLY19)
            assert not res.valid, f"H3 failed to reject open [ɐ]: {bad_a!r}"
        assert not validate_ipa("fɐ ˈtæp", Period.EARLY19, allow_multiword=True).valid

        for bad_g in ("ʔæt", "ˀpæt", "ˀkæt", "fɐsʔ", "wɑnʔ", "θɪŋˀk", "əˈʔæk", "ˈbæˀpˀpə"):
            res = validate_ipa(bad_g, Period.LATE19_EARLY20)
            assert not res.valid, f"H3 failed to reject non-post-vocalic glottal: {bad_g!r}"


class TestPass5MediumAndLowFixes:
    def test_m1_to_m8_phonology_and_lifter_fixes(self) -> None:
        # M1: R02 never feeds on doomed R_CODA
        assert _compile("querulous", Period.EARLY19)[0] == "ˈkwɜːjələs"
        syn_m1 = compile_early19(
            "test", ("STRESS1", "K", "START", "R_CODA", "Y", "GOOSE"), _TABLES
        )
        assert syn_m1.primary == "ˈkaːjʉː"

        # M2: R07a medial syllabic [l̩] before non-{Z,D,S} consonants
        late = Period.LATE19_EARLY20
        assert "l̩" in tokenize_ipa(_compile("cycleways", late)[0], late)
        assert "l̩" in tokenize_ipa(_compile("navelwort", late)[0], late)
        syn_m2 = compile_late19_early20(
            "battlefield",
            ("STRESS1", "B", "TRAP", "T", "L", "STRESS2", "F", "FLEECE", "L", "D"),
            _TABLES,
        )
        assert syn_m2.primary == "ˈbæʔl̩ˌfɪild"

        # M3: monosyllabic *mure* recovers CURE [mɜː]
        assert _compile("mure", Period.EARLY19)[0] == "mɜː"
        assert _compile("mure", Period.LATE19_EARLY20)[0] == "mɜː"

        # M4: SHORT_U compounds (*legroom, strongroom, bootlegger, outspokenness*)
        for w in ("legroom", "strongroom", "bootlegger", "bootlegging", "outspokenness"):
            if w not in _LEX.records:
                continue
            assert "ʊ" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), f"M4: {w}"

        # M5: CLOTH prefix compounds
        for w in (
            "frogmen", "strongmen", "crossbred", "dogtooth", "dogface", "hogtied",
            "longship", "longshoremen", "costless", "logbook", "songster", "tosspot",
        ):
            if w not in _LEX.records:
                continue
            assert "ɔː" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), f"M5: {w}"

        # M6: *burly* is closed ME ur -> NURSE_CHK [ɐ]
        assert _compile("burly", Period.EARLY19)[0] == "ˈbɐlə"

        # M7: *trying* variant has alveolar [n] (no velar ŋ), lexical *restring* retains [ŋ]
        trying_vars = lift_all_variants(_LEX.records["trying"], _TABLES)
        for v in trying_vars:
            c = compile_early19("trying", v.ea_ir, _TABLES, flags=v.flags)
            assert "ŋ" not in c.primary
        assert "ŋ" in _compile("restring", Period.EARLY19)[0]

        # M8: unstressed *-ward(s)* drops /w/, German mineral *wolfram* keeps /w/
        assert _compile("straightforward", Period.EARLY19)[0] == "ˌstɹæɪtˈfɔːəd"
        assert _compile("henceforward", Period.EARLY19)[0] == "ˌhɛnsəˈfɔːəd"
        assert _compile("wolfram", Period.EARLY19)[0].startswith("ˈwʊ")
        assert _compile("wolframite", Period.EARLY19)[0].startswith("ˈwʊ")

    def test_m9_adapter_validation_hardening(self, tmp_path: Path) -> None:
        # Bad period on empty JSON
        bad_p = tmp_path / "badp.json"
        bad_p.write_text(json.dumps({"period": "totally_fake", "entries": []}), encoding="utf-8")
        with pytest.raises(ValueError):
            read_canonical_json(bad_p)

        # Bad ea_ir & bad ipa_tokens in JSON / JSONL
        bad_ir = tmp_path / "badir.json"
        rec_ir = {
            "word": "cat",
            "period": "tea_early19",
            "ipa_primary": "kæt",
            "ea_ir": ["BOGUS_SYMBOL"],
        }
        bad_ir.write_text(
            json.dumps({"period": "tea_early19", "entry_count": 1, "entries": [rec_ir]})
        )
        with pytest.raises(ValueError, match="Invalid EA-IR"):
            read_canonical_json(bad_ir)

        bad_toks = tmp_path / "badtoks.jsonl"
        rec_tok = {
            "word": "cat",
            "period": "tea_early19",
            "ipa_primary": "kæt",
            "ipa_tokens": ["k", "ʋ", "t"],
        }
        bad_toks.write_text(json.dumps(rec_tok) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid ipa_tokens"):
            read_canonical_jsonl(bad_toks)

        # MFA reader rejects bad phones, duplicate prons, internal space in word
        bad_mfa_phone = tmp_path / "bad_phone.dict"
        bad_mfa_phone.write_text("cat\tk ʋ t\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid MFA phone"):
            read_mfa_dictionary(bad_mfa_phone)

        bad_mfa_dup = tmp_path / "bad_dup.dict"
        bad_mfa_dup.write_text("cat\tk æ t\ncat\tk æ t\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate pronunciation"):
            read_mfa_dictionary(bad_mfa_dup)

        bad_mfa_space = tmp_path / "bad_space.dict"
        bad_mfa_space.write_text("bad word\tk æ t\n", encoding="utf-8")
        with pytest.raises(ValueError, match="whitespace"):
            read_mfa_dictionary(bad_mfa_space)

        # eSpeak rejects // comment prefix
        comment_e = (LexiconEntry(word="//evil", period=Period.EARLY19, ipa_primary="kæt"),)
        with pytest.raises(ValueError, match="comment"):
            export_espeak_ng(comment_e, Period.EARLY19, tmp_path / "es")

        # VT/FF control whitespace & internal space rejected consistently
        vt_e = (LexiconEntry(word="cat\x0bdog", period=Period.EARLY19, ipa_primary="kæt"),)
        sp_e = (LexiconEntry(word="cat dog", period=Period.EARLY19, ipa_primary="kæt"),)
        with pytest.raises(ValueError):
            write_canonical_tsv(vt_e, tmp_path / "vt.tsv")
        with pytest.raises(ValueError):
            write_canonical_json(sp_e, tmp_path / "sp.json")
        with pytest.raises(ValueError):
            export_neural_native(sp_e, Period.EARLY19, tmp_path / "nn")
        with pytest.raises(ValueError):
            export_neural_projected(sp_e, Period.EARLY19, "piper_en_gb", tmp_path / "np")

    def test_l1_to_l3_low_fixes(self) -> None:
        # L1: R01_w_loss 3-cons onset & TH+W + redundant monosyllabic stress strip
        r_str = compile_early19(
            "x",
            ("K", "COMMA", "S", "T", "R", "STRUT", "M", "STRESS1", "W_DROP", "LOT", "T"),
            _TABLES,
        )
        assert r_str.primary == "kəˈstɹʌmət"
        r_thw = compile_early19(
            "x",
            ("K", "COMMA", "TH", "W", "STRUT", "M", "STRESS1", "W_DROP", "LOT", "T"),
            _TABLES,
        )
        assert r_thw.primary == "kəˈθwʌmət"
        r_mono = compile_early19("wood", ("STRESS1", "W_DROP", "FOOT", "D"), _TABLES)
        assert r_mono.primary == "ʊd"

        # L2: postlex cross-word smoothing requires stressed verb + matching EA-IR
        unstr = compile_phrase(
            [
                PhraseToken("do", ("D", "GOOSE"), stressed=False),
                PhraseToken("it", ("KIT", "T"), stressed=False),
            ],
            Period.LATE19_EARLY20,
            _TABLES,
        )
        assert "P02_cross_word_smoothing:do_it" not in unstr.applied_postlex_rules

        # L3: join_ipa_tokens_safely clean XOR affrication vs vowelless pair
        assert join_ipa_tokens_safely(("t", "ʃ", "æ", "t"), Period.EARLY19) == "tʃæt"
        assert join_ipa_tokens_safely(("ˈ", "k", "æ", "t", "ʃ"), Period.EARLY19) == "ˈkætʃ"
        assert join_ipa_tokens_safely(("t", "ʃ"), Period.EARLY19) == "t.ʃ"
        assert validate_ipa("t.ʃ", Period.EARLY19, require_nucleus=False).valid
