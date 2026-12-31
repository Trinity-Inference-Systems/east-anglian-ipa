"""Regression tests proving EVERY ONE of the 21 Red-Team Pass 4 findings (C1-L5) is fixed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ea_ipa.cli import build_period_entries
from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_jsonl,
    read_canonical_tsv,
    write_canonical_json,
    write_canonical_jsonl,
)
from ea_ipa.export.espeak_ng import export_espeak_ng
from ea_ipa.export.mfa import export_mfa_dictionary
from ea_ipa.export.neural_tts import (
    export_neural_native,
    export_neural_projected,
    project_ipa_string,
)
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import tokenize_ipa, validate_ipa
from ea_ipa.lift import lift_all_variants, lift_word
from ea_ipa.postlex import PhraseToken, compile_phrase
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import load_curated_tables, load_gold_benchmarks

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _compile(word: str, period: Period) -> tuple[str, tuple[str, ...]]:
    raw = _LEX.records[word]
    lifted = lift_word(raw, _TABLES)
    fn = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    res = fn(word, lifted.ea_ir, _TABLES, flags=lifted.flags)
    return res.primary, res.variants


class TestPass4CriticalAndHighFixes:
    def test_c1_post_palatal_and_liquid_cure_recovers_nurse_not_rp_thought(self) -> None:
        cure_words = (
            "sure", "surely", "unsure", "ensure", "ensured", "insure", "insurance",
            "lured", "lures", "allure", "alluring", "matured", "matures", "immature",
            "prematurely", "juries", "jurist", "jurisprudence", "injurious",
            "plurals", "rurally", "gourmets", "centurion", "couture", "telluric",
        )
        for w in cure_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɜː" in tokenize_ipa(ipa, Period.EARLY19), (
                f"C1 modern RP CURE->THOUGHT leak on {w!r}: {ipa!r}"
            )
        # Non-yod CURE_THOUGHT & genuine THOUGHT/NORTH words (*poor, moor, tour, your,
        # boorishness, aurora, inaugurated, purported, churchwarden, rapporteur*) stay [ɔː]
        for w in (
            "poor", "moor", "moored", "tour", "your", "boorishness",
            "aurora", "inaugurated", "purported", "churchwarden", "rapporteur",
        ):
            if w not in _LEX.records:
                continue
            assert "ɔː" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), (
                f"False CURE overwrite on {w!r}: {_compile(w, Period.EARLY19)[0]!r}"
            )

    def test_h1_validator_multiword_non_rhoticity_and_checked_nurse_before_r_ban(self) -> None:
        assert not validate_ipa("kaːɹd", Period.EARLY19, allow_multiword=True).valid
        assert not validate_ipa("kaːɹ dɔːɡ", Period.EARLY19, allow_multiword=True).valid
        assert not validate_ipa("kaːɹ", Period.EARLY19, allow_multiword=True).valid
        assert validate_ipa("kaːɹ ən", Period.EARLY19, allow_multiword=True).valid
        assert not validate_ipa("ˈwɐɹən", Period.EARLY19).valid
        assert not validate_ipa("ˈwɐɹən", Period.LATE19_EARLY20).valid

    def test_h2_coda_glottaling_before_stressed_vowel_particles(self) -> None:
        expected_late = {
            "setup": "ˈsɛʔˌʌˀp",
            "startup": "ˈstaːʔˌʌˀp",
            "makeup": "ˈmeːˀkˌʌˀp",
            "pickup": "ˈpɪˀkˌʌˀp",
            "backup": "ˈbæˀkˌʌˀp",
            "checkout": "ˈtʃɛˀkˌɛʉʔ",
            "lookup": "ˈlʊˀkˌʌˀp",
            "takeover": "ˈteːˀkˌʊuvə",
            "workout": "ˈwɐˀkˌɛʉʔ",
        }
        for w, exp in expected_late.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H2 particle glottaling failed on {w!r}: {got!r} != {exp!r}"

    def test_h3_compound_onset_boundaries_inflected_s_x_and_y(self) -> None:
        assert _compile("uproots", Period.LATE19_EARLY20)[0] == "ʌˀpˈɹʊʔs"
        assert _compile("uploaded", Period.LATE19_EARLY20)[0] == "ˈʌˀpˌlʊudəd"
        assert _compile("uplifts", Period.LATE19_EARLY20)[0] == "ʌˀpˈlɪfts"
        assert _compile("outreaches", Period.LATE19_EARLY20)[0] == "ɛʉʔˈɹɪitʃəz"
        assert _compile("postcard", Period.EARLY19)[0] == "ˈpʊsˌkaːd"
        assert _compile("taxpayer", Period.EARLY19)[0] == "ˈtæksˌpæɪə"
        assert _compile("spacecraft", Period.EARLY19)[0] == "ˈspeːsˌkɹaːft"
        assert _compile("businessman", Period.EARLY19)[0] == "ˈbɪznəsˌmæn"
        assert _compile("expat", Period.EARLY19)[0] == "ˈɛksˌpæt"
        assert _compile("courtyard", Period.EARLY19)[0] == "ˈkɔːtˌjaːd"
        assert _compile("courtyard", Period.LATE19_EARLY20)[0] == "ˈkɔːʔˌjaːd"
        assert _compile("unyoked", Period.EARLY19)[0] == "ʌnˈjʊukt"

    def test_h4_nurse_agentive_her_french_eur_and_open_stems(self) -> None:
        for w in ("lurcher", "lurchers", "furnisher", "skirmishers", "burghers"):
            if w not in _LEX.records:
                continue
            assert "ɐ" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), f"H4: {w}"
        french_eur = (
            "entrepreneurs", "chauffeurs", "chauffeured", "connoisseurs",
            "masseurs", "saboteurs", "voyeurs",
            "firs", "slurs", "spurs", "whirs", "whirred", "burs",
        )
        for w in french_eur:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɜː" in tokenize_ipa(ipa, Period.EARLY19), f"H4 NURSE_OPEN lost on {w!r}: {ipa}"

    def test_h5_short_u_inflected_compounds_and_mushroom_guard(self) -> None:
        short_u_words = (
            "boathouses", "boatyards", "moonbeams", "moonstones", "postboxes",
            "toothbrushes", "railroaded", "rebooted", "uprooted", "waterproofed",
            "coatings", "postings", "brokenly", "supposedly", "bonier", "smokiness",
            "outspoken", "heartbroken", "foremost", "bespoke",
        )
        for w in short_u_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʊ" in tokenize_ipa(ipa, Period.EARLY19), f"H5 SHORT_U missed {w!r}: {ipa!r}"
        for w in ("mushroom", "mushrooms"):
            if w not in _LEX.records:
                continue
            assert "ʉː" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19)

    def test_h6_no_happy_fleece_tensing_leak_and_would_be(self) -> None:
        assert _compile("toffees", Period.EARLY19)[0] == "ˈtɔːfəz"
        assert _compile("subcommittee", Period.EARLY19)[0] == "ˈsʌbkəˌmɪtə"
        assert _compile("obituaries", Period.EARLY19)[0].endswith("ɹəz")
        assert _compile("yeses", Period.EARLY19)[0] == "ˈjɪsəz"
        assert "ɪi" not in _compile("twenty-five", Period.EARLY19)[0]
        assert _compile("would-be", Period.EARLY19)[0] == "ˈʊdbɪi"


class TestPass4MediumAndLowFixes:
    def test_m1_to_m6_etymology_and_phonology_fixes(self) -> None:
        # M1: steward/brewery hiatus in early19
        assert _compile("steward", Period.EARLY19)[0] == "ˈstʉːəd"
        assert _compile("brewery", Period.EARLY19)[0] == "ˈbɹʉːəɹə"
        # M2: moldova, trollies, caffeinated, segueing
        assert _compile("moldova", Period.EARLY19)[0] == "ˌmɑlˈdʊuwə"
        assert "ʌʊ" in tokenize_ipa(_compile("trollies", Period.EARLY19)[0], Period.EARLY19)
        assert "neːt" in _compile("caffeinated", Period.EARLY19)[0]
        assert "eː" in tokenize_ipa(_compile("segueing", Period.EARLY19)[0], Period.EARLY19)
        # M3: CLOTH / DRESS_RAISED / L_OLD paradigm symmetry
        for w in ("albatrosses", "embosses", "toffs", "bossiness", "coffers", "doggie"):
            if w not in _LEX.records:
                continue
            assert "ɔː" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), f"M3: {w}"
        assert _compile("doggone", Period.EARLY19)[0] == "ˈdɔːɡɔːn"
        assert _compile("steadily", Period.EARLY19)[0] == "ˈstɪdələ"
        assert "l" not in tokenize_ipa(_compile("goldsmith", Period.EARLY19)[0], Period.EARLY19)
        # M4: wood-/wool-/woman-/wolf- initial w-loss
        for w in ("woolen", "woodland", "woodwork", "womanhood", "wolfhound"):
            if w not in _LEX.records:
                continue
            assert not _compile(w, Period.EARLY19)[0].lstrip("ˈˌ").startswith("w"), f"M4: {w}"
        # M5: medial -ing- compounds alveolarized
        for w in ("working-class", "willingness", "meaningful", "mockingbird", "herringbone"):
            if w not in _LEX.records:
                continue
            assert "ŋ" not in _compile(w, Period.EARLY19)[0], f"M5 velar ŋ in {w!r}"
        # M6: backfired, bricklaying, wrongdoer, quagmires smooth in late19_early20
        assert _compile("backfired", Period.LATE19_EARLY20)[0] == "ˈbæˀkˌfaːd"
        assert _compile("bricklaying", Period.LATE19_EARLY20)[0] == "ˈbɹɪˀkˌlæːn"
        assert _compile("wrongdoer", Period.LATE19_EARLY20)[0] == "ˈɹɔːŋˌdɜː"

    def test_m7_m8_m9_linking_r_w_loss_and_stock_projection_pairs(self) -> None:
        # M7: gold player + is emits linking /r/
        gold_l = {r.word: r for r in load_gold_benchmarks(Period.LATE19_EARLY20)}
        res_pl = compile_phrase(
            [PhraseToken("player", gold_l["player"].ea_ir), PhraseToken("is", ("KIT", "Z"), False)],
            Period.LATE19_EARLY20,
            _TABLES,
        )
        assert res_pl.ipa == "plæːɹ ɪz" and "P03_linking_r:0" in res_pl.applied_postlex_rules
        # M8: all-schwa prefix before STRESS1 W_DROP does not crash
        res_w = compile_early19(
            "test", ("P", "COMMA", "STRESS1", "W_DROP", "LOT", "T", "COMMA"), _TABLES
        )
        assert validate_ipa(res_w.primary, Period.EARLY19).valid
        # M9: stock projection avoids pairwise greedy collisions on general valid IPA
        p1, _ = project_ipa_string("kɪʊu", Period.EARLY19, "piper_en_gb")
        assert "ɪ.əʊ" in p1
        p2, _ = project_ipa_string("kɪl̩", Period.EARLY19, "kokoro_gb")
        assert "ɪ.əl" in p2
        p3, _ = project_ipa_string("kɪəʊu", Period.EARLY19, "piper_en_gb")
        assert "ɪə.əʊ" in p3

    def test_l1_to_l5_low_findings(self, tmp_path: Path) -> None:
        # L1: A-Z stratification preserved for limit=100 and limit=50
        e100 = build_period_entries(Period.EARLY19, _LEX, _TABLES, limit=100)
        assert len(e100) == 100 and any(e.word >= "w" for e in e100)
        e50 = build_period_entries(Period.EARLY19, _LEX, _TABLES, limit=50)
        assert len(e50) == 50 and any(
            e.source != "" and not e.source.startswith("curated:") for e in e50
        )

        # L2: consistent duplicate & control-char headword rejection across all writers/readers
        dup = (
            LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary="kæt"),
            LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary="kæt"),
        )
        with pytest.raises(ValueError, match="Duplicate headword"):
            export_mfa_dictionary(dup, Period.EARLY19, tmp_path / "mfa")
        bad_tsv = tmp_path / "dup.tsv"
        bad_tsv.write_text(
            "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
            "cat\tkæt\t\ttea_early19\tTRAP\t\ts\n"
            "cat\tkæt\t\ttea_early19\tTRAP\t\ts\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Duplicate headword"):
            read_canonical_tsv(bad_tsv)
        bad_json = tmp_path / "dup.json"
        rec = {"word": "cat", "period": "tea_early19", "ipa_primary": "kæt"}
        bad_json.write_text(
            json.dumps({"period": "tea_early19", "entry_count": 2, "entries": [rec, rec]})
        )
        with pytest.raises(ValueError, match="Duplicate headword"):
            read_canonical_json(bad_json)
        bad_jsonl = tmp_path / "dup.jsonl"
        bad_jsonl.write_text(f"{json.dumps(rec)}\n{json.dumps(rec)}\n")
        with pytest.raises(ValueError, match="Duplicate headword"):
            read_canonical_jsonl(bad_jsonl)
        ctrl = (LexiconEntry(word="cat\tdog", period=Period.EARLY19, ipa_primary="kæt"),)
        with pytest.raises(ValueError, match="control character|control-char"):
            write_canonical_json(ctrl, tmp_path / "c.json")
        with pytest.raises(ValueError, match="control character|control-char"):
            write_canonical_jsonl(ctrl, tmp_path / "c.jsonl")
        with pytest.raises(ValueError, match="control character|control-char"):
            export_neural_native(ctrl, Period.EARLY19, tmp_path / "cn1")
        with pytest.raises(ValueError, match="control character|control-char"):
            export_neural_projected(ctrl, Period.EARLY19, "piper_en_gb", tmp_path / "cn2")

        # L3: no H-dropped weak variant on *him*
        him_vars = lift_all_variants(_LEX.records["him"], _TABLES)
        assert all(r.ea_ir[0] == "H" for r in him_vars)

        # L4: edge-case final R_CODA (*o'er, kieselguhr, curare, brr*)
        for w in ("o'er", "kieselguhr", "curare", "brr"):
            if w not in _LEX.records:
                continue
            assert lift_word(_LEX.records[w], _TABLES).ea_ir[-1] == "R_CODA", f"L4: {w}"

        # L5: export_espeak_ng & export_neural_projected validate ipa_variants
        bad_var = (
            LexiconEntry(
                word="cat",
                period=Period.EARLY19,
                ipa_primary="kæt",
                ipa_variants=("kəʊt",),
            ),
        )
        with pytest.raises(ValueError, match="Invalid variant IPA"):
            export_espeak_ng(bad_var, Period.EARLY19, tmp_path / "ev")
        with pytest.raises(ValueError, match="Invalid variant IPA"):
            export_neural_projected(bad_var, Period.EARLY19, "piper_en_gb", tmp_path / "nv")
