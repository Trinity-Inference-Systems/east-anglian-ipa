"""Regression tests proving EVERY ONE of the 21 Red-Team Pass 3 findings (C1-L4) is fixed."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.audit import diff_periods
from ea_ipa.cli import build_period_entries
from ea_ipa.export.canonical import (
    write_canonical_json,
    write_canonical_jsonl,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import export_espeak_ng
from ea_ipa.export.mfa import export_mfa_dictionary
from ea_ipa.export.neural_tts import (
    export_neural_native,
    export_neural_projected,
    project_ipa_string,
)
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import join_ipa_tokens_safely, tokenize_ipa, validate_ipa
from ea_ipa.lift import lift_word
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


class TestPass3CriticalFixes:
    def test_c1_total_yod_drop_across_stress_and_complex_clusters(self) -> None:
        # 19 C+j words + 2 C+l+j words + 7 historical jə /juː/ words
        assert _compile("assures", Period.EARLY19)[0] == "əˈʃɜːz"
        assert _compile("abjure", Period.EARLY19)[0] == "əbˈdʒɜː"
        assert _compile("superfluity", Period.EARLY19)[0] == "ˌsʉːpəˈflʉːətə"
        assert _compile("glomerulus", Period.EARLY19)[0] == "ˈɡlɑməˌɹʊləs"
        for w in (
            "assuring", "assurances", "reassurance", "luxurious", "luxuriate",
            "tureen", "tureens", "failure", "failures", "tenure", "tenured", "tenures",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "j" not in tokenize_ipa(ipa, Period.EARLY19), (
                f"C1 retained yod on {w!r}: {ipa!r}"
            )
        # Palatal /j/ before schwa (*million, onion, behaviour*) remains untouched
        assert "j" in tokenize_ipa(_compile("behaviour", Period.EARLY19)[0], Period.EARLY19)
        assert "j" in tokenize_ipa(_compile("million", Period.EARLY19)[0], Period.EARLY19)

    def test_c2_no_checked_nurse_before_intervocalic_r(self) -> None:
        for w in (
            "whirring", "furriness", "stirringly", "spurring", "slurring",
            "reoccurrence", "chauffeuring", "couriers", "pleura", "pleurisy",
            "sura", "squirrelling", "sirrah", "hiragana", "dirham",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɐ" not in ipa and "ɜː" in ipa, f"C2 checked [ɐ] before /r/ on {w!r}: {ipa!r}"

    def test_c3_strict_non_rhoticity_no_coda_or_preconsonantal_r(self) -> None:
        for w in (
            "marquis", "marquises", "murres", "justiciar", "sclera",
            "antirrhinum", "arrhythmia", "arrhythmic", "pyrrhic",
            "garrotted", "garrotting", "glomerulus",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert validate_ipa(ipa, Period.EARLY19).valid, (
                f"C3 non-rhoticity failed on {w!r}: {ipa}"
            )
        assert _compile("marquis", Period.EARLY19)[0] == "maːˈkɪi"
        assert _compile("justiciar", Period.EARLY19)[0] == "ˈdʒʌstəʃə"
        assert not validate_ipa("maːɹˈkɪi", Period.EARLY19).valid
        assert not validate_ipa("sklɪəɹ", Period.EARLY19).valid

    def test_c4_all_downstream_adapters_enforce_validate_ipa(self, tmp_path: Path) -> None:
        contaminants = [
            LexiconEntry(word="boat", period=Period.EARLY19, ipa_primary="bəʊt"),
            LexiconEntry(word="bad", period=Period.EARLY19, ipa_primary="ˈbət"),
            LexiconEntry(word="city", period=Period.EARLY19, ipa_primary="ˈsɪtɪ"),
            LexiconEntry(word="foo", period=Period.EARLY19, ipa_primary="ˈfəə"),
            LexiconEntry(word="water", period=Period.EARLY19, ipa_primary="wɔːtə"),
            LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary=" kæt\n"),
        ]
        for bad in contaminants:
            with pytest.raises(ValueError, match="Invalid IPA"):
                export_mfa_dictionary((bad,), Period.EARLY19, tmp_path / "mfa")
            with pytest.raises(ValueError, match="Invalid IPA"):
                export_espeak_ng((bad,), Period.EARLY19, tmp_path / "es")
            with pytest.raises(ValueError, match="Invalid IPA"):
                export_neural_native((bad,), Period.EARLY19, tmp_path / "n1")
            with pytest.raises(ValueError, match="Invalid IPA"):
                export_neural_projected((bad,), Period.EARLY19, "piper_en_gb", tmp_path / "n2")


class TestPass3HighFixes:
    def test_h1_anchored_hiatus_regex_preserves_waist_plaice_jamaica(self) -> None:
        assert _compile("waist", Period.EARLY19)[0] == "wæɪst"
        assert _compile("waste", Period.EARLY19)[0] == "weːst"
        assert _compile("plaice", Period.EARLY19)[0] == "plæɪs"
        assert _compile("place", Period.EARLY19)[0] == "pleːs"
        for w in ("waists", "waistband", "waistcoat", "waistline", "jamaica", "capsaicin"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "æɪ" in tokenize_ipa(ipa, Period.EARLY19), f"H1 FACE_II lost on {w!r}: {ipa!r}"

    def test_h2_short_u_on_ipa_dict_compounds_and_new_entries(self) -> None:
        for w in (
            "raincoat", "steamboat", "classrooms", "ballroom", "headstone", "backbone",
            "sunroof", "fireproof", "teaspoon", "crossroad", "signpost", "lifeboat",
            "moonstone", "homeroom", "uproot", "inroad", "oat", "sooner", "soonest",
            "mostly", "broken", "spoken",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʊ" in tokenize_ipa(ipa, Period.EARLY19), f"H2 SHORT_U missed {w!r}: {ipa!r}"
        # *bridegroom* must NOT falsely shorten via 'room' inside 'groom'
        for w in ("bridegroom", "bridegrooms"):
            if w not in _LEX.records:
                continue
            assert "ʉː" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19)

    def test_h3_multi_hyphen_closest_boundary_and_bestride_sublime(self) -> None:
        assert _compile("mother-in-law", Period.EARLY19)[0] == "ˈmʌðəɹənˌlɔː"
        assert _compile("stoke-on-trent", Period.EARLY19)[0] == "ˌstʊukɑnˈtɹɛnt"
        assert _compile("whoops-a-daisy", Period.EARLY19)[0] == "ˈwʉːpsəˌdæɪzə"
        assert _compile("chester-le-street", Period.EARLY19)[0] == "ˈtʃɛstələˌstɹɪit"
        assert _compile("bestride", Period.EARLY19)[0] == "bəˈstɹɒɪd"
        assert _compile("sublime", Period.EARLY19)[0] == "səˈblɒɪm"

    def test_h4_stock_projection_fixes_stress_schwa_greedy_iou_and_hiatus_dots(self) -> None:
        # Stress-separated əˌəʊ -> ɪˌəʊ (no əˌəʊ!)
        proj_audio, _ = project_ipa_string("ˈɔːdəˌʊu", Period.EARLY19, "piper_en_gb")
        assert proj_audio == "ˈɔːdɪˌəʊ" and "əˌəʊ" not in proj_audio
        # Adjacent əʊu -> ɪ.əʊ (no greedy ɪəʊ collision!)
        proj_casio, _ = project_ipa_string("ˈkæsəʊu", Period.EARLY19, "piper_en_gb")
        assert proj_casio == "ˈkæsɪ.əʊ" and "ɪəʊ" not in proj_casio
        # Preserved hiatus dots in BOTH targets (*dryish, nucleic, recces*)
        for target in ("piper_en_gb", "kokoro_gb"):
            p_dry, _ = project_ipa_string("ˈdɹɪ.əʃ", Period.EARLY19, target)
            assert "ɪ.ə" in p_dry
            p_rec, _ = project_ipa_string("ɹəkˈsɛ.əz", Period.EARLY19, target)
            assert "ɛ.ə" in p_rec

    def test_h5_diff_periods_classifies_fleece_hiatus_smoothing(self) -> None:
        d = diff_periods(
            [LexiconEntry(word="being", period=Period.EARLY19, ipa_primary="ˈbɪiən")],
            [LexiconEntry(word="being", period=Period.LATE19_EARLY20, ipa_primary="bɪən")],
        )
        assert d["delta_reasons"].get("smoothing") == 1 and "other" not in d["delta_reasons"]

    def test_h6_rule_w_loss_stress_promotion_skips_pretonic_schwa(self) -> None:
        res = compile_early19(
            "test", ("P", "COMMA", "S", "STRUT", "M", "STRESS1", "W_DROP", "LOT", "T"), _TABLES
        )
        assert res.primary == "pəˈsʌmət"
        assert validate_ipa(res.primary, Period.EARLY19).valid


class TestPass3MediumAndLowFixes:
    def test_m1_to_m4_etymology_and_paradigm_symmetry(self) -> None:
        # M1: scaffold/threshold keep /l/; old-fashioned/goldstone drop /l/
        for w in ("scaffold", "scaffolds", "scaffolding", "threshold", "thresholds"):
            if w not in _LEX.records:
                continue
            assert "l" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19)
        if "old-fashioned" in _LEX.records:
            of_toks = tokenize_ipa(_compile("old-fashioned", Period.EARLY19)[0], Period.EARLY19)
            assert "l" not in of_toks
        # M2: sewn, controllable, steamrollered, drollery -> GOAT_II [ʌʊ]
        for w in ("sewn", "controllable", "uncontrollable", "steamrollered", "drollery"):
            if w not in _LEX.records:
                continue
            assert "ʌʊ" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19)
        # M3: CLOTH plural compounds + defrosted/alongside/begone/long-term vs Greek LOT loans
        cloth_m3 = (
            "crossbars", "doglegs", "longboats", "offloads",
            "defrosted", "alongside", "begone", "long-term",
        )
        for w in cloth_m3:
            if w not in _LEX.records:
                continue
            assert "ɔː" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19)
        for w in ("ionosphere", "isosceles", "kiosk", "dos", "profligate"):
            if w not in _LEX.records:
                continue
            assert "ɑ" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19)
        # M4: incursion, sunburnt, byword, upturn, t-shirt -> NURSE_CHK [ɐ]
        for w in ("incursion", "incursions", "sunburnt", "byword", "upturn", "t-shirt"):
            if w not in _LEX.records:
                continue
            assert "ɐ" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19)

    def test_m5_m6_m7_postlex_r_coda_and_compound_smoothing(self) -> None:
        # M5: 'for' respects apply_r_sandhi=False and logs P03_linking_r when True
        toks = [
            PhraseToken("for", ("F", "NORTH", "R_CODA"), stressed=False),
            PhraseToken("apples", ("STRESS1", "TRAP_RAISED", "P", "L", "Z")),
        ]
        no_r = compile_phrase(
            toks, Period.EARLY19, _TABLES, apply_weak_forms=True, apply_r_sandhi=False
        )
        with_r = compile_phrase(
            toks, Period.EARLY19, _TABLES, apply_weak_forms=True, apply_r_sandhi=True
        )
        assert no_r.ipa == "fə ˈɛpl̩z"
        assert with_r.ipa == "fəɹ ˈɛpl̩z"
        assert "P03_linking_r:0" in with_r.applied_postlex_rules

        # M6: mayor, jaguar, -saur, -oire, -iar carry final R_CODA
        for w in ("mayor", "jaguar", "tyrannosaur", "conservatoire", "foliar", "coir"):
            if w not in _LEX.records:
                continue
            assert lift_word(_LEX.records[w], _TABLES).ea_ir[-1] == "R_CODA", (
                f"M6 missing R_CODA: {w}"
            )

        # M7: ipa_dict compound heads smooth symmetrically in late19_early20
        assert _compile("taxpayers", Period.LATE19_EARLY20)[0] == "ˈtæˀksˌpæːz"
        assert _compile("sunflower", Period.LATE19_EARLY20)[0] == "ˈsʌnˌflaː"
        assert _compile("bonfire", Period.LATE19_EARLY20)[0] == "ˈbɑnˌfaː"
        assert _compile("lawnmower", Period.LATE19_EARLY20)[0] == "ˈlɔːnˌmɜː"
        assert _compile("churchgoing", Period.LATE19_EARLY20)[0] == "ˈtʃɐtʃˌɡɔːn"

    def test_l1_to_l4_low_findings(self, tmp_path: Path) -> None:
        # L1: reject secondary-only monosyllable and stressed syllabic sonorants
        for bad in ("ˌkæt", "ˈn̩tə", "ˈl̩tə"):
            assert not validate_ipa(bad, Period.EARLY19).valid
        # L2: join_ipa_tokens_safely scans per-word, never crossing ' '
        joined = join_ipa_tokens_safely(
            ("k", "æ", "t", " ", "t", "ʃ", " ", "d", "ɔː", "ɡ"), Period.EARLY19
        )
        assert joined == "kæt tʃ dɔːɡ"
        mid_nuc = join_ipa_tokens_safely(
            ("k", "æ", "t", " ", "t", "ʃ", "æ", "t", " ", "d", "ɔː", "ɡ"), Period.EARLY19
        )
        assert mid_nuc == "kæt tʃæt dɔːɡ"
        assert validate_ipa(mid_nuc, Period.EARLY19, allow_multiword=True).valid

        # L3: build_period_entries(limit=100000) preserves all 67 curated dialect entries
        full_lim = build_period_entries(Period.EARLY19, _LEX, _TABLES, limit=100000)
        words_lim = {e.word for e in full_lim}
        assert "bor" in words_lim and "mawther" in words_lim and len(full_lim) >= 67378

        # L4: canonical writers reject padded headwords and duplicate headwords
        padded = (LexiconEntry(word=" cat ", period=Period.EARLY19, ipa_primary="kæt"),)
        with pytest.raises(ValueError, match="whitespace-padded"):
            write_canonical_tsv(padded, tmp_path / "p.tsv")
        dup = (
            LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary="kæt"),
            LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary="kæt"),
        )
        with pytest.raises(ValueError, match="Duplicate headword"):
            write_canonical_tsv(dup, tmp_path / "d.tsv")
        with pytest.raises(ValueError, match="Duplicate headword"):
            write_canonical_json(dup, tmp_path / "d.json")
        with pytest.raises(ValueError, match="Duplicate headword"):
            write_canonical_jsonl(dup, tmp_path / "d.jsonl")
