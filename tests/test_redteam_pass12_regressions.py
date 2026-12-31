"""Regression tests proving EVERY ONE of the 11 Red-Team Pass 12 findings (H1-L2) is fixed."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ea_ipa.audit import audit_corpus
from ea_ipa.export.canonical import write_canonical_json, write_canonical_jsonl
from ea_ipa.export.mfa import read_mfa_dictionary
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import (
    validate_ipa,
    validate_lexicon_entry,
    validate_mfa_phone_sequence,
)
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import DerivationStep, LexiconEntry, Period
from ea_ipa.tables import DEFAULT_DATA_DIR, load_curated_tables, load_gold_benchmarks

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _compile(word: str, period: Period) -> tuple[str, tuple[str, ...]]:
    raw = _LEX.records[word]
    lifted = lift_word(raw, _TABLES)
    fn = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    res = fn(word, lifted.ea_ir, _TABLES, flags=lifted.flags)
    return res.primary, res.variants


class TestPass12HighFixes:
    def test_h1_phantom_ipa_dict_short_i_secondary_stress_stripped(self) -> None:
        expected_late = {
            "cobwebby": "ˈkɑbwəbə",
            "remedied": "ˈɹɛmədəd",
            "remedying": "ˈɹɛmədɪən",
            "inventoried": "ˈɪnvəntɹəd",
            "pilloried": "ˈpɪləɹəd",
            "slipperier": "ˈslɪˀpəɹɪə",
            "anemones": "əˈnɛmənəz",
            "facsimile": "fæˀkˈsɪmələ",
            "simile": "ˈsɪmələ",
            "sesame": "ˈsɛsəmə",
            "aborigine": "ˌæbəˈɹɪdʒənə",
            "aborigines": "ˌæbəˈɹɪdʒənəz",
            "reverie": "ˈɹɛvəɹə",
            "overemphasis": "ˌʊuvəˈɹɛmfəsəz",
            "acropolis": "æˈkɹɑˀpələz",
            "calamari": "ˈkæləməɹə",
            "nuclei": "ˈnʉːklɪə",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H1 late {w!r}: got {got!r}, expected {exp!r}"
        # Early 19th remedying and slipperier must not emit phantom stressed ˌɪi
        assert _compile("remedying", Period.EARLY19)[0] == "ˈɹɛmədɪən"
        assert _compile("slipperier", Period.EARLY19)[0] == "ˈslɪpəɹɪə"

    def test_h2_unstressed_ual_does_not_falsely_smooth(self) -> None:
        expected_late = {
            "spiritual": "ˈspɪɹətʃʉːəl",
            "spirituals": "ˈspɪɹətʃʉːəlz",
            "spiritually": "ˈspɪɹətʃʉːələ",
            "spiritualism": "ˈspɪɹətʃʉːələzəm",
            "spiritualist": "ˈspɪɹətʃʉːələst",
            "spiritualists": "ˈspɪɹətʃʉːələsts",
            "unspiritual": "ʌnˈspɪɹətʃʉːəl",
            "audiovisual": "ˈɔːdəˌʊuvəʒʉːəl",
            "subtextual": "ˈsʌbtəˀkstʃʉːəl",
            # Genuine compounds still smooth their stressed -doer/-viewer/-brewer heads
            "evildoers": "ˈɪivəlˌdɜːz",
            "interviewers": "ˈɪntəˌvɜːz",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H2 {w!r}: got {got!r}, expected {exp!r}"

    def test_h3_residual_weak_suffix_and_policy_seam_cleanup(self) -> None:
        expected_late = {
            "policyholder": "ˈpɑləsəhʌʊdə",
            "policyholders": "ˈpɑləsəhʌʊdəz",
            "policymakers": "ˈpɑləsəmeːˀkəz",
            "acronym": "ˈækɹənəm",
            "acronyms": "ˈækɹənəmz",
            "antonym": "ˈæntənəm",
            "homonym": "ˈhɑmənəm",
            "homonyms": "ˈhɑmənəmz",
            "pseudonym": "ˈsʉːdʊunəm",
            "synonym": "ˈsɪnənəm",
            "eponyms": "ˈɛˀpənəmz",
            "labyrinths": "ˈlæbəɹənθs",
            "hyacinths": "ˈhaːsənθs",
            "asterisks": "ˈaːstəɹəsks",
            "asterisked": "ˈaːstəɹəskt",
            "basilisk": "ˈbæzələsk",
            "tamarisk": "ˈtæməɹəsk",
            "tamarind": "ˈtæməɹənd",
            "tamarinds": "ˈtæməɹəndz",
            "horseradish": "ˈhɔːsɹədəʃ",
            "horseradishes": "ˈhɔːsɹədəʃəz",
            "cavendish": "ˈkævəndəʃ",
            "daffodil": "ˈdæfədəl",
            "daffodils": "ˈdæfədəlz",
            "codicil": "ˈkɑdəsəl",
            "codicils": "ˈkɑdəsəlz",
            "whatchamacallit": "ˈwɑʔtʃəˌmæˀkələʔ",
            "circuitous": "səˈkɜːʔəs",
            "gobbledygook": "ˈɡɑbəldəɡʊˀk",
            "bolshevik": "ˈbɑlʃəvəˀk",
            "refuseniks": "ɹəˈfʉːsənəˀks",
            "sardonyx": "ˈsaːdənəˀks",
            "archaeopteryx": "ˈaːkɪiˌɑˀptəɹəˀks",
            "benedicts": "ˈbɛnədəˀkts",
            "slivovitz": "ˈslɪvəvəʔs",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H3 {w!r}: got {got!r}, expected {exp!r}"
        got_hum, _ = _compile("humiliatingly", Period.LATE19_EARLY20)
        assert "ˌlɪ" not in got_hum
        assert _compile("circuitous", Period.EARLY19)[0] == "səˈkʉːətəs"

    def test_h4_mfa_prosody_stress_and_unstressed_kit_guards(self, tmp_path: Path) -> None:
        bad_seqs = [
            ("ˈ", "ˈ", "k", "æ", "t"),
            ("ˈ", "k", "æ", "ˈ", "t", "ə"),
            ("ˌ", "k", "æ", "t"),
            ("k", "æ", "t", "ˈ"),
            ("ˈ", "k", "æ", "t", "ˌ", "s"),
            (".", "k", "æ", "t"),
            ("k", "æ", "t", "."),
            ("k", "æ", ".", ".", "t", "ə"),
            ("ˈ", ".", "k", "æ", "t"),
            ("k", "æ", "t", ".", "s"),
            ("ˈ", "ə"),
            ("ˈ", "k", "æ", "t", "ˌ", "ə"),
            ("ˈ", "k", "æ", "t", "ɪ"),
        ]
        for idx, seq in enumerate(bad_seqs):
            with pytest.raises(ValueError):
                validate_mfa_phone_sequence(seq, Period.LATE19_EARLY20, f"bad_{idx}")
            p = tmp_path / f"bad_pros_{idx}.dict"
            p.write_text(f"cat\t{' '.join(seq)}\n", encoding="utf-8")
            with pytest.raises(ValueError):
                read_mfa_dictionary(p, period=Period.LATE19_EARLY20)
        # Valid stress-marked MFA phone sequence still passes
        validate_mfa_phone_sequence(
            ("ˈ", "b", "ʌ", "ʔ", "n̩"), Period.LATE19_EARLY20, "valid_button"
        )


class TestPass12MediumAndLowFixes:
    def test_m1_discredit_splits_transparently_while_discreet_stays_opaque(self) -> None:
        expected_late = {
            "discredit": "dəsˈkɹɛdəʔ",
            "discreditable": "dəsˈkɹɛdəʔəbl̩",
            "discredited": "dəsˈkɹɛdəʔəd",
            "discrediting": "dəsˈkɹɛdəʔən",
            "discredits": "dəsˈkɹɛdəʔs",
            "discreet": "dəˈskɹɪiʔ",
            "discrete": "dəˈskɹɪiʔ",
            "discretion": "dəˈskɹɛʃən",
            "discrepancy": "dəˈskɹɛˀpənsə",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"M1 {w!r}: got {got!r}, expected {exp!r}"

    def test_m2_morpheme_boundary_k_glottalization_on_quely_and_lies(self) -> None:
        assert _compile("obliquely", Period.LATE19_EARLY20)[0] == "əˈblɪiˀklə"
        assert _compile("uniquely", Period.LATE19_EARLY20)[0] == "jʉːˈnɪiˀklə"
        assert _compile("weeklies", Period.LATE19_EARLY20)[0] == "ˈwɪiˀkləz"

    def test_m3_transparent_stop_compound_boundaries_glottalize_coda_stops(self) -> None:
        expected_late = {
            "uprightness": "ˈʌˀpˌɹɒɪʔnəs",
            "uprisings": "ˈʌˀpˌɹɒɪzənz",
            "shipwreck": "ˈʃɪˀpˌɹɛˀk",
            "shipwrecked": "ˈʃɪˀpˌɹɛˀkt",
            "shipwrecks": "ˈʃɪˀpˌɹɛˀks",
            "stepladder": "ˈstɛˀpˌlædə",
            "stepladders": "ˈstɛˀpˌlædəz",
            "meetup": "ˈmɪiʔˌʌˀp",
            "letup": "ˈlɛʔˌʌˀp",
            "cockup": "ˈkɑˀkˌʌˀp",
            "cockups": "ˈkɑˀkˌʌˀps",
            "buckwheat": "ˈbʌˀkˌwɪiʔ",
            "shirtwaist": "ˈʃɐʔˌwæɪst",
            "tightwad": "ˈtɒɪʔˌwɑd",
            "nightwatchman": "ˈnɒɪʔˌwɑtʃmən",
            "heartwarming": "ˈhaːʔˌwɔːmən",
            "heartrending": "ˈhaːʔˌɹɛndən",
            "lacklustre": "ˈlæˀkˌlʌstə",
            "backwoodsman": "ˈbæˀkˌwʊdzmən",
            "backwoodsmen": "ˈbæˀkˌwʊdzˌmɛn",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"M3 {w!r}: got {got!r}, expected {exp!r}"

    def test_m4_phonotactic_holes_closed_in_ipa_and_mfa_validators(self) -> None:
        # Glides/h/identical sonorants before syllabic sonorants rejected
        for bad in ("ˈbæjl̩", "ˈbæwl̩", "ˈbæhl̩", "ˈbæll̩", "ˈbænn̩"):
            assert not validate_ipa(bad, Period.LATE19_EARLY20).valid, f"M4 accepted {bad!r}"
        for seq in (("k", "æ", "j", "l̩"), ("k", "æ", "w", "l̩"), ("k", "æ", "h", "l̩")):
            with pytest.raises(ValueError):
                validate_mfa_phone_sequence(seq, Period.LATE19_EARLY20, "m4_syl")
        # Word-final coda [w] after [ɐ] rejected; prevocalic [w] after [ɐ] stays valid
        assert not validate_ipa("kɐw", Period.LATE19_EARLY20).valid
        assert validate_ipa("ˈkɐwətʃə", Period.EARLY19).valid
        with pytest.raises(ValueError):
            validate_mfa_phone_sequence(("k", "ɐ", "w"), Period.LATE19_EARLY20, "m4_aw")
        # Linking [ɹ] after checked short vowels rejected in multiword mode
        assert not validate_ipa("kæɹ æ", Period.LATE19_EARLY20, allow_multiword=True).valid
        assert not validate_ipa("kɪɹ æ", Period.LATE19_EARLY20, allow_multiword=True).valid
        assert validate_ipa("kaːɹ æ", Period.LATE19_EARLY20, allow_multiword=True).valid

    def test_m5_tables_variant_drift_duplicates_and_gold_variant_guards(
        self, tmp_path: Path
    ) -> None:
        src_tables = DEFAULT_DATA_DIR / "tables"
        src_gold = DEFAULT_DATA_DIR / "gold"

        def _clone_tables(name: str) -> Path:
            dst = tmp_path / name
            shutil.copytree(src_tables, dst)
            return dst

        # 1. Dialect variant drift caught
        d_var = _clone_tables("t_var")
        dp = d_var / "dialect_lexis_and_toponyms.tsv"
        txt = dp.read_text(encoding="utf-8")
        assert "\tˈdɛːɹəm\t" in txt
        dp.write_text(txt.replace("\tˈdɛːɹəm\t", "\tkæʔ\t", 1), encoding="utf-8")
        with pytest.raises(ValueError, match="Dialect variant drift"):
            load_curated_tables(d_var)

        # 2. Duplicate rows caught in all 4 remaining tables
        dup_cases = [
            ("short_u_goat_goose.tsv", "home\tGOAT_I\tSHORTEN\tTrudgill 2021\tdup\n"),
            ("short_nurse_checked.tsv", "church\tNURSE_CHK\tTrudgill 2021\tdup\n"),
            ("face_goat_exceptions.tsv", "great\tFACE_I\tME\tTrudgill 2021\tdup\n"),
            ("l_loss_old.tsv", "old\tTrudgill 2021\tdup\n"),
        ]
        for idx, (fname, line) in enumerate(dup_cases):
            dt = _clone_tables(f"t_dup_{idx}")
            with (dt / fname).open("a", encoding="utf-8") as fh:
                fh.write(line)
            with pytest.raises(ValueError, match="Duplicate"):
                load_curated_tables(dt)

        # 3. Gold duplicate / self-duplicating expected_variants caught
        gd = tmp_path / "gold_dup"
        shutil.copytree(src_gold, gd)
        gp = gd / "tea_late19_early20_gold.tsv"
        with gp.open("a", encoding="utf-8") as fh:
            fh.write("synthcat\tK TRAP T\tkæʔ\tkæʔ|kæt|kæt\tGLOTTAL\tTest\tdup\n")
        with pytest.raises(ValueError, match="Duplicate gold variant"):
            load_gold_benchmarks(Period.LATE19_EARLY20, gd)

    def test_l1_l2_derivation_before_after_ctrl_and_mfa_nbsp_guards(self, tmp_path: Path) -> None:
        bad_deriv = LexiconEntry(
            word="cat",
            period=Period.LATE19_EARLY20,
            ipa_primary="kæʔ",
            source="test",
            derivation=(DerivationStep("R01", ("K\x00",), ("k\n",), "ok"),),
        )
        with pytest.raises(ValueError, match="Illegal control character"):
            validate_lexicon_entry(bad_deriv, "test")
        with pytest.raises(ValueError, match="Illegal control character"):
            write_canonical_json([bad_deriv], tmp_path / "d.json")
        with pytest.raises(ValueError, match="Illegal control character"):
            write_canonical_jsonl([bad_deriv], tmp_path / "d.jsonl")
        with pytest.raises(ValueError, match="Illegal control character"):
            audit_corpus([bad_deriv], Period.LATE19_EARLY20)

        # L2: NBSP in MFA phones rejected
        mfa_nbsp = tmp_path / "nbsp.dict"
        mfa_nbsp.write_text("cat\tk\u00a0æ\u00a0ʔ\n", encoding="utf-8")
        with pytest.raises(ValueError, match="non-ASCII whitespace"):
            read_mfa_dictionary(mfa_nbsp, period=Period.LATE19_EARLY20)
