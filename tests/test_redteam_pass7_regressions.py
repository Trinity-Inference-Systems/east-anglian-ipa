"""Regression tests proving EVERY ONE of the 9 Red-Team Pass 7 findings (H1-L1) is fixed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ea_ipa.audit import audit_corpus, diff_periods
from ea_ipa.export.canonical import read_canonical_json, write_canonical_json
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa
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


class TestPass7HighFixes:
    def test_h1_non_rhotic_ipa_dict_schwa_emits_comma_not_letter(self) -> None:
        # Word-final -a/-ah and initial/medial schwa in ipa_dict emit COMMA, NOT LETTER!
        for w in ("armada", "abba", "acacia", "alpaca", "amoeba", "abandonment", "abduct"):
            if w not in _LEX.records:
                continue
            lifted = lift_word(_LEX.records[w], _TABLES)
            assert "LETTER" not in lifted.ea_ir, f"H1 bogus LETTER on {w!r}: {lifted.ea_ir}"
            assert "COMMA" in lifted.ea_ir
        # Postlex classifies *armada is* as P04_intrusive_r (NOT P03_linking_r!)
        armada_ir = lift_word(_LEX.records["armada"], _TABLES).ea_ir
        is_ir = lift_word(_LEX.records["is"], _TABLES).ea_ir
        phr = compile_phrase(
            [
                PhraseToken("armada", armada_ir, stressed=True),
                PhraseToken("is", is_ir, stressed=True),
            ],
            Period.LATE19_EARLY20,
            _TABLES,
        )
        assert phr.applied_postlex_rules == ("P04_intrusive_r:0",)
        # True r-final -er (*butter, farmer*) still emits LETTER + R_CODA -> P03_linking_r
        butter_ir = lift_word(_LEX.records["butter"], _TABLES).ea_ir
        assert butter_ir[-2:] == ("LETTER", "R_CODA")

    def test_h2_no_bogus_liness_or_less_stress_or_castrate_split(self) -> None:
        # "lines" + "s" = "liness" bug eliminated
        assert _compile("courtliness", Period.EARLY19)[0] == "ˈkɔːtlənəs"
        assert _compile("courtliness", Period.LATE19_EARLY20)[0] == "ˈkɔːʔlənəs"
        assert _compile("deadliness", Period.EARLY19)[0] == "ˈdɛdlənəs"
        assert _compile("earthliness", Period.EARLY19)[0] == "ˈɜːθlənəs"
        assert _compile("homeliness", Period.EARLY19)[0] == "ˈhʊmlənəs"
        assert _compile("likeliness", Period.LATE19_EARLY20)[0] == "ˈlɒɪˀklənəs"

        # Derivational -less reduces to [ləs] (NOT [ˌlɪs]), while coda p/k reinforces [ˀp, ˀk]
        assert _compile("homeless", Period.EARLY19)[0] == "ˈhʊmləs"
        assert _compile("pointless", Period.EARLY19)[0] == "ˈpɔɪntləs"
        assert _compile("topless", Period.EARLY19)[0] == "ˈtɑpləs"
        assert _compile("topless", Period.LATE19_EARLY20)[0] == "ˈtɑˀpləs"
        assert _compile("worthless", Period.EARLY19)[0] == "ˈwɐθləs"

        # Non-compound onset splits eliminated (*castrate*, *restring*, *subliming*)
        assert _compile("castrate", Period.LATE19_EARLY20)[0] == "ˈkaːstɹeːʔ"
        assert _compile("castrated", Period.LATE19_EARLY20)[0] == "ˈkaːstɹeːʔəd"
        assert _compile("restring", Period.EARLY19)[0] == "ˈɹɛˌstɹɪŋ"
        assert _compile("subliming", Period.EARLY19)[0] == "sʌˈblɒɪmən"

    def test_h3_nurse_chk_preserved_before_stress_boundaries(self) -> None:
        assert _compile("surname", Period.EARLY19)[0] == "ˈsɐˌneːm"
        assert _compile("surname", Period.LATE19_EARLY20)[0] == "ˈsɐˌneːm"
        assert "ˈsɜːˌneːm" in _compile("surname", Period.LATE19_EARLY20)[1]
        assert _compile("thirteen", Period.EARLY19)[0] == "ˈθɐˌtɪin"
        assert _compile("usurpation", Period.EARLY19)[0] == "jʉːˌzɐˈpeːʃən"
        survey_vars = [
            compile_early19("survey", v.ea_ir, _TABLES, flags=v.flags).primary
            for v in lift_all_variants(_LEX.records["survey"], _TABLES)
        ]
        assert "ˈsɐˌwæɪ" in survey_vars
        # Open [ɐ] before end/vowel/dot/ɹ is STILL strictly rejected
        for bad in ("fɐ", "bəˈfɐ", "ˈfɐə", "ˈfɐ.tə", "ˌfɐˈæp", "ˈfɐɹə"):
            assert not validate_ipa(bad, Period.EARLY19).valid

    def test_h4_rule_w_loss_handles_initial_stress2_and_syl_boundaries(self) -> None:
        r_s2 = compile_late19_early20(
            "woodcarving",
            (
                "STRESS2", "W_DROP", "FOOT", "D",
                "STRESS1", "K", "START", "V", "WEAK_KIT", "NG_UNSTRESSED",
            ),
            _TABLES,
        )
        assert r_s2.primary == "ˌʊdˈkaːvən"

        r_syl1 = compile_early19(
            "syl_before_promoted",
            ("B", "TRAP", "K", "SYL", "P", "TRAP", "K", "STRESS1", "W_DROP", "LOT", "D"),
            _TABLES,
        )
        assert r_syl1.primary == "bækˈpækəd"

        r_syl2 = compile_early19(
            "syl_before_wdrop",
            ("STRESS1", "B", "TRAP", "T", "COMMA", "SYL", "W_DROP", "LOT", "D"),
            _TABLES,
        )
        assert r_syl2.primary == "ˈbætəd"


class TestPass7MediumAndLowFixes:
    def test_m1_to_m3_happy_ow_and_compound_fixes(self) -> None:
        # M1: unhyphenated -y/-ey Britfone compounds & unstressed iː+ə hiatus
        assert _compile("copyright", Period.LATE19_EARLY20)[0] == "ˈkɑˀpəˌɹɒɪʔ"
        assert _compile("copyrighted", Period.EARLY19)[0] == "ˈkɑpəˌɹɒɪtəd"
        assert _compile("ladyboy", Period.EARLY19)[0] == "ˈleːdəˌbɔɪ"
        assert _compile("volleyball", Period.LATE19_EARLY20)[0] == "ˈvɑləˌbɔːl"
        assert _compile("easier", Period.EARLY19)[0] == "ˈɪizɪə"
        assert _compile("medias", Period.EARLY19)[0] == "ˈmɪidɪəz"
        assert _compile("dahlia", Period.EARLY19)[0] == "ˈdeːlɪə"
        assert _compile("brilliance", Period.EARLY19)[0] == "ˈbɹɪlɪəns"
        assert _compile("vitriol", Period.EARLY19)[0] == "ˈwɪtɹɪəl"
        assert _compile("vitriol", Period.LATE19_EARLY20)[0] == "ˈvɪtɹɪəl"

        # M2: unstressed -ow left & right compounds
        for w in (
            "bedfellow", "bedfellows", "schoolfellows", "eyeshadow",
            "marshmallow", "marshmallows", "wheelbarrow", "wheelbarrows",
            "pillowcase", "pillowcases", "pillowslip", "arrowhead", "arrowroot",
            "marrowbone", "marrowfat", "sparrowhawk", "swallowtail",
            "yellowlegs", "hollowware", "meadowland",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʌʊ" not in ipa, f"M2 unreduced -ow on {w!r}: {ipa!r}"

        # M3: onset stealing & coda glottaling on transparent compounds & -less/-land/-let
        m3_expected = {
            "batwing": "ˈbæʔˌwɪŋ",
            "hookworm": "ˈhʊˀkˌwɐm",
            "cockroach": "ˈkɑˀkˌɹʊutʃ",
            "upraised": "ʌˀpˈɹæɪzd",
            "adware": "ˈædˌwɛə",
            "lugworm": "ˈlʌɡˌwɐm",
            "wardrobe": "ˈwɔːdˌɹʊub",
            "passport": "ˈpaːsˌpɔːʔ",
            "discounts": "ˈdɪsˌkɛʉnts",
            "catwalk": "ˈkæʔˌwɔːˀk",
            "cartwheel": "ˈkaːʔˌwɪil",
            "heatwave": "ˈhɪiʔˌweːv",
            "tightrope": "ˈtɒɪʔˌɹʊuˀp",
            "beetroot": "ˈbɪiʔˌɹʊʔ",
            "chatroom": "ˈtʃæʔˌɹʊm",
            "cloakroom": "ˈklʊuˀkˌɹʊm",
            "sickroom": "ˈsɪˀkˌɹʊm",
            "cookware": "ˈkʊˀkˌwɛə",
            "walkway": "ˈwɔːˀkˌwæɪ",
            "neckline": "ˈnɛˀkˌlɒɪn",
            "folklore": "ˈfʊˀkˌlɔː",
            "scrapyard": "ˈskɹæˀpˌjaːd",
            "backlit": "ˈbæˀkˌlɪʔ",
            "forklift": "ˈfɔːˀkˌlɪft",
            "dockland": "ˈdɑˀklənd",
            "oakland": "ˈʊˀklənd",
            "parkland": "ˈpaːˀklənd",
            "backless": "ˈbæˀkləs",
            "luckless": "ˈlʌˀkləs",
            "trackless": "ˈtɹæˀkləs",
            "sleepless": "ˈslɪiˀpləs",
            "strapless": "ˈstɹæˀpləs",
            "booklet": "ˈbʊˀkləʔ",
            "droplet": "ˈdɹɑˀpləʔ",
        }
        for w, exp in m3_expected.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"M3 {w!r}: got {got!r}, expected {exp!r}"

    def test_m4_and_l1_audit_and_canonical_structural_guards(self, tmp_path: Path) -> None:
        # M4: audit_corpus & diff_periods reject duplicates and invalid unshared IPA
        e_ok = LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary="kæt")
        l_ok = LexiconEntry(word="cat", period=Period.LATE19_EARLY20, ipa_primary="kæʔ")
        l_bad = LexiconEntry(word="bad", period=Period.LATE19_EARLY20, ipa_primary="bɑːd")
        with pytest.raises(ValueError, match="Duplicate headword"):
            audit_corpus((e_ok, e_ok), Period.EARLY19)
        with pytest.raises(ValueError, match="Duplicate headword"):
            diff_periods((e_ok, e_ok), (l_ok,))
        with pytest.raises(ValueError, match="Invalid tea_late19_early20 IPA"):
            diff_periods((e_ok,), (l_bad,))

        # L1: contradictory period='empty' & stray '.' inside ipa_tokens
        bad_empty = tmp_path / "empty_bad.json"
        bad_empty.write_text(
            json.dumps(
                {
                    "period": "empty",
                    "entries": [{"word": "cat", "period": "tea_early19", "ipa_primary": "kæt"}],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Contradictory period='empty'"):
            read_canonical_json(bad_empty)

        stray_dots = (
            LexiconEntry(
                word="cat",
                period=Period.EARLY19,
                ipa_primary="kæt",
                ipa_tokens=(".", "k", ".", "æ", "t", "."),
            ),
        )
        with pytest.raises(ValueError, match="ipa_tokens mismatch"):
            write_canonical_json(stray_dots, tmp_path / "dots.json")
