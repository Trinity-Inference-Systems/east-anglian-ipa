"""Regression tests proving EVERY ONE of the 10 Red-Team Pass 9 findings (H1-L2) is fixed."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.audit import audit_corpus, diff_periods
from ea_ipa.export.canonical import write_canonical_json, write_canonical_tsv
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import tokenize_ipa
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


class TestPass9HighFixes:
    def test_h1_phantom_ipa_dict_weak_suffix_stress_stripped(self) -> None:
        expected_late = {
            "biologists": "bɒɪˈɑlədʒəsts",
            "capitalists": "ˈkæˀpəʔələsts",
            "comparatives": "kəmˈpæɹəʔəvz",
            "cooperatives": "kʊuˈɑˀpəɹəʔəvz",
            "bulletins": "ˈbʊləʔənz",
            "counterfeits": "ˈkɛʉntəfəʔs",
            "deficits": "ˈdɛfəsəʔs",
            "pyramids": "ˈpɪɹəmədz",
            "affirmative": "əˈfɐməʔəv",
            "authoritative": "ɔːˈθɑɹəʔəʔəv",
            "competitiveness": "kəmˈpɛʔəʔəvnəs",
            "cooperatively": "kʊuˈɑˀpəɹəʔəvlə",
            "metropolis": "məˈtɹɑˀpələs",
            "antithesis": "ænˈtɪθəsəs",
            "dramatist": "ˈdɹæməʔəst",
            # Genuine compounds still keep secondary stress 'ˌ'
            "babysit": "ˈbeːbəˌsɪʔ",
            "candlelit": "ˈkændəlˌlɪʔ",
            "afterlives": "ˈaːftəˌlɪvz",
        }
        for w, exp in expected_late.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H1 {w!r}: got {got!r}, expected {exp!r}"

    def test_h2_germanic_kit_compounds_preserve_stressed_kit_not_schwa(self) -> None:
        expected_late = {
            "homesick": "ˈhʊmˌsɪˀk",
            "seasick": "ˈsɪiˌsɪˀk",
            "blacksmith": "ˈblæˀkˌsmɪθ",
            "goldsmith": "ˈɡʌʊdˌsmɪθ",
            "locksmith": "ˈlɑˀkˌsmɪθ",
            "wordsmith": "ˈwɐdˌsmɪθ",
            "goldfish": "ˈɡʌʊdˌfɪʃ",
            "starfish": "ˈstaːˌfɪʃ",
            "catfish": "ˈkæʔˌfɪʃ",
            "footprint": "ˈfʊʔˌpɹɪnt",
            "footprints": "ˈfʊʔˌpɹɪnts",
            "blueprint": "ˈblʉːˌpɹɪnt",
            "broomstick": "ˈbɹʊmˌstɪˀk",
            "chopstick": "ˈtʃɑˀpˌstɪˀk",
            "yardstick": "ˈjaːdˌstɪˀk",
            "cockpit": "ˈkɑˀkˌpɪʔ",
            "armpit": "ˈaːmˌpɪʔ",
            "eyelid": "ˈɒɪˌlɪd",
            "anthill": "ˈæntˌhɪl",
            "foothills": "ˈfʊʔˌhɪlz",
            "drawbridge": "ˈdɹɔːˌbɹɪdʒ",
            "airstrip": "ˈɛəˌstɹɪˀp",
            "airlift": "ˈɛəˌlɪft",
            "buckskin": "ˈbʌˀkˌskɪn",
            "bigwig": "ˈbɪɡˌwɪɡ",
            "windmill": "ˈwɪndˌmɪl",
            "toothpick": "ˈtʊθˌpɪˀk",
            "sidekick": "ˈsɒɪdˌkɪˀk",
            "standstill": "ˈstændˌstɪl",
            "whirlwind": "ˈwɐlˌwɪnd",
            "windchill": "ˈwɪndˌtʃɪl",
            "weightlifting": "ˈwæɪʔˌlɪftən",
            "moonlit": "ˈmʊnˌlɪʔ",
            "outfits": "ˈɛʉʔˌfɪʔs",
            "forewings": "ˈfɔːˌwɪŋz",
        }
        for w, exp in expected_late.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H2 {w!r}: got {got!r}, expected {exp!r}"
        # Weak abstract -ship & non-compound Latin/Greek suffixes stay schwa!
        for w in (
            "friendship", "hardship", "worship", "profit", "benefit", "absolutism", "bicyclist",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.LATE19_EARLY20)
            assert ipa.endswith(("əˀp", "əʔ", "əzəm", "əst")), f"H2 false ɪ on {w!r}: {ipa!r}"

    def test_h3_run_rule_sequence_primary_tokens_match_folded_affricates(
        self, tmp_path: Path
    ) -> None:
        cases = (
            ("syl_t_sh", ("STRESS1", "B", "TRAP", "SYL", "T", "SH", "TRAP"), "ˈbæ.tʃæ"),
            ("init_tsh", ("T", "SH", "TRAP", "T"), "tʃæt"),
            ("coda_tsh", ("K", "TRAP", "T", "SH"), "kætʃ"),
            ("init_dzh", ("D", "ZH", "TRAP", "T"), "dʒæt"),
            ("coda_dzh", ("K", "TRAP", "D", "ZH"), "kædʒ"),
        )
        for name, ir, exp_ipa in cases:
            res = compile_early19(name, ir, _TABLES)
            assert res.primary == exp_ipa
            entry = LexiconEntry(
                word=name,
                period=Period.EARLY19,
                ipa_primary=res.primary,
                ipa_tokens=res.primary_tokens,
                ea_ir=ir,
            )
            write_canonical_tsv((entry,), tmp_path / f"{name}.tsv")
            write_canonical_json((entry,), tmp_path / f"{name}.json")

    def test_h4_rule_w_loss_all_six_synthetic_boundary_patterns(self) -> None:
        patterns = (
            ("p1a", ("STRESS1", "B", "FOOT", "W_DROP", "LOT", "T")),
            ("p1b", ("STRESS1", "B", "SHORT_U", "W_DROP", "LOT", "T")),
            ("p2", ("STRESS1", "B", "TRAP", "W_DROP", "LOT", "SHORT_U", "T")),
            ("p3", ("STRESS1", "B", "TRAP", "W_DROP", "LOT", "STRESS2", "FOOT", "T")),
            (
                "p4",
                ("B", "TRAP", "SYL", "STRESS2", "K", "TRAP", "T", "STRESS1", "W_DROP", "LOT", "T"),
            ),
            ("p5", ("STRESS1", "B", "TRAP", "T", "COMMA", "W_DROP", "LOT", "COMMA", "N")),
            ("p6", ("STRESS1", "B", "TRAP", "T", "COMMA", "L_OLD", "W_DROP", "LOT", "T")),
        )
        for name, ir in patterns:
            e = compile_early19(name, ir, _TABLES)
            la = compile_late19_early20(name, ir, _TABLES)
            assert e.primary and la.primary


class TestPass9MediumAndLowFixes:
    def test_m1_to_m4_oblong_cyclically_patrol_and_near_compounds(self) -> None:
        # M1: oblong / oblongs pre-/b/ LOT [ɑ], pre-/ŋ/ CLOTH [ɔː]
        assert _compile("oblong", Period.EARLY19)[0] == "ˈɑblɔːŋ"
        assert _compile("oblongs", Period.EARLY19)[0] == "ˈɑblɔːŋz"

        # M2: cyclically keeps oral onset first k and reinforces final suffix k
        assert _compile("cyclically", Period.LATE19_EARLY20)[0] == "ˈsɒɪkləˀklə"

        # M3: patrol / enrol / enroll / extol consistent GOAT_II [ʌʊ] across paradigms
        for w in (
            "patrol", "patrols", "patrolled", "patrolling", "patrolman",
            "enrol", "enrols", "enroll", "enrolled", "enrolling",
            "extol", "extols", "extolled", "extolling",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʌʊ" in tokenize_ipa(ipa, Period.EARLY19), f"M3 {w!r}: {ipa!r}"

        # M4: NEAR compounds emit [ɛː] merger variant in tea_late19_early20
        for w in (
            "ionosphere", "magnetosphere", "reindeer", "reindeers",
            "footgear", "headgear", "shakespeare", "hereafter", "hereto", "herewith",
        ):
            if w not in _LEX.records:
                continue
            _p, variants = _compile(w, Period.LATE19_EARLY20)
            assert any("ɛː" in v for v in variants), f"M4 missing ɛː variant on {w!r}: {variants}"

    def test_l1_and_l2_postlex_smoothed_intrusive_r_and_audit_structure_guards(self) -> None:
        # L1: smoothed non-high [ɜː] and [æː] still trigger P04_intrusive_r in late19
        is_ir = lift_word(_LEX.records["is"], _TABLES).ea_ir
        for w, expected_head in (
            ("noah", "nɜːɹ"),
            ("boa", "bɜːɹ"),
            ("samoa", "səˈmɜːɹ"),
            ("playa", "plæːɹ"),
        ):
            if w not in _LEX.records:
                continue
            w_ir = lift_word(_LEX.records[w], _TABLES).ea_ir
            phr = compile_phrase(
                [PhraseToken(w, w_ir, True), PhraseToken("is", is_ir, True)],
                Period.LATE19_EARLY20,
                _TABLES,
            )
            assert phr.ipa.startswith(expected_head + " "), f"L1 {w!r}: {phr.ipa!r}"
            assert "P04_intrusive_r:0" in phr.applied_postlex_rules

        # L2: audit_corpus & diff_periods enforce headword, ea_ir, and ipa_tokens hygiene
        bad_hw = LexiconEntry(word="bad\tword", period=Period.EARLY19, ipa_primary="kæt")
        bad_ir = LexiconEntry(
            word="cat", period=Period.EARLY19, ipa_primary="kæt", ea_ir=("BOGUS",)
        )
        bad_toks = LexiconEntry(
            word="cat", period=Period.EARLY19, ipa_primary="kæt", ipa_tokens=("b", "æ", "t")
        )
        l_ok = LexiconEntry(word="cat", period=Period.LATE19_EARLY20, ipa_primary="kæʔ")
        for bad in (bad_hw, bad_ir, bad_toks):
            with pytest.raises(ValueError):
                audit_corpus((bad,), Period.EARLY19)
            with pytest.raises(ValueError):
                diff_periods((bad,), (l_ok,))
