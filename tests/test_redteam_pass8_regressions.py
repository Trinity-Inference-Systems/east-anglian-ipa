"""Regression tests proving EVERY ONE of the 9 Red-Team Pass 8 findings (H1-M5) is fixed."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.audit import diff_periods
from ea_ipa.export.canonical import read_canonical_tsv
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


class TestPass8HighFixes:
    def test_h1_no_false_compound_split_on_cartridge_and_partridge(self) -> None:
        for w, exp_e, exp_l in (
            ("cartridge", "ˈkaːtɹədʒ", "ˈkaːtɹədʒ"),
            ("cartridges", "ˈkaːtɹədʒəz", "ˈkaːtɹədʒəz"),
            ("partridge", "ˈpaːtɹədʒ", "ˈpaːtɹədʒ"),
            ("partridges", "ˈpaːtɹədʒəz", "ˈpaːtɹədʒəz"),
        ):
            assert _compile(w, Period.EARLY19)[0] == exp_e
            assert _compile(w, Period.LATE19_EARLY20)[0] == exp_l

    def test_h2_phrasal_verb_tolerance_unified_keeps_coda_glottaling(self) -> None:
        expected = {
            "checkup": "ˈtʃɛˀkˌʌˀp",
            "checkups": "ˈtʃɛˀkˌʌˀps",
            "shakeup": "ˈʃeːˀkˌʌˀp",
            "buildup": "ˈbɪldˌʌˀp",
            "roundup": "ˈɹɛʉndˌʌˀp",
        }
        for w, exp in expected.items():
            assert _compile(w, Period.LATE19_EARLY20)[0] == exp, f"H2: {w}"

    def test_h3_rule_w_loss_stressed_onset_clusters_and_forward_lookahead(self) -> None:
        # Stressed onset clusters C + W_DROP drop ONLY W_DROP, keeping stressed V
        r1 = compile_early19(
            "x", ("STRESS1", "S", "W_DROP", "FOOT", "D", "COMMA", "N"), _TABLES
        )
        assert r1.primary == "ˈsʊdən"
        r2 = compile_early19(
            "x", ("STRESS1", "B", "TRAP", "STRESS2", "S", "W_DROP", "LOT", "D"), _TABLES
        )
        assert r2.primary == "ˈbæˌsɑd"
        r3 = compile_early19(
            "x", ("B", "COMMA", "STRESS1", "S", "W_DROP", "LOT", "T"), _TABLES
        )
        assert r3.primary == "bəˈsɑt"
        r4 = compile_early19("x", ("STRESS1", "V", "W_DROP", "LOT", "D"), _TABLES)
        assert r4.primary == "wɑd"

        # Forward lookahead prevents əə / ə.ə and RP əʊ crashes
        r5 = compile_early19(
            "x", ("STRESS1", "B", "TRAP", "W_DROP", "LOT", "COMMA", "N"), _TABLES
        )
        assert r5.primary == "ˈbæən"
        r6 = compile_early19(
            "x", ("STRESS1", "B", "TRAP", "W_DROP", "LOT", "SYL", "COMMA"), _TABLES
        )
        assert r6.primary == "ˈbæə"
        r7 = compile_early19(
            "x", ("STRESS1", "B", "TRAP", "W_DROP", "LOT", "FOOT", "T"), _TABLES
        )
        assert r7.primary == "ˈbæʊt"

    def test_h4_morpheme_ly_and_upland_glottal_reinforcement(self) -> None:
        expected = {
            "likely": "ˈlɒɪˀklə",
            "unlikely": "ʌnˈlɒɪˀklə",
            # P23-M2: prickle + -y has tautosyllabic onset kl (not *prick + -ly)
            "prickly": "ˈpɹɪklə",
            "weekly": "ˈwɪiˀklə",
            "quickly": "ˈkwɪˀklə",
            "sickly": "ˈsɪˀklə",
            "deeply": "ˈdɪiˀplə",
            "cheaply": "ˈtʃɪiˀplə",
            "steeply": "ˈstɪiˀplə",
            "shapely": "ˈʃeːˀplə",
            "darkly": "ˈdaːˀklə",
            "publicly": "ˈpʌbləˀklə",
            "basically": "ˈbeːsəˀklə",
            "upland": "ˈʌˀplənd",
            "uplands": "ˈʌˀpləndz",
            # Non-adverbial monomorphemic Greek *panoply* & *-ply* verbs stay oral
            "panoply": "ˈpænəplə",
            "reply": "ɹəˈplɒɪ",
            "apply": "əˈplɒɪ",
            "supply": "səˈplɒɪ",
        }
        for w, exp in expected.items():
            if w not in _LEX.records:
                continue
            assert _compile(w, Period.LATE19_EARLY20)[0] == exp, f"H4: {w}"


class TestPass8MediumFixes:
    def test_m1_to_m4_goat_re_compounds_and_lexical_splits(self) -> None:
        # M1: cross-morpheme o|w in *microwav** stays GOAT_I [ʊu] (glowworm stays GOAT_II)
        for w in ("microwaves", "microwaved", "microwaving", "microwavable", "microwaveable"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʊu" in tokenize_ipa(ipa, Period.EARLY19) and "ʌʊ" not in ipa, f"M1: {w}"
        assert "ʌʊ" in _compile("glowworm", Period.EARLY19)[0]

        # M2: -re words with already-pronounced onset R (*genre, macabre, oeuvre, eire, parterre*)
        for w in ("genre", "macabre", "oeuvre", "eire", "parterre"):
            if w not in _LEX.records:
                continue
            ir = lift_word(_LEX.records[w], _TABLES).ea_ir
            assert ir[-1] == "COMMA" and "R_CODA" not in ir[-2:], f"M2: {w} -> {ir}"
        genre_ir = lift_word(_LEX.records["genre"], _TABLES).ea_ir
        is_ir = lift_word(_LEX.records["is"], _TABLES).ea_ir
        phr = compile_phrase(
            [
                PhraseToken("genre", genre_ir, stressed=True),
                PhraseToken("is", is_ir, stressed=True),
            ],
            Period.LATE19_EARLY20,
            _TABLES,
        )
        assert phr.applied_postlex_rules == ("P04_intrusive_r:0",)

        # M3: 27 remaining transparent compounds
        m3_expected = {
            "outweigh": "ɛʉʔˈwæɪ",
            "outweighed": "ɛʉʔˈwæɪd",
            "outwit": "ɛʉʔˈwɪʔ",
            "outwitted": "ɛʉʔˈwɪʔəd",
            "outwitting": "ɛʉʔˈwɪʔən",
            "outwith": "ɛʉʔˈwɪð",
            "outrank": "ɛʉʔˈɹæŋk",
            "outrange": "ɛʉʔˈɹeːndʒ",
            "outrace": "ɛʉʔˈɹeːs",
            "outran": "ɛʉʔˈɹæn",
            "outrigger": "ɛʉʔˈɹɪɡə",
            "outroar": "ɛʉʔˈɹɔː",
            "codeword": "ˈkʊudˌwɐd",
            "bratwurst": "ˈbɹæʔˌwɐst",
            "knockwurst": "ˈnɑˀkˌwɐst",
            "anticlockwise": "ˌæntəˈklɑˀkˌwɒɪz",
            "counterclockwise": "ˈkɛʉntəˌklɑˀkˌwɒɪz",
            "bikeway": "ˈbɒɪˀkˌwæɪ",
            "cakewalk": "ˈkeːˀkˌwɔːˀk",
            "makeweight": "ˈmeːˀkˌwæɪʔ",
            "typewriting": "ˈtɒɪˀpˌɹɒɪʔən",
        }
        for w, exp in m3_expected.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"M3 {w!r}: got {got!r}, expected {exp!r}"

        # M4: *lours*, *deist*, *stoney/smokey/boneless/roofless/moonless/bootless/roadworthy*
        assert _compile("lours", Period.EARLY19)[0] == "lɜːz"
        assert _compile("deist", Period.EARLY19)[0] == "ˈdeːəst"
        assert _compile("deist", Period.LATE19_EARLY20)[0] == "ˈdeːəst"
        for w in (
            "stoney", "smokey", "boneless", "roofless", "moonless",
            "bootless", "roadworthy", "homegirl", "homegirls",
        ):
            if w not in _LEX.records:
                continue
            assert "ʊ" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), f"M4: {w}"

    def test_m5_tsv_reader_metadata_sanitization_and_diff_periods_variant_validation(
        self, tmp_path: Path
    ) -> None:
        bad_tsv = tmp_path / "ctrl_meta.tsv"
        bad_tsv.write_text(
            "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
            "cat\tkæt\t\ttea_early19\tTRAP\tflag\x7fx\tsrc\x00y\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Illegal control character"):
            read_canonical_tsv(bad_tsv)

        e_bad_v = LexiconEntry(
            word="cat", period=Period.EARLY19, ipa_primary="kæt", ipa_variants=("kæʔ",)
        )
        l_ok = LexiconEntry(word="cat", period=Period.LATE19_EARLY20, ipa_primary="kæʔ")
        with pytest.raises(ValueError, match="Invalid tea_early19 variant IPA"):
            diff_periods((e_bad_v,), (l_ok,))

        e_ok = LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary="kæt")
        l_bad_v = LexiconEntry(
            word="cat", period=Period.LATE19_EARLY20, ipa_primary="kæʔ", ipa_variants=("kæʋ",)
        )
        with pytest.raises(ValueError, match="Invalid tea_late19_early20 variant IPA"):
            diff_periods((e_ok,), (l_bad_v,))
