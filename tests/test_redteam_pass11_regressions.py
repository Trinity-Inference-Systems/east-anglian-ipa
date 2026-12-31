"""Regression tests proving EVERY ONE of the 10 Red-Team Pass 11 findings (H1-M4) is fixed."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ea_ipa.audit import audit_corpus, diff_periods
from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_jsonl,
    read_canonical_tsv,
    write_canonical_json,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import export_espeak_ng
from ea_ipa.export.mfa import read_mfa_dictionary
from ea_ipa.export.neural_tts import build_phoneme_id_map
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import VALID_IPA_TOKENS, LexiconEntry, Period
from ea_ipa.tables import DEFAULT_DATA_DIR, load_curated_tables

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _compile(word: str, period: Period) -> tuple[str, tuple[str, ...]]:
    raw = _LEX.records[word]
    lifted = lift_word(raw, _TABLES)
    fn = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    res = fn(word, lifted.ea_ir, _TABLES, flags=lifted.flags)
    return res.primary, res.variants


class TestPass11HighFixes:
    def test_h1_ying_eying_ieing_participles_alveolar_n(self) -> None:
        expected_late = {
            "carrying": "ˈkæɹɪən",
            "copying": "ˈkɑˀpɪən",
            "accompanying": "əˈkʌmpənɪən",
            "marrying": "ˈmæɹɪən",
            "studying": "ˈstʌdɪən",
            "varying": "ˈvɛəɹɪən",
            "worrying": "ˈwʌɹɪən",
            "worryingly": "ˈwʌɹɪənlə",
            "hurrying": "ˈhʌɹɪən",
            "burying": "ˈbɛɹɪən",
            "bullying": "ˈbʊlɪən",
            "taxiing": "ˈtæˀksɪən",
            "journeying": "ˈdʒɐnɪən",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H1 late {w!r}: got {got!r}, expected {exp!r}"
        # Early 19th also emits alveolar -ɪən (with v->w on varying)
        assert _compile("carrying", Period.EARLY19)[0] == "ˈkæɹɪən"
        assert _compile("copying", Period.EARLY19)[0] == "ˈkɑpɪən"
        assert _compile("varying", Period.EARLY19)[0] == "ˈwɛəɹɪən"

    def test_h2_early19_forbids_anachronistic_merged_smoothed_vowels(self, tmp_path: Path) -> None:
        for tok in ("ɛː", "æː"):
            assert tok not in VALID_IPA_TOKENS[Period.EARLY19]
            assert tok in VALID_IPA_TOKENS[Period.LATE19_EARLY20]
            assert tok not in build_phoneme_id_map(Period.EARLY19)
            assert tok in build_phoneme_id_map(Period.LATE19_EARLY20)
        for bad in ("bɛː", "hɛː", "plæː", "plæːn"):
            assert not validate_ipa(bad, Period.EARLY19).valid
            assert validate_ipa(bad, Period.LATE19_EARLY20).valid
        # eSpeak phspec for early19 excludes ɛː and æː
        good = LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary="kæt", source="test")
        _, spec_path = export_espeak_ng([good], Period.EARLY19, tmp_path)
        spec_text = spec_path.read_text(encoding="utf-8")
        assert '"ɛː"' not in spec_text and '"æː"' not in spec_text

    def test_h3_residual_phantom_secondary_stress_britfone_and_ipa_dict(self) -> None:
        expected_late = {
            # Britfone fixes
            "politics": "ˈpɑləʔəˀks",
            "lunatic": "ˈlʉːnəʔəˀk",
            "hospital": "ˈhɑspəʔəl",
            "hospitals": "ˈhɑspəʔəlz",
            "perfect": "ˈpɜːfəˀkt",
            "sundays": "ˈsʌndəz",
            # ipa_dict weak suffix fixes
            "disciplined": "ˈdɪsəplənd",
            "undisciplined": "ʌnˈdɪsəplənd",
            "mavericks": "ˈmævəɹəˀks",
            "limerick": "ˈlɪməɹəˀk",
            "limericks": "ˈlɪməɹəˀks",
            "positivism": "ˈpɑzəʔəvəzəm",
            "negativism": "ˈnɛɡəʔəvəzəm",
            "primitivism": "ˈpɹɪməʔəvəzəm",
            "favouritism": "ˈfeːvəɹəʔəzəm",
            "accompaniment": "əˈkʌmpənəmənt",
            "accompaniments": "əˈkʌmpənəmənts",
            "habiliments": "ˈhæbələmənts",
            "equipage": "ˈɛkwəˀpədʒ",
            "sacrilege": "ˈsækɹələdʒ",
            # Genuine compounds stay stressed
            "candlestick": "ˈkændəlˌstɪˀk",
            "picnic": "ˈpɪˀkˌnɪˀk",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H3 {w!r}: got {got!r}, expected {exp!r}"

    def test_h4_dis_mis_prefix_and_mincemeat_boundaries(self) -> None:
        expected_late = {
            "dislike": "dəsˈlɒɪˀk",
            "disliked": "dəsˈlɒɪˀkt",
            "dislodge": "dəsˈlɑdʒ",
            "disloyal": "dəsˈlɔːl",
            "dismantle": "dəsˈmæntl̩",
            "dismember": "dəsˈmɛmbə",
            "dismiss": "dəsˈmɪs",
            "dismount": "dəsˈmɛʉnt",
            "displace": "dəsˈpleːs",
            "displease": "dəsˈplɪiz",
            "disprove": "dəsˈpɹʉːv",
            "distaste": "dəsˈteːst",
            "distrust": "dəsˈtɹʌst",
            "mistake": "məsˈteːˀk",
            "mistaken": "məsˈteːˀkən",
            "mistakenly": "məsˈteːˀkənlə",
            "mismanage": "məsˈmænədʒ",
            "mismatch": "məsˈmætʃ",
            "misplace": "məsˈpleːs",
            "misprinted": "məsˈpɹɪntəd",
            "mistreat": "məsˈtɹɪiʔ",
            "mistrust": "məsˈtɹʌst",
            "misleadingly": "məsˈlɪidənlə",
            "mincemeat": "ˈmɪnsˌmɪiʔ",
            # Opaque Latinate dis+C stems keep standard MOP s+C onset
            "display": "dəˈsplæɪ",
            "distinct": "dəˈstɪŋkt",
            "distort": "dəˈstɔːʔ",
            "distract": "dəˈstɹæˀkt",
            "disturb": "dəˈstɐb",
            "disciple": "dəˈsɒɪˀpl̩",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H4 {w!r}: got {got!r}, expected {exp!r}"

    def test_h5_swomen_compounds_preserve_stressed_plural_stem(self) -> None:
        expected_late = {
            "policewomen": "pəˈlɪisˌwɪmən",
            "spokeswomen": "ˈspʊˀksˌwɪmən",
            "sportswomen": "ˈspɔːʔsˌwɪmən",
            "craftswomen": "ˈkɹaːftsˌwɪmən",
            "townswomen": "ˈtɛʉnsˌwɪmən",
            "tradeswomen": "ˈtɹeːdsˌwɪmən",
            "tribeswomen": "ˈtɹɒɪbsˌwɪmən",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H5 {w!r}: got {got!r}, expected {exp!r}"

    def test_h6_canonical_duplicate_variant_empty_meta_and_json_type_guards(
        self, tmp_path: Path
    ) -> None:
        dup_var = LexiconEntry(
            word="cat",
            period=Period.LATE19_EARLY20,
            ipa_primary="kæʔ",
            ipa_variants=("kæt", "kæt"),
            source="test",
        )
        same_as_primary = LexiconEntry(
            word="cat",
            period=Period.LATE19_EARLY20,
            ipa_primary="kæʔ",
            ipa_variants=("kæʔ",),
            source="test",
        )
        empty_flag = LexiconEntry(
            word="cat",
            period=Period.LATE19_EARLY20,
            ipa_primary="kæʔ",
            flags=("", "foo"),
            source="test",
        )
        for bad in (dup_var, same_as_primary, empty_flag):
            with pytest.raises(ValueError):
                write_canonical_tsv([bad], tmp_path / "x.tsv")
            with pytest.raises(ValueError):
                write_canonical_json([bad], tmp_path / "x.json")
            with pytest.raises(ValueError):
                audit_corpus([bad], Period.LATE19_EARLY20)
            with pytest.raises(ValueError):
                diff_periods([], [bad])

        # Malformed JSON root/entries/types must raise ValueError (never AttributeError/KeyError)
        bad_json_payloads = [
            "[]",
            "null",
            '{"entries": "abc"}',
            '{"entries": {"a": 1}}',
            '{"entries": [123]}',
            '{"period": "tea_late19_early20"}',
            (
                '{"entries": [{"word": "cat", "period": "tea_late19_early20", '
                '"ipa_primary": "kæʔ", "ipa_variants": "ə"}]}'
            ),
            (
                '{"entries": [{"word": "cat", "period": "tea_late19_early20", '
                '"ipa_primary": "kæʔ", "flags": "abc"}]}'
            ),
            (
                '{"entries": [{"word": "cat", "period": "tea_late19_early20", '
                '"ipa_primary": "kæʔ", "derivation": "bad"}]}'
            ),
        ]
        for idx, payload in enumerate(bad_json_payloads):
            p = tmp_path / f"bad_{idx}.json"
            p.write_text(payload, encoding="utf-8")
            with pytest.raises(ValueError):
                read_canonical_json(p)

        # JSONL bare string type-confusion also rejected
        jl = tmp_path / "bad.jsonl"
        jl.write_text(
            '{"word": "cat", "period": "tea_late19_early20", '
            '"ipa_primary": "kæʔ", "flags": "abc"}\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            read_canonical_jsonl(jl)

        # TSV empty metadata slot rejected on read
        tsv_empty_flag = tmp_path / "empty_flag.tsv"
        tsv_empty_flag.write_text(
            "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
            "cat\tkæʔ\t\ttea_late19_early20\tTRAP\t,foo\ttest\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Empty metadata slot"):
            read_canonical_tsv(tsv_empty_flag)


class TestPass11MediumFixes:
    def test_m1_read_mfa_dictionary_phonotactic_and_period_guards(self, tmp_path: Path) -> None:
        bad_lines = [
            ("cat\tʔ æ t\n", Period.LATE19_EARLY20),
            ("cat\tk ɐ\n", Period.LATE19_EARLY20),
            ("cat\tk ɐ ɹ ə\n", Period.LATE19_EARLY20),
            ("cat\tk ə ʊ\n", Period.LATE19_EARLY20),
            ("cat\tk ʊ ə\n", Period.LATE19_EARLY20),
            ("cat\tk ə ə\n", Period.LATE19_EARLY20),
            ("cat\tk æ ʔ ʔ\n", Period.LATE19_EARLY20),
            ("cat\tl̩\n", Period.LATE19_EARLY20),
            ("bear\tb ɛː\n", Period.EARLY19),
            ("player\tp l æː\n", Period.EARLY19),
        ]
        for idx, (content, period) in enumerate(bad_lines):
            p = tmp_path / f"bad_mfa_{idx}.dict"
            p.write_text(content, encoding="utf-8")
            with pytest.raises(ValueError):
                read_mfa_dictionary(p, period=period)

    def test_m2_validate_ipa_syllabic_sonorants_and_multiword_linking_r(self) -> None:
        for bad in ("l̩", "n̩", "ˈbæl̩", "ˈbæn̩"):
            assert not validate_ipa(bad, Period.LATE19_EARLY20).valid, f"M2 accepted {bad!r}"
        assert validate_ipa("ˈbɑʔl̩", Period.LATE19_EARLY20).valid
        assert validate_ipa("ˈbʌʔn̩", Period.LATE19_EARLY20).valid
        # Multiword post-consonantal final linking /r/ rejected; post-vocalic linking /r/ valid
        assert not validate_ipa("kætɹ ˈæ", Period.LATE19_EARLY20, allow_multiword=True).valid
        assert validate_ipa("kaːɹ ˈɪz", Period.LATE19_EARLY20, allow_multiword=True).valid

    def test_m3_load_curated_tables_conflicts_duplicates_and_drift(self, tmp_path: Path) -> None:
        src_tables = DEFAULT_DATA_DIR / "tables"

        def _clone(name: str) -> Path:
            dst = tmp_path / name
            shutil.copytree(src_tables, dst)
            return dst

        # 1. short_vowel_shifts.tsv conflict
        d1 = _clone("t1")
        with (d1 / "short_vowel_shifts.tsv").open("a", encoding="utf-8") as fh:
            fh.write("get\tTRAP_RAISED\tForby 1830\tconflict\n")
        with pytest.raises(ValueError, match="Conflicting short vowel shift"):
            load_curated_tables(d1)

        # 2. w_loss.tsv conflict
        d2 = _clone("t2")
        with (d2 / "w_loss.tsv").open("a", encoding="utf-8") as fh:
            fh.write("wood\tUNSTRESSED\tTrudgill 2021\tconflict\n")
        with pytest.raises(ValueError, match="Conflicting w_loss position"):
            load_curated_tables(d2)

        # 3. forby_paragoge.tsv duplicate
        d3 = _clone("t3")
        with (d3 / "forby_paragoge.tsv").open("a", encoding="utf-8") as fh:
            fh.write("gown\tgownd\tD\t\tForby 1830\tdup\n")
        with pytest.raises(ValueError, match="Duplicate word"):
            load_curated_tables(d3)

        # 4. dialect_lexis_and_toponyms.tsv EA-IR vs IPA drift
        d4 = _clone("t4")
        p4 = d4 / "dialect_lexis_and_toponyms.tsv"
        text = p4.read_text(encoding="utf-8")
        assert "\tbɜː\tbɜː\t" in text
        p4.write_text(text.replace("\tbɜː\tbɜː\t", "\tbɑ\tbɜː\t", 1), encoding="utf-8")
        with pytest.raises(ValueError, match="Dialect table drift"):
            load_curated_tables(d4)

    def test_m4_short_u_compounds_and_polyester_happy_guard(self) -> None:
        assert _compile("wholehearted", Period.LATE19_EARLY20)[0] == "ˈhʊlhaːʔəd"
        assert _compile("wholeheartedly", Period.LATE19_EARLY20)[0] == "ˈhʊlhaːʔədlə"
        assert _compile("postwoman", Period.LATE19_EARLY20)[0] == "ˈpʊstˌwʊmən"
        assert _compile("polyester", Period.LATE19_EARLY20)[0] == "ˌpɑləˈɛstə"
