"""Regression tests proving EVERY ONE of the 12 Red-Team Pass 13 findings (H1-L3) is fixed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ea_ipa.export.canonical import (
    read_canonical_json,
    write_canonical_jsonl,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import export_espeak_ng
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
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import DEFAULT_DATA_DIR, load_curated_tables

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _compile(word: str, period: Period) -> tuple[str, tuple[str, ...]]:
    raw = _LEX.records[word]
    lifted = lift_word(raw, _TABLES)
    fn = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    res = fn(word, lifted.ea_ir, _TABLES, flags=lifted.flags)
    return res.primary, res.variants


class TestPass13HighFixes:
    def test_h1_germanic_kit_compounds_and_hyphenated_phrasal_particles(self) -> None:
        expected_late = {
            # Unambiguous KIT heads no longer blocked by CMU IH0/IH1
            "blowfish": "ˈblʌʊˌfɪʃ",
            "crayfish": "ˈkɹæɪˌfɪʃ",
            "hagfish": "ˈhæɡˌfɪʃ",
            "carsick": "ˈkaːˌsɪˀk",
            "drumstick": "ˈdɹʌmˌstɪˀk",
            "backspin": "ˈbæˀkˌspɪn",
            "downwind": "ˈdɛʉnˌwɪnd",
            "handpick": "ˈhændˌpɪˀk",
            "handpicked": "ˈhændˌpɪˀkt",
            "nitpick": "ˈnɪʔˌpɪˀk",
            # Britfone KIT compounds omitting 'ˌ'
            "reprint": "ˈɹɪiˌpɹɪnt",
            "hammersmith": "ˈhæməˌsmɪθ",
            "bandwidth": "ˈbændˌwɪdθ",
            "prefix": "ˈpɹɪiˌfɪˀks",
            "prefixed": "ˈpɹɪiˌfɪˀkst",
            "permalink": "ˈpɜːməˌlɪŋk",
            # Derivational -ness on KIT heads
            "homesickness": "ˈhʊmˌsɪˀknəs",
            "lovesickness": "ˈlʌvˌsɪˀknəs",
            "seasickness": "ˈsɪiˌsɪˀknəs",
            # Productive expanded Germanic KIT heads
            "landfill": "ˈlændˌfɪl",
            "backfill": "ˈbæˀkˌfɪl",
            "goldfinch": "ˈɡʌʊdˌfɪntʃ",
            "bullfinch": "ˈbʊlˌfɪntʃ",
            "postscript": "ˈpʊustˌskɹɪˀpt",
            "subscript": "ˈsʌbˌskɹɪˀpt",
            "typescript": "ˈtɒɪˀpˌskɹɪˀpt",
            "schoolchildren": "ˈskʉːlˌtʃɪldɹən",
            "godchildren": "ˈɡɑdˌtʃɪldɹən",
            "stepchildren": "ˈstɛˀpˌtʃɪldɹən",
            "forefinger": "ˈfɔːˌfɪŋɡə",
            "forelimb": "ˈfɔːˌlɪm",
            "frostbitten": "ˈfɹɔːstˌbɪʔn̩",
            "gunslinger": "ˈɡʌnˌslɪŋɡə",
            "makeshift": "ˈmeːˀkˌʃɪft",
            "hoodwink": "ˈhʊdˌwɪŋk",
            "cufflink": "ˈkʌfˌlɪŋk",
            "painkiller": "ˈpæɪŋˌkɪlə",
            "roadkill": "ˈɹʊdˌkɪl",
            "snowdrift": "ˈsnʌʊˌdɹɪft",
            "catmint": "ˈkæʔˌmɪnt",
            "spearmint": "ˈspɪəˌmɪnt",
            "spendthrift": "ˈspɛndˌθɹɪft",
            "skinflint": "ˈskɪnˌflɪnt",
            "midwinter": "ˈmɪdˌwɪntə",
            "clingfilm": "ˈklɪŋˌfɪlm",
            "downriver": "ˈdɛʉnˌɹɪvə",
            "inbuilt": "ˈɪnˌbɪlt",
            "quicksilver": "ˈkwɪˀkˌsɪlvə",
            "redbrick": "ˈɹɛdˌbɹɪˀk",
            "suffix": "ˈsʌˌfɪˀks",
            # Hyphenated phrasal particle
            "plug-in": "ˈplʌɡˌɪn",
            # Non-compound / unstressed-toponym exclusions stay weak
            "selfish": "ˈsɛlfəʃ",
            "selfishness": "ˈsɛlfəʃnəs",
            "raffish": "ˈɹæfəʃ",
            "cambridge": "ˈkeːmbɹədʒ",
            "churchill": "ˈtʃɐtʃəl",
            "varmint": "ˈvaːmənt",
            "wharfinger": "ˈwɔːfəŋɡə",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H1 {w!r}: got {got!r}, expected {exp!r}"

    def test_h2_unstressed_hiatus_ia_does_not_emit_near_merger_variants(self) -> None:
        no_merger_words = (
            "seventieth",
            "hyperthermia",
            "militiaman",
            "militiamen",
            "equestrianism",
            "memorialised",
            "pedestrianised",
            "luxuriant",
            "luxuriantly",
            "remediable",
            "parochialism",
            "entrepreneurialism",
            "heterogeneous",
            "ytterbium",
            "arboreal",
            "corporeal",
            "marmoreal",
            "cerulean",
            "herculean",
            "cochineal",
            "laryngeal",
            "meningeal",
            "pharyngeal",
            "perineal",
        )
        for w in no_merger_words:
            primary, variants = _compile(w, Period.LATE19_EARLY20)
            assert not any("ɛː" in v for v in variants), (
                f"H2 {w!r} emitted spurious NEAR/SQUARE [ɛː] variant: {primary!r} / {variants!r}"
            )
        # Genuine NEAR compounds keep their [ɛː] variant
        for w in ("atmospheres", "hemispheres", "superhero", "amphitheatre", "yesteryear"):
            _, variants = _compile(w, Period.LATE19_EARLY20)
            assert any("ɛː" in v for v in variants), f"H2 genuine NEAR {w!r} lost [ɛː]: {variants}"

    def test_h3_nurse_chk_before_non_prevocalic_w_realizes_open_3_without_crashing(self) -> None:
        cases = [
            (("K", "NURSE_CHK", "W"), "kɜːw", "kɜːw"),
            (("K", "NURSE_CHK", "W", "T"), "kɜːwt", "kɜːwt"),
            (("STRESS1", "K", "NURSE_CHK", "W", "STRESS2", "T", "TRAP"), "ˈkɜːwˌtæ", "ˈkɜːwˌtæ"),
            (("STRESS1", "K", "NURSE_CHK", "W_DROP", "R", "TRAP"), "ˈkɜːwɹæ", "ˈkɜːwɹæ"),
            (("STRESS1", "K", "NURSE_CHK", "W", "SYL", "TRAP"), "ˈkɜːw.æ", "ˈkɜːw.æ"),
        ]
        for seq, exp_e, exp_l in cases:
            res_e = compile_early19("synth_nw", seq, _TABLES)
            res_l = compile_late19_early20("synth_nw", seq, _TABLES)
            assert res_e.primary == exp_e and validate_ipa(res_e.primary, Period.EARLY19).valid
            assert (
                res_l.primary == exp_l
                and validate_ipa(res_l.primary, Period.LATE19_EARLY20).valid
            )
        # Prevocalic [w] after NURSE_CHK (early19 curvature -> ˈkɐwətʃə) stays checked [ɐ]
        res_prevoc = compile_early19(
            "curvature", ("STRESS1", "K", "NURSE_CHK", "V", "COMMA", "CH", "LETTER", "R_CODA"),
            _TABLES,
        )
        assert res_prevoc.primary == "ˈkɐwətʃə"

    def test_h4_weak_ness_and_some_neutralize_to_schwa(self) -> None:
        expected_late = {
            "bounciness": "ˈbɛʉnsənəs",
            "fanciness": "ˈfænsənəs",
            "iciness": "ˈɒɪsənəs",
            "juiciness": "ˈdʒʉːsənəs",
            "sauciness": "ˈsɔːsənəs",
            "governess": "ˈɡʌvənəs",
            "governesses": "ˈɡʌvənəsəz",
            "marchioness": "ˈmaːʃənəs",
            "troublesome": "ˈtɹʌbəlsəm",
            "cumbersome": "ˈkʌmbəsəm",
            "burdensome": "ˈbɐdənsəm",
            "bothersome": "ˈbɑðəsəm",
            "quarrelsome": "ˈkwɑɹəlsəm",
            "meddlesome": "ˈmɛdəlsəm",
            "worrisome": "ˈwʌɹəsəm",
            "wearisome": "ˈwɛəɹəsəm",
            "adventuresome": "ədˈvɛntʃəsəm",
        }
        for w, exp in expected_late.items():
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H4 {w!r}: got {got!r}, expected {exp!r}"


class TestPass13MediumAndLowFixes:
    def test_m1_short_u_prefix_compounds_consistent(self) -> None:
        expected_late = {
            "proofread": "ˈpɹʊfˌɹɪid",
            "proofreading": "ˈpɹʊfˌɹɪidən",
            "spoonfed": "ˈspʊnfɛd",
            "spoondrift": "ˈspʊnˌdɹɪft",
            "wholefood": "ˈhʊlfʉːd",
            "wholewheat": "ˈhʊlˌwɪiʔ",
            "oatmeal": "ˈʊʔmɪəl",
            "oatcake": "ˈʊʔkeːˀk",
            "gooseberry": "ˈɡʊsbəɹə",
            "goosebumps": "ˈɡʊsbʌmps",
            "gooseneck": "ˈɡʊsnɛˀk",
            "homemaker": "ˈhʊmmeːˀkə",
            "homeboy": "ˈhʊmbɔɪ",
            "stonecutter": "ˈstʊnkʌʔə",
            "stonefish": "ˈstʊnˌfɪʃ",
            "roadhog": "ˈɹʊdhɔːɡ",
            "roadster": "ˈɹʊdstə",
            "toadfish": "ˈtʊdˌfɪʃ",
            "moonfish": "ˈmʊnˌfɪʃ",
            "moonstruck": "ˈmʊnstɹʌˀk",
            "boneshaker": "ˈbʊnʃeːˀkə",
            "bootjack": "ˈbʊʔdʒæˀk",
            "toothsome": "ˈtʊθsəm",
        }
        for w, exp in expected_late.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"M1 {w!r}: got {got!r}, expected {exp!r}"

    def test_m2_m3_validator_and_mfa_prosody_linking_r_onset_and_glottal_guards(
        self, tmp_path: Path
    ) -> None:
        # M2: dot-only MFA polysyllables without ˈ rejected
        for seq in (
            ("b", "æ", ".", "t", "ə"),
            ("b", "ɪ", ".", "ə"),
            ("b", "æ", ".", "t", "ɪ"),
            ("b", "æ", ".", "t", "ɐ", "t"),
        ):
            with pytest.raises(ValueError):
                validate_mfa_phone_sequence(seq, Period.LATE19_EARLY20, "m2")
            p = tmp_path / "m2.dict"
            p.write_text(f"cat\t{' '.join(seq)}\n", encoding="utf-8")
            with pytest.raises(ValueError):
                read_mfa_dictionary(p, period=Period.LATE19_EARLY20)

        # M3.1: multiword linking [ɹ] after high/closing vowels & diphthongs rejected
        for bad_mw in (
            "bɪiɹ ˈæpl̩",
            "bʉːɹ ˈæpl̩",
            "bæɪɹ ˈæpl̩",
            "bʊuɹ ˈæpl̩",
            "bɒɪɹ ˈæpl̩",
            "bɛʉɹ ˈæpl̩",
        ):
            assert not validate_ipa(bad_mw, Period.LATE19_EARLY20, allow_multiword=True).valid
        # Non-high linking vowels stay valid
        for good_mw in ("kaːɹ ˈæpl̩", "ˈsɪstəɹ ˈæpl̩", "bɪəɹ ˈæpl̩", "plæːɹ ˈæpl̩"):
            assert validate_ipa(good_mw, Period.LATE19_EARLY20, allow_multiword=True).valid

        # M3.2: onset-unanchored consonant(s) before stress rejected in IPA and MFA
        for bad_on in ("kˈæt", "kˈæ.tə", "pɹˈɪnt"):
            assert not validate_ipa(bad_on, Period.LATE19_EARLY20).valid
        with pytest.raises(ValueError):
            validate_mfa_phone_sequence(("k", "ˈ", "æ", "t"), Period.LATE19_EARLY20, "m3_on")

        # M3.3: glottals before direct full vowels or onset [ɹ, j] rejected
        for bad_gl in ("ˈbæʔæ", "ˈbæʔɔː", "ˈbæʔeː", "ˈbæʔ.æ", "ˈbæʔɹə", "ˈbæʔjə"):
            assert not validate_ipa(bad_gl, Period.LATE19_EARLY20).valid
        with pytest.raises(ValueError):
            validate_mfa_phone_sequence(
                ("ˈ", "b", "æ", "ʔ", "ɹ", "ə"), Period.LATE19_EARLY20, "m3_gl"
            )
        # Trochaic word-final ʊu/ʊuz and compound ʔˌV remain valid
        assert validate_ipa("ˈɡɛʔʊu", Period.LATE19_EARLY20).valid
        assert validate_ipa("ˈɡɹɑʔʊuz", Period.LATE19_EARLY20).valid
        assert validate_ipa("ˈmɪiʔˌʌˀp", Period.LATE19_EARLY20).valid

    def test_m4_m5_json_header_delimiter_derivation_and_dialect_empty_variant_guards(
        self, tmp_path: Path
    ) -> None:
        # M4.1: missing period / entry_count rejected
        p_no_hdr = tmp_path / "no_hdr.json"
        p_no_hdr.write_text(
            json.dumps(
                {"entries": [{"word": "cat", "period": "tea_early19", "ipa_primary": "kæt"}]}
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Missing required 'period'"):
            read_canonical_json(p_no_hdr)

        p_no_cnt = tmp_path / "no_cnt.json"
        p_no_cnt.write_text(
            json.dumps(
                {
                    "period": "tea_early19",
                    "entries": [{"word": "cat", "period": "tea_early19", "ipa_primary": "kæt"}],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Missing required 'entry_count'"):
            read_canonical_json(p_no_cnt)

        # M4.2: comma in flags/lexical_sets rejected on JSON read & validate_lexicon_entry
        p_comma = tmp_path / "comma.json"
        p_comma.write_text(
            json.dumps(
                {
                    "period": "tea_early19",
                    "entry_count": 1,
                    "entries": [
                        {
                            "word": "cat",
                            "period": "tea_early19",
                            "ipa_primary": "kæt",
                            "flags": ["a,b"],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Illegal delimiter"):
            read_canonical_json(p_comma)

        # M4.3: empty rule_id or missing before/after in derivation rejected
        p_deriv = tmp_path / "bad_deriv.json"
        p_deriv.write_text(
            json.dumps(
                {
                    "period": "tea_early19",
                    "entry_count": 1,
                    "entries": [
                        {
                            "word": "cat",
                            "period": "tea_early19",
                            "ipa_primary": "kæt",
                            "derivation": [{"rule_id": ""}],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            read_canonical_json(p_deriv)

        # M5: empty '|' slot in dialect_lexis_and_toponyms.tsv rejected
        d_bad = tmp_path / "tables_m5"
        shutil.copytree(DEFAULT_DATA_DIR / "tables", d_bad)
        dp = d_bad / "dialect_lexis_and_toponyms.tsv"
        txt = dp.read_text(encoding="utf-8")
        assert "\tˈdɛːɹəm\t" in txt
        dp.write_text(txt.replace("\tˈdɛːɹəm\t", "\t|ˈdɛːɹəm||\t", 1), encoding="utf-8")
        with pytest.raises(ValueError, match="Empty variant slot"):
            load_curated_tables(d_bad)

    def test_l1_l2_l3_c1_ctrl_tsh_contractions_and_uproarious(self, tmp_path: Path) -> None:
        # L1: C1 control \x9b and Unicode line separators \u0085/\u2028/\u2029 rejected
        for bad_ch in ("\x9b", "\u0085", "\u2028", "\u2029"):
            bad_e = LexiconEntry(
                word="cat",
                period=Period.LATE19_EARLY20,
                ipa_primary="kæʔ",
                source=f"src{bad_ch}bad",
            )
            with pytest.raises(ValueError, match="Illegal control character"):
                validate_lexicon_entry(bad_e, "l1")
            with pytest.raises(ValueError, match="Illegal control character"):
                write_canonical_tsv([bad_e], tmp_path / "l1.tsv")
            with pytest.raises(ValueError, match="Illegal control character"):
                write_canonical_jsonl([bad_e], tmp_path / "l1.jsonl")
            with pytest.raises(ValueError, match="Illegal control character"):
                export_espeak_ng([bad_e], Period.LATE19_EARLY20, tmp_path / "l1_es")

        # L2: ts|h contractions/compounds keep affricate tʃ
        assert _compile("whatshername", Period.LATE19_EARLY20)[0] == "ˈwɑtʃəˌneːm"
        assert _compile("whatshisname", Period.LATE19_EARLY20)[0] == "ˈwɑtʃəzˌneːm"
        assert _compile("hartshorn", Period.LATE19_EARLY20)[0] == "ˈhaːtʃɔːn"

        # L3: uproarious / uproariously keep coda /p/ in prefix
        assert _compile("uproarious", Period.EARLY19)[0] == "ʌpˈɹɔːɹɪəs"
        assert _compile("uproarious", Period.LATE19_EARLY20)[0] == "ʌˀpˈɹɔːɹɪəs"
        assert _compile("uproariously", Period.LATE19_EARLY20)[0] == "ʌˀpˈɹɔːɹɪəslə"
