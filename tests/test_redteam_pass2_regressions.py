"""Regression tests proving EVERY ONE of the 21 Red-Team Pass 2 findings (C1-L5) is fixed."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.audit import diff_periods
from ea_ipa.cli import build_period_entries
from ea_ipa.cli import main as cli_main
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


class TestPass2CriticalFixes:
    def test_c1_indivisible_complex_onsets_not_split_or_glottalized(self) -> None:
        expected_late = {
            "betray": "bəˈtɹæɪ",
            "portray": "pɔːˈtɹæɪ",
            "surprise": "səˈpɹɒɪz",
            "decline": "dəˈklɒɪn",
            "recline": "ɹəˈklɒɪn",
            "o'clock": "əˈklɑˀk",
            "waterproof": "ˈwɔːʔəˌpɹʊf",
            "penetrate": "ˈpɛnəˌtɹeːʔ",
            "abroad": "əˈbɹɔːd",
            "celebrate": "ˈsɛləˌbɹeːʔ",
            "interplay": "ˌɪntəˈplæɪ",
            "paperclip": "ˈpeːˀpəˌklɪˀp",
            "thundercloud": "ˈθʌndəˌklɛʉd",
            "candyfloss": "ˈkændəˌflɔːs",
            "afterglow": "ˈaːftəˌɡlʌʊ",
        }
        for w, exp in expected_late.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"C1 onset split/glottal bug on {w!r}: got {got!r}, expected {exp!r}"

    def test_c2_secondary_stress_not_stranded_on_non_particles(self) -> None:
        expected_early = {
            "icon": "ˈɒɪˌkɑn",
            "icons": "ˈɒɪˌkɑnz",
            "honeymoon": "ˈhʌnəˌmʊn",
            "tablespoon": "ˈteːbəlˌspʊn",
            "buttercup": "ˈbʌtəˌkʌp",
            "grandson": "ˈɡɹænˌsʌn",
            "hardcover": "ˈhaːdˌkʌwə",
            "gelatin": "ˈdʒɛlətən",
            "echelon": "ˈɛʃəˌlɑn",
        }
        for w, exp in expected_early.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.EARLY19)
            assert got == exp, f"C2 particle bug on {w!r}: got {got!r}, expected {exp!r}"
        # True phrasal compound *pickup* still splits before particle
        assert _compile("pickup", Period.EARLY19)[0] == "ˈpɪkˌʌp"

    def test_c3_no_primary_stressed_schwa_and_validator_hardened(self) -> None:
        assert _compile("somewhat", Period.EARLY19)[0] == "ˈsʌmət"
        assert _compile("somewhat", Period.LATE19_EARLY20)[0] == "ˈsʌməʔ"
        assert _compile("ninja", Period.EARLY19)[0] == "ˈnɪndʒə"
        assert _compile("inference", Period.EARLY19)[0] == "ˈɪnfɹəns"
        for w in ("adversity", "adversities", "enure", "impious", "ahem", "mhm"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ˈə" not in ipa and "ˌə" not in ipa, f"C3 stressed schwa on {w!r}: {ipa!r}"
            assert validate_ipa(ipa, Period.EARLY19).valid
        # Validator explicitly rejects ˈə, ˌə, ˌkəˈə, kæʔˈʔæ
        for bad, p in (
            ("ˈə", Period.EARLY19),
            ("ˈkətə", Period.EARLY19),
            ("ˌkəˈə", Period.EARLY19),
            ("kæʔˈʔæ", Period.LATE19_EARLY20),
        ):
            assert not validate_ipa(bad, p).valid, f"C3 validator failed to reject {bad!r}"

    def test_c4_whole_shortens_despite_hole_exclude(self) -> None:
        assert _compile("whole", Period.EARLY19)[0] == "hʊl"
        assert _compile("wholes", Period.EARLY19)[0] == "hʊlz"
        assert _compile("wholesome", Period.EARLY19)[0].startswith("ˈhʊl")
        assert _compile("wholesale", Period.EARLY19)[0].startswith("ˈhʊl")
        # While *hole* and *keyhole* stay long GOAT_I [ʊu]
        assert _compile("hole", Period.EARLY19)[0] == "hʊul"
        assert "ʊu" in tokenize_ipa(_compile("keyhole", Period.EARLY19)[0], Period.EARLY19)


class TestPass2HighFixes:
    def test_h1_cloth_no_false_positives_on_ology_dogma_brothel_boggle(self) -> None:
        lot_words = (
            "technology", "sociology", "chronology", "cosmology", "anthropology",
            "astrology", "criminology", "catalog", "analog", "blog",
            "dogma", "dogmatic", "brothel", "boggle", "behemoth", "costa", "anopheles",
        )
        for w in lot_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɑ" in tokenize_ipa(ipa, Period.EARLY19), f"H1 false CLOTH on {w!r}: {ipa!r}"
        # Paradigm gaps closed (*belongings*, *slothful* -> CLOTH [ɔː])
        assert "ɔː" in tokenize_ipa(_compile("belongings", Period.EARLY19)[0], Period.EARLY19)
        assert "ɔː" in tokenize_ipa(_compile("slothful", Period.EARLY19)[0], Period.EARLY19)

    def test_h2_nurse_chk_not_defeated_by_short_open_prefixes(self) -> None:
        chk_words = (
            "curb", "curdle", "curfew", "curve", "curlers", "furnace", "furnish",
            "furniture", "furtherance", "furthermore", "furthermost", "furthest",
            "blurb", "blurt", "sirloin", "stirling", "caseworkers", "homeworkers",
        )
        for w in chk_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɐ" in tokenize_ipa(ipa, Period.EARLY19), f"H2 missed [ɐ] on {w!r}: {ipa!r}"
        # Open-stem prefixed *bestirred* stays NURSE_OPEN [ɜː]
        if "bestirred" in _LEX.records:
            assert "ɜː" in tokenize_ipa(_compile("bestirred", Period.EARLY19)[0], Period.EARLY19)

    def test_h3_post_consonantal_yod_cure_and_curiosity(self) -> None:
        for w in (
            "pureness", "pureed", "purees", "demureness", "obscurely",
            "curating", "durability", "endurable", "liqueur", "curiosity",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            toks = tokenize_ipa(ipa, Period.EARLY19)
            assert "j" not in toks and "ɜː" in toks, f"H3 CURE/yod-drop failed on {w!r}: {ipa!r}"

    def test_h4_short_u_no_false_positives_on_non_etymological_words(self) -> None:
        for w in (
            "soak", "cloak", "croak", "groom", "booth", "trombone", "broker",
            "bothy", "coati", "toady", "homeopath", "postage", "postal",
            "postmodern", "postmortem", "posthumous", "postscript", "spoonerism",
        ):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            toks = tokenize_ipa(ipa, Period.EARLY19)
            assert "ʊu" in toks or "ʉː" in toks, f"H4 false SHORT_U on {w!r}: {ipa!r}"

    def test_h5_cli_includes_homographs_and_validates_limit(self) -> None:
        # build_period_entries preserves homographs (e.g. *bass* has BOTH bæs & beːs!)
        entries = build_period_entries(Period.EARLY19, _LEX, _TABLES)
        by_word = {e.word: e for e in entries}
        bass = by_word["bass"]
        assert "bæs" in (bass.ipa_primary, *bass.ipa_variants)
        assert "beːs" in (bass.ipa_primary, *bass.ipa_variants)
        # Invalid --limit rejected cleanly (no ZeroDivisionError or negative slice)
        with pytest.raises(ValueError, match="positive integer"):
            build_period_entries(Period.EARLY19, _LEX, _TABLES, limit=0)
        with pytest.raises(ValueError, match="positive integer"):
            build_period_entries(Period.EARLY19, _LEX, _TABLES, limit=-5)
        assert cli_main(["build", "--out", "/tmp/unused_ea_test", "--limit", "0"]) == 2
        # Small limit respects cap cleanly
        small = build_period_entries(Period.EARLY19, _LEX, _TABLES, limit=5)
        assert len(small) <= 5


class TestPass2MediumAndLowFixes:
    def test_m1_goat_proximity_nowhere_borrowing_and_fellowships(self) -> None:
        assert _compile("nowhere", Period.EARLY19)[0] == "ˈnʊuˌwɛə"
        assert _compile("borrowing", Period.LATE19_EARLY20)[0] == "ˈbɑɹʌʊən"
        assert _compile("fellowships", Period.EARLY19)[0].startswith("ˈfɛlə")
        tg_l, tg_v = _compile("thoroughgoing", Period.LATE19_EARLY20)
        assert "ɔːn" in tg_l and any("ɜːn" in v for v in tg_v)
        pv_e, _ = _compile("photovoltaic", Period.EARLY19)
        assert pv_e.startswith("ˌfʊutʊu")

    def test_m2_face_hiatus_moneymaking_pureeing_and_gaol(self) -> None:
        for w in ("archaic", "prosaic", "algebraic", "mosaic", "dais", "laity"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "eː" in tokenize_ipa(ipa, Period.EARLY19), (
                f"M2 hiatus FACE_I failed on {w!r}: {ipa!r}"
            )
        assert "meːk" in _compile("moneymaking", Period.EARLY19)[0]
        assert "eː" in tokenize_ipa(_compile("pureeing", Period.EARLY19)[0], Period.EARLY19)
        assert _compile("gaol", Period.EARLY19)[0] == _compile("jail", Period.EARLY19)[0] == "dʒæɪl"

    def test_m3_ing_phantom_stress_and_lexical_noun_compounds(self) -> None:
        # 30 ipa_dict participles now drop phantom ˌ and alveolarize to [ən]
        for w in ("galloping", "pedalling", "challengingly", "frustratingly", "wrongdoing"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ŋ" not in ipa or w == "wrongdoing" and ipa.startswith("ˈɹɔːŋ")
            assert not ipa.endswith("ŋ") and "ˌɪŋ" not in ipa, f"M3 phantom ˌɪŋ on {w!r}: {ipa!r}"
        # Lexical noun compounds (*earring, keyring, bowstring, lapwing, viking*) keep velar [ŋ]
        for w in ("earring", "keyring", "bowstring", "offsprings", "lapwing", "viking"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ŋ" in ipa, f"M3 lexical noun compound lost [ŋ] on {w!r}: {ipa!r}"

    def test_m4_l_loss_plural_symmetry_and_no_false_positives(self) -> None:
        for w in ("folders", "holders", "holdings", "shareholders", "householders"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "l" not in tokenize_ipa(ipa, Period.EARLY19), (
                f"M4 missed L-loss on {w!r}: {ipa!r}"
            )
        for w in ("polder", "mold", "cuckold", "wold"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "l" in tokenize_ipa(ipa, Period.EARLY19), f"M4 false L-loss on {w!r}: {ipa!r}"

    def test_m5_r_coda_extended_and_no_bogus_duh_milieu(self) -> None:
        for w in ("amateur", "murmur", "martyr", "barrier", "courier", "earlier", "cashmere"):
            if w not in _LEX.records:
                continue
            assert lift_word(_LEX.records[w], _TABLES).ea_ir[-1] == "R_CODA", (
                f"M5 missing R_CODA: {w}"
            )
        for w in ("duh", "milieu"):
            if w not in _LEX.records:
                continue
            assert lift_word(_LEX.records[w], _TABLES).ea_ir[-1] != "R_CODA", (
                f"M5 bogus R_CODA: {w}"
            )

    def test_m6_writer_validation_empty_word_and_stock_projection_guards(
        self, tmp_path: Path
    ) -> None:
        bad_entry = (LexiconEntry(word="water", period=Period.EARLY19, ipa_primary="ˈwɔːʔə"),)
        with pytest.raises(ValueError, match="Invalid IPA"):
            write_canonical_tsv(bad_entry, tmp_path / "b.tsv")
        with pytest.raises(ValueError, match="Invalid IPA"):
            write_canonical_json(bad_entry, tmp_path / "b.json")
        with pytest.raises(ValueError, match="Invalid IPA"):
            write_canonical_jsonl(bad_entry, tmp_path / "b.jsonl")

        empty_word = (LexiconEntry(word="", period=Period.EARLY19, ipa_primary="kaː"),)
        with pytest.raises(ValueError):
            export_mfa_dictionary(empty_word, Period.EARLY19, tmp_path / "mfa")
        with pytest.raises(ValueError):
            export_espeak_ng(empty_word, Period.EARLY19, tmp_path / "es")
        with pytest.raises(ValueError):
            export_neural_native(empty_word, Period.EARLY19, tmp_path / "n1")
        with pytest.raises(ValueError):
            export_neural_projected(empty_word, Period.EARLY19, "piper_en_gb", tmp_path / "n2")

        # Stock projection prevents false tʃ affricate and əəʊ double schwa
        proj_hs, _ = project_ipa_string("ˈhɑʔʃɑʔ", Period.LATE19_EARLY20, "piper_en_gb")
        assert "t.ʃ" in proj_hs and "tʃ" not in proj_hs
        proj_casio, _ = project_ipa_string("ˈkæsəʊu", Period.EARLY19, "piper_en_gb")
        assert "əə" not in proj_casio

    def test_m7_britfone_ee_words_keep_fleece_not_happy(self) -> None:
        assert _compile("employee", Period.EARLY19)[0].endswith("ɪi")
        assert _compile("nominee", Period.EARLY19)[0] == "ˌnɑməˈnɪi"
        assert _compile("goatee", Period.EARLY19)[0].endswith("ɪi")
        assert _compile("refugee", Period.EARLY19)[0].endswith("ɪi")
        # Genuine unstressed -ee stays HAPPY [ə]
        assert _compile("coffee", Period.EARLY19)[0] == "ˈkɔːfə"

    def test_l1_to_l5_low_findings_fixed(self) -> None:
        # L1: -dons syllabic nasal
        assert _compile("pardons", Period.EARLY19)[0] == "ˈpaːdn̩z"
        # L2: *chester* not DRESS-raised
        assert _compile("chester", Period.EARLY19)[0] == "ˈtʃɛstə"
        # L3: cross-word smoothing respects stressed=True and apply_weak_forms=False
        stressed_do_it = compile_phrase(
            [
                PhraseToken("do", ("D", "GOOSE"), stressed=True),
                PhraseToken("it", ("KIT", "T"), stressed=True),
            ],
            Period.LATE19_EARLY20,
            _TABLES,
            apply_weak_forms=False,
        )
        assert stressed_do_it.ipa == "dʉː ɪʔ"
        # L4: diff_periods classifies *foregoing* / *firearm* as smoothing, not 'other'
        d = diff_periods(
            [LexiconEntry(word="foregoing", period=Period.EARLY19, ipa_primary="fɔːˈɡʊuən")],
            [LexiconEntry(word="foregoing", period=Period.LATE19_EARLY20, ipa_primary="fɔːˈɡɔːn")],
        )
        assert d["delta_reasons"].get("smoothing") == 1 and "other" not in d["delta_reasons"]
        # L5: join_ipa_tokens_safely on tautosyllabic onset/coda ('t','ʃ') produces valid IPA
        coda_tsh = join_ipa_tokens_safely(("ˈ", "k", "æ", "t", "ʃ"), Period.EARLY19)
        onset_tsh = join_ipa_tokens_safely(("t", "ʃ", "æ", "t"), Period.EARLY19)
        assert validate_ipa(coda_tsh, Period.EARLY19).valid
        assert validate_ipa(onset_tsh, Period.EARLY19).valid
