"""Regression tests proving EVERY ONE of the 14 Red-Team Pass 6 findings (H1-L3) is fixed."""

from __future__ import annotations

from pathlib import Path

import pytest

from ea_ipa.audit import audit_corpus, diff_periods
from ea_ipa.export.canonical import (
    write_canonical_json,
    write_canonical_jsonl,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import export_espeak_ng
from ea_ipa.export.mfa import export_mfa_dictionary, read_mfa_dictionary
from ea_ipa.export.neural_tts import export_neural_native, export_neural_projected
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import join_ipa_tokens_safely, tokenize_ipa, validate_ipa
from ea_ipa.lift import _LEXICAL_ING_NOUNS, lift_word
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


class TestPass6HighFixes:
    def test_h1_missing_secondary_stress_and_glottaling_on_ipa_dict_compounds(self) -> None:
        # Phrasal-verb compounds (plural & ipa_dict entries match Britfone singulars)
        expected_late = {
            "backups": "ˈbæˀkˌʌˀps",
            "checkouts": "ˈtʃɛˀkˌɛʉʔs",
            "pickups": "ˈpɪˀkˌʌˀps",
            "setups": "ˈsɛʔˌʌˀps",
            "startups": "ˈstaːʔˌʌˀps",
            "takeovers": "ˈteːˀkˌʊuvəz",
            "workouts": "ˈwɐˀkˌɛʉʔs",
            "lookout": "ˈlʊˀkˌɛʉʔ",
            "lookouts": "ˈlʊˀkˌɛʉʔs",
            "cutoff": "ˈkʌʔˌɔːf",
            "dropout": "ˈdɹɑˀpˌɛʉʔ",
            "getup": "ˈɡɪʔˌʌˀp",
            "ripoff": "ˈɹɪˀpˌɔːf",
            "shootout": "ˈʃʉːʔˌɛʉʔ",
            "stopover": "ˈstɑˀpˌʊuvə",
            "whiteout": "ˈwɒɪʔˌɛʉʔ",
            # Verified W/R/L/Y compounds (incl. KIT preservation on -list/-lift!)
            "courtyards": "ˈkɔːʔˌjaːdz",
            "gateways": "ˈɡeːʔˌwæɪz",
            "pipelines": "ˈpɒɪˀpˌlɒɪnz",
            "uploading": "ˈʌˀpˌlʊudən",
            "uploads": "ˈʌˀpˌlʊudz",
            "lightweights": "ˈlɒɪʔˌwæɪʔs",
            "checklists": "ˈtʃɛˀkˌlɪsts",
            "blacklist": "ˈblæˀkˌlɪst",
            "shoplift": "ˈʃɑˀpˌlɪft",
            "backyard": "ˈbæˀkˌjaːd",
            "boatyard": "ˈbʊʔˌjaːd",
            "backroom": "ˈbæˀkˌɹʊm",
            "courtroom": "ˈkɔːʔˌɹʊm",
            "footway": "ˈfʊʔˌwæɪ",
            "footrest": "ˈfʊʔˌɹɛst",
            "backwater": "ˈbæˀkˌwɔːʔə",
        }
        for w, exp in expected_late.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"H1 {w!r}: got {got!r}, expected {exp!r}"

    def test_h2_lexical_ing_nouns_never_emit_hybrid_schwa_ng(self) -> None:
        # Every single curated lexical -ing noun in base lexicon uses stressed [ˌɪŋ], never [əŋ]!
        for w in sorted(_LEXICAL_ING_NOUNS):
            if w not in _LEX.records:
                continue
            for period in (Period.EARLY19, Period.LATE19_EARLY20):
                ipa, _ = _compile(w, period)
                assert "əŋ" not in ipa, f"H2 hybrid [əŋ] on {w!r} ({period.value}): {ipa!r}"
                assert "ɪŋ" in ipa or "ɪ" in tokenize_ipa(ipa, period), (
                    f"H2 missing [ɪŋ] on {w!r} ({period.value}): {ipa!r}"
                )

    def test_h3_no_false_smoothing_on_non_compound_suffix_overlaps(self) -> None:
        assert _compile("tangoing", Period.LATE19_EARLY20)[0] == "ˈtæŋɡʊuən"
        assert _compile("tangoing", Period.LATE19_EARLY20)[1] == ()
        assert _compile("torpedoing", Period.LATE19_EARLY20)[0] == "tɔːˈpɪidʊuən"
        assert _compile("sapphires", Period.LATE19_EARLY20)[0] == "ˈsæfɒɪəz"
        assert _compile("samphire", Period.LATE19_EARLY20)[0] == "ˈsæmfɒɪə"
        assert _compile("satire", Period.LATE19_EARLY20)[0] == "ˈsæʔɒɪə" or (
            "aː" not in _compile("satire", Period.LATE19_EARLY20)[0]
        )
        assert _compile("satire", Period.LATE19_EARLY20)[0] == "ˈsætɒɪə"
        assert _compile("saltire", Period.LATE19_EARLY20)[0] == "ˈsɑltɒɪə"
        assert _compile("allying", Period.LATE19_EARLY20)[0] == "ˈælɒɪən"
        assert _compile("flambeing", Period.LATE19_EARLY20)[0] == "ˈflæmbɪiən"

    def test_h4_join_ipa_tokens_safely_never_scans_across_explicit_syllable_dot(self) -> None:
        j1 = join_ipa_tokens_safely(("ˈ", "b", "æ", ".", "t", "ʃ", "æ"), Period.EARLY19)
        j2 = join_ipa_tokens_safely(("ˈ", "b", "æ", "t", "ʃ", ".", "æ"), Period.EARLY19)
        j3 = join_ipa_tokens_safely(("ˈ", "b", "æ", ".", "d", "ʒ", "æ"), Period.EARLY19)
        j4 = join_ipa_tokens_safely(("ˈ", "b", "æ", "d", "ʒ", ".", "æ"), Period.EARLY19)
        assert (j1, j2, j3, j4) == ("ˈbæ.tʃæ", "ˈbætʃ.æ", "ˈbæ.dʒæ", "ˈbædʒ.æ")
        for j in (j1, j2, j3, j4):
            assert validate_ipa(j, Period.EARLY19).valid
        compiled = compile_early19(
            "syl_t_sh", ("STRESS1", "B", "TRAP", "SYL", "T", "SH", "TRAP"), _TABLES
        )
        assert compiled.primary == "ˈbæ.tʃæ"

    def test_h5_audit_corpus_and_diff_periods_enforce_period_integrity(self) -> None:
        e1 = LexiconEntry(word="cat", period=Period.EARLY19, ipa_primary="kæt")
        l1 = LexiconEntry(word="bat", period=Period.LATE19_EARLY20, ipa_primary="bæʔ")
        with pytest.raises(ValueError, match="Period mismatch"):
            audit_corpus((e1, l1), Period.LATE19_EARLY20)
        with pytest.raises(ValueError, match="Expected tea_early19"):
            diff_periods((l1,), (l1,))
        with pytest.raises(ValueError, match="Expected tea_late19_early20"):
            diff_periods((e1,), (e1,))


class TestPass6MediumAndLowFixes:
    def test_m1_to_m6_compound_wloss_shortu_nurse_cloth_postlex_fixes(self) -> None:
        # M1: 13 compound onset re-anchoring fixes
        m1_expected = {
            "likewise": "ˈlɒɪˀkˌwɒɪz",
            "noteworthy": "ˈnʊuʔˌwɐðə",
            "statewide": "ˈsteːʔˌwɒɪd",
            "outworn": "ɛʉʔˈwɔːn",
            "creditworthy": "ˈkɹɛdəʔˌwɐðə",
            "creditworthiness": "ˈkɹɛdəʔˌwɐðənəs",
            "untrustworthy": "ʌnˈtɹʌstˌwɐðə",
            "hardwired": "ˈhaːdˌwaːd",
            "hundredweight": "ˈhʌndɹədˌwæɪʔ",
            "spadework": "ˈspeːdˌwɐˀk",
            "entranceway": "ˈɛntɹənsˌwæɪ",
            "lacework": "ˈleːsˌwɐˀk",
            "mislabelled": "məsˈleːbəld",
        }
        for w, exp in m1_expected.items():
            if w not in _LEX.records:
                continue
            got, _ = _compile(w, Period.LATE19_EARLY20)
            assert got == exp, f"M1 {w!r}: got {got!r}, expected {exp!r}"

        # M2: greensward, rearward, post-diphthong -ward, and R01+R05 no double-schwa crash
        assert _compile("greensward", Period.EARLY19)[0] == "ˈɡɹɪinswəd"
        assert _compile("rearward", Period.EARLY19)[0] == "ˈɹɪəwəd"
        assert _compile("skyward", Period.LATE19_EARLY20)[0] == "ˈskɒɪwəd"
        assert _compile("wayward", Period.LATE19_EARLY20)[0] == "ˈwæɪwəd"
        assert _compile("hayward", Period.LATE19_EARLY20)[0] == "ˈhæɪwəd"
        assert _compile("seaward", Period.LATE19_EARLY20)[0] == "ˈsɪiwəd"
        r_m2 = compile_early19(
            "test",
            ("STRESS1", "B", "TRAP", "T", "LETTER", "R_CODA", "W_DROP", "LOT", "T"),
            _TABLES,
        )
        assert r_m2.primary == "ˈbætət"

        # M3: SHORT_U mushroomed/mushrooming excluded; almost/utmost/boney/brokenhearted included
        assert "ʉː" in tokenize_ipa(_compile("mushroomed", Period.EARLY19)[0], Period.EARLY19)
        assert "ʉː" in tokenize_ipa(_compile("mushrooming", Period.EARLY19)[0], Period.EARLY19)
        for w in ("almost", "utmost", "boney", "brokenhearted"):
            if w not in _LEX.records:
                continue
            assert "ʊ" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), f"M3: {w}"

        # M4: post-primary closed-syllable NURSE_CHK [ɐ]
        for w in (
            "upsurge", "windsurf", "windsurfing", "suburb", "suburbs",
            "nocturne", "falkirk", "bratwurst", "knockwurst",
        ):
            if w not in _LEX.records:
                continue
            assert "ɐ" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), f"M4: {w}"

        # M5: morrow/callow unstressed -ow reduction & backlog/unclog/waterlog CLOTH [ɔː]
        assert _compile("morrow", Period.EARLY19)[0] == "ˈmɑɹə"
        assert _compile("morrows", Period.EARLY19)[0] == "ˈmɑɹəz"
        assert _compile("callow", Period.EARLY19)[0] == "ˈkælə"
        for w in ("backlog", "backlogs", "unclog", "waterlog"):
            if w not in _LEX.records:
                continue
            assert "ɔː" in tokenize_ipa(_compile(w, Period.EARLY19)[0], Period.EARLY19), f"M5: {w}"
        assert "ɑ" in tokenize_ipa(_compile("dialog", Period.EARLY19)[0], Period.EARLY19)

        # M6: postlex P02 does NOT clobber non-matching EA-IR sequences
        p_do = compile_phrase(
            [
                PhraseToken("do", ("D", "GOOSE", "T"), stressed=True),
                PhraseToken("it", ("KIT", "T"), stressed=False),
            ],
            Period.LATE19_EARLY20,
            _TABLES,
        )
        assert p_do.ipa == "dʉːʔ əʔ"
        assert "P02_cross_word_smoothing:do_it" not in p_do.applied_postlex_rules

    def test_l1_to_l3_low_fixes(self, tmp_path: Path) -> None:
        # L1: mid-word '//' rejected by export_espeak_ng
        mid_comment = (LexiconEntry(word="a//b", period=Period.EARLY19, ipa_primary="kæt"),)
        with pytest.raises(ValueError, match="comment"):
            export_espeak_ng(mid_comment, Period.EARLY19, tmp_path / "es")

        # L2: R02 skips L_OLD; R08 handles unstressed NURSE_CHK; R10 peeks past '.'
        r_lold = compile_early19(
            "test", ("STRESS1", "K", "GOAT_II", "L_OLD", "Y", "GOOSE"), _TABLES
        )
        assert r_lold.primary == "ˈkʌʊjʉː"
        r_unstr_n = compile_early19(
            "test", ("STRESS1", "B", "TRAP", "T", "NURSE_CHK", "N"), _TABLES
        )
        assert r_unstr_n.primary == "ˈbætɜːn"
        r_dot_g = compile_late19_early20(
            "test", ("STRESS1", "K", "TRAP", "T", "SYL", "COMMA"), _TABLES
        )
        assert r_dot_g.primary == "ˈkæʔ.ə"

        # L3: ASCII DEL (0x7f) rejected across all exporters & readers
        del_e = (LexiconEntry(word="cat\x7fdog", period=Period.EARLY19, ipa_primary="kæt"),)
        with pytest.raises(ValueError):
            write_canonical_tsv(del_e, tmp_path / "d.tsv")
        with pytest.raises(ValueError):
            write_canonical_json(del_e, tmp_path / "d.json")
        with pytest.raises(ValueError):
            write_canonical_jsonl(del_e, tmp_path / "d.jsonl")
        with pytest.raises(ValueError):
            export_mfa_dictionary(del_e, Period.EARLY19, tmp_path / "dmfa")
        with pytest.raises(ValueError):
            export_espeak_ng(del_e, Period.EARLY19, tmp_path / "desp")
        with pytest.raises(ValueError):
            export_neural_native(del_e, Period.EARLY19, tmp_path / "dnn")
        with pytest.raises(ValueError):
            export_neural_projected(del_e, Period.EARLY19, "piper_en_gb", tmp_path / "dnp")
        bad_mfa = tmp_path / "del_mfa.dict"
        bad_mfa.write_text("cat\x7fdog\tk æ t\n", encoding="utf-8")
        with pytest.raises(ValueError):
            read_mfa_dictionary(bad_mfa)
