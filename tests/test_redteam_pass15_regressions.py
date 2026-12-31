"""Regression tests for all 7 Red-Team Pass 15 findings (H1-H2, M1-M3, L1-L2)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from ea_ipa.export.canonical import read_canonical_json, read_canonical_tsv
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa, validate_mfa_phone_sequence
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.rules import RulePipelineError
from ea_ipa.schema import Period
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# H1: rule_w_loss 3 crash classes + proactive R_CODA/SYL cousins + fuzzer
# ---------------------------------------------------------------------------
def test_h1_rule_w_loss_all_three_crash_classes_and_cousins() -> None:
    tables = load_curated_tables()
    both = (Period.EARLY19, Period.LATE19_EARLY20)
    late_only = (Period.LATE19_EARLY20,)
    cases: list[tuple[str, tuple[str, ...], tuple[Period, ...]]] = [
        # Crash 1: dangling SYL before doomed R_CODA / L_OLD (both periods)
        (
            "syl_rcoda",
            ("STRESS1", "K", "TRAP", "COMMA", "SYL", "R_CODA", "W_DROP", "LOT", "P"),
            both,
        ),
        ("syl_lold", ("STRESS1", "K", "TRAP", "COMMA", "SYL", "L_OLD", "W_DROP", "LOT", "P"), both),
        # Crash 2: monosyllable STRESS1 stripper missing [l̩] across R_CODA / L_OLD (both periods)
        ("syll_rcoda", ("STRESS1", "ZH", "SHORT_U", "W_DROP", "FOOT", "B", "R_CODA", "L"), both),
        ("syll_lold", ("STRESS1", "ZH", "SHORT_U", "W_DROP", "FOOT", "B", "L_OLD", "L"), both),
        # Crash 3: deleting W_DROP + smoothable V bleeds R09_smoothing -> əʊ / əə (late19 only;
        # invalid even with 'W' in early19 where smoothing does not exist)
        (
            "bleed_eu",
            ("B", "LOT", "STRESS1", "W_DROP", "GOAT_II", "WEAK_U", "FOOT", "ZH"),
            late_only,
        ),
        (
            "bleed_ee",
            ("STRESS2", "K", "LOT", "STRESS1", "W_DROP", "GOOSE", "WEAK_U", "WEAK_U"),
            late_only,
        ),
        (
            "bleed_comma",
            ("STRESS1", "K", "TRAP", "STRESS2", "W_DROP", "PRICE", "COMMA", "COMMA"),
            late_only,
        ),
        # Proactive cousins: STRESS1 promotion onto full_v after SYL + C (+ R_CODA) (both periods)
        (
            "syl_c_rcoda",
            ("K", "TRAP", "SYL", "P", "R_CODA", "LOT", "STRESS1", "W_DROP", "LOT", "P"),
            both,
        ),
        ("syl_cc", ("K", "TRAP", "SYL", "B", "P", "LOT", "STRESS1", "W_DROP", "LOT", "P"), both),
        # Proactive 50k-fuzzer catch: obstruent+L+W_DROP+V must not bleed [l̩]
        ("bleed_syll_v1", ("D", "L", "STRESS1", "W_DROP", "LOT"), both),
        ("bleed_syll_v2", ("ZH", "R_CODA", "L_OLD", "L", "STRESS1", "W_DROP", "FACE_II"), both),
        (
            "bleed_syll_v3",
            ("PRICE", "P", "B", "SYL", "D", "L", "W_DROP", "STRESS1", "PRICE", "FOOT", "P"),
            both,
        ),
        # Proactive 100k-fuzzer catch: D+W_DROP+ZH / T+W_DROP+SH avoids d.ʒˈ / t.ʃˈ
        (
            "affric_dzh",
            ("NURSE_CHK", "ZH", "NURSE_CHK", "D", "W_DROP", "ZH", "STRESS1", "FOOT"),
            both,
        ),
        (
            "affric_tsh",
            ("STRESS1", "K", "TRAP", "T", "W_DROP", "SH", "STRESS2", "FOOT"),
            both,
        ),
    ]
    compilers = {
        Period.EARLY19: compile_early19,
        Period.LATE19_EARLY20: compile_late19_early20,
    }
    for label, ir, periods in cases:
        ir_with_w = tuple("W" if t == "W_DROP" else t for t in ir)
        for period in periods:
            compiler = compilers[period]
            # Confirm input is genuinely valid-with-'W' in this period
            compiler(label, ir_with_w, tables)
            res = compiler(label, ir, tables)
            v = validate_ipa(res.primary, period)
            assert v.valid, f"{label} ({period.value}) invalid IPA {res.primary!r}: {v.errors}"


def test_h1_rule_w_loss_structured_fuzz_12k() -> None:
    """12,000-trial structured fuzzer targeting R_CODA/L_OLD/SYL/L/smoothing interactions."""
    tables = load_curated_tables()
    rng = random.Random(202615)
    pool = [
        "STRESS1", "STRESS2", "SYL", "R_CODA", "L_OLD",
        "B", "P", "K", "T", "L", "R", "ZH", "S",
        "TRAP", "LOT", "FOOT", "SHORT_U", "COMMA", "WEAK_U",
        "GOAT_II", "GOOSE", "PRICE", "NURSE_CHK",
    ]
    tested_valid = 0
    for trial in range(12000):
        length = rng.randint(5, 11)
        toks = [rng.choice(pool) for _ in range(length)]
        w_pos = rng.randrange(length)
        toks[w_pos] = "W"
        ir_w = tuple(toks)
        toks[w_pos] = "W_DROP"
        ir_wd = tuple(toks)
        for period, compiler in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            try:
                compiler(f"f{trial}", ir_w, tables)
            except RulePipelineError:
                continue
            tested_valid += 1
            res = compiler(f"f{trial}", ir_wd, tables)
            v = validate_ipa(res.primary, period)
            assert v.valid, f"W_DROP broke valid-with-W {ir_w} -> {res.primary!r}: {v.errors}"
    assert tested_valid >= 400


# ---------------------------------------------------------------------------
# H2: SHORT_U inflections, compound tails, irregular derivs, and exclusions
# ---------------------------------------------------------------------------
def test_h2_short_u_inflections_and_compound_tails(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_short_u = {
        "tablespoonful": "ˈteːbəlˌspʊnfəl",
        "tablespoonfuls": "ˌteːbəlˈspʊnfəlz",
        "teaspoonful": "ˈtɪispʊnfəl",
        "teaspoonfuls": "tɪiˈspʊnfəlz",
        "lifeboatmen": "ˈlɒɪfbʊʔˌmɛn",
        "boater": "ˈbʊʔə",
        "boaters": "ˈbʊʔəz",
        "honeymooner": "ˌhʌnəˈmʊnə",
        "honeymooners": "ˌhʌnəˈmʊnəz",
        "moony": "ˈmʊnə",
        "homelier": "ˈhʊmlɪə",
        "homeliness": "ˈhʊmlənəs",
        "homey": "ˈhʊmə",
        "homeys": "ˈhʊməz",
        "smoker": "ˈsmʊˀkə",
        "smokers": "ˈsmʊˀkəz",
        "roofer": "ˈɹʊfə",
        "roofers": "ˈɹʊfəz",
        "roomy": "ˈɹʊmə",
        "roomier": "ˈɹʊmɪə",
        "roominess": "ˈɹʊmənəs",
        "rooter": "ˈɹʊʔə",
        "rooters": "ˈɹʊʔəz",
        "rootlets": "ˈɹʊʔləʔs",
        "rootlike": "ˈɹʊʔˌlɒɪˀk",
        "folklorist": "ˈfʊˀkˌlɔːɹəst",
        "folklorists": "ˈfʊˀkˌlɔːɹəsts",
        "folksy": "ˈfʊˀksə",
        "folksiness": "ˈfʊˀksənəs",
        "oaken": "ˈʊˀkən",
        "oaten": "ˈʊʔn̩",
        "throaty": "ˈθɹʊʔə",
        "toothy": "ˈtʊθə",
    }
    for word, exp_late in expected_short_u.items():
        lifted = lift_word(records[word], tables)
        assert "SHORT_U" in lifted.ea_ir, f"{word} missing SHORT_U: {lifted.ea_ir}"
        c_late = compile_late19_early20(word, lifted.ea_ir, tables)
        c_early = compile_early19(word, lifted.ea_ir, tables)
        assert c_late.primary == exp_late, f"{word}: got {c_late.primary!r}, expected {exp_late!r}"
        assert "ʊ" in c_early.primary, f"{word} early19 missing ʊ: {c_early.primary!r}"

    # Non-etymological / surname exclusions must stay long [ʉː]
    for excl in ("freebooter", "freebooters", "cooper", "coopers", "hooper"):
        lifted = lift_word(records[excl], tables)
        assert "SHORT_U" not in lifted.ea_ir, f"{excl} falsely shortened: {lifted.ea_ir}"


# ---------------------------------------------------------------------------
# M1: eyewitnesses kcenter bug + transparent Germanic KIT compounds
# ---------------------------------------------------------------------------
def test_m1_germanic_kit_kcenter_and_missing_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_late = {
        "eyewitness": "ˈɒɪˌwɪʔnəs",
        "eyewitnesses": "ˈɒɪˌwɪʔnəsəz",
        "shipbuilder": "ˈʃɪˀpˌbɪldə",
        "shipbuilders": "ˈʃɪˀpˌbɪldəz",
        "shipbuilding": "ˈʃɪˀpˌbɪldən",
        "stickpin": "ˈstɪˀkˌpɪn",
        "wingtip": "ˈwɪŋˌtɪˀp",
        "wingtips": "ˈwɪŋˌtɪˀps",
        "earwig": "ˈɪəˌwɪɡ",
        "earwigs": "ˈɪəˌwɪɡz",
        "schoolkid": "ˈskʉːlˌkɪd",
        "schoolkids": "ˈskʉːlˌkɪdz",
        "gravedigger": "ˈɡɹeːvˌdɪɡə",
        "gravediggers": "ˈɡɹeːvˌdɪɡəz",
        "pinprick": "ˈpɪnˌpɹɪˀk",
        "pinpricks": "ˈpɪnˌpɹɪˀks",
        "mudskipper": "ˈmʌdˌskɪˀpə",
        "mudskippers": "ˈmʌdˌskɪˀpəz",
        "midrib": "ˈmɪdˌɹɪb",
        "midribs": "ˈmɪdˌɹɪbz",
        "spareribs": "ˈspɛəˌɹɪbz",
        "cowlick": "ˈkɛʉˌlɪˀk",
        "catnip": "ˈkæʔˌnɪˀp",
        "godwit": "ˈɡɑdˌwɪʔ",
        "godwits": "ˈɡɑdˌwɪʔs",
        "peewit": "ˈpɪiˌwɪʔ",
        "headshrinkers": "ˈhɛdˌʃɹɪŋkəz",
        "hijinks": "ˈhɒɪˌdʒɪŋks",
        "forthwith": "ˈfɔːθˌwɪθ",
    }
    for word, exp_late in expected_late.items():
        lifted = lift_word(records[word], tables)
        c_late = compile_late19_early20(word, lifted.ea_ir, tables)
        c_early = compile_early19(word, lifted.ea_ir, tables)
        assert c_late.primary == exp_late, f"{word}: got {c_late.primary!r}, expected {exp_late!r}"
        assert "ˌ" in c_early.primary and "ɪ" in c_early.primary.split("ˌ", 1)[1], (
            f"{word} early19 missing stressed KIT: {c_early.primary!r}"
        )


# ---------------------------------------------------------------------------
# M2: wheatear / wheatears glottalization consistency across NEAR variant
# ---------------------------------------------------------------------------
def test_m2_wheatear_glottalization_consistency(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    for word, exp_e19, exp_l19, exp_var in (
        ("wheatear", "ˈwɪitˌɪə", "ˈwɪiʔˌɪə", "ˈwɪiʔˌɛː"),
        ("wheatears", "ˈwɪitˌɪəz", "ˈwɪiʔˌɪəz", "ˈwɪiʔˌɛːz"),
    ):
        lifted = lift_word(records[word], tables)
        c_early = compile_early19(word, lifted.ea_ir, tables)
        c_late = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c_early.primary == exp_e19
        assert c_late.primary == exp_l19
        assert exp_var in c_late.variants


# ---------------------------------------------------------------------------
# M3: L_OLD derivatives and compounds (while preserving bare surname Holden)
# ---------------------------------------------------------------------------
def test_m3_l_old_derivatives_and_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_no_l = {
        "beholden": "bəˈhʌʊdn̩",
        "embolden": "ɛmˈbʌʊdn̩",
        "emboldened": "ɛmˈbʌʊdənd",
        "emboldens": "ɛmˈbʌʊdn̩z",
        "olden": "ˈʌʊdn̩",
        "oldish": "ˈʌʊdəʃ",
        "oldster": "ˈʌʊdstə",
        "oldsters": "ˈʌʊdstəz",
        "holdfast": "ˈhʌʊdfaːst",
        "coldfield": "ˈkʌʊdfɪild",
    }
    for word, exp_ipa in expected_no_l.items():
        lifted = lift_word(records[word], tables)
        assert "L_OLD" in lifted.ea_ir, f"{word} missing L_OLD: {lifted.ea_ir}"
        c_early = compile_early19(word, lifted.ea_ir, tables)
        c_late = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c_early.primary == exp_ipa, f"{word} early19: {c_early.primary!r} != {exp_ipa!r}"
        assert c_late.primary == exp_ipa, f"{word} late19: {c_late.primary!r} != {exp_ipa!r}"

    # Proper surname Holden is not forced into L_OLD
    lifted_holden = lift_word(records["holden"], tables)
    assert "L_OLD" not in lifted_holden.ea_ir


# ---------------------------------------------------------------------------
# L1: Reject direct glottal + [w] except [ˀpw] and compound-boundary [ʔˌw]
# ---------------------------------------------------------------------------
def test_l1_reject_illegal_direct_glottal_before_w() -> None:
    for bad, phones in (
        ("ˈbæʔwə", ("ˈ", "b", "æ", "ʔ", "w", "ə")),
        ("ˈbæˀtwə", ("ˈ", "b", "æ", "ˀt", "w", "ə")),
        ("ˈbæˀkwə", ("ˈ", "b", "æ", "ˀk", "w", "ə")),
    ):
        assert not validate_ipa(bad, Period.LATE19_EARLY20).valid, f"Should reject {bad!r}"
        with pytest.raises(ValueError, match="directly before onset"):
            validate_mfa_phone_sequence(phones, Period.LATE19_EARLY20, context="test")

    good_cases: list[tuple[str, tuple[str, ...]]] = [
        ("ˈsæˀpwʊd", ("ˈ", "s", "æ", "ˀp", "w", "ʊ", "d")),
        ("ˈbæʔˌwɪd", ("ˈ", "b", "æ", "ʔ", "ˌ", "w", "ɪ", "d")),
        ("ˈbæˀkˌwɪd", ("ˈ", "b", "æ", "ˀk", "ˌ", "w", "ɪ", "d")),
    ]
    for good, g_phones in good_cases:
        assert validate_ipa(good, Period.LATE19_EARLY20).valid, f"Should accept {good!r}"
        validate_mfa_phone_sequence(g_phones, Period.LATE19_EARLY20, context="test")


# ---------------------------------------------------------------------------
# L2: Vowelless dot 'ʃ.ʃ', empty derivation token, mid-file blank TSV line
# ---------------------------------------------------------------------------
def test_l2_validator_and_canonical_edge_cases(tmp_path: Path) -> None:
    # 1. Vowelless interjection with spurious '.' must be rejected (keep 't.ʃ' disambiguator)
    assert validate_ipa("ʃ", Period.LATE19_EARLY20, require_nucleus=False).valid
    assert validate_ipa("t.ʃ", Period.EARLY19, require_nucleus=False).valid
    assert not validate_ipa("ʃ.ʃ", Period.LATE19_EARLY20, require_nucleus=False).valid
    assert not validate_ipa("p.f", Period.LATE19_EARLY20, require_nucleus=False).valid

    # 2. Empty token inside derivation before/after must be rejected
    bad_json = tmp_path / "bad_deriv.json"
    bad_json.write_text(
        json.dumps(
            {
                "period": "tea_early19",
                "entry_count": 1,
                "entries": [
                    {
                        "word": "boat",
                        "period": "tea_early19",
                        "ipa_primary": "bʊt",
                        "ipa_variants": [],
                        "ipa_tokens": ["b", "ʊ", "t"],
                        "ea_ir": ["B", "SHORT_U", "T"],
                        "lexical_sets": ["SHORT_U"],
                        "flags": [],
                        "source": "test",
                        "derivation": [
                            {"rule_id": "R08", "before": [""], "after": ["b"], "note": ""}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Empty token in derivation"):
        read_canonical_json(bad_json)

    # 3. Mid-file blank line in canonical TSV must be rejected
    bad_tsv = tmp_path / "blank_mid.tsv"
    bad_tsv.write_text(
        "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
        "boat\tbʊt\t\ttea_early19\tSHORT_U\t\ttest\n"
        "\n"
        "road\tɹʊd\t\ttea_early19\tSHORT_U\t\ttest\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Blank line"):
        read_canonical_tsv(bad_tsv)
