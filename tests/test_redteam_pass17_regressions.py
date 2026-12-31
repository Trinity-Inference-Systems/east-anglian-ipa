"""Regression tests for all 6 Red-Team Pass 17 findings (H1-H2, M1-M3, L1)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_jsonl,
    read_canonical_tsv,
)
from ea_ipa.export.mfa import read_mfa_dictionary
from ea_ipa.export.neural_tts import export_neural_projected
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.ipa_validate import validate_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import LexiconEntry, Period
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# H1: Four rule_w_loss crash classes on valid-with-W EA-IR inputs
# ---------------------------------------------------------------------------
def test_h1_rule_w_loss_four_crash_classes() -> None:
    tables = load_curated_tables()
    both = (Period.EARLY19, Period.LATE19_EARLY20)
    early_only = (Period.EARLY19,)
    compilers = {
        Period.EARLY19: compile_early19,
        Period.LATE19_EARLY20: compile_late19_early20,
    }
    cases: list[tuple[str, tuple[str, ...], tuple[Period, ...], frozenset[str]]] = [
        # 1. Stressed [l̩] during STRESS1 promotion (word-initial & post-SYL)
        ("syl_l_init", ("D", "L", "V", "LOT", "STRESS1", "W_DROP", "CHOICE"), both, frozenset()),
        (
            "syl_l_dot",
            ("K", "TRAP", "SYL", "D", "L", "V", "LOT", "STRESS1", "W_DROP", "CHOICE"),
            both,
            frozenset(),
        ),
        # 2. Implicit d.ʒ / t.ʃ dot during STRESS1 promotion
        (
            "prom_dzh",
            ("K", "TRAP", "D", "ZH", "S", "TRAP", "STRESS1", "W_DROP", "DRESS"),
            both,
            frozenset(),
        ),
        (
            "prom_tsh_rcoda",
            ("K", "COMMA", "T", "R_CODA", "SH", "S", "TRAP", "STRESS1", "W_DROP", "DRESS"),
            early_only,
            frozenset(),
        ),
        # 3. Implicit d.ʒ / t.ʃ dot during will_suppress_comma deletion
        (
            "supp_dzh",
            ("K", "TRAP", "D", "ZH", "W_DROP", "LOT", "STRESS1", "FOOT", "T"),
            both,
            frozenset(),
        ),
        (
            "supp_tsh",
            ("K", "TRAP", "T", "SH", "W_DROP", "LOT", "STRESS1", "FOOT", "T"),
            early_only,
            frozenset(),
        ),
        # 4. Vowelless sole W_DROP must retain 'W' instead of emitting ''
        (
            "sole_w",
            ("W_DROP",),
            both,
            frozenset({"vowelless_interjection"}),
        ),
    ]
    for label, ir, periods, flags in cases:
        ir_w = tuple("W" if t == "W_DROP" else t for t in ir)
        req_nuc = "vowelless_interjection" not in flags
        for period in periods:
            compiler = compilers[period]
            compiler(label, ir_w, tables, flags=flags)
            res = compiler(label, ir, tables, flags=flags)
            v = validate_ipa(res.primary, period, require_nucleus=req_nuc)
            assert v.valid, f"{label} ({period.value}) invalid {res.primary!r}: {v.errors}"


# ---------------------------------------------------------------------------
# H2: Four lift_word -> compiler crash classes on synthetic UK records
# ---------------------------------------------------------------------------
def test_h2_lift_word_synthetic_uk_crash_classes() -> None:
    tables = load_curated_tables()
    synth_records = [
        # 1. Checked SHORT_U unguarded in vowel hiatus before/after schwa
        RawLexiconRecord("home", "ipa_dict_en_uk", ("uː", "ə"), (("uː", "ə"),)),
        RawLexiconRecord("home", "britfone", ("ə", "əʊ"), (("ə", "əʊ"),)),
        RawLexiconRecord("home", "ipa_dict_en_uk", ("m", "ʊ", "ɪ"), (("m", "ʊ", "ɪ"),)),
        # 2. _count_syllabic_l_nuclei missing syllabic L across doomed R_CODA
        RawLexiconRecord(
            "fire",
            "ipa_dict_en_uk",
            ("ˈ", "aɪ", "ð", "ɹ", "l"),
            (("ˈ", "aɪ", "ð", "ɹ", "l"),),
        ),
        # 3. 1-schwa + 1-syllabic-[l̩] word stressing schwa [ˈə]
        RawLexiconRecord("test", "britfone", ("ə", "t", "l"), (("ə", "t", "l"),)),
        # 4. Initial syllabic [l̩] stressed or d.ʒ / t.ʃ stranded before stress
        RawLexiconRecord(
            "kitten",
            "britfone",
            ("ʃ", "l", "k", "ˌ", "ʌ", "ˌ", "ɑ"),
            (("ʃ", "l", "k", "ˌ", "ʌ", "ˌ", "ɑ"),),
        ),
        RawLexiconRecord(
            "pickup",
            "britfone",
            ("u", "d", "ʒ", "ˈ", "k", "əʊ"),
            (("u", "d", "ʒ", "ˈ", "k", "əʊ"),),
        ),
        # 5. Proactive 30k-fuzzer catches: ʊ+ɜː+ɹ hiatus & ɹ+j+SHORT_U yod-drop
        RawLexiconRecord("wood", "britfone", ("ʊ", "ɜː", "ɹ", "ʒ"), (("ʊ", "ɜː", "ɹ", "ʒ"),)),
        RawLexiconRecord(
            "home",
            "britfone",
            ("m", "s", "u", "ŋ", "æ", "ɹ", "j", "u", "ð", "ʃ"),
            (("m", "s", "u", "ŋ", "æ", "ɹ", "j", "u", "ð", "ʃ"),),
        ),
    ]
    for rec in synth_records:
        lifted = lift_word(rec, tables)
        for period, compiler in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            res = compiler(rec.word, lifted.ea_ir, tables, flags=lifted.flags)
            req_nuc = "vowelless_interjection" not in lifted.flags
            v = validate_ipa(res.primary, period, require_nucleus=req_nuc)
            assert v.valid, f"{rec.word} {rec.uk_tokens} -> {res.primary!r}: {v.errors}"


def test_h2_synthetic_uk_lift_compile_fuzzer_5k() -> None:
    """5,000-trial random synthetic UK record fuzzer (lift_word -> both compilers)."""
    tables = load_curated_tables()
    rng = random.Random(202617)
    uk_pool = [
        "ˈ", "ˌ", "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z",
        "ʃ", "ʒ", "tʃ", "dʒ", "m", "n", "ŋ", "l", "ɹ", "w", "j", "h",
        "ɪ", "ɛ", "æ", "ʌ", "ɒ", "ʊ", "ə", "ɐ", "i", "iː", "uː", "u",
        "ɑː", "ɔː", "ɜː", "eɪ", "əʊ", "aɪ", "ɔɪ", "aʊ", "ɪə", "ɛə",
    ]
    uk_vowels = (
        "ɪ", "ɛ", "æ", "ʌ", "ɒ", "ʊ", "ə", "ɐ", "i", "iː", "uː", "u",
        "ɑː", "ɔː", "ɜː", "eɪ", "əʊ", "aɪ", "ɔɪ", "aʊ", "ɪə", "ɛə",
    )
    sample_words = ("home", "fire", "test", "kitten", "pickup", "boat", "old", "wood", "bird")
    tested = 0
    for trial in range(5000):
        word = rng.choice(sample_words)
        src = "britfone" if trial % 2 == 0 else "ipa_dict_en_uk"
        tok_list = [rng.choice(uk_pool) for _ in range(rng.randint(2, 9))]
        # Ensure at least one UK vowel (vowelless 'ɹ' violates non-rhoticity by definition)
        if not any(t in uk_vowels for t in tok_list):
            tok_list[rng.randrange(len(tok_list))] = rng.choice(uk_vowels)
        toks = tuple(tok_list)
        rec = RawLexiconRecord(word, src, toks, (toks,))
        lifted = lift_word(rec, tables)
        if not lifted.ea_ir:
            continue
        tested += 1
        req_nuc = "vowelless_interjection" not in lifted.flags
        for period, compiler in (
            (Period.EARLY19, compile_early19),
            (Period.LATE19_EARLY20, compile_late19_early20),
        ):
            res = compiler(word, lifted.ea_ir, tables, flags=lifted.flags)
            v = validate_ipa(res.primary, period, require_nucleus=req_nuc)
            assert v.valid, f"trial {trial} {word} {toks} -> {res.primary!r}: {v.errors}"
    assert tested == 5000


# ---------------------------------------------------------------------------
# M1: Control-character validation bypass in TSV, JSON, JSONL, and MFA readers
# ---------------------------------------------------------------------------
def test_m1_control_char_bypass_rejected_across_all_readers(tmp_path: Path) -> None:
    ctrl_chars = ("\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")
    hdr = "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
    row1 = "cat\tkæt\t\ttea_early19\tTRAP\t\tsrc"
    row2 = "dog\tdɔːɡ\t\ttea_early19\tCLOTH\t\tsrc\n"

    for idx, ch in enumerate(ctrl_chars):
        # TSV: embedded control char between rows + trailing control char at EOF
        p_mid = tmp_path / f"tsv_mid_{idx}.tsv"
        p_mid.write_text(hdr + row1 + ch + row2, encoding="utf-8")
        with pytest.raises(ValueError, match="control character"):
            read_canonical_tsv(p_mid)

        p_eof = tmp_path / f"tsv_eof_{idx}.tsv"
        p_eof.write_text(hdr + row1 + ch, encoding="utf-8")
        with pytest.raises(ValueError, match="control character"):
            read_canonical_tsv(p_eof)

        # JSONL: control char framing valid JSON line
        obj = json.dumps(
            {
                "word": "cat",
                "period": "tea_early19",
                "ipa_primary": "kæt",
                "ipa_variants": [],
                "ipa_tokens": ["k", "æ", "t"],
                "ea_ir": ["K", "TRAP", "T"],
                "lexical_sets": ["TRAP"],
                "flags": [],
                "source": "src",
            }
        )
        p_jsonl = tmp_path / f"jsonl_{idx}.jsonl"
        p_jsonl.write_text(ch + obj + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="control character"):
            read_canonical_jsonl(p_jsonl)

        # JSON: control char outside string
        p_json = tmp_path / f"json_{idx}.json"
        p_json.write_text(
            ch + json.dumps({"period": "empty", "entry_count": 0, "entries": []}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="control character"):
            read_canonical_json(p_json)

        # MFA: standalone control-char line
        p_mfa = tmp_path / f"mfa_{idx}.dict"
        p_mfa.write_text(f"cat\tk æ t\n{ch}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="control character"):
            read_mfa_dictionary(p_mfa, period=Period.EARLY19)


# ---------------------------------------------------------------------------
# M2: Vowel-initial compounds (pineapple, landowner, teenage, battleaxe, ...)
# ---------------------------------------------------------------------------
def test_m2_additional_vowel_initial_compounds_and_crossover(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected: dict[str, tuple[str, str]] = {
        "pineapple": ("ˈpɒɪnˌæpl̩", "ˈpɒɪnˌæˀpl̩"),
        "pineapples": ("ˈpɒɪnˌæpl̩z", "ˈpɒɪnˌæˀpl̩z"),
        "landowner": ("ˈlændˌʌʊnə", "ˈlændˌʌʊnə"),
        "landowners": ("ˈlændˌʌʊnəz", "ˈlændˌʌʊnəz"),
        "homeowner": ("ˈhʊmˌʌʊnə", "ˈhʊmˌʌʊnə"),
        "homeowners": ("ˈhʊmˌʌʊnəz", "ˈhʊmˌʌʊnəz"),
        "teenage": ("ˈtɪinˌeːdʒ", "ˈtɪinˌeːdʒ"),
        "teenager": ("ˈtɪinˌeːdʒə", "ˈtɪinˌeːdʒə"),
        "teenagers": ("ˈtɪinˌeːdʒəz", "ˈtɪinˌeːdʒəz"),
        "battleaxe": ("ˈbætəlˌæks", "ˈbæʔəlˌæˀks"),
        "battleaxes": ("ˈbætəlˌæksəz", "ˈbæʔəlˌæˀksəz"),
        "pickaxe": ("ˈpɪkˌæks", "ˈpɪˀkˌæˀks"),
        "pickaxes": ("ˈpɪkˌæksəz", "ˈpɪˀkˌæˀksəz"),
        "goldeneye": ("ˈɡʌʊdənˌɒɪ", "ˈɡʌʊdənˌɒɪ"),
        "crossover": ("ˈkɹɔːsˌʊuwə", "ˈkɹɔːsˌʊuvə"),
        "crossovers": ("ˈkɹɔːsˌʊuwəz", "ˈkɹɔːsˌʊuvəz"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lifted = lift_word(records[word], tables)
        c1 = compile_early19(word, lifted.ea_ir, tables)
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# M3: Non-NEAR Greek/Italian/Latinate hiatus must NOT emit [ɛː] variants
# ---------------------------------------------------------------------------
def test_m3_non_near_hiatus_no_spurious_square_merger(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected_no_e_var = {
        "geographically": "ˌdʒɪəˈɡɹæfəˀklə",
        "geologic": "ˌdʒɪəˈlɑdʒəˀk",
        "geologically": "ˌdʒɪəˈlɑdʒəˀklə",
        "pedestrianisation": "ˌpɛdəˌstɹɪənɒɪˈzeːʃən",
        "pianist": "ˈpɪənəst",
        "pianists": "ˈpɪənəsts",
        "pianoforte": "ˌpɪənəˈfɔːteː",
    }
    for word, exp_l19 in expected_no_e_var.items():
        lifted = lift_word(records[word], tables)
        assert "NEAR" not in lifted.ea_ir, f"{word} should not lift to NEAR: {lifted.ea_ir}"
        c2 = compile_late19_early20(word, lifted.ea_ir, tables)
        assert c2.primary == exp_l19, f"{word}: {c2.primary!r} != {exp_l19!r}"
        assert not any("ɛː" in v for v in c2.variants), f"{word} emitted [ɛː]: {c2.variants}"


# ---------------------------------------------------------------------------
# L1: export_neural_projected counts hiatus-dot-only modifications
# ---------------------------------------------------------------------------
def test_l1_neural_projected_counts_hiatus_dot_modification(tmp_path: Path) -> None:
    entry = LexiconEntry(word="theea", period=Period.EARLY19, ipa_primary="ˈθɪəə")
    assert validate_ipa(entry.ipa_primary, Period.EARLY19).valid
    for target in ("piper_en_gb", "kokoro_gb"):
        sub = tmp_path / target
        _, _, report = export_neural_projected([entry], Period.EARLY19, target, sub)
        assert report.modified_entries == 1, f"{target} reported modified={report.modified_entries}"
