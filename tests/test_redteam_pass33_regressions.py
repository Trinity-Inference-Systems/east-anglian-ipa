"""Regression tests for all 12 Red-Team Pass 33 findings (P33-H1..H5, M1..M5, L1..L2)."""

from __future__ import annotations

import pytest

from ea_ipa.export.neural_tts import project_ipa_string
from ea_ipa.ingest import (
    RawLexiconRecord,
    _split_ipa_dict_tsh_compound,
    load_base_lexicon,
    tokenize_raw_uk_ipa,
)
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import Period
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# P33-H1: Open-syllable NURSE_OPEN [ɜː] preserved in hyphenated compounds
# ---------------------------------------------------------------------------
def test_p33_h1_open_syllable_nurse_hyphenated_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("fur-coat", "fˈɜːkˌəʊt", "ˈfɜːˌkʊt", "ˈfɜːˌkʊʔ"),
        ("fur-lined", "fˈɜːlˌaɪnd", "ˈfɜːˌlɒɪnd", "ˈfɜːˌlɒɪnd"),
        ("fir-tree", "fˈɜːtɹˌiː", "ˈfɜːˌtɹɪi", "ˈfɜːˌtɹɪi"),
        ("stir-fry", "stˈɜːfɹˌaɪ", "ˈstɜːˌfɹɒɪ", "ˈstɜːˌfɹɒɪ"),
        ("stir-crazy", "stˌɜːkɹˈeɪzi", "ˌstɜːˈkɹeːzə", "ˌstɜːˈkɹeːzə"),
        ("spur-track", "spˈɜːtɹˌæk", "ˈspɜːˌtɹæk", "ˈspɜːˌtɹæˀk"),
        ("blur-free", "blˈɜːfɹˌiː", "ˈblɜːˌfɹɪi", "ˈblɜːˌfɹɪi"),
        ("cur-dog", "kˈɜːdˌɒɡ", "ˈkɜːˌdɔːɡ", "ˈkɜːˌdɔːɡ"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
        assert "NURSE_CHK" not in lr.ea_ir, f"{word} wrongly lifted NURSE_CHK: {lr.ea_ir}"


# ---------------------------------------------------------------------------
# P33-H2: Hyphenated East Anglian Short /ʊ/ compounds shorten productively
# ---------------------------------------------------------------------------
def test_p33_h2_hyphenated_short_u_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("home-made", "hˈəʊmmˌeɪd", "ˈhʊmˌmeːd", "ˈhʊmˌmeːd"),
        ("home-work", "hˈəʊmwˌɜːk", "ˈhʊmˌwɐk", "ˈhʊmˌwɐˀk"),
        ("home-grown", "hˌəʊmɡɹˈəʊn", "ˌhʊmˈɡɹʌʊn", "ˌhʊmˈɡɹʌʊn"),
        ("road-map", "ɹˈəʊdmˌæp", "ˈɹʊdˌmæp", "ˈɹʊdˌmæˀp"),
        ("boat-house", "bˈəʊthˌaʊs", "ˈbʊtˌhɛʉs", "ˈbʊʔˌhɛʉs"),
        ("boat-load", "bˈəʊtlˌəʊd", "ˈbʊtˌlʊud", "ˈbʊʔˌlʊud"),
        ("stone-cold", "stˈəʊnkˌəʊld", "ˈstʊnˌkʌʊd", "ˈstʊnˌkʌʊd"),
        ("coat-tail", "kˈəʊttˌeɪl", "ˈkʊtˌtæɪl", "ˈkʊʔˌtæɪl"),
        ("roof-top", "ɹˈuːftˌɒp", "ˈɹʊfˌtɑp", "ˈɹʊfˌtɑˀp"),
        ("spoon-fed", "spˈuːnfˌɛd", "ˈspʊnˌfɛd", "ˈspʊnˌfɛd"),
        ("moon-lit", "mˈuːnlˌɪt", "ˈmʊnˌlɪt", "ˈmʊnˌlɪʔ"),
        ("boot-lace", "bˈuːtlˌeɪs", "ˈbʊtˌleːs", "ˈbʊʔˌleːs"),
        ("tooth-brush", "tˈuːθbɹˌʌʃ", "ˈtʊθˌbɹʌʃ", "ˈtʊθˌbɹʌʃ"),
        ("post-box", "pˈəʊstbˌɒks", "ˈpʊstˌbɑks", "ˈpʊstˌbɑˀks"),
        ("whole-sale", "hˈəʊlsˌeɪl", "ˈhʊlˌseːl", "ˈhʊlˌseːl"),
        ("broken-down", "bɹˌəʊkəndˈaʊn", "ˌbɹʊkənˈdɛʉn", "ˌbɹʊˀkənˈdɛʉn"),
        ("smoke-free", "smˈəʊkfɹˌiː", "ˈsmʊkˌfɹɪi", "ˈsmʊˀkˌfɹɪi"),
        ("folk-song", "fˈəʊksˌɒŋ", "ˈfʊkˌsɔːŋ", "ˈfʊˀkˌsɔːŋ"),
        ("u-boat", "jˈuːbˌəʊt", "ˈjʉːˌbʊt", "ˈjʉːˌbʊʔ"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P33-H3: Positional historical /l/-loss across hyphenated compounds
# ---------------------------------------------------------------------------
def test_p33_h3_positional_l_loss_old_hyphenated_compounds(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("year-old", "jˈɪəɹˌəʊld", "ˈjɪəˌɹʌʊd", "ˈjɪəˌɹʌʊd"),
        ("age-old", "ˈeɪdʒˌəʊld", "ˈeːdʒˌʌʊd", "ˈeːdʒˌʌʊd"),
        ("day-old", "dˈeɪˌəʊld", "ˈdæɪˌʌʊd", "ˈdæɪˌʌʊd"),
        ("sold-out", "sˈəʊldˌaʊt", "ˈsʌʊdˌɛʉt", "ˈsʌʊdˌɛʉʔ"),
        ("hold-up", "hˈəʊldˌʌp", "ˈhʌʊdˌʌp", "ˈhʌʊdˌʌˀp"),
        ("fold-out", "fˈəʊldˌaʊt", "ˈfʌʊdˌɛʉt", "ˈfʌʊdˌɛʉʔ"),
        ("bold-face", "bˈəʊldfˌeɪs", "ˈbʌʊdˌfeːs", "ˈbʌʊdˌfeːs"),
        ("ice-cold-beer", "ˌaɪskˌəʊldbˈɪə", "ˌɒɪsˌkʌʊdˈbɪə", "ˌɒɪsˌkʌʊdˈbɪə"),
        # Exclusions must NOT bleed /l/-deletion across the hyphen
        ("cold-shoulder", "kˈəʊldʃˌəʊldə", "ˈkʌʊdˌʃʌʊldə", "ˈkʌʊdˌʃʌʊldə"),
        ("old-boulder", "ˈəʊldbˌəʊldə", "ˈʌʊdˌbʌʊldə", "ˈʌʊdˌbʌʊldə"),
        ("gold-mould", "ɡˈəʊldmˌəʊld", "ˈɡʌʊdˌmʌʊld", "ˈɡʌʊdˌmʌʊld"),
        ("cold-mould", "kˈəʊldmˌəʊld", "ˈkʌʊdˌmʌʊld", "ˈkʌʊdˌmʌʊld"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P33-H4: Initial digraphs, aisled/ochre/brontë, and bare-l -Cle hyphen splits
# ---------------------------------------------------------------------------
def test_p33_h4_digraphs_exceptions_and_bare_l_hyphen_boundaries(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("gnat-act", "nˈætˌækt", "ˈnætˌækt", "ˈnæʔˌæˀkt"),
        ("khan-act", "kˈɑːnˌækt", "ˈkaːnˌækt", "ˈkaːnˌæˀkt"),
        ("gwen-act", "ɡwˈɛnˌækt", "ˈɡwɛnˌækt", "ˈɡwɛnˌæˀkt"),
        ("vlad-act", "vlˈædˌækt", "ˈvlædˌækt", "ˈvlædˌæˀkt"),
        ("aisled-in", "ˈaɪldˌɪn", "ˈɒɪldˌɪn", "ˈɒɪldˌɪn"),
        ("ochres-act", "ˈəʊkəzˌækt", "ˈʊukəzˌækt", "ˈʊuˀkəzˌæˀkt"),
        ("brontës-act", "bɹˈɒntɪzˌækt", "ˈbɹɑntəzˌækt", "ˈbɹɑntəzˌæˀkt"),
        ("apple-act", "ˈæplˌækt", "ˈɛpəlˌækt", "ˈɛˀpəlˌæˀkt"),
        ("people-aid", "pˈiːplˌeɪd", "ˈpɪipəlˌæɪd", "ˈpɪiˀpəlˌæɪd"),
        ("middle-aged", "mˈɪdlˌeɪdʒd", "ˈmɪdəlˌeːdʒd", "ˈmɪdəlˌeːdʒd"),
        ("bottle-opener", "bˈɒtlˌəʊpənə", "ˈbɑtəlˌʊupənə", "ˈbɑʔəlˌʊuˀpənə"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P33-H5: Align _classify_goat with is_going_lexeme on hyphenated/suffixed going
# ---------------------------------------------------------------------------
def test_p33_h5_going_goat_i_alignment_with_smoothing_and_variants(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        (
            "thoroughgoing-man", "θˌʌɹəɡˈəʊɪŋmˌæn",
            "ˌθʌɹəˈɡʊuənˌmæn", "ˌθʌɹəˈɡɔːnˌmæn", "ˌθʌɹəˈɡɜːnˌmæn",
        ),
        (
            "thoroughgoing-case", "θˌʌɹəɡˈəʊɪŋkˌeɪs",
            "ˌθʌɹəˈɡʊuənˌkeːs", "ˌθʌɹəˈɡɔːnˌkeːs", "ˌθʌɹəˈɡɜːnˌkeːs",
        ),
        (
            "slow-going-man", "slˌəʊɡˈəʊɪŋmˌæn",
            "ˌslʌʊˈɡʊuənˌmæn", "ˌslʌʊˈɡɔːnˌmæn", "ˌslʌʊˈɡɜːnˌmæn",
        ),
        ("thoroughgoingly", "θˌʌɹəɡˈəʊɪŋli", "ˌθʌɹəˈɡʊuənlə", "ˌθʌɹəˈɡɔːnlə", "ˌθʌɹəˈɡɜːnlə"),
    ]
    for word, uk, exp_e19, exp_l19, exp_var in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
        assert exp_var in c2.variants, f"{word} missing variant {exp_var!r}: {c2.variants}"


# ---------------------------------------------------------------------------
# P33-M1: 12 real seed-corpus unhyphenated initialisms keep letter codas
# ---------------------------------------------------------------------------
def test_p33_m1_real_corpus_unhyphenated_initialisms(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "vhf": ("ˌwɪiˌeːtʃˈɛf", "ˌvɪiˌeːtʃˈɛf"),
        "mho": ("ˌɛmˌeːtʃˈʊu", "ˌɛmˌeːtʃˈʊu"),
        "hl": ("ˌeːtʃˈɛl", "ˌeːtʃˈɛl"),
        "asap": ("ˌeːˌɛsˌeːˈpɪi", "ˌeːˌɛsˌeːˈpɪi"),
        "eff": ("ˌɪiˌɛfˈɛf", "ˌɪiˌɛfˈɛf"),
        "ssh": ("ˌɛsˌɛsˈeːtʃ", "ˌɛsˌɛsˈeːtʃ"),
        "lm": ("ˌɛlˈɛm", "ˌɛlˈɛm"),
        "ln": ("ˌɛlˈɛn", "ˌɛlˈɛn"),
        "ls": ("ˌɛlˈɛs", "ˌɛlˈɛs"),
        "lx": ("ˌɛlˈɛks", "ˌɛlˈɛˀks"),
        "mf": ("ˌɛmˈɛf", "ˌɛmˈɛf"),
        "ss": ("ˌɛsˈɛs", "ˌɛsˈɛs"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P33-M2: Hyphenated t-sh compounds split greedy tʃ in ipa_dict ingestion
# ---------------------------------------------------------------------------
def test_p33_m2_hyphenated_t_sh_compound_split(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("sweat-shirt", "swˈɛtʃˌɜːt", "ˈswɛtˌʃɐt", "ˈswɛʔˌʃɐʔ"),
        ("hot-shot", "hˈɒtʃˌɒt", "ˈhɑtˌʃɑt", "ˈhɑʔˌʃɑʔ"),
        ("sweet-shop", "swˈiːtʃˌɒp", "ˈswɪitˌʃɑp", "ˈswɪiʔˌʃɑˀp"),
        ("night-shirt", "nˈaɪtʃˌɜːt", "ˈnɒɪtˌʃɐt", "ˈnɒɪʔˌʃɐʔ"),
        ("pot-shot", "pˈɒtʃˌɒt", "ˈpɑtˌʃɑt", "ˈpɑʔˌʃɑʔ"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = _split_ipa_dict_tsh_compound(word, tokenize_raw_uk_ipa(uk))
        rec = RawLexiconRecord(word, "ipa_dict_en_uk", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P33-M3: 3-letter GOAT_II root *sew* in compounds (never corrupting rosewater)
# ---------------------------------------------------------------------------
def test_p33_m3_sew_goat_ii_compounds_and_rosewater_guard(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    cases = [
        ("sewing-machine", "sˈəʊɪŋməʃˈiːn", "ˌsʌʊənməˈʃɪin", "ˌsɜːnməˈʃɪin"),
        ("sewing-kit", "sˈəʊɪŋkˌɪt", "ˈsʌʊənˌkɪt", "ˈsɜːnˌkɪʔ"),
        ("oversew", "ˌəʊvəsˈəʊ", "ˌʊuwəˈsʌʊ", "ˌʊuvəˈsʌʊ"),
        ("resew", "ɹˌiːsˈəʊ", "ˌɹɪiˈsʌʊ", "ˌɹɪiˈsʌʊ"),
        ("sew-on", "sˈəʊˌɒn", "ˈsʌʊˌɑn", "ˈsʌʊˌɑn"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
    # Guard: rosewood / rosewater remain GOAT_I [ʊu]
    for guard_w in ("rosewood", "rosewater"):
        if guard_w in records:
            lr = lift_word(records[guard_w], tables)
            assert compile_early19(guard_w, lr.ea_ir, tables, flags=lr.flags).primary.startswith(
                "ˈɹʊuz"
            )


# ---------------------------------------------------------------------------
# P33-M4: project_ipa_string never synthesizes OOV diphthongs æɪ / ɒɪ
# ---------------------------------------------------------------------------
def test_p33_m4_neural_projection_no_oov_diphthong_synthesis() -> None:
    cases = [
        ("ˈkæəʌʊt", Period.EARLY19, "kokoro_gb", "ˈkæ.ɪ.əʊt"),
        ("ˈkæəʊut", Period.EARLY19, "piper_en_gb", "ˈkæ.ɪ.əʊt"),
        ("ˈkɑəʌʊt", Period.EARLY19, "kokoro_gb", "ˈkɒ.ɪ.əʊt"),
        ("ˈkɑəʊut", Period.EARLY19, "piper_en_gb", "ˈkɒ.ɪ.əʊt"),
        ("ˈkæəˌʌʊt", Period.LATE19_EARLY20, "kokoro_gb", "ˈkæ.ɪˌəʊt"),
    ]
    for ipa, period, target, expected in cases:
        proj, _col = project_ipa_string(ipa, period, target)
        assert proj == expected, f"{ipa} ({target}): {proj!r} != {expected!r}"
        assert "æɪ" not in proj and "ɒɪ" not in proj


# ---------------------------------------------------------------------------
# P33-M5: Glottalization -le+y / -plet / -oply exclusions apply when prefixed/hyphenated
# ---------------------------------------------------------------------------
def test_p33_m5_glottalization_exclusions_prefixed_and_hyphenated(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("unprickly", "ʌnpɹˈɪkli", "ʌnˈpɹɪklə"),
        ("non-prickly", "nˌɒnpɹˈɪkli", "ˌnɑnˈpɹɪklə"),
        ("unsparkly", "ʌnspˈɑːkli", "ʌnˈspaːklə"),
        ("super-sparkly", "sˌuːpəspˈɑːkli", "ˌsʉːˀpəˈspaːklə"),
        ("semi-treacly", "sˌɛmitɹˈiːkli", "ˌsɛməˈtɹɪiklə"),
        ("double-buckly", "dˌʌbəlbˈʌkli", "ˌdʌbəlˈbʌklə"),
        ("cat-triplet", "kˈættɹˌɪplət", "ˈkæʔˌtɹɪpləʔ"),
        ("mini-couplet", "mˈɪnikˌʌplət", "ˈmɪnəˌkʌpləʔ"),
        ("non-panoply", "nˌɒnpˈænəpli", "ˌnɑnˈpænəplə"),
    ]
    for word, uk, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P33-L1: Spelled-out final -O in multi-letter initialisms retains ˌ
# ---------------------------------------------------------------------------
def test_p33_l1_spelled_out_final_o_initialisms_keep_secondary_stress(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("ex-ceo", "ˈɛkssˌiːiːˌəʊ", "ˈɛksˌsɪiɪiˌʊu", "ˈɛˀksˌsɪiɪiˌʊu"),
        ("ex-cfo", "ˈɛkssˌiːɛfˌəʊ", "ˈɛksˌsɪiɛfˌʊu", "ˈɛˀksˌsɪiɛfˌʊu"),
        ("post-ipo", "pˈəʊstˌaɪpiːˌəʊ", "ˈpʊustˌɒɪpɪiˌʊu", "ˈpʊustˌɒɪpɪiˌʊu"),
        ("non-ngo", "nˈɒnˌɛndʒiːˌəʊ", "ˈnɑnˌɛndʒɪiˌʊu", "ˈnɑnˌɛndʒɪiˌʊu"),
        ("anti-ufo", "ˈæntiˌjuːɛfˌəʊ", "ˈæntəˌjʉːɛfˌʊu", "ˈæntəˌjʉːɛfˌʊu"),
        ("non-gmo", "nˈɒndʒˌiːɛmˌəʊ", "ˈnɑnˌdʒɪiɛmˌʊu", "ˈnɑnˌdʒɪiɛmˌʊu"),
        ("cat-cto", "kˈætsˌiːtiːˌəʊ", "ˈkætˌsɪitɪiˌʊu", "ˈkæʔˌsɪitɪiˌʊu"),
        ("ufo", "jˈuːɛfˌəʊ", "ˈjʉːɛfˌʊu", "ˈjʉːɛfˌʊu"),
        ("kayo", "kˈeɪˌəʊ", "ˈkæɪˌʊu", "ˈkæɪˌʊu"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P33-L2: Real corpus upstream ipa_dict stress-shift repairs
# ---------------------------------------------------------------------------
def test_p33_l2_real_corpus_easygoing_innings_reburying_repairs(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    lr_easy = lift_word(records["easygoing"], tables)
    assert compile_early19("easygoing", lr_easy.ea_ir, tables, flags=lr_easy.flags).primary == (
        "ˌɪizəˈɡʊuən"
    )
    c2_easy = compile_late19_early20("easygoing", lr_easy.ea_ir, tables, flags=lr_easy.flags)
    assert c2_easy.primary == "ˌɪizəˈɡɔːn"
    assert "ˌɪizəˈɡɜːn" in c2_easy.variants

    lr_inn = lift_word(records["innings"], tables)
    assert compile_early19("innings", lr_inn.ea_ir, tables, flags=lr_inn.flags).primary == "ˈɪnənz"
    assert compile_late19_early20("innings", lr_inn.ea_ir, tables, flags=lr_inn.flags).primary == (
        "ˈɪnənz"
    )

    lr_reb = lift_word(records["reburying"], tables)
    assert compile_early19("reburying", lr_reb.ea_ir, tables, flags=lr_reb.flags).primary == (
        "ˌɹɪiˈbɛɹɪən"
    )
    assert compile_late19_early20(
        "reburying", lr_reb.ea_ir, tables, flags=lr_reb.flags
    ).primary == "ˌɹɪiˈbɛɹɪən"
