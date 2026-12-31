"""Regression tests for all 8 Final Confirmation Audit (Pass 34) findings."""

from __future__ import annotations

import pytest

from ea_ipa.export.neural_tts import project_ipa_string
from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon, tokenize_raw_uk_ipa
from ea_ipa.ipa_validate import validate_ipa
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
# P34-C1: Never split -Cle + Cl- onset clusters (real Britfone middle-class + everyday compounds)
# ---------------------------------------------------------------------------
def test_p34_c1_middle_class_and_cle_cl_compounds_not_split(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    lr_mc = lift_word(records["middle-class"], tables)
    assert compile_early19("middle-class", lr_mc.ea_ir, tables, flags=lr_mc.flags).primary == (
        "ˈmɪdəlˌklaːs"
    )
    assert compile_late19_early20(
        "middle-class", lr_mc.ea_ir, tables, flags=lr_mc.flags
    ).primary == "ˈmɪdəlˌklaːs"

    cases = [
        ("double-click", "dˈʌbəlklˌɪk", "ˈdʌbəlˌklɪk", "ˈdʌbəlˌklɪˀk"),
        ("battle-plan", "bˈætəlplˌæn", "ˈbætəlˌplæn", "ˈbæʔəlˌplæn"),
        ("apple-blossom", "ˈæpəlblˌɒsəm", "ˈɛpəlˌblɔːsəm", "ˈɛˀpəlˌblɔːsəm"),
        ("bottle-blonde", "bˈɒtəlblˌɒnd", "ˈbɑtəlˌblɑnd", "ˈbɑʔəlˌblɑnd"),
        ("people-pleaser", "pˈiːpəlplˌiːzə", "ˈpɪipəlˌplɪizə", "ˈpɪiˀpəlˌplɪizə"),
        ("saddle-cloth", "sˈædəlklˌɒθ", "ˈsædəlˌklɔːθ", "ˈsædəlˌklɔːθ"),
        ("cycle-club", "sˈaɪkəlklˌʌb", "ˈsɒɪkəlˌklʌb", "ˈsɒɪˀkəlˌklʌb"),
        ("double-glazed", "dˌʌbəlɡlˈeɪzd", "ˌdʌbəlˈɡleːzd", "ˌdʌbəlˈɡleːzd"),
        ("bubble-blowing", "bˈʌbəlblˌəʊɪŋ", "ˈbʌbəlˌblʌʊən", "ˈbʌbəlˌblɜːn"),
        ("muscle-flex", "mˈʌsəlflˌɛks", "ˈmʌsəlˌflɛks", "ˈmʌsəlˌflɛˀks"),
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
# P34-H1: 14 real 67k-corpus upstream stress-shift & missing-schwa repairs
# ---------------------------------------------------------------------------
def test_p34_h1_real_corpus_14_upstream_repairs(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env
    expected = {
        "liven": ("ˈlɒɪwən", "ˈlɒɪvən"),
        "livened": ("ˈlɒɪwənd", "ˈlɒɪvənd"),
        "livens": ("ˈlɒɪwənz", "ˈlɒɪvənz"),
        "linguist": ("ˈlɪŋɡwəst", "ˈlɪŋɡwəst"),
        "achingly": ("ˈeːkənlə", "ˈeːˀkənlə"),
        "revery": ("ˈɹɛwəɹə", "ˈɹɛvəɹə"),
        "reveries": ("ˈɹɛwəɹəz", "ˈɹɛvəɹəz"),
        "bindery": ("ˈbɒɪndəɹə", "ˈbɒɪndəɹə"),
        "chlorosis": ("klɔːˈɹʊusəs", "klɔːˈɹʊusəs"),
        "commies": ("ˈkɑməz", "ˈkɑməz"),
        "conic": ("ˈkɑnək", "ˈkɑnəˀk"),
        "impious": ("ˈɪmpɪəs", "ˈɪmpɪəs"),
        "innit": ("ˈɪnət", "ˈɪnəʔ"),
        "nonce": ("nɑns", "nɑns"),
        "ingle": ("ˈɪŋɡl̩", "ˈɪŋɡl̩"),
    }
    for word, (exp_e19, exp_l19) in expected.items():
        lr = lift_word(records[word], tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
    # Guard: liven(ed/s) also emit late19 recessive /v/->[w] variants
    for w, wvar in (("liven", "ˈlɒɪwən"), ("livened", "ˈlɒɪwənd"), ("livens", "ˈlɒɪwənz")):
        lr = lift_word(records[w], tables)
        c2 = compile_late19_early20(w, lr.ea_ir, tables, flags=lr.flags)
        assert wvar in c2.variants, f"{w} missing [w] variant {wvar!r}: {c2.variants}"


# ---------------------------------------------------------------------------
# P34-H2: Hyphenated -ow + w- compounds keep GOAT_II [ʌʊ]
# ---------------------------------------------------------------------------
def test_p34_h2_hyphenated_ow_w_compounds_keep_goat_ii(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("glow-worm", "ɡlˈəʊwˌɜːm", "ˈɡlʌʊˌwɐm", "ˈɡlʌʊˌwɐm"),
        ("slow-worm", "slˈəʊwˌɜːm", "ˈslʌʊˌwɐm", "ˈslʌʊˌwɐm"),
        ("snow-white", "snˌəʊwˈaɪt", "ˌsnʌʊˈwɒɪt", "ˌsnʌʊˈwɒɪʔ"),
        ("low-water", "lˌəʊwˈɔːtə", "ˌlʌʊˈwɔːtə", "ˌlʌʊˈwɔːʔə"),
        ("low-wage", "lˌəʊwˈeɪdʒ", "ˌlʌʊˈweːdʒ", "ˌlʌʊˈweːdʒ"),
        ("show-window", "ʃˈəʊwˌɪndəʊ", "ˈʃʌʊˌwɪndə", "ˈʃʌʊˌwɪndə"),
        ("bow-window", "bˈəʊwˌɪndəʊ", "ˈbʌʊˌwɪndə", "ˈbʌʊˌwɪndə"),
        ("throw-weight", "θɹˈəʊwˌeɪt", "ˈθɹʌʊˌwæɪt", "ˈθɹʌʊˌwæɪʔ"),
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
# P34-H3: Plural -Os, possessive 's, and left-side hyphenated initialisms
# ---------------------------------------------------------------------------
def test_p34_h3_plural_possessive_and_left_hyphenated_initialisms(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("ufos", "jˈuːɛfˌəʊz", "ˈjʉːɛfˌʊuz", "ˈjʉːɛfˌʊuz"),
        ("ufo's", "jˈuːɛfˌəʊz", "ˈjʉːɛfˌʊuz", "ˈjʉːɛfˌʊuz"),
        ("ceos", "sˈiːiːˌəʊz", "ˈsɪiɪiˌʊuz", "ˈsɪiɪiˌʊuz"),
        ("cfos", "sˈiːɛfˌəʊz", "ˈsɪiɛfˌʊuz", "ˈsɪiɛfˌʊuz"),
        ("ipos", "ˈaɪpiːˌəʊz", "ˈɒɪpɪiˌʊuz", "ˈɒɪpɪiˌʊuz"),
        ("ngos", "ˈɛndʒiːˌəʊz", "ˈɛndʒɪiˌʊuz", "ˈɛndʒɪiˌʊuz"),
        ("gmos", "dʒˈiːɛmˌəʊz", "ˈdʒɪiɛmˌʊuz", "ˈdʒɪiɛmˌʊuz"),
        ("ex-cfos", "ˈɛkssˌiːɛfˌəʊz", "ˈɛksˌsɪiɛfˌʊuz", "ˈɛˀksˌsɪiɛfˌʊuz"),
        ("non-ngos", "nˈɒnˌɛndʒiːˌəʊz", "ˈnɑnˌɛndʒɪiˌʊuz", "ˈnɑnˌɛndʒɪiˌʊuz"),
        ("vhf-radio", "ˌviːeɪtʃˌɛfɹˈeɪdiəʊ", "ˌwɪieːtʃˌɛfˈɹeːdəʊu", "ˌvɪieːtʃˌɛfˈɹeːdəʊu"),
        ("vhf-uhf", "ˌviːeɪtʃˌɛfjˌuːeɪtʃˈɛf", "ˌwɪieːtʃˌɛfˌʉːeːtʃˈɛf", "ˌvɪieːtʃˌɛfˌʉːeːtʃˈɛf"),
        ("sms-text", "ˌɛsɛmˌɛstˈɛkst", "ˌɛsɛmˌɛsˈtɛkst", "ˌɛsɛmˌɛsˈtɛˀkst"),
        ("nfl-game", "ˌɛnɛfˌɛlɡˈeɪm", "ˌɛnɛfˌɛlˈɡeːm", "ˌɛnɛfˌɛlˈɡeːm"),
        ("nhl-playoff", "ˌɛneɪtʃˌɛlplˈeɪɒf", "ˌɛneːtʃˌɛlˈplæɪɔːf", "ˌɛneːtʃˌɛlˈplæɪɔːf"),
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
# P34-M1: Hyphen-component delegation in CLOTH, DRESS_RAISED, and TRAP_RAISED
# ---------------------------------------------------------------------------
def test_p34_m1_hyphen_delegation_cloth_dress_trap_raised(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("post-office", "pˈəʊstˌɒfɪs", "ˈpʊstˌɔːfəs", "ˈpʊstˌɔːfəs"),
        ("box-office", "bˈɒksˌɒfɪs", "ˈbɑksˌɔːfəs", "ˈbɑˀksˌɔːfəs"),
        ("head-office", "hˈɛdˌɒfɪs", "ˈhɪdˌɔːfəs", "ˈhɪdˌɔːfəs"),
        ("home-office", "hˈəʊmˌɒfɪs", "ˈhʊmˌɔːfəs", "ˈhʊmˌɔːfəs"),
        ("front-office", "fɹˈʌntˌɒfɪs", "ˈfɹʌntˌɔːfəs", "ˈfɹʌntˌɔːfəs"),
        ("head-first", "hˌɛdfˈɜːst", "ˌhɪdˈfɐst", "ˌhɪdˈfɐst"),
        ("get-together", "ɡˈɛttəɡˌɛðə", "ˈɡɪttəˌɡɪðə", "ˈɡɪʔtəˌɡɪðə"),
        ("meadow-sweet", "mˈɛdəʊswˌiːt", "ˈmɪdəˌswɪit", "ˈmɪdəˌswɪiʔ"),
        ("apple-pie", "ˌæpəlpˈaɪ", "ˌɛpəlˈpɒɪ", "ˌɛˀpəlˈpɒɪ"),
        ("apple-tree", "ˈæpəltɹˌiː", "ˈɛpəlˌtɹɪi", "ˈɛˀpəlˌtɹɪi"),
        ("catch-phrase", "kˈætʃfɹˌeɪz", "ˈkɛtʃˌfɹeːz", "ˈkɛtʃˌfɹeːz"),
        ("narrow-minded", "nˌæɹəʊmˈaɪndɪd", "ˌnɛɹəˈmɒɪndəd", "ˌnɛɹəˈmɒɪndəd"),
        ("sparrow-hawk", "spˈæɹəʊhˌɔːk", "ˈspɛɹəˌhɔːk", "ˈspɛɹəˌhɔːˀk"),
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
# P34-M2: Morpheme-boundary [ˀp, ˀk] before -ly/-less/-let in hyphenated compounds
# ---------------------------------------------------------------------------
def test_p34_m2_hyphenated_morpheme_l_glottal_reinforcement(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("deeply-held", "dˌiːplihˈɛld", "ˌdɪiˀpləˈhɛld"),
        ("deeply-rooted", "dˌiːpliɹˈuːtɪd", "ˌdɪiˀpləˈɹʊʔəd"),
        ("quickly-made", "kwˌɪklimˈeɪd", "ˌkwɪˀkləˈmeːd"),
        ("likely-looking", "lˌaɪklilˈʊkɪŋ", "ˌlɒɪˀkləˈlʊˀkən"),
        ("sharply-worded", "ʃˌɑːpliwˈɜːdɪd", "ˌʃaːˀpləˈwɐdəd"),
        ("thickly-sliced", "θˌɪklislˈaɪst", "ˌθɪˀkləˈslɒɪst"),
        ("back-less", "bˈækləs", "ˈbæˀkləs"),
        ("book-let", "bˈʊklət", "ˈbʊˀkləʔ"),
    ]
    for word, uk, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P34-M3: project_ipa_string inserts '.' on ('ɑ', 'ɪə') to prevent OOV 'ɒɪ'
# ---------------------------------------------------------------------------
def test_p34_m3_neural_projection_no_oov_on_a_ia_hiatus() -> None:
    assert validate_ipa("ˈkɑɪə", Period.EARLY19).valid
    for target in ("piper_en_gb", "kokoro_gb"):
        proj, _ = project_ipa_string("ˈkɑɪə", Period.EARLY19, target)
        assert proj == "ˈkɒ.ɪə", f"{target}: {proj!r} != 'ˈkɒ.ɪə'"
        assert "ɒɪ" not in proj


# ---------------------------------------------------------------------------
# P34-L1: -goingness nominalizations smooth to [ɔː] with [ɜː] variant
# ---------------------------------------------------------------------------
def test_p34_l1_goingness_nominalizations(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("outgoingness", "aʊtɡˈəʊɪŋnəs", "ɛʉʔˈɡɔːnnəs", "ɛʉʔˈɡɜːnnəs"),
        ("easygoingness", "ˌiːziɡˈəʊɪŋnəs", "ˌɪizəˈɡɔːnnəs", "ˌɪizəˈɡɜːnnəs"),
    ]
    for word, uk, exp_l19, exp_var in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
        assert exp_var in c2.variants, f"{word} missing variant {exp_var!r}: {c2.variants}"
