"""Regression tests for all 7 Red-Team Pass 32 findings (P32-H1..H2, M1..M3, L1..L2)."""

from __future__ import annotations

import pytest

from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon, tokenize_raw_uk_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# P32-H1: Accurate hyphen syllable estimation across non-hiatus digraphs,
#         -Cled participles, pronounced-e plurals, Unicode diacritics,
#         silent-e compounds, -gue/-que, and -thm/-sm
# ---------------------------------------------------------------------------
def test_p32_h1_hyphen_syllable_estimator_comprehensive(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        # qu-/gu- non-hiatus ua
        ("guard-rail", "ɡˈɑːdɹˌeɪl", "ˈɡaːdˌɹæɪl", "ˈɡaːdˌɹæɪl"),
        ("equal-arm", "ˈiːkwəlˌɑːm", "ˈɪikwəlˌaːm", "ˈɪikwəlˌaːm"),
        ("equal-ops", "ˈiːkwəlˌɒps", "ˈɪikwəlˌɑps", "ˈɪikwəlˌɑˀps"),
        ("language-art", "lˈæŋɡwɪdʒˌɑːt", "ˈlæŋɡwədʒˌaːt", "ˈlæŋɡwədʒˌaːʔ"),
        # Palatalized -io/-ia/-eo non-hiatus suffixes & digraphs
        ("national-art", "nˈæʃənəlˌɑːt", "ˈnæʃənəlˌaːt", "ˈnæʃənəlˌaːʔ"),
        ("international-aid", "ˌɪntənˈæʃənəlˌeɪd", "ˌɪntəˈnæʃənəlˌæɪd", "ˌɪntəˈnæʃənəlˌæɪd"),
        ("fashion-art", "fˈæʃənˌɑːt", "ˈfæʃənˌaːt", "ˈfæʃənˌaːʔ"),
        ("union-act", "jˈuːnjənˌækt", "ˈjʉːnjənˌækt", "ˈjʉːnjənˌæˀkt"),
        ("relations-office", "ɹɪlˈeɪʃənzˌɒfɪs", "ɹəˈleːʃənzˌɔːfəs", "ɹəˈleːʃənzˌɔːfəs"),
        ("social-aid", "sˈəʊʃəlˌeɪd", "ˈsʊuʃəlˌæɪd", "ˈsʊuʃəlˌæɪd"),
        ("special-ops", "spˈɛʃəlˌɒps", "ˈspɛʃəlˌɑps", "ˈspɛʃəlˌɑˀps"),
        ("martial-art", "mˈɑːʃəlˌɑːt", "ˈmaːʃəlˌaːt", "ˈmaːʃəlˌaːʔ"),
        ("marriage-act", "mˈæɹɪdʒˌækt", "ˈmæɹədʒˌækt", "ˈmæɹədʒˌæˀkt"),
        ("people-art", "pˈiːpəlˌɑːt", "ˈpɪipəlˌaːt", "ˈpɪiˀpəlˌaːʔ"),
        ("george-owned", "dʒˌɔːdʒˈəʊnd", "ˌdʒɔːdʒˈʌʊnd", "ˌdʒɔːdʒˈʌʊnd"),
        # Syllabic -Cled past participles
        ("bottled-up", "bˈɒtəldˌʌp", "ˈbɑtəldˌʌp", "ˈbɑʔəldˌʌˀp"),
        ("bottled-water", "bˈɒtəldwˌɔːtə", "ˈbɑtəldˌwɔːtə", "ˈbɑʔəldˌwɔːʔə"),
        ("settled-in", "sˈɛtəldˌɪn", "ˈsɛtəldˌɪn", "ˈsɛʔəldˌɪn"),
        ("pickled-egg", "pˈɪkəldˌɛɡ", "ˈpɪkəldˌɛɡ", "ˈpɪˀkəldˌɛɡ"),
        ("tangled-up", "tˈæŋɡəldˌʌp", "ˈtæŋɡəldˌʌp", "ˈtæŋɡəldˌʌˀp"),
        ("coupled-up", "kˈʌpəldˌʌp", "ˈkʌpəldˌʌp", "ˈkʌˀpəldˌʌˀp"),
        # Non-syllabic -lled/-rled past participles remain 1-syllable
        ("called-off", "kˈɔːldˌɒf", "ˈkɔːldˌɔːf", "ˈkɔːldˌɔːf"),
        ("curled-up", "kˈɜːldˌʌp", "ˈkɐldˌʌp", "ˈkɐldˌʌˀp"),
        # Plurals of pronounced final -e loans & Unicode accented words
        ("cafes-open", "kˈæfeɪzˌəʊpən", "ˈkæfeːzˌʊupən", "ˈkæfeːzˌʊuˀpən"),
        ("cafés-open", "kˈæfeɪzˌəʊpən", "ˈkæfeːzˌʊupən", "ˈkæfeːzˌʊuˀpən"),
        ("recipes-app", "ɹˈɛsəpizˌæp", "ˈɹɛsəpəzˌæp", "ˈɹɛsəˀpəzˌæˀp"),
        ("naïve-art", "naɪˈiːvˌɑːt", "nɒɪˈɪivˌaːt", "nɒɪˈɪivˌaːʔ"),
        ("naive-art", "naɪˈiːvˌɑːt", "nɒɪˈɪivˌaːt", "nɒɪˈɪivˌaːʔ"),
        # Unhyphenated silent-e compounds, -gue/-que, and -thm/-sm
        ("lifeboat-aid", "lˈaɪfbəʊtˌeɪd", "ˈlɒɪfbʊtˌæɪd", "ˈlɒɪfbʊʔˌæɪd"),
        ("housework-aid", "hˈaʊswɜːkˌeɪd", "ˈhɛʉsˌwɐkˌæɪd", "ˈhɛʉsˌwɐˀkˌæɪd"),
        ("rhythm-and", "ɹˈɪðəmˌænd", "ˈɹɪðəmˌænd", "ˈɹɪðəmˌænd"),
        ("league-table", "lˈiːɡtˌeɪbəl", "ˈlɪiɡˌteːbl̩", "ˈlɪiɡˌteːbl̩"),
        ("antique-shop", "æntˈiːkʃˌɒp", "ænˈtɪikˌʃɑp", "ænˈtɪiˀkˌʃɑˀp"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
    # Guard: naïve-art / naive-art must NOT emit a spurious V->W coda variant in late19
    for w in ("naïve-art", "naive-art"):
        toks = tokenize_raw_uk_ipa("naɪˈiːvˌɑːt")
        lr = lift_word(RawLexiconRecord(w, "britfone", toks, (toks,), None), tables)
        c2 = compile_late19_early20(w, lr.ea_ir, tables, flags=lr.flags)
        assert c2.variants == (), f"{w} unexpected variants: {c2.variants!r}"


# ---------------------------------------------------------------------------
# P32-H2: Multi-hyphen medial lexical -ing heads preserve [ɪŋ] & coda glottaling
# ---------------------------------------------------------------------------
def test_p32_h2_medial_lexical_ing_heads_and_participle_guards(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("x-wing-fighter", "ˈɛkswɪŋfˌaɪtə", "ˈɛksˌwɪŋˌfɒɪtə", "ˈɛˀksˌwɪŋˌfɒɪʔə"),
        ("o-ring-seal", "ˈəʊɹɪŋsˌiːl", "ˈʊuˌɹɪŋˌsɪil", "ˈʊuˌɹɪŋˌsɪil"),
        ("key-ring-holder", "kˈiːɹɪŋhˌəʊldə", "ˈkɪiˌɹɪŋˌhʌʊdə", "ˈkɪiˌɹɪŋˌhʌʊdə"),
        ("right-wing-press", "ɹˈaɪtwɪŋpɹˌɛs", "ˈɹɒɪtˌwɪŋˌpɹɛs", "ˈɹɒɪʔˌwɪŋˌpɹɛs"),
        ("cat-ring-tone", "kˈætɹɪŋtˌəʊn", "ˈkætˌɹɪŋˌtʊun", "ˈkæʔˌɹɪŋˌtʊun"),
        ("left-wing-group", "lˈɛftwɪŋɡɹˌuːp", "ˈlɛftˌwɪŋˌɡɹʉːp", "ˈlɛftˌwɪŋˌɡɹʉːˀp"),
        ("g-string-bikini", "dʒˈiːstɹɪŋbɪkˌiːni", "ˈdʒɪiˌstɹɪŋbəˌkɪinə", "ˈdʒɪiˌstɹɪŋbəˌkɪinə"),
        # Positive guard: lexical medial -wing- + participial final -flying
        ("x-wing-flying", "ˈɛkswɪŋflˌaɪɪŋ", "ˈɛksˌwɪŋˌflɒɪən", "ˈɛˀksˌwɪŋˌflaːn"),
        # Positive guard: pre-primary medial -wing- also preserved
        ("x-wing-pilot", "ˌɛkswɪŋpˈaɪlət", "ˌɛksˌwɪŋˈpɒɪlət", "ˌɛˀksˌwɪŋˈpɒɪləʔ"),
    ]
    for src in ("britfone", "ipa_dict_en_uk"):
        for word, uk, exp_e19, exp_l19 in cases:
            toks = tokenize_raw_uk_ipa(uk)
            rec = RawLexiconRecord(word, src, toks, (toks,), None)
            lr = lift_word(rec, tables)
            c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
            c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
            assert c1.primary == exp_e19, f"{word} ({src}) e19: {c1.primary!r} != {exp_e19!r}"
            assert c2.primary == exp_l19, f"{word} ({src}) l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P32-M1: X+vowel (/ɛks/) and Y+vowel (/waɪ/) initialisms across hyphens
# ---------------------------------------------------------------------------
def test_p32_m1_x_and_y_vowel_initialisms(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("cat-xy", "kˈætˌɛkswaɪ", "ˈkætˌɛkswɒɪ", "ˈkæʔˌɛˀkswɒɪ"),
        ("non-xy", "nˌɒnˌɛksˈwaɪ", "ˌnɑnˌɛksˈwɒɪ", "ˌnɑnˌɛˀksˈwɒɪ"),
        ("cat-xo", "kˈætˌɛksəʊ", "ˈkætˌɛksʊu", "ˈkæʔˌɛˀksʊu"),
        ("cat-xa", "kˈætˌɛkseɪ", "ˈkætˌɛkseː", "ˈkæʔˌɛˀkseː"),
        ("cat-xi", "kˈætˌɛksaɪ", "ˈkætˌɛksɒɪ", "ˈkæʔˌɛˀksɒɪ"),
        ("cat-xe", "kˈætˌɛksiː", "ˈkætˌɛksɪi", "ˈkæʔˌɛˀksɪi"),
        ("cat-xu", "kˈætˌɛksjuː", "ˈkætˌɛksʉː", "ˈkæʔˌɛˀksʉː"),
        ("cat-ya", "kˈætwˌaɪeɪ", "ˈkætˌwɒɪeː", "ˈkæʔˌwɒɪeː"),
        ("back-ya", "bˈækwˌaɪeɪ", "ˈbækˌwɒɪeː", "ˈbæˀkˌwɒɪeː"),
        ("post-ya", "pˈəʊstwˌaɪeɪ", "ˈpʊustˌwɒɪeː", "ˈpʊustˌwɒɪeː"),
        ("cat-yo", "kˈætwˌaɪəʊ", "ˈkætˌwɒɪʊu", "ˈkæʔˌwɒɪʊu"),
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
# P32-M2: Preserve secondary stress on monosyllabic hyphenated -o heads
# ---------------------------------------------------------------------------
def test_p32_m2_monosyllabic_hyphenated_o_heads_keep_secondary_stress(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("cat-ro", "kˈætɹˌəʊ", "ˈkætˌɹʊu", "ˈkæʔˌɹʊu"),
        ("back-lo", "bˈæklˌəʊ", "ˈbækˌlʊu", "ˈbæˀkˌlʊu"),
        ("pop-lo", "pˈɒplˌəʊ", "ˈpɑpˌlʊu", "ˈpɑˀpˌlʊu"),
        ("yes-no", "jˈɛsnˌəʊ", "ˈjɪsˌnʊu", "ˈjɪsˌnʊu"),
        ("no-go", "nˈəʊɡˌəʊ", "ˈnʊuˌɡʊu", "ˈnʊuˌɡʊu"),
        ("so-so", "sˈəʊsˌəʊ", "ˈsʊuˌsʊu", "ˈsʊuˌsʊu"),
        ("say-so", "sˈeɪsˌəʊ", "ˈsæɪˌsʊu", "ˈsæɪˌsʊu"),
        ("semi-pro", "sˈɛmipɹˌəʊ", "ˈsɛməˌpɹʊu", "ˈsɛməˌpɹʊu"),
        ("non-pro", "nˈɒnpɹˌəʊ", "ˈnɑnˌpɹʊu", "ˈnɑnˌpɹʊu"),
        ("touch-and-go", "tˈʌtʃəndɡˌəʊ", "ˈtʌtʃəndˌɡʊu", "ˈtʌtʃəndˌɡʊu"),
        ("to-and-fro", "tˈuːəndfɹˌəʊ", "ˈtʉːəndˌfɹʊu", "ˈtɜːndˌfɹʊu"),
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
# P32-M3: Localized going(s) smoothing & medial "ings-" alveolar reduction
# ---------------------------------------------------------------------------
def test_p32_m3_localized_going_smoothing_and_medial_ings(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    going_cases = [
        ("boa-going", "bˌəʊəɡˈəʊɪŋ", "ˌbɜːˈɡɔːn", "ˌbɜːˈɡɜːn"),
        ("noah-going", "nˌəʊəɡˈəʊɪŋ", "ˌnɜːˈɡɔːn", "ˌnɜːˈɡɜːn"),
        ("going-over", "ɡˈəʊɪŋˌəʊvə", "ˈɡɔːnˌʊuvə", "ˈɡɜːnˌʊuvə"),
        ("going-concern", "ɡˈəʊɪŋkənsˈɜːn", "ˌɡɔːnkənˈsɜːn", "ˌɡɜːnkənˈsɜːn"),
        ("goings-on", "ɡˈəʊɪŋzˌɒn", "ˈɡɔːnzˌɑn", "ˈɡɜːnzˌɑn"),
    ]
    for word, uk, exp_l19, exp_er_var in going_cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
        assert exp_er_var in c2.variants, (
            f"{word} missing [ɜː] variant {exp_er_var!r}: {c2.variants}"
        )

    ings_cases = [
        ("goings-on", "ɡˈəʊɪŋzˌɒn", "ˈɡʊuənzˌɑn", "ˈɡɔːnzˌɑn"),
        ("savings-bank", "sˈeɪvɪŋzbˌæŋk", "ˈseːwənzˌbæŋk", "ˈseːvənzˌbæŋk"),
        ("earnings-call", "ˈɜːnɪŋzkˌɔːl", "ˈɜːnənzˌkɔːl", "ˈɜːnənzˌkɔːl"),
        ("buildings-act", "bˈɪldɪŋzˌækt", "ˈbɪldənzˌækt", "ˈbɪldənzˌæˀkt"),
    ]
    for word, uk, exp_e19, exp_l19 in ings_cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P32-L1: Protect -ski(s) compounds while neutralizing RP-tensed unstressed -i
# ---------------------------------------------------------------------------
def test_p32_l1_skis_compounds_and_unstressed_final_i(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("water-skis", "wˈɔːtəskiːz", "ˈwɔːtəskɪiz", "ˈwɔːʔəskɪiz"),
        ("jet-skis", "dʒˈɛtskiːz", "ˈdʒɛtskɪiz", "ˈdʒɛʔskɪiz"),
        ("waterskis", "wˈɔːtəskiːz", "ˈwɔːtəskɪiz", "ˈwɔːʔəskɪiz"),
        ("snow-skis", "snˈəʊskiːz", "ˈsnʌʊskɪiz", "ˈsnʌʊskɪiz"),
        ("water-ski", "wˈɔːtəskiː", "ˈwɔːtəskɪi", "ˈwɔːʔəskɪi"),
        ("kiwi", "kˈiːwiː", "ˈkɪiwə", "ˈkɪiwə"),
        ("taxi", "tˈæksiː", "ˈtæksə", "ˈtæˀksə"),
        ("taxis", "tˈæksiːz", "ˈtæksəz", "ˈtæˀksəz"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "ipa_dict_en_uk", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"


# ---------------------------------------------------------------------------
# P32-L2: Yiddish/German SH+C and PF loanword onsets across hyphens
# ---------------------------------------------------------------------------
def test_p32_l2_sh_cluster_and_pf_loanword_onsets_across_hyphens(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, _records = env
    cases = [
        ("anti-schwa", "ˌæntɪʃwˈɑː", "ˌæntəˈʃwaː", "ˌæntəˈʃwaː"),
        ("non-shtick", "nˌɒnʃtˈɪk", "ˌnɑnˈʃtɪk", "ˌnɑnˈʃtɪˀk"),
        ("anti-schmuck", "ˌæntɪʃmˈʌk", "ˌæntəˈʃmʌk", "ˌæntəˈʃmʌˀk"),
        ("anti-pfennig", "ˌæntɪpfˈɛnɪɡ", "ˌæntəˈpfɛnəɡ", "ˌæntəˈpfɛnəɡ"),
        ("non-kvetch", "nˌɒnkvˈɛtʃ", "ˌnɑnˈkwɛtʃ", "ˌnɑnˈkvɛtʃ"),
    ]
    for word, uk, exp_e19, exp_l19 in cases:
        toks = tokenize_raw_uk_ipa(uk)
        rec = RawLexiconRecord(word, "britfone", toks, (toks,), None)
        lr = lift_word(rec, tables)
        c1 = compile_early19(word, lr.ea_ir, tables, flags=lr.flags)
        c2 = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert c1.primary == exp_e19, f"{word} e19: {c1.primary!r} != {exp_e19!r}"
        assert c2.primary == exp_l19, f"{word} l19: {c2.primary!r} != {exp_l19!r}"
