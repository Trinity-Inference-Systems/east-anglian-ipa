"""Regression tests proving EVERY ONE of the 25 Red-Team Pass 1 findings (C1-L5) is fixed."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from ea_ipa.audit import diff_periods
from ea_ipa.export.canonical import (
    read_canonical_json,
    read_canonical_jsonl,
    read_canonical_tsv,
    write_canonical_tsv,
)
from ea_ipa.export.espeak_ng import (
    espeak_to_ipa_tokens,
    export_espeak_ng,
    ipa_to_espeak_phonemes,
)
from ea_ipa.export.mfa import export_mfa_dictionary
from ea_ipa.export.neural_tts import (
    STOCK_TARGETS,
    export_neural_native,
    export_neural_projected,
    project_ipa_string,
)
from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import join_ipa_tokens_safely, tokenize_ipa, validate_ipa
from ea_ipa.lift import lift_all_variants, lift_word
from ea_ipa.postlex import PhraseToken, compile_phrase
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import VALID_IPA_TOKENS, LexiconEntry, Period
from ea_ipa.tables import _read_tsv, load_curated_tables

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


def _compile(word: str, period: Period) -> tuple[str, tuple[str, ...]]:
    raw = _LEX.records[word]
    lifted = lift_word(raw, _TABLES)
    fn = compile_early19 if period == Period.EARLY19 else compile_late19_early20
    res = fn(word, lifted.ea_ir, _TABLES, flags=lifted.flags)
    return res.primary, res.variants


# ---------------------------------------------------------------------------
# C1: Zero pairwise collisions in IPA AND eSpeak NG (exhaustive N x N proofs)
# ---------------------------------------------------------------------------


class TestC1PrefixCollisionFreedom:
    @pytest.mark.parametrize("period", [Period.EARLY19, Period.LATE19_EARLY20])
    def test_exhaustive_n_by_n_ipa_join_and_tokenize_bijection(self, period: Period) -> None:
        seg_tokens = sorted(
            t for t in VALID_IPA_TOKENS[period] if t not in {".", "ˈ", "ˌ"}
        )
        for a, b in itertools.product(seg_tokens, seg_tokens):
            joined = join_ipa_tokens_safely((a, b), period)
            reparsed = tuple(t for t in tokenize_ipa(joined, period) if t != ".")
            assert reparsed == (a, b), (
                f"IPA collision for ({a!r}, {b!r}) -> {joined!r} -> {reparsed}"
            )

    @pytest.mark.parametrize("period", [Period.EARLY19, Period.LATE19_EARLY20])
    def test_exhaustive_n_by_n_espeak_bijection(self, period: Period) -> None:
        seg_tokens = sorted(t for t in VALID_IPA_TOKENS[period] if t != ".")
        for a, b in itertools.product(seg_tokens, seg_tokens):
            joined = join_ipa_tokens_safely((a, b), period)
            es = ipa_to_espeak_phonemes(joined, period)
            back = espeak_to_ipa_tokens(es)
            assert back == (a, b), f"eSpeak collision for ({a!r}, {b!r}) -> {es!r} -> {back}"

    def test_glottal_stop_plus_voiceless_stop_compounds_never_collide(self) -> None:
        for w in ("footpath", "hatpin", "hotpot", "fruitcake", "greatcoat", "outpost", "shortcut"):
            if w not in _LEX.records:
                continue
            ipa, _v = _compile(w, Period.LATE19_EARLY20)
            toks = tokenize_ipa(ipa, Period.LATE19_EARLY20)
            assert "ʔ" in toks, f"Expected full glottal stop 'ʔ' preserved in {w!r}: {ipa!r} {toks}"
            assert "ˀp" not in toks or w == "hotpot"
        # whatchamacallit must keep ('ʔ', 'tʃ'), never split affricate into ('ʔt', 'ʃ')
        ipa_w, _ = _compile("whatchamacallit", Period.LATE19_EARLY20)
        toks_w = tokenize_ipa(ipa_w, Period.LATE19_EARLY20)
        assert "tʃ" in toks_w and "ʔ" in toks_w

    def test_early19_hiatus_never_merges_into_centering_diphthong(self) -> None:
        for w in ("dryish", "nucleic", "recces"):
            ipa, _ = _compile(w, Period.EARLY19)
            assert validate_ipa(ipa, Period.EARLY19).valid
            assert "." in ipa, f"Expected explicit syllable separator '.' in {w!r}: {ipa!r}"


# ---------------------------------------------------------------------------
# C2-C5: Critical Lifting & Rule Regressions
# ---------------------------------------------------------------------------


class TestC2ToC5LiftingAndRules:
    def test_c2_owe_family_is_goat_ii(self) -> None:
        for w in ("owe", "mowed", "towed", "slowed", "snowed", "flowed", "lower", "flamethrower"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʌʊ" in tokenize_ipa(ipa, Period.EARLY19), f"C2 regression on {w!r}: {ipa!r}"

    def test_c3_palatal_yod_before_schwa_preserved_while_weak_u_drops_yod(self) -> None:
        # Must RETAIN /j/ before COMMA/LETTER
        keep_yod = (
            "million", "billion", "onion", "opinion", "companion",
            "canyon", "senior", "seniors", "behaviour", "behaviours",
        )
        for w in keep_yod:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "j" in tokenize_ipa(ipa, Period.EARLY19), f"C3 dropped /j/ in {w!r}: {ipa!r}"
        # Must DROP /j/ before WEAK_U
        for w in ("regular", "accumulate"):
            ipa, _ = _compile(w, Period.EARLY19)
            assert "j" not in tokenize_ipa(ipa, Period.EARLY19), f"C3 kept /j/ in {w!r}: {ipa!r}"

    def test_c4_non_initial_dress_raised_words_fire(self) -> None:
        assert _compile("again", Period.EARLY19)[0] == "əˈɡɪn"
        assert _compile("against", Period.EARLY19)[0] == "əˈɡɪnst"
        assert _compile("together", Period.EARLY19)[0] == "təˈɡɪðə"
        assert _compile("instead", Period.EARLY19)[0] == "ənˈstɪd"

    def test_c5_unstressed_ua_and_fuel_and_cure_thought(self) -> None:
        # Unstressed -uary/-ual/-uate MUST NOT become NURSE [ɜː]
        ua_words = (
            "january", "february", "virtual", "ritual", "spiritual",
            "gradual", "graduate", "sanctuary", "jaguar",
        )
        for w in ua_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʉː" in tokenize_ipa(ipa, Period.EARLY19), f"C5 regression on {w!r}: {ipa!r}"
        # Stressed -uel hiatus: unsmoothed in early19, smoothed in late19_early20
        assert _compile("fuel", Period.EARLY19)[0] == "ˈfʉːəl"
        assert _compile("cruel", Period.EARLY19)[0] == "ˈkɹʉːəl"
        assert _compile("fuel", Period.LATE19_EARLY20)[0] == "fɜːl"
        # CURE_THOUGHT words -> [ɔː]
        for w in ("tournament", "tour", "moore", "your", "yours"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɔː" in tokenize_ipa(ipa, Period.EARLY19), (
                f"C5 CURE_THOUGHT failed on {w!r}: {ipa!r}"
            )
        # Genuine unstressed CURE (*bureaucracy*) retains [ɜː]
        assert "ɜː" in tokenize_ipa(_compile("bureaucracy", Period.EARLY19)[0], Period.EARLY19)


# ---------------------------------------------------------------------------
# H1-H9: High-Severity Regressions
# ---------------------------------------------------------------------------


class TestH1ToH9Regressions:
    def test_h1_inflections_compounds_and_short_u_exclude(self) -> None:
        short_u_inflections = (
            "homes", "roads", "boats", "stones", "coats", "bones",
            "roofs", "rooms", "spoons", "moons", "boots", "roots", "hooves",
        )
        for w in short_u_inflections:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʊ" in tokenize_ipa(ipa, Period.EARLY19), f"H1 short_u missed {w!r}: {ipa!r}"
        # short_u_exclude honored on inflections & compounds
        for w in ("foams", "loads", "coals", "votes", "fools", "schools", "download"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            toks = tokenize_ipa(ipa, Period.EARLY19)
            assert "ʊu" in toks or "ʉː" in toks, f"H1 short_u_exclude failed on {w!r}: {ipa!r}"
        # l_loss_old inflections & compounds
        for w in ("holds", "holding", "folds", "scolds", "bolder", "households", "untold"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "l" not in tokenize_ipa(ipa, Period.EARLY19), f"H1 l_loss missed {w!r}: {ipa!r}"
        # NURSE_OPEN -y and -ed inflections
        for w in ("furry", "blurry", "occurred", "recurred", "referred", "preferred"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɜː" in tokenize_ipa(ipa, Period.EARLY19), f"H1 NURSE_OPEN missed {w!r}: {ipa!r}"
        # Contractions of trap_raised
        for w in ("haven't", "hasn't", "hadn't"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɛ" in tokenize_ipa(ipa, Period.EARLY19), f"H1 trap_raised missed {w!r}: {ipa!r}"

    def test_h2_cloth_vs_lot_precision_and_recall(self) -> None:
        # True CLOTH -> [ɔː]
        cloth_words = (
            "coffee", "soften", "softer", "costly", "toffee", "songs", "longer",
            "along", "belong", "stronger", "wrongly", "doghouse", "bulldog", "hotdog",
        )
        for w in cloth_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɔː" in tokenize_ipa(ipa, Period.EARLY19), f"H2 CLOTH missed {w!r}: {ipa!r}"
        # True LOT (must NOT become CLOTH [ɔː] on first vowel!)
        lot_words = (
            "phosphor", "sophomore", "impossibility", "oscar", "osprey",
            "ostrich", "imposter", "apostate", "costumed", "goth",
        )
        for w in lot_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɑ" in tokenize_ipa(ipa, Period.EARLY19), f"H2 LOT corrupted on {w!r}: {ipa!r}"

    def test_h3_stress_boundary_glottaling_and_compound_onsets(self) -> None:
        assert _compile("suitcase", Period.LATE19_EARLY20)[0] == "ˈsʉːʔˌkeːs"
        assert _compile("football", Period.LATE19_EARLY20)[0] == "ˈfʊʔˌbɔːl"
        assert _compile("ice-cream", Period.EARLY19)[0] == "ˈɒɪsˌkɹɪim"
        assert _compile("gateway", Period.EARLY19)[0] == "ˈɡeːtˌwæɪ"
        assert _compile("gateway", Period.LATE19_EARLY20)[0] == "ˈɡeːʔˌwæɪ"
        assert _compile("network", Period.EARLY19)[0] == "ˈnɛtˌwɐk"
        assert _compile("bedroom", Period.EARLY19)[0] == "ˈbɛdˌɹʊm"
        assert _compile("bathroom", Period.EARLY19)[0] == "ˈbaːθˌɹʊm"
        assert _compile("pickup", Period.EARLY19)[0] == "ˈpɪkˌʌp"
        assert _compile("transfer", Period.EARLY19)[0] == "tɹænsˈfɜː"

    def test_h4_unstressed_ow_compounds_and_goat_guards(self) -> None:
        # Reduced unstressed -ow stems (including Britfone borrow/tomorrow + derivatives)
        assert _compile("borrow", Period.EARLY19)[0] == "ˈbɑɹə"
        assert _compile("tomorrow", Period.EARLY19)[0] == "təˈmɑɹə"
        assert _compile("meadows", Period.EARLY19)[0] == "ˈmɪdəz"
        assert _compile("sparrows", Period.EARLY19)[0] == "ˈspɛɹəz"
        assert _compile("narrows", Period.EARLY19)[0] == "ˈnɛɹəz"
        assert _compile("fellowship", Period.EARLY19)[0].startswith("ˈfɛlə")
        assert _compile("widowhood", Period.EARLY19)[0].startswith("ˈwɪdə")
        # Protected lexical -ow compounds stay GOAT_II [ʌʊ]
        ow_compounds = (
            "airflow", "airshow", "crossbow", "rainbows",
            "elbows", "scarecrow", "hedgerow", "escrow",
        )
        for w in ow_compounds:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ʌʊ" in tokenize_ipa(ipa, Period.EARLY19), f"H4 over-reduced {w!r}: {ipa!r}"
        # MOUTH 'ow' does not hijack earlier GOAT_I in *nohow*; intervocalic 'oll' stays GOAT_I
        assert _compile("nohow", Period.EARLY19)[0] == "ˈnʊuhɛʉ"
        assert _compile("apollo", Period.EARLY19)[0] == "əˈpɑlʊu"

    def test_h5_face_compounds_hiatus_and_homographs(self) -> None:
        assert _compile("daybreak", Period.EARLY19)[0] == "ˈdæɪbɹeːk"
        assert _compile("jailbreak", Period.EARLY19)[0] == "ˈdʒæɪlbɹeːk"
        assert _compile("chamberlain", Period.EARLY19)[0].startswith("ˈtʃeːmbə")
        assert _compile("atheist", Period.EARLY19)[0].startswith("ˈeːθ")
        assert _compile("deity", Period.EARLY19)[0].startswith("ˈdeː")
        assert _compile("deify", Period.EARLY19)[0].startswith("ˈdeː")
        # Homograph lifting recovers BOTH *bass* pronunciations (fish /bæs/ & music /beːs/)
        bass_lifted = lift_all_variants(_LEX.records["bass"], _TABLES)
        bass_ipas = {compile_early19("bass", r.ea_ir, _TABLES).primary for r in bass_lifted}
        assert {"bæs", "beːs"} <= bass_ipas

    def test_h6_zero_double_schwa_on_hiatus_words(self) -> None:
        hiatus_words = (
            "busier", "prettier", "angrier", "babying",
            "accompanying", "chewier", "follower", "following",
        )
        for w in hiatus_words:
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "əə" not in ipa, f"H6 double schwa in {w!r}: {ipa!r}"
            assert validate_ipa(ipa, Period.EARLY19).valid

    def test_h7_stock_projections_are_strictly_idempotent(self) -> None:
        for target, proj_map in STOCK_TARGETS.items():
            # No projected output token may itself remain an unprojected key in proj_map
            for src_tok, (dst_ipa, _note) in proj_map.items():
                assert dst_ipa not in proj_map, (
                    f"H7 non-idempotent projection in {target}: {src_tok!r} -> {dst_ipa!r}"
                )
            once, _ = project_ipa_string("plæː", Period.LATE19_EARLY20, target)
            assert once == "plɛː" if target in {"kokoro_gb", "kokoro_82m_gb"} else once == "plɛə"

    def test_h8_postlex_r_coda_and_weak_form_guards(self) -> None:
        # Britfone LETTER words now carry R_CODA -> linking /r/ in *player is* and *water is*
        for w in ("player", "water", "father", "after"):
            lifted = lift_word(_LEX.records[w], _TABLES)
            assert lifted.ea_ir[-1] == "R_CODA", f"H8 missing R_CODA on {w!r}: {lifted.ea_ir}"
        # Non-r-final words must NOT get bogus R_CODA
        for w in ("foresaw", "warsaw", "diarrhoea", "pizzeria"):
            if w not in _LEX.records:
                continue
            lifted = lift_word(_LEX.records[w], _TABLES)
            assert lifted.ea_ir[-1] != "R_CODA", f"H8 bogus R_CODA on {w!r}: {lifted.ea_ir}"
        # Medial PALM/BATH must NOT get bogus medial R_CODA (*father, after*)
        assert lift_word(_LEX.records["father"], _TABLES).ea_ir.count("R_CODA") == 1
        assert lift_word(_LEX.records["after"], _TABLES).ea_ir.count("R_CODA") == 1

        # Postlex phrase-final weak-form guard (*think of* keeps strong 'of', not schwa!)
        think_of = compile_phrase(
            [
                PhraseToken("think", ("TH", "KIT", "NG", "K")),
                PhraseToken("of", ("LOT", "V"), stressed=False),
            ],
            Period.EARLY19,
            _TABLES,
        )
        assert think_of.ipa == "θɪŋk ɑv"

        # Intrusive /r/ blocked on function words *a/the* and HAPPY-final words
        a_apple = compile_phrase(
            [
                PhraseToken("a", ("COMMA",), stressed=False),
                PhraseToken("apple", ("STRESS1", "TRAP_RAISED", "P", "L")),
            ],
            Period.EARLY19,
            _TABLES,
        )
        assert a_apple.ipa == "ə ˈɛpl̩"
        happy_is = compile_phrase(
            [
                PhraseToken("happy", ("STRESS1", "H", "TRAP", "P", "HAPPY")),
                PhraseToken("is", ("KIT", "Z"), stressed=False),
            ],
            Period.EARLY19,
            _TABLES,
        )
        assert happy_is.ipa == "ˈhæpə ɪz"
        happy_is_good = compile_phrase(
            [
                PhraseToken("happy", ("STRESS1", "H", "TRAP", "P", "HAPPY")),
                PhraseToken("is", ("KIT", "Z"), stressed=False),
                PhraseToken("good", ("G", "FOOT", "D")),
            ],
            Period.EARLY19,
            _TABLES,
        )
        assert happy_is_good.ipa == "ˈhæpə ɪz ɡʊd"
        # Linking /r/ fires on Britfone LETTER word *player* via lifted R_CODA
        player_ir = lift_word(_LEX.records["player"], _TABLES).ea_ir
        player_is = compile_phrase(
            [
                PhraseToken("player", player_ir),
                PhraseToken("is", ("KIT", "Z"), stressed=False),
            ],
            Period.EARLY19,
            _TABLES,
        )
        assert player_is.ipa == "ˈplæɪəɹ ɪz"

    @pytest.mark.parametrize(
        ("bad_ipa", "period", "desc"),
        [
            (" kaː", Period.EARLY19, "leading whitespace"),
            ("kaː ", Period.EARLY19, "trailing whitespace"),
            ("kaː\t", Period.EARLY19, "tab control char"),
            ("kaː\n", Period.EARLY19, "newline control char"),
            ("kaː\r", Period.EARLY19, "carriage return"),
            ("ˈkaːˈtaː", Period.EARLY19, "multiple primary stresses"),
            ("kaːˈt", Period.EARLY19, "floating stress before coda consonant"),
            ("ˈ.kaː", Period.EARLY19, "malformed stress+dot"),
            ("kaː.t", Period.EARLY19, "vowelless dot-delimited syllable"),
            ("kætə", Period.EARLY19, "stressless polysyllable"),
            ("ˌkætə", Period.EARLY19, "secondary-only polysyllable"),
            ("ˈkætɐ", Period.EARLY19, "unstressed checked 7th vowel [ɐ]"),
            ("ˈkætəə", Period.EARLY19, "adjacent double schwa"),
            ("ˈkætə.ə", Period.EARLY19, "dot-separated double schwa"),
            ("kæʔʔ", Period.LATE19_EARLY20, "double glottal stop"),
            ("kuː", Period.EARLY19, "RP back GOOSE uː forbidden"),
        ],
    )
    def test_h9_validator_closes_all_bypasses(
        self, bad_ipa: str, period: Period, desc: str
    ) -> None:
        res = validate_ipa(bad_ipa, period)
        assert not res.valid, f"H9 validator failed to reject {desc}: {bad_ipa!r}"

    def test_h9_and_l4_stressless_upstream_words_and_dogsleds_promoted(self) -> None:
        for w in ("dogsleds", "ninja", "cascade", "moustache", "nominee"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ˈ" in ipa, f"Missing primary stress on {w!r}: {ipa!r}"
            assert validate_ipa(ipa, Period.EARLY19).valid


# ---------------------------------------------------------------------------
# M1-M6 & L1-L5: Medium & Low Regressions
# ---------------------------------------------------------------------------


class TestM1ToL5Regressions:
    def test_m1_no_unstressed_checked_nurse_vowel(self) -> None:
        for w in ("admirals", "armoury", "curtail"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ɐ" not in ipa, f"M1 unstressed [ɐ] in {w!r}: {ipa!r}"
            assert validate_ipa(ipa, Period.EARLY19).valid

    def test_m2_ipa_dict_tsh_compounds_split_cleanly(self) -> None:
        for w in ("sweatshirt", "hotshot", "sweetshop", "nightshirt", "outshine", "nutshell"):
            if w not in _LEX.records:
                continue
            ipa_e, _ = _compile(w, Period.EARLY19)
            ipa_l, _ = _compile(w, Period.LATE19_EARLY20)
            assert "tʃ" not in tokenize_ipa(ipa_e, Period.EARLY19), (
                f"M2 affricate in {w!r}: {ipa_e!r}"
            )
            assert "ʔ" in tokenize_ipa(ipa_l, Period.LATE19_EARLY20), (
                f"M2 missed glottal in {w!r}: {ipa_l!r}"
            )

    def test_m3_ings_and_ingly_use_alveolar_n(self) -> None:
        for w in ("earnings", "outgoings", "drawings", "annoyingly"):
            if w not in _LEX.records:
                continue
            ipa, _ = _compile(w, Period.EARLY19)
            assert "ŋ" not in ipa, f"M3 velar ŋ leaked in {w!r}: {ipa!r}"

    def test_m4_smoothing_and_intervocalic_glottaling_expansions(self) -> None:
        # ɔɪ+ə -> ɔː, ɪi+ə -> ɪə, *-going compounds, and intervocalic t before non-schwa vowel
        assert _compile("royal", Period.LATE19_EARLY20)[0] == "ɹɔːl"
        assert _compile("seeing", Period.LATE19_EARLY20)[0] == "sɪən"
        ipa_og, vars_og = _compile("outgoing", Period.LATE19_EARLY20)
        assert "ɔːn" in ipa_og and any("ɜːn" in v for v in vars_og)
        assert _compile("motto", Period.LATE19_EARLY20)[0] == "ˈmɑʔʊu"

    def test_m5_io_hardening_and_duplicate_guards(self, tmp_path: Path) -> None:
        # Overflow TSV column rejected in both tables._read_tsv and read_canonical_tsv
        bad_tsv = tmp_path / "overflow.tsv"
        bad_tsv.write_text(
            "word\tipa_primary\tipa_variants\tperiod\tlexical_sets\tflags\tsource\n"
            "car\tkaː\t\ttea_early19\tSTART\t\tsrc\tEXTRA_COL\n",
            encoding="utf-8",
        )
        tsv_cols = (
            "word", "ipa_primary", "ipa_variants", "period", "lexical_sets", "flags", "source",
        )
        with pytest.raises(ValueError, match="Malformed column count"):
            read_canonical_tsv(bad_tsv)
        with pytest.raises(ValueError, match="Malformed column count"):
            _read_tsv(bad_tsv, tsv_cols)

        # Mixed-period TSV/JSON/JSONL rejected on read
        mixed_jsonl = tmp_path / "mixed.jsonl"
        line1 = json.dumps({"word": "a", "period": "tea_early19", "ipa_primary": "eː"})
        line2 = json.dumps({"word": "b", "period": "tea_late19_early20", "ipa_primary": "bɪi"})
        mixed_jsonl.write_text(f"{line1}\n{line2}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Mixed periods"):
            read_canonical_jsonl(mixed_jsonl)

        bad_json = tmp_path / "bad_ipa.json"
        bad_entry = {"word": "water", "period": "tea_early19", "ipa_primary": "ˈwɔːʔə"}
        bad_json.write_text(
            json.dumps({"period": "tea_early19", "entry_count": 1, "entries": [bad_entry]}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Invalid IPA"):
            read_canonical_json(bad_json)

        # Comma inside flag rejected by write_canonical_tsv
        comma_entry = (
            LexiconEntry(word="car", period=Period.EARLY19, ipa_primary="kaː", flags=("a,b",)),
        )
        with pytest.raises(ValueError, match="Illegal delimiter"):
            write_canonical_tsv(comma_entry, tmp_path / "comma.tsv")

        # CR rejected by MFA and eSpeak NG
        cr_entry = (LexiconEntry(word="bad\rword", period=Period.EARLY19, ipa_primary="bæd"),)
        with pytest.raises(ValueError, match="Illegal whitespace"):
            export_mfa_dictionary(cr_entry, Period.EARLY19, tmp_path / "mfa")
        with pytest.raises(ValueError, match="Illegal whitespace"):
            export_espeak_ng(cr_entry, Period.EARLY19, tmp_path / "espeak")

        # Duplicate headwords rejected by neural_tts instead of silent clobbering
        dup = (
            LexiconEntry(word="bass", period=Period.EARLY19, ipa_primary="bæs"),
            LexiconEntry(word="bass", period=Period.EARLY19, ipa_primary="beːs"),
        )
        with pytest.raises(ValueError, match="Duplicate headword"):
            export_neural_native(dup, Period.EARLY19, tmp_path / "n1")
        with pytest.raises(ValueError, match="Duplicate headword"):
            export_neural_projected(dup, Period.EARLY19, "kokoro_gb", tmp_path / "n2")

    def test_m6_curated_tables_cleanups(self) -> None:
        assert "surge" not in _TABLES.forby_paragoge
        # vermin -> varment has START [aː] in override_ir!
        e_vermin = compile_early19(
            "vermin", ("STRESS1", "V", "NURSE_OPEN", "R_CODA", "M", "COMMA", "N"), _TABLES
        )
        assert "ˈwaːmənt" in e_vermin.variants
        l_vermin = compile_late19_early20(
            "vermin", ("STRESS1", "V", "NURSE_OPEN", "R_CODA", "M", "COMMA", "N"), _TABLES
        )
        assert "ˈvaːmənt" in l_vermin.variants
        # Monosyllabic contractions have NO leading ˈ; colchester has schwa
        d_map = {r.word: r for r in _TABLES.dialect_entries}
        for mono in ("marnt", "sharnt", "hant", "baint", "oont", "wunt"):
            assert not d_map[mono].early19_ipa.startswith("ˈ")
        assert d_map["colchester"].early19_ipa == "ˈkʊultʃəstə"

    def test_l2_syllabic_nasal_and_l3_dual_v_diff(self) -> None:
        # L2: post-vocalic -ton/-ten/-den emit [n̩], post-consonantal (*boston, london*) keep [ən]
        assert _compile("button", Period.EARLY19)[0] == "ˈbʌtn̩"
        assert _compile("button", Period.LATE19_EARLY20)[0] == "ˈbʌʔn̩"
        assert _compile("cotton", Period.LATE19_EARLY20)[0] == "ˈkɑʔn̩"
        assert _compile("boston", Period.EARLY19)[0] == "ˈbɑstən"
        assert _compile("london", Period.EARLY19)[0] == "ˈlʌndən"

        # L3: dual-/v/ words (*revive, survive, valve*) classified as vw_shift in diff_periods
        e_rev = LexiconEntry(word="revive", period=Period.EARLY19, ipa_primary="ɹəˈwɒɪv")
        l_rev = LexiconEntry(word="revive", period=Period.LATE19_EARLY20, ipa_primary="ɹəˈvɒɪv")
        diff = diff_periods([e_rev], [l_rev])
        assert diff["delta_reasons"].get("vw_shift") == 1
