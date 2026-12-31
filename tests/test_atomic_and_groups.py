"""Stage 4 Tests: Smallest atomic inputs/outputs, Wells lexical-set groups (LSA), & edge cases."""

from __future__ import annotations

import pytest

from ea_ipa.ingest import load_base_lexicon
from ea_ipa.ipa_validate import tokenize_ipa, validate_ipa
from ea_ipa.lift import lift_word
from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import EAIR_CONSONANTS, EAIR_FREE_VOWELS, EAIR_SHORT_VOWELS, Period
from ea_ipa.tables import CuratedTables, load_curated_tables

_TABLES = load_curated_tables()
_LEX = load_base_lexicon()


@pytest.fixture(scope="module")
def tables() -> CuratedTables:
    return _TABLES


class TestSmallestAtomicInputsOutputs:
    @pytest.mark.parametrize(
        ("word", "expected_early", "expected_late"),
        [
            # 1-phoneme atomic English words
            ("a", "eː", "eː"),
            ("i", "ɒɪ", "ɒɪ"),
            ("oh", "ʊu", "ʊu"),
            ("eye", "ɒɪ", "ɒɪ"),
            ("awe", "ɔː", "ɔː"),
            ("owe", "ʌʊ", "ʌʊ"),
            ("err", "ɜː", "ɜː"),
            ("oar", "ɔː", "ɔː"),
            # 2-phoneme CV and VC atomic English words
            ("go", "ɡʊu", "ɡʊu"),
            ("no", "nʊu", "nʊu"),
            ("so", "sʊu", "sʊu"),
            ("do", "dʉː", "dʉː"),
            ("be", "bɪi", "bɪi"),
            ("me", "mɪi", "mɪi"),
            ("he", "hɪi", "hɪi"),
            ("by", "bɒɪ", "bɒɪ"),
            ("at", "æt", "æʔ"),
            ("in", "ɪn", "ɪn"),
            ("on", "ɑn", "ɑn"),
            ("up", "ʌp", "ʌˀp"),
            ("it", "ɪt", "ɪʔ"),
            ("or", "ɔː", "ɔː"),
        ],
    )
    def test_one_and_two_phoneme_words(
        self, word: str, expected_early: str, expected_late: str, tables: CuratedTables
    ) -> None:
        raw = _LEX.records[word]
        lifted = lift_word(raw, tables)
        e = compile_early19(word, lifted.ea_ir, tables, flags=lifted.flags)
        la = compile_late19_early20(word, lifted.ea_ir, tables, flags=lifted.flags)
        assert e.primary == expected_early, f"{word} early: got {e.primary!r} from {lifted.ea_ir}"
        assert la.primary == expected_late, f"{word} late: got {la.primary!r} from {lifted.ea_ir}"

    def test_every_single_isolated_vowel_compiles(self, tables: CuratedTables) -> None:
        for v in sorted(EAIR_SHORT_VOWELS | EAIR_FREE_VOWELS):
            e = compile_early19(f"atom_{v.lower()}", (v,), tables)
            la = compile_late19_early20(f"atom_{v.lower()}", (v,), tables)
            assert validate_ipa(e.primary, Period.EARLY19).valid
            assert validate_ipa(la.primary, Period.LATE19_EARLY20).valid

    def test_every_consonant_cv_atom_compiles(self, tables: CuratedTables) -> None:
        for c in sorted(EAIR_CONSONANTS):
            if c in {"R_CODA", "L_OLD", "W_DROP", "NG_UNSTRESSED"}:
                continue
            e = compile_early19("cv", (c, "TRAP"), tables)
            la = compile_late19_early20("cv", (c, "TRAP"), tables)
            assert validate_ipa(e.primary, Period.EARLY19).valid
            assert validate_ipa(la.primary, Period.LATE19_EARLY20).valid

    @pytest.mark.parametrize(
        "edge_word",
        [
            "'d", "'ll", "'s", "'ve", "'em", "can't", "don't", "won't", "o'clock",
            "hm", "mm", "psst", "sh", "shh",
            "cliche", "fete", "masseuse", "croissant", "loch",
            "co-op", "x-ray", "ok", "uk", "bbc", "tv",
        ],
    )
    def test_edge_orthographies_and_clitics(
        self, edge_word: str, tables: CuratedTables
    ) -> None:
        if edge_word not in _LEX.records:
            pytest.skip(f"{edge_word!r} not in merged base lexicon")
        raw = _LEX.records[edge_word]
        lifted = lift_word(raw, tables)
        e = compile_early19(edge_word, lifted.ea_ir, tables, flags=lifted.flags)
        la = compile_late19_early20(edge_word, lifted.ea_ir, tables, flags=lifted.flags)
        req_nuc = "vowelless_interjection" not in lifted.flags
        assert validate_ipa(e.primary, Period.EARLY19, require_nucleus=req_nuc).valid
        assert validate_ipa(la.primary, Period.LATE19_EARLY20, require_nucleus=req_nuc).valid


class TestWellsLexicalSetGroupsLSA:
    """Systematic Lexical-Set Audit (LSA) across every Wells lexical set & TEA split."""

    @pytest.mark.parametrize(
        ("group_name", "words", "required_ipa_token", "period"),
        [
            ("KIT", ("kit", "bit", "sit", "ship", "milk"), "ɪ", Period.EARLY19),
            ("DRESS", ("dress", "bed", "red", "step", "neck"), "ɛ", Period.EARLY19),
            ("DRESS_RAISED", ("get", "yet", "yes", "head", "again"), "ɪ", Period.EARLY19),
            ("TRAP", ("trap", "cat", "bad", "hand", "land"), "æ", Period.EARLY19),
            ("TRAP_RAISED", ("catch", "have", "that", "apple", "radish"), "ɛ", Period.EARLY19),
            ("LOT_UNROUNDED", ("lot", "pot", "hot", "top", "box"), "ɑ", Period.EARLY19),
            ("CLOTH_LONG", ("dog", "off", "cloth", "cross", "frost"), "ɔː", Period.EARLY19),
            ("STRUT", ("strut", "cup", "sun", "mud", "duck"), "ʌ", Period.EARLY19),
            ("FOOT", ("foot", "good", "book", "put", "push"), "ʊ", Period.EARLY19),
            ("SHORT_U", ("home", "road", "boat", "stone", "roof", "spoon"), "ʊ", Period.EARLY19),
            (
                "NURSE_CHK_7TH",
                ("church", "first", "bird", "shirt", "dirt", "word"),
                "ɐ",
                Period.EARLY19,
            ),
            (
                "NURSE_OPEN",
                ("fur", "fern", "heard", "earth", "learn", "serve"),
                "ɜː",
                Period.EARLY19,
            ),
            ("START_FRONT", ("car", "far", "star", "barn", "farm"), "aː", Period.EARLY19),
            ("BATH_FRONT", ("bath", "path", "grass", "dance", "laugh"), "aː", Period.EARLY19),
            ("PALM_FRONT", ("palm", "calm", "father", "psalm"), "aː", Period.EARLY19),
            ("FLEECE_UPGLIDE", ("fleece", "sheep", "green", "tree", "seed"), "ɪi", Period.EARLY19),
            ("GOOSE_FRONTED", ("goose", "food", "blue", "shoe", "true"), "ʉː", Period.EARLY19),
            ("FACE_I_MONO", ("made", "daze", "face", "gate", "name", "late"), "eː", Period.EARLY19),
            (
                "FACE_II_DIPH",
                ("maid", "days", "rain", "tail", "sail", "eight"),
                "æɪ",
                Period.EARLY19,
            ),
            ("GOAT_I_HIGH", ("moan", "nose", "sole", "doe", "foam", "coal"), "ʊu", Period.EARLY19),
            (
                "GOAT_II_LOW",
                ("mown", "knows", "soul", "dough", "snow", "grow"),
                "ʌʊ",
                Period.EARLY19,
            ),
            ("PRICE_BACKED", ("price", "line", "mice", "light", "time"), "ɒɪ", Period.EARLY19),
            ("CHOICE", ("choice", "loin", "boil", "voice", "noise"), "ɔɪ", Period.EARLY19),
            ("MOUTH_FRONTED", ("mouth", "house", "town", "down", "brown"), "ɛʉ", Period.EARLY19),
            ("NEAR_UNMERGED", ("beer", "here", "near", "dear", "clear"), "ɪə", Period.EARLY19),
            ("SQUARE_UNMERGED", ("bear", "hair", "square", "care", "fair"), "ɛə", Period.EARLY19),
            ("CURE_NURSE", ("pure", "cure", "endure", "mature"), "ɜː", Period.EARLY19),
            ("CURE_THOUGHT", ("poor", "moor", "tour", "detour", "contour"), "ɔː", Period.EARLY19),
            (
                "HAPPY_SCHWA",
                ("city", "money", "happy", "very", "turkey", "ability"),
                "ə",
                Period.EARLY19,
            ),
            ("L_LOSS_OLD", ("old", "cold", "told", "fold", "hold", "sold"), "ʌʊ", Period.EARLY19),
            ("SMOOTHING_LATE", ("player", "playing"), "æː", Period.LATE19_EARLY20),
            ("SMOOTHING_FIRE_TOWER", ("fire", "tower", "trying"), "aː", Period.LATE19_EARLY20),
            ("SMOOTHING_DOING_KNOWING", ("doing", "knowing", "lower"), "ɜː", Period.LATE19_EARLY20),
        ],
    )
    def test_lexical_set_group_realization(
        self,
        group_name: str,
        words: tuple[str, ...],
        required_ipa_token: str,
        period: Period,
        tables: CuratedTables,
    ) -> None:
        compiler = compile_early19 if period == Period.EARLY19 else compile_late19_early20
        for w in words:
            if w == "goose" and group_name == "GOOSE_FRONTED":
                # Note: 'goose' itself is in short_u_goat_goose.tsv (GOOSE shortening)!
                continue
            raw = _LEX.records[w]
            lifted = lift_word(raw, tables)
            res = compiler(w, lifted.ea_ir, tables, flags=lifted.flags)
            toks = tokenize_ipa(res.primary, period)
            assert required_ipa_token in toks, (
                f"LSA failure in group {group_name} for {w!r}: "
                f"expected token {required_ipa_token!r} in {toks} ({res.primary!r})"
            )


class TestCompoundAndUnstressedGuards:
    def test_dual_orthography_compounds_resolve_positionally(
        self, tables: CuratedTables
    ) -> None:
        # slowpoke: GOAT_II (slow) + GOAT_I (poke)
        sp = compile_early19("slowpoke", lift_word(_LEX.records["slowpoke"], tables).ea_ir, tables)
        assert sp.primary == "ˈslʌʊpʊuk"

        # brainwaves: FACE_II (brain) + FACE_I (waves)
        bw = compile_early19(
            "brainwaves", lift_word(_LEX.records["brainwaves"], tables).ea_ir, tables
        )
        assert bw.primary == "ˈbɹæɪnweːvz"

        # earthworms: NURSE_OPEN (earth) + secondary-stressed NURSE_CHK (worms)
        ew = compile_early19(
            "earthworms", lift_word(_LEX.records["earthworms"], tables).ea_ir, tables
        )
        assert ew.primary == "ˈɜːθˌwɐmz"

    def test_unstressed_syllables_never_falsely_smooth_in_late_period(
        self, tables: CuratedTables
    ) -> None:
        for w, expected_substr in (
            ("actual", "ʉːəl"),
            ("ambiguous", "ʉːəs"),
            ("genuine", "ʉːən"),
            ("videoing", "ʊuən"),
        ):
            lifted = lift_word(_LEX.records[w], tables)
            res = compile_late19_early20(w, lifted.ea_ir, tables, flags=lifted.flags)
            assert expected_substr in res.primary, (
                f"False unstressed smoothing on {w!r}: got {res.primary!r}"
            )

    def test_unstressed_ia_never_triggers_near_square_merger(
        self, tables: CuratedTables
    ) -> None:
        for w in ("accordion", "academia", "abstemious", "acrimonious", "napoleon"):
            if w not in _LEX.records:
                continue
            lifted = lift_word(_LEX.records[w], tables)
            res = compile_late19_early20(w, lifted.ea_ir, tables, flags=lifted.flags)
            assert "NEAR" not in lifted.ea_ir
            assert not any("ɛː" in v for v in res.variants), (
                f"False NEAR-SQUARE merger variant on unstressed {w!r}: {res.variants}"
            )
