"""Stage 2 Gate Tests: Post-lexical phrase phonology (linking/intrusive /r/, smoothing, weak)."""

from __future__ import annotations

import pytest

from ea_ipa.postlex import PhraseToken, compile_phrase
from ea_ipa.schema import Period
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def tables() -> CuratedTables:
    return load_curated_tables()


class TestPostLexicalPhraseRules:
    def test_linking_r_before_vowel_and_absent_before_consonant(
        self, tables: CuratedTables
    ) -> None:
        # *car in town* -> linking /r/ + non-final weak 'in'; *car in* -> phrase-final strong 'in'
        car_in_town = compile_phrase(
            [
                PhraseToken("car", ("K", "START", "R_CODA")),
                PhraseToken("in", ("KIT", "N"), stressed=False),
                PhraseToken("town", ("T", "MOUTH", "N")),
            ],
            Period.EARLY19,
            tables,
        )
        assert car_in_town.ipa == "kaːɹ ən tɛʉn"
        assert any(r.startswith("P03_linking_r") for r in car_in_town.applied_postlex_rules)

        car_in = compile_phrase(
            [
                PhraseToken("car", ("K", "START", "R_CODA")),
                PhraseToken("in", ("KIT", "N"), stressed=False),
            ],
            Period.EARLY19,
            tables,
        )
        assert car_in.ipa == "kaːɹ ɪn"
        assert any(r.startswith("P03_linking_r") for r in car_in.applied_postlex_rules)

        car_go = compile_phrase(
            [
                PhraseToken("car", ("K", "START", "R_CODA")),
                PhraseToken("go", ("G", "GOAT_I")),
            ],
            Period.EARLY19,
            tables,
        )
        assert car_go.ipa == "kaː ɡʊu"
        assert not any(r.startswith("P03_linking_r") for r in car_go.applied_postlex_rules)

    def test_intrusive_r_after_non_high_vowel(self, tables: CuratedTables) -> None:
        # *saw it* -> sɔːɹ ət (early19) / sɔːɹ əʔ (late19_early20)
        saw_it_e = compile_phrase(
            [
                PhraseToken("saw", ("S", "THOUGHT")),
                PhraseToken("it", ("KIT", "T"), stressed=False),
            ],
            Period.EARLY19,
            tables,
        )
        saw_it_l = compile_phrase(
            [
                PhraseToken("saw", ("S", "THOUGHT")),
                PhraseToken("it", ("KIT", "T"), stressed=False),
            ],
            Period.LATE19_EARLY20,
            tables,
        )
        assert saw_it_e.ipa == "sɔːɹ ət"
        assert saw_it_l.ipa == "sɔːɹ əʔ"
        assert any(r.startswith("P04_intrusive_r") for r in saw_it_e.applied_postlex_rules)

    def test_cross_word_smoothing_only_in_late_period(self, tables: CuratedTables) -> None:
        do_it_tokens = [
            PhraseToken("do", ("D", "GOOSE")),
            PhraseToken("it", ("KIT", "T"), stressed=False),
        ]
        early = compile_phrase(do_it_tokens, Period.EARLY19, tables)
        late = compile_phrase(do_it_tokens, Period.LATE19_EARLY20, tables)

        assert early.ipa == "dʉː ət"
        assert late.ipa == "dɜːʔ"
        assert "P02_cross_word_smoothing:do_it" in late.applied_postlex_rules
        assert not any(
            r.startswith("P02_cross_word_smoothing") for r in early.applied_postlex_rules
        )

    def test_weak_form_side_of_it(self, tables: CuratedTables) -> None:
        # *side of it* -> sɒɪd əv ət (before vowel *it*) vs *side of town* -> sɒɪd ə tɛʉn
        side_of_town = compile_phrase(
            [
                PhraseToken("side", ("S", "PRICE", "D")),
                PhraseToken("of", ("LOT", "V"), stressed=False),
                PhraseToken("town", ("T", "MOUTH", "N")),
            ],
            Period.EARLY19,
            tables,
        )
        assert side_of_town.ipa == "sɒɪd ə tɛʉn"
        assert "P01_weak_form:of" in side_of_town.applied_postlex_rules

    def test_empty_phrase(self, tables: CuratedTables) -> None:
        res = compile_phrase([], Period.EARLY19, tables)
        assert res.ipa == ""
        assert res.words == ()
