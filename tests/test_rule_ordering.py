"""Stage 2 Gate Tests: Explicit feeding, bleeding, counterfeeding & derivation trace checks."""

from __future__ import annotations

import pytest

from ea_ipa.profiles.early19 import compile_early19
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.tables import CuratedTables, load_curated_tables


@pytest.fixture(scope="module")
def tables() -> CuratedTables:
    return load_curated_tables()


class TestRuleOrderingInteractions:
    def test_counterfeeding_vw_merger_does_not_trigger_w_loss(
        self, tables: CuratedTables
    ) -> None:
        # /v/ -> [w] in *vote* and *vow* MUST NOT feed /w/-loss (unlike *wood* / *woman*)
        vote = compile_early19("vote", ("V", "GOAT_I", "T"), tables)
        vow = compile_early19("vow", ("V", "MOUTH"), tables)
        wood = compile_early19("wood", ("W_DROP", "FOOT", "D"), tables)

        assert vote.primary == "wʊut"
        assert vow.primary == "wɛʉ"
        assert wood.primary == "ʊd"
        assert "R03_vw_merger" in vote.applied_rules
        assert "R01_w_loss" not in vote.applied_rules
        assert "R01_w_loss" in wood.applied_rules

    def test_feeding_yod_drop_feeds_vw_merger_in_view(self, tables: CuratedTables) -> None:
        # V Y GOOSE -> (R02 yod-drop) V GOOSE -> (R03 v->w) W GOOSE -> wʉː
        view = compile_early19("view", ("V", "Y", "GOOSE"), tables)
        assert view.primary == "wʉː"
        assert view.applied_rules.index("R02_total_yod_drop") < view.applied_rules.index(
            "R03_vw_merger"
        )

    def test_feeding_yod_drop_precedes_cure_realization(self, tables: CuratedTables) -> None:
        # P Y CURE R_CODA -> P CURE R_CODA -> pɜː (NEVER pjɜː)
        pure_early = compile_early19("pure", ("P", "Y", "CURE", "R_CODA"), tables)
        pure_late = compile_late19_early20("pure", ("P", "Y", "CURE", "R_CODA"), tables)
        assert pure_early.primary == "pɜː"
        assert pure_late.primary == "pɜː"
        assert "j" not in pure_early.primary
        assert "j" not in pure_late.primary

    def test_word_initial_yod_is_never_dropped(self, tables: CuratedTables) -> None:
        # Word-initial /j/ before GOOSE (*use*, *you*) is NOT preceded by a consonant
        use_e = compile_early19("use", ("Y", "GOOSE", "Z"), tables)
        use_l = compile_late19_early20("use", ("Y", "GOOSE", "Z"), tables)
        assert use_e.primary == "jʉːz"
        assert use_l.primary == "jʉːz"
        assert "R02_total_yod_drop" not in use_e.applied_rules

    def test_coda_v_does_not_merge_to_w(self, tables: CuratedTables) -> None:
        # *have*, *five*, *love* have coda /v/, never prevocalic
        have = compile_early19("have", ("H", "TRAP_RAISED", "V"), tables)
        five = compile_early19("five", ("F", "PRICE", "V"), tables)
        assert have.primary == "hɛv"
        assert five.primary == "fɒɪv"
        assert "R03_vw_merger" not in have.applied_rules

    def test_alveolar_ing_and_schwa_feed_smoothing_in_late_period(
        self, tables: CuratedTables
    ) -> None:
        # *doing*: D GOOSE WEAK_KIT NG_UNSTRESSED -> d ʉː ə n -> dɜːn
        doing_e = compile_early19(
            "doing", ("STRESS1", "D", "GOOSE", "WEAK_KIT", "NG_UNSTRESSED"), tables
        )
        doing_l = compile_late19_early20(
            "doing", ("STRESS1", "D", "GOOSE", "WEAK_KIT", "NG_UNSTRESSED"), tables
        )
        assert doing_e.primary == "ˈdʉːən"
        assert doing_l.primary == "dɜːn"
        assert "R09_smoothing" in doing_l.applied_rules
        assert "R09_smoothing" not in doing_e.applied_rules

    def test_smoothing_preserves_stress_when_still_polysyllabic(
        self, tables: CuratedTables
    ) -> None:
        # *powerful*: ˈpɛʉəfəl -> ˈpaːfəl (still 2 nuclei -> retains ˈ)
        ir = ("STRESS1", "P", "MOUTH", "LETTER", "F", "COMMA", "L")
        res = compile_late19_early20("powerful", ir, tables)
        assert res.primary == "ˈpaːfəl"

    def test_glottalization_respects_onset_and_cluster_guards(
        self, tables: CuratedTables
    ) -> None:
        # Stressed onset /t/ in *attack* must NOT glottalize; coda /k/ gets ˀk
        attack = compile_late19_early20("attack", ("COMMA", "STRESS1", "T", "TRAP", "K"), tables)
        assert attack.primary == "əˈtæˀk"

        # Post-nasal /t/ and /k/ stay oral
        wanted = compile_late19_early20(
            "wanted", ("STRESS1", "W", "LOT", "N", "T", "WEAK_KIT", "D"), tables
        )
        think = compile_late19_early20("think", ("TH", "KIT", "NG", "K"), tables)
        assert wanted.primary == "ˈwɑntəd"
        assert think.primary == "θɪŋk"

        # Post-obstruent /t/ stays oral
        first = compile_late19_early20("first", ("F", "NURSE_CHK", "R_CODA", "S", "T"), tables)
        assert first.primary == "fɐst"

        # Pre-liquid onset cluster /tɹ/ must NOT glottalize (*patron*)
        patron = compile_late19_early20(
            "patron", ("STRESS1", "P", "FACE_I", "T", "R", "COMMA", "N"), tables
        )
        assert patron.primary == "ˈpeːtɹən"

    def test_minimal_pair_contrasts_preserved_in_both_periods(
        self, tables: CuratedTables
    ) -> None:
        for fn in (compile_early19, compile_late19_early20):
            assert fn("made", ("M", "FACE_I", "D"), tables).primary != fn(
                "maid", ("M", "FACE_II", "D"), tables
            ).primary
            assert fn("moan", ("M", "GOAT_I", "N"), tables).primary != fn(
                "mown", ("M", "GOAT_II", "N"), tables
            ).primary
            assert fn("line", ("L", "PRICE", "N"), tables).primary != fn(
                "loin", ("L", "CHOICE", "N"), tables
            ).primary
            assert fn("bird", ("B", "NURSE_CHK", "R_CODA", "D"), tables).primary != fn(
                "heard", ("H", "NURSE_OPEN", "R_CODA", "D"), tables
            ).primary
            assert fn("home", ("H", "SHORT_U", "M"), tables).primary != fn(
                "foam", ("F", "GOAT_I", "M"), tables
            ).primary

    def test_derivation_trace_is_auditable_and_deterministic(
        self, tables: CuratedTables
    ) -> None:
        ir = ("STRESS1", "B", "Y", "GOOSE", "T", "WEAK_KIT", "F", "COMMA", "L")
        r1 = compile_late19_early20("beautiful", ir, tables)
        r2 = compile_late19_early20("beautiful", ir, tables)
        assert r1 == r2
        assert r1.primary == "ˈbʉːʔəfəl"
        assert len(r1.derivation) >= 3
        assert r1.derivation[0].before == ir
        for prev_step, next_step in zip(r1.derivation, r1.derivation[1:], strict=False):
            assert prev_step.after == next_step.before
