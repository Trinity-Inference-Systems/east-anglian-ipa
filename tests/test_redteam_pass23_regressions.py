"""Regression tests for Red-Team Pass 23 findings (P23-M1 and P23-M2)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ea_ipa.ingest import RawLexiconRecord, load_base_lexicon
from ea_ipa.lift import lift_word
from ea_ipa.profiles.late19_early20 import compile_late19_early20
from ea_ipa.schema import Period
from ea_ipa.tables import DEFAULT_DATA_DIR, CuratedTables, load_curated_tables, load_gold_benchmarks


@pytest.fixture(scope="module")
def env() -> tuple[CuratedTables, dict[str, RawLexiconRecord]]:
    tables = load_curated_tables()
    lex = load_base_lexicon()
    return tables, lex.records


# ---------------------------------------------------------------------------
# P23-M1: Strict no-.strip() validation on variants, tags, citations, paragoge_form, EA-IR
# ---------------------------------------------------------------------------
def test_p23_m1_gold_rejects_padded_variants_empty_tags_and_blank_citations(
    tmp_path: Path,
) -> None:
    header = (
        "word\tea_ir\texpected_primary\texpected_variants\tfeature_tags\tcitation\tnotes\n"
    )

    bad_rows = [
        # Space-padded / NBSP-padded / whitespace-only expected_variants
        ("beer\tB NEAR R_CODA\tbɪə\t bɛː \tnear_square\tTrudgill 2021\tnote\n", "variant"),
        (
            "beer\tB NEAR R_CODA\tbɪə\t\u00a0bɛː\u00a0\tnear_square\tTrudgill 2021\tnote\n",
            "variant",
        ),
        ("beer\tB NEAR R_CODA\tbɪə\t   \tnear_square\tTrudgill 2021\tnote\n", "variant"),
        ("beer\tB NEAR R_CODA\tbɪə\t\u00a0\tnear_square\tTrudgill 2021\tnote\n", "variant"),
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː | bɛə\tnear_square\tTrudgill 2021\tnote\n", "variant"),
        # Malformed / duplicate / empty-slot feature_tags
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː\tnear_square,,\tTrudgill 2021\tnote\n", "feature_tags"),
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː\t near_square \tTrudgill 2021\tnote\n", "feature_tags"),
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː\tnear_square, trap\tTrudgill 2021\tnote\n", "feature_tags"),
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː\ttrap,trap\tTrudgill 2021\tnote\n", "feature_tag"),
        # Whitespace-only / NBSP-only / padded citation
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː\tnear_square\t   \tnote\n", "citation"),
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː\tnear_square\t\u00a0\tnote\n", "citation"),
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː\tnear_square\t Trudgill 2021 \tnote\n", "citation"),
        # Padded / NBSP EA-IR and whitespace-only notes
        ("beer\t B NEAR R_CODA \tbɪə\tbɛː\tnear_square\tTrudgill 2021\tnote\n", "EA-IR"),
        ("beer\tB\u00a0NEAR R_CODA\tbɪə\tbɛː\tnear_square\tTrudgill 2021\tnote\n", "EA-IR"),
        ("beer\tB NEAR R_CODA\tbɪə\tbɛː\tnear_square\tTrudgill 2021\t   \n", "notes"),
    ]
    for idx, (row, match_pat) in enumerate(bad_rows):
        gd = tmp_path / f"gold_{idx}"
        gd.mkdir()
        (gd / "tea_late19_early20_gold.tsv").write_text(header + row, encoding="utf-8")
        with pytest.raises(ValueError, match=match_pat):
            load_gold_benchmarks(Period.LATE19_EARLY20, gold_dir=gd)


def test_p23_m1_curated_tables_reject_padded_variants_paragoge_citation_and_ir(
    tmp_path: Path,
) -> None:
    src_tables = DEFAULT_DATA_DIR / "tables"

    def _clone(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(src_tables, dst)
        return dst

    # 1. Dialect late19_early20_variants padded with ASCII spaces or NBSP or whitespace-only
    for idx, repl in enumerate(
        (
            "\t ˈdɛːɹəm \t",
            "\t\u00a0ˈdɛːɹəm\u00a0\t",
            "\t   \t",
            "\t\u00a0\t",
        )
    ):
        td = _clone(f"dvar_{idx}")
        p = td / "dialect_lexis_and_toponyms.tsv"
        txt = p.read_text(encoding="utf-8")
        assert "\tˈdɛːɹəm\t" in txt
        p.write_text(txt.replace("\tˈdɛːɹəm\t", repl, 1), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid late19_early20 variant"):
            load_curated_tables(td)

    # 2. forby_paragoge empty / padded / internal-whitespace paragoge_form & whitespace override_ir
    for idx, (old, new, pat) in enumerate(
        (
            ("sermon\tsermont\tT\t", "sermon\t\tT\t", "paragoge_form"),
            ("sermon\tsermont\tT\t", "sermon\t sermont \tT\t", "paragoge_form"),
            ("sermon\tsermont\tT\t", "sermon\t\u00a0sermont\u00a0\tT\t", "paragoge_form"),
            ("sermon\tsermont\tT\t", "sermon\tser mont\tT\t", "paragoge_form"),
            ("sermon\tsermont\tT\t\tForby", "sermon\tsermont\tT\t   \tForby", "override_ir"),
            ("sermon\tsermont\tT\t\tForby", "sermon\tsermont\tT\t\u00a0\tForby", "override_ir"),
        )
    ):
        td = _clone(f"para_{idx}")
        p = td / "forby_paragoge.tsv"
        txt = p.read_text(encoding="utf-8")
        assert old in txt
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            load_curated_tables(td)

    # 3. Whitespace-only / NBSP-only citation across curated tables
    for idx, (fname, bad_cit) in enumerate(
        (
            ("short_u_goat_goose.tsv", "   "),
            ("short_nurse_checked.tsv", "\u00a0"),
            ("short_vowel_shifts.tsv", "   "),
            ("face_goat_exceptions.tsv", "\u00a0"),
            ("l_loss_old.tsv", "   "),
            ("w_loss.tsv", "\u00a0"),
            ("forby_paragoge.tsv", "   "),
            ("dialect_lexis_and_toponyms.tsv", "\u00a0"),
        )
    ):
        td = _clone(f"cit_{idx}")
        p = td / fname
        lines = p.read_text(encoding="utf-8").splitlines()
        hdr = lines[0].split("\t")
        cit_idx = hdr.index("citation")
        for i in range(1, len(lines)):
            if not lines[i].startswith("#"):
                cols = lines[i].split("\t")
                cols[cit_idx] = bad_cit
                lines[i] = "\t".join(cols)
                break
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="citation"):
            load_curated_tables(td)


# ---------------------------------------------------------------------------
# P23-M2: Oral [pl, kl] on -le + -ing, -le + -y/-iest/-iness, and -pal + -ly
# ---------------------------------------------------------------------------
def test_p23_m2_non_morpheme_le_ing_le_y_and_pal_ly_stay_oral(
    env: tuple[CuratedTables, dict[str, RawLexiconRecord]],
) -> None:
    tables, records = env

    # All 36 -le + -ing participles/gerunds must keep oral [pl, kl] (never fake *stem + -ling)
    le_ing_words = (
        "bicycling", "buckling", "cackling", "chronicling", "chuckling", "circling",
        "coupling", "couplings", "crackling", "crippling", "cycling", "dappling",
        "decoupling", "encircling", "freckling", "grappling", "heckling", "knuckling",
        "motorcycling", "peopling", "pickling", "prickling", "quadrupling", "recycling",
        "rippling", "shackling", "sparkling", "speckling", "stapling", "stippling",
        "swashbuckling", "tackling", "tickling", "toppling", "trickling", "tripling",
    )
    for word in le_ing_words:
        lr = lift_word(records[word], tables)
        comp = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert "ˀpl" not in comp.primary and "ˀkl" not in comp.primary, (
            f"{word} falsely glottalized onset cluster: {comp.primary!r}"
        )

    # All 9 -le + -y/-iest/-iness adjectives + -pal + -ly adverb must stay oral
    expected_oral = {
        "tripling": "ˈtɹɪplən",
        "quadrupling": "ˈkwɑdɹʉːplən",
        "coupling": "ˈkʌplən",
        "couplings": "ˈkʌplənz",
        "decoupling": "dəˈkʌplən",
        "circling": "ˈsɐklən",
        "encircling": "ɛnˈsɐklən",
        "cycling": "ˈsɒɪklən",
        "buckling": "ˈbʌklən",
        "crackly": "ˈkɹæklə",
        "freckly": "ˈfɹɛklə",
        "prickly": "ˈpɹɪklə",
        "prickliest": "ˈpɹɪklɪəst",
        "prickliness": "ˈpɹɪklənəs",
        "ripply": "ˈɹɪplə",
        "sparkly": "ˈspaːklə",
        "tickly": "ˈtɪklə",
        "treacly": "ˈtɹɪiklə",
        "principally": "ˈpɹɪnsəplə",
    }
    for word, exp in expected_oral.items():
        lr = lift_word(records[word], tables)
        comp = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert comp.primary == exp, f"{word}: {comp.primary!r} != {exp!r}"

    # Positive guards: genuine Germanic -ling(s), -ly/-lier/-liest/-lihood(s), and -ic/-ac + -ally
    expected_glottal = {
        "duckling": "ˈdʌˀklən",
        "ducklings": "ˈdʌˀklənz",
        "sapling": "ˈsæˀplən",
        "saplings": "ˈsæˀplənz",
        "weakling": "ˈwɪiˀklən",
        "weaklings": "ˈwɪiˀklənz",
        "stripling": "ˈstɹɪˀplən",
        "darkling": "ˈdaːˀklən",
        "suckling": "ˈsʌˀklən",
        "sucklings": "ˈsʌˀklənz",
        "deeply": "ˈdɪiˀplə",
        "quickly": "ˈkwɪˀklə",
        "likely": "ˈlɒɪˀklə",
        "likelier": "ˈlɒɪˀklɪə",
        "likeliest": "ˈlɒɪˀklɪəst",
        "likeliness": "ˈlɒɪˀklənəs",
        "likelihood": "ˈlɒɪˀkləˌhʊd",
        "basically": "ˈbeːsəˀklə",
        "maniacally": "məˈnaːˀklə",
        "booklet": "ˈbʊˀkləʔ",
        "upland": "ˈʌˀplənd",
    }
    for word, exp in expected_glottal.items():
        lr = lift_word(records[word], tables)
        comp = compile_late19_early20(word, lr.ea_ir, tables, flags=lr.flags)
        assert comp.primary == exp, f"{word}: {comp.primary!r} != {exp!r}"
