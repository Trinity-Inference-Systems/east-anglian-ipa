"""Strict loaders and validators for curated lexical tables and gold oracle benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ea_ipa.ipa_validate import is_ctrl_char, validate_eair, validate_ipa
from ea_ipa.schema import GoldRecord, Period

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True, slots=True)
class CuratedTables:
    """All curated deterministic lexical override tables loaded from ``data/tables/``."""

    short_u_include: frozenset[str]
    short_u_exclude: frozenset[str]
    nurse_checked_include: frozenset[str]
    nurse_checked_exclude: frozenset[str]
    dress_raised: frozenset[str]
    trap_raised: frozenset[str]
    face_goat_overrides: dict[str, str]  # word -> FACE_I | FACE_II | GOAT_I | GOAT_II | THOUGHT
    l_loss_old: frozenset[str]
    w_loss_initial: frozenset[str]
    w_loss_unstressed: frozenset[str]
    # base_word -> (paragoge_word, added_phone, optional_override_ir)
    forby_paragoge: dict[str, tuple[str, str, tuple[str, ...]]]
    dialect_entries: tuple[DialectLexisRow, ...]


@dataclass(frozen=True, slots=True)
class DialectLexisRow:
    """Explicit Traditional East Anglian dialect word or toponym with EA-IR & verified IPA."""

    word: str
    category: str  # lexis | contraction | toponym
    ea_ir: tuple[str, ...]
    early19_ipa: str
    late19_early20_ipa: str
    late19_early20_variants: tuple[str, ...]
    citation: str
    gloss: str


def _read_tsv(path: Path, expected_columns: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required TSV file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        raw_text = handle.read()
    if any(is_ctrl_char(ch) and ch not in ("\n", "\r", "\t") for ch in raw_text):
        raise ValueError(f"Illegal control character in curated TSV {path.name}")
    norm_text = raw_text.replace("\r\n", "\n")
    if "\r" in norm_text:
        raise ValueError(f"Illegal carriage-return control character in curated TSV {path.name}")
    if norm_text.endswith("\n"):
        norm_text = norm_text[:-1]
    if not norm_text:
        raise ValueError(
            f"Header mismatch in {path.name}: expected {expected_columns}, got None"
        )
    raw_lines = norm_text.split("\n")
    header = tuple(raw_lines[0].split("\t"))
    if header != expected_columns:
        raise ValueError(
            f"Header mismatch in {path.name}: expected {expected_columns}, got {list(header)}"
        )
    expected_len = len(expected_columns)
    rows: list[dict[str, str]] = []
    for lineno, raw_line in enumerate(raw_lines[1:], start=2):
        if raw_line == "":
            raise ValueError(f"Blank line in curated TSV {path.name}:{lineno}")
        if raw_line.startswith("#"):
            continue
        parts = raw_line.split("\t")
        if len(parts) != expected_len:
            raise ValueError(f"Malformed column count in {path.name}:{lineno}")
        row = dict(zip(expected_columns, parts, strict=True))
        raw_word = row["word"]
        if not raw_word or any(ch.isspace() for ch in raw_word):
            raise ValueError(
                f"Illegal whitespace or empty headword {raw_word!r} in {path.name}:{lineno}"
            )
        rows.append(row)
    return rows


def _require_nonempty_text(value: str, field_name: str, word: str, filename: str) -> str:
    if not value or not value.strip() or value != value.strip():
        raise ValueError(
            f"Missing or whitespace-padded {field_name} {value!r} for {word!r} in {filename}"
        )
    return value


def _validate_optional_text(value: str, field_name: str, word: str, filename: str) -> str:
    if value and (not value.strip() or value != value.strip()):
        raise ValueError(
            f"Illegal whitespace in {field_name} {value!r} for {word!r} in {filename}"
        )
    return value


def _parse_eair_field(
    raw: str,
    field_name: str,
    word: str,
    filename: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if raw == "":
        if allow_empty:
            return ()
        raise ValueError(f"Invalid {field_name} for {word!r} in {filename}: empty sequence")
    if raw != raw.strip() or "  " in raw or any(ch.isspace() and ch != " " for ch in raw):
        raise ValueError(
            f"Invalid {field_name} whitespace {raw!r} for {word!r} in {filename}"
        )
    symbols = tuple(raw.split(" "))
    ir_errs = validate_eair(symbols)
    if ir_errs:
        raise ValueError(f"Invalid {field_name} for {word!r} in {filename}: {ir_errs}")
    return symbols


def load_curated_tables(tables_dir: Path | None = None) -> CuratedTables:
    """Load and cross-check all curated lexical tables from ``data/tables/``."""
    base = tables_dir or (DEFAULT_DATA_DIR / "tables")

    # 1. East Anglian Short /ʊ/ (GOAT & GOOSE closed syllables)
    short_u_inc: set[str] = set()
    short_u_exc: set[str] = set()
    for row in _read_tsv(
        base / "short_u_goat_goose.tsv",
        ("word", "historical_set", "action", "citation", "notes"),
    ):
        word = row["word"].lower()
        action = row["action"]
        hist_set = _require_nonempty_text(
            row["historical_set"], "historical_set", word, "short_u_goat_goose.tsv"
        )
        if hist_set not in {"GOAT_I", "GOOSE"}:
            raise ValueError(
                f"Invalid historical_set {hist_set!r} in short_u_goat_goose.tsv"
            )
        _require_nonempty_text(row["citation"], "citation", word, "short_u_goat_goose.tsv")
        _validate_optional_text(row["notes"], "notes", word, "short_u_goat_goose.tsv")
        if action == "SHORTEN":
            if word in short_u_exc:
                raise ValueError(f"Conflicting action for {word!r} in short_u_goat_goose.tsv")
            if word in short_u_inc:
                raise ValueError(f"Duplicate word {word!r} in short_u_goat_goose.tsv")
            short_u_inc.add(word)
        elif action == "KEEP_LONG":
            if word in short_u_inc:
                raise ValueError(f"Conflicting action for {word!r} in short_u_goat_goose.tsv")
            if word in short_u_exc:
                raise ValueError(f"Duplicate word {word!r} in short_u_goat_goose.tsv")
            short_u_exc.add(word)
        else:
            raise ValueError(f"Invalid action {action!r} in short_u_goat_goose.tsv")

    # 2. 7th Checked Short Vowel [ɐ] (closed ME ir/ur/or NURSE vs [ɜː])
    nurse_inc: set[str] = set()
    nurse_exc: set[str] = set()
    for row in _read_tsv(
        base / "short_nurse_checked.tsv",
        ("word", "target_set", "citation", "notes"),
    ):
        word = row["word"].lower()
        target = row["target_set"]
        _require_nonempty_text(row["citation"], "citation", word, "short_nurse_checked.tsv")
        _validate_optional_text(row["notes"], "notes", word, "short_nurse_checked.tsv")
        if target == "NURSE_CHK":
            if word in nurse_exc:
                raise ValueError(f"Conflicting NURSE class for {word!r}")
            if word in nurse_inc:
                raise ValueError(f"Duplicate word {word!r} in short_nurse_checked.tsv")
            nurse_inc.add(word)
        elif target == "NURSE_OPEN":
            if word in nurse_inc:
                raise ValueError(f"Conflicting NURSE class for {word!r}")
            if word in nurse_exc:
                raise ValueError(f"Duplicate word {word!r} in short_nurse_checked.tsv")
            nurse_exc.add(word)
        else:
            raise ValueError(f"Invalid target_set {target!r} in short_nurse_checked.tsv")

    # 3. Traditional DRESS-raising and TRAP-raising
    dress_raised: set[str] = set()
    trap_raised: set[str] = set()
    for row in _read_tsv(
        base / "short_vowel_shifts.tsv",
        ("word", "shift_class", "citation", "notes"),
    ):
        word = row["word"].lower()
        shift = row["shift_class"]
        _require_nonempty_text(row["citation"], "citation", word, "short_vowel_shifts.tsv")
        _validate_optional_text(row["notes"], "notes", word, "short_vowel_shifts.tsv")
        if shift == "DRESS_RAISED":
            if word in trap_raised:
                raise ValueError(f"Conflicting short vowel shift for {word!r}")
            if word in dress_raised:
                raise ValueError(f"Duplicate word {word!r} in short_vowel_shifts.tsv")
            dress_raised.add(word)
        elif shift == "TRAP_RAISED":
            if word in dress_raised:
                raise ValueError(f"Conflicting short vowel shift for {word!r}")
            if word in trap_raised:
                raise ValueError(f"Duplicate word {word!r} in short_vowel_shifts.tsv")
            trap_raised.add(word)
        else:
            raise ValueError(f"Invalid shift_class {shift!r} in short_vowel_shifts.tsv")

    # 4. Etymological overrides for FACE I/II and GOAT I/II
    allowed_fg = {"FACE_I", "FACE_II", "GOAT_I", "GOAT_II", "THOUGHT"}
    face_goat: dict[str, str] = {}
    for row in _read_tsv(
        base / "face_goat_exceptions.tsv",
        ("word", "target_set", "me_etymology", "citation", "notes"),
    ):
        word = row["word"].lower()
        target = row["target_set"]
        if target not in allowed_fg:
            raise ValueError(f"Invalid target_set {target!r} in face_goat_exceptions.tsv")
        _require_nonempty_text(
            row["me_etymology"], "me_etymology", word, "face_goat_exceptions.tsv"
        )
        _require_nonempty_text(row["citation"], "citation", word, "face_goat_exceptions.tsv")
        _validate_optional_text(row["notes"], "notes", word, "face_goat_exceptions.tsv")
        if word in face_goat:
            if face_goat[word] != target:
                raise ValueError(
                    f"Duplicate conflicting entry for {word!r} in face_goat_exceptions"
                )
            raise ValueError(f"Duplicate word {word!r} in face_goat_exceptions.tsv")
        face_goat[word] = target

    # 5. Historical /l/-loss before /d/ (old, cold, told...)
    l_loss_old: set[str] = set()
    for row in _read_tsv(
        base / "l_loss_old.tsv",
        ("word", "citation", "notes"),
    ):
        w_low = row["word"].lower()
        _require_nonempty_text(row["citation"], "citation", w_low, "l_loss_old.tsv")
        _validate_optional_text(row["notes"], "notes", w_low, "l_loss_old.tsv")
        if w_low in l_loss_old:
            raise ValueError(f"Duplicate word {w_low!r} in l_loss_old.tsv")
        l_loss_old.add(w_low)

    # 6. Traditional /w/-loss (initial before back rounded & unstressed)
    w_loss_init: set[str] = set()
    w_loss_unstr: set[str] = set()
    for row in _read_tsv(
        base / "w_loss.tsv",
        ("word", "position", "citation", "notes"),
    ):
        word = row["word"].lower()
        pos = row["position"]
        _require_nonempty_text(row["citation"], "citation", word, "w_loss.tsv")
        _validate_optional_text(row["notes"], "notes", word, "w_loss.tsv")
        if pos == "INITIAL_BACK_ROUNDED":
            if word in w_loss_unstr:
                raise ValueError(f"Conflicting w_loss position for {word!r}")
            if word in w_loss_init:
                raise ValueError(f"Duplicate word {word!r} in w_loss.tsv")
            w_loss_init.add(word)
        elif pos == "UNSTRESSED":
            if word in w_loss_init:
                raise ValueError(f"Conflicting w_loss position for {word!r}")
            if word in w_loss_unstr:
                raise ValueError(f"Duplicate word {word!r} in w_loss.tsv")
            w_loss_unstr.add(word)
        else:
            raise ValueError(f"Invalid position {pos!r} in w_loss.tsv")

    # 7. Forby (1830) Paragoge
    forby_paragoge: dict[str, tuple[str, str, tuple[str, ...]]] = {}
    for row in _read_tsv(
        base / "forby_paragoge.tsv",
        ("word", "paragoge_form", "added_eair", "override_ir", "citation", "notes"),
    ):
        word = row["word"].lower()
        if word in forby_paragoge:
            raise ValueError(f"Duplicate word {word!r} in forby_paragoge.tsv")
        raw_pform = row["paragoge_form"]
        if not raw_pform or any(ch.isspace() for ch in raw_pform):
            raise ValueError(
                f"Illegal whitespace or empty paragoge_form {raw_pform!r} "
                f"for {word!r} in forby_paragoge.tsv"
            )
        added = row["added_eair"]
        if added not in {"T", "D"}:
            raise ValueError(f"Invalid added_eair {added!r} in forby_paragoge.tsv")
        _require_nonempty_text(row["citation"], "citation", word, "forby_paragoge.tsv")
        _validate_optional_text(row["notes"], "notes", word, "forby_paragoge.tsv")
        override_ir = _parse_eair_field(
            row["override_ir"],
            "override_ir",
            word,
            "forby_paragoge.tsv",
            allow_empty=True,
        )
        forby_paragoge[word] = (raw_pform.lower(), added, override_ir)

    # 8. Traditional East Anglian Dialect Vocabulary, Contractions & Toponyms
    dialect_rows: list[DialectLexisRow] = []
    seen_dialect: set[str] = set()
    for row in _read_tsv(
        base / "dialect_lexis_and_toponyms.tsv",
        (
            "word",
            "category",
            "ea_ir",
            "early19_ipa",
            "late19_early20_ipa",
            "late19_early20_variants",
            "citation",
            "gloss",
        ),
    ):
        word = row["word"].lower()
        if word in seen_dialect:
            raise ValueError(f"Duplicate word {word!r} in dialect_lexis_and_toponyms.tsv")
        seen_dialect.add(word)
        if row["category"] not in {"lexis", "contraction", "toponym"}:
            raise ValueError(f"Invalid category {row['category']!r} for {word!r}")
        _require_nonempty_text(
            row["citation"], "citation", word, "dialect_lexis_and_toponyms.tsv"
        )
        _require_nonempty_text(row["gloss"], "gloss", word, "dialect_lexis_and_toponyms.tsv")

        ea_ir = _parse_eair_field(
            row["ea_ir"], "EA-IR", word, "dialect_lexis_and_toponyms.tsv"
        )

        res_e = validate_ipa(row["early19_ipa"], Period.EARLY19, allow_multiword=True)
        if not res_e.valid:
            raise ValueError(
                f"Invalid early19 IPA {row['early19_ipa']!r} for {word!r}: {res_e.errors}"
            )
        res_l = validate_ipa(
            row["late19_early20_ipa"], Period.LATE19_EARLY20, allow_multiword=True
        )
        if not res_l.valid:
            raise ValueError(
                f"Invalid late19_early20 IPA {row['late19_early20_ipa']!r} for {word!r}: "
                f"{res_l.errors}"
            )
        raw_dvars = row["late19_early20_variants"]
        if raw_dvars == "":
            variants: tuple[str, ...] = ()
        else:
            dvar_parts = raw_dvars.split("|")
            if any(v == "" for v in dvar_parts):
                raise ValueError(
                    f"Empty variant slot in late19_early20_variants {raw_dvars!r} for {word!r}"
                )
            if len(set(dvar_parts)) != len(dvar_parts):
                raise ValueError(
                    f"Duplicate variant in late19_early20_variants {raw_dvars!r} for {word!r}"
                )
            if row["late19_early20_ipa"] in dvar_parts:
                raise ValueError(
                    f"Variant duplicates late19_early20_ipa {row['late19_early20_ipa']!r} "
                    f"for {word!r}"
                )
            variants = tuple(dvar_parts)
        for v in variants:
            res_v = validate_ipa(v, Period.LATE19_EARLY20, allow_multiword=True)
            if not res_v.valid:
                raise ValueError(
                    f"Invalid late19_early20 variant {v!r} for {word!r}: {res_v.errors}"
                )

        dialect_rows.append(
            DialectLexisRow(
                word=word,
                category=row["category"],
                ea_ir=ea_ir,
                early19_ipa=row["early19_ipa"],
                late19_early20_ipa=row["late19_early20_ipa"],
                late19_early20_variants=variants,
                citation=row["citation"],
                gloss=row["gloss"],
            )
        )

    tables = CuratedTables(
        short_u_include=frozenset(short_u_inc),
        short_u_exclude=frozenset(short_u_exc),
        nurse_checked_include=frozenset(nurse_inc),
        nurse_checked_exclude=frozenset(nurse_exc),
        dress_raised=frozenset(dress_raised),
        trap_raised=frozenset(trap_raised),
        face_goat_overrides=face_goat,
        l_loss_old=frozenset(l_loss_old),
        w_loss_initial=frozenset(w_loss_init),
        w_loss_unstressed=frozenset(w_loss_unstr),
        forby_paragoge=forby_paragoge,
        dialect_entries=tuple(dialect_rows),
    )

    # M3: Verify curated dialect EA-IR compiles identically to the TSV IPA columns (no silent drift)
    from ea_ipa.profiles.early19 import compile_early19
    from ea_ipa.profiles.late19_early20 import compile_late19_early20
    from ea_ipa.rules import RulePipelineError

    for drow in tables.dialect_entries:
        ce = compile_early19(drow.word, drow.ea_ir, tables)
        if ce.primary != drow.early19_ipa:
            raise ValueError(
                f"Dialect table drift for {drow.word!r} (tea_early19): "
                f"EA-IR compiles to {ce.primary!r}, TSV has {drow.early19_ipa!r}"
            )
        cl = compile_late19_early20(drow.word, drow.ea_ir, tables)
        if cl.primary != drow.late19_early20_ipa:
            raise ValueError(
                f"Dialect table drift for {drow.word!r} (tea_late19_early20): "
                f"EA-IR compiles to {cl.primary!r}, TSV has {drow.late19_early20_ipa!r}"
            )
        if cl.variants != drow.late19_early20_variants:
            raise ValueError(
                f"Dialect variant drift for {drow.word!r} (tea_late19_early20): "
                f"EA-IR compiles to {cl.variants!r}, TSV has {drow.late19_early20_variants!r}"
            )

    # P26-L1: Compile-validate forby_paragoge.tsv override_ir under both periods at load time
    tables_no_paragoge = replace(tables, forby_paragoge={})
    for pword, (_pform, _added, override_ir) in tables.forby_paragoge.items():
        if not override_ir:
            continue
        try:
            compile_early19(pword, override_ir, tables_no_paragoge)
            compile_late19_early20(pword, override_ir, tables_no_paragoge)
        except (RulePipelineError, ValueError) as exc:
            raise ValueError(
                f"Uncompilable override_ir for {pword!r} in forby_paragoge.tsv: {exc}"
            ) from exc

    return tables


def load_gold_benchmarks(
    period: Period, gold_dir: Path | None = None
) -> tuple[GoldRecord, ...]:
    """Load and strictly validate a period's hand-verified gold oracle TSV."""
    base = gold_dir or (DEFAULT_DATA_DIR / "gold")
    path = base / f"{period.value}_gold.tsv"
    records: list[GoldRecord] = []
    seen_keys: set[tuple[str, tuple[str, ...]]] = set()

    for row in _read_tsv(
        path,
        (
            "word",
            "ea_ir",
            "expected_primary",
            "expected_variants",
            "feature_tags",
            "citation",
            "notes",
        ),
    ):
        word = row["word"].lower()
        ea_ir = _parse_eair_field(row["ea_ir"], "EA-IR", word, path.name)
        key = (word, ea_ir)
        if key in seen_keys:
            raise ValueError(f"Duplicate gold entry {word!r} in {path.name}")
        seen_keys.add(key)

        res_p = validate_ipa(row["expected_primary"], period)
        if not res_p.valid:
            raise ValueError(
                f"Invalid gold primary IPA {row['expected_primary']!r} for {word!r} "
                f"({period.value}): {res_p.errors}"
            )

        raw_vars = row["expected_variants"]
        if raw_vars == "":
            variants: tuple[str, ...] = ()
        else:
            var_parts = raw_vars.split("|")
            if any(v == "" for v in var_parts):
                raise ValueError(
                    f"Empty gold variant slot in {raw_vars!r} for {word!r} in {path.name}"
                )
            if len(set(var_parts)) != len(var_parts):
                raise ValueError(
                    f"Duplicate gold variant in {raw_vars!r} for {word!r} in {path.name}"
                )
            if row["expected_primary"] in var_parts:
                raise ValueError(
                    f"Gold variant duplicates expected_primary {row['expected_primary']!r} "
                    f"for {word!r} in {path.name}"
                )
            variants = tuple(var_parts)
        for v in variants:
            res_v = validate_ipa(v, period)
            if not res_v.valid:
                raise ValueError(
                    f"Invalid gold variant IPA {v!r} for {word!r} ({period.value}): {res_v.errors}"
                )

        raw_tags = row["feature_tags"]
        if not raw_tags:
            raise ValueError(f"Missing feature_tags for gold word {word!r} in {path.name}")
        tag_parts = raw_tags.split(",")
        if any(not t or any(ch.isspace() for ch in t) for t in tag_parts):
            raise ValueError(
                f"Malformed feature_tags {raw_tags!r} for gold word {word!r} in {path.name}"
            )
        if len(set(tag_parts)) != len(tag_parts):
            raise ValueError(
                f"Duplicate feature_tag in {raw_tags!r} for gold word {word!r} in {path.name}"
            )
        tags = tuple(tag_parts)
        _require_nonempty_text(row["citation"], "citation", word, path.name)
        _validate_optional_text(row["notes"], "notes", word, path.name)

        records.append(
            GoldRecord(
                word=word,
                period=period,
                ea_ir=ea_ir,
                expected_primary=row["expected_primary"],
                expected_variants=variants,
                feature_tags=tags,
                citation=row["citation"],
                notes=row["notes"],
            )
        )

    return tuple(records)
