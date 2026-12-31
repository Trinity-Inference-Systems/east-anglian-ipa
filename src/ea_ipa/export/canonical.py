"""Canonical IPA TSV, JSON, and JSONL writers and strict round-trip readers."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ea_ipa.ipa_validate import (
    is_ctrl_char as _is_ctrl,
)
from ea_ipa.ipa_validate import (
    validate_lexicon_entry,
)
from ea_ipa.schema import DerivationStep, LexiconEntry, Period

TSV_COLUMNS: tuple[str, ...] = (
    "word",
    "ipa_primary",
    "ipa_variants",
    "period",
    "lexical_sets",
    "flags",
    "source",
)


def _sanitize_tsv_field(value: str) -> str:
    """Reject ASCII control characters (0x00-0x1F and DEL 0x7F) in TSV fields (M9/L3)."""
    if any(_is_ctrl(ch) for ch in value):
        raise ValueError(f"Illegal control character in TSV field: {value!r}")
    return value


def _sanitize_delimited_items(items: Sequence[str], delimiter: str, field_name: str) -> str:
    """Join sequence items while forbidding the delimiter inside individual items."""
    for item in items:
        if delimiter in item:
            raise ValueError(
                f"Illegal delimiter {delimiter!r} inside {field_name} item: {item!r}"
            )
    return _sanitize_tsv_field(delimiter.join(items))


def _validate_entry_ipa(entry: LexiconEntry, context: str) -> None:
    validate_lexicon_entry(entry, context)


def _validate_unique_entries(entries: Sequence[LexiconEntry], context: str) -> None:
    seen: set[str] = set()
    for entry in entries:
        _validate_entry_ipa(entry, context)
        if entry.word in seen:
            raise ValueError(f"Duplicate headword {entry.word!r} in {context}")
        seen.add(entry.word)


def write_canonical_tsv(entries: Sequence[LexiconEntry], path: Path) -> int:
    """Write a single-period canonical IPA TSV lexicon (UTF-8 NFC, sorted by word)."""
    if not entries:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\t".join(TSV_COLUMNS) + "\n", encoding="utf-8")
        return 0

    periods = {e.period for e in entries}
    if len(periods) != 1:
        raise ValueError(f"Refusing to mix periods in one TSV file: {periods}")

    ordered = sorted(entries, key=lambda e: e.word)
    _validate_unique_entries(ordered, f"write_canonical_tsv:{path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(TSV_COLUMNS) + "\n")
        for entry in ordered:
            fields = (
                _sanitize_tsv_field(entry.word),
                _sanitize_tsv_field(entry.ipa_primary),
                _sanitize_delimited_items(entry.ipa_variants, "|", "ipa_variants"),
                _sanitize_tsv_field(entry.period.value),
                _sanitize_delimited_items(entry.lexical_sets, ",", "lexical_sets"),
                _sanitize_delimited_items(entry.flags, ",", "flags"),
                _sanitize_tsv_field(entry.source),
            )
            handle.write("\t".join(fields) + "\n")
    return len(ordered)


def read_canonical_tsv(path: Path) -> tuple[LexiconEntry, ...]:
    """Read and strictly validate a single-period canonical IPA TSV lexicon."""
    entries: list[LexiconEntry] = []
    seen_periods: set[Period] = set()
    seen_words: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        raw_text = handle.read()
    if any(_is_ctrl(ch) and ch not in ("\n", "\r", "\t") for ch in raw_text):
        raise ValueError(f"Illegal control character in canonical TSV {path}")
    # Normalize CRLF only; bare CR is rejected as an illegal control character (P17-M1/P19-M1)
    norm_text = raw_text.replace("\r\n", "\n")
    if "\r" in norm_text:
        raise ValueError(f"Illegal carriage-return control character in canonical TSV {path}")
    if norm_text.endswith("\n"):
        norm_text = norm_text[:-1]
    if not norm_text:
        raise ValueError(f"Invalid TSV header in {path}: None")
    raw_lines = norm_text.split("\n")
    for raw_lineno, raw_line in enumerate(raw_lines, start=1):
        if raw_line == "":
            raise ValueError(f"Blank line in canonical TSV at {path}:{raw_lineno}")
    reader = csv.DictReader(raw_lines, delimiter="\t", quoting=csv.QUOTE_NONE)
    if reader.fieldnames is None or tuple(reader.fieldnames) != TSV_COLUMNS:
        raise ValueError(f"Invalid TSV header in {path}: {reader.fieldnames}")
    for lineno, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"Malformed column count at {path}:{lineno}")
        for col in TSV_COLUMNS:
            _sanitize_tsv_field(row[col])
        period = Period(row["period"])
        seen_periods.add(period)
        if len(seen_periods) > 1:
            raise ValueError(f"Mixed periods detected in {path}:{lineno}: {seen_periods}")
        raw_flags = row["flags"]
        if raw_flags == "":
            flags: tuple[str, ...] = ()
        else:
            flag_parts = raw_flags.split(",")
            if any(f == "" for f in flag_parts):
                raise ValueError(
                    f"Empty metadata slot in flags {raw_flags!r} at {path}:{lineno}"
                )
            flags = tuple(flag_parts)
        raw_sets = row["lexical_sets"]
        if raw_sets == "":
            lexical_sets: tuple[str, ...] = ()
        else:
            set_parts = raw_sets.split(",")
            if any(s == "" for s in set_parts):
                raise ValueError(
                    f"Empty metadata slot in lexical_sets {raw_sets!r} at {path}:{lineno}"
                )
            lexical_sets = tuple(set_parts)
        raw_variants = row["ipa_variants"]
        if raw_variants == "":
            variants: tuple[str, ...] = ()
        else:
            var_parts = raw_variants.split("|")
            if any(v == "" for v in var_parts):
                raise ValueError(
                    f"Empty variant slot in ipa_variants {raw_variants!r} at {path}:{lineno}"
                )
            if len(set(var_parts)) != len(var_parts):
                raise ValueError(
                    f"Duplicate variant in ipa_variants {raw_variants!r} at {path}:{lineno}"
                )
            variants = tuple(var_parts)
        entry = LexiconEntry(
            word=row["word"],
            period=period,
            ipa_primary=row["ipa_primary"],
            ipa_variants=variants,
            lexical_sets=lexical_sets,
            flags=flags,
            source=row["source"],
        )
        _validate_entry_ipa(entry, f"{path}:{lineno}")
        if entry.word in seen_words:
            raise ValueError(f"Duplicate headword {entry.word!r} at {path}:{lineno}")
        seen_words.add(entry.word)
        entries.append(entry)
    return tuple(entries)


def _entry_to_dict(entry: LexiconEntry, *, include_derivation: bool) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "word": entry.word,
        "period": entry.period.value,
        "ipa_primary": entry.ipa_primary,
        "ipa_variants": list(entry.ipa_variants),
        "ipa_tokens": list(entry.ipa_tokens),
        "ea_ir": list(entry.ea_ir),
        "lexical_sets": list(entry.lexical_sets),
        "flags": list(entry.flags),
        "source": entry.source,
    }
    if include_derivation:
        obj["derivation"] = [
            {
                "rule_id": step.rule_id,
                "before": list(step.before),
                "after": list(step.after),
                "note": step.note,
            }
            for step in entry.derivation
        ]
    return obj


def _require_str(obj: dict[str, Any], key: str, *, required: bool = True, default: str = "") -> str:
    if key not in obj:
        if required:
            raise ValueError(f"Missing required field {key!r} in JSON entry")
        return default
    val = obj[key]
    if not isinstance(val, str):
        raise ValueError(f"Field {key!r} must be a string, got {type(val).__name__}")
    return val


def _require_str_list(obj: dict[str, Any], key: str, *, required: bool = False) -> tuple[str, ...]:
    if key not in obj:
        if required:
            raise ValueError(f"Missing required list field {key!r} in JSON entry")
        return ()
    val = obj[key]
    if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
        raise ValueError(f"Field {key!r} must be a list of strings, got {type(val).__name__}")
    return tuple(val)


def _dict_to_entry(obj: Any) -> LexiconEntry:
    if not isinstance(obj, dict):
        raise ValueError(f"JSON entry must be an object, got {type(obj).__name__}")
    raw_deriv = obj.get("derivation", [])
    if not isinstance(raw_deriv, list):
        raise ValueError(f"Field 'derivation' must be a list, got {type(raw_deriv).__name__}")
    deriv_steps: list[DerivationStep] = []
    for d in raw_deriv:
        if not isinstance(d, dict):
            raise ValueError(
                f"Derivation step must be an object, got {type(d).__name__}"
            )
        rule_id = _require_str(d, "rule_id")
        if not rule_id or any(ch.isspace() for ch in rule_id):
            raise ValueError(
                f"Derivation step 'rule_id' must be non-empty and free of whitespace: {rule_id!r}"
            )
        before_toks = _require_str_list(d, "before", required=True)
        after_toks = _require_str_list(d, "after", required=True)
        if not before_toks or not after_toks:
            raise ValueError("Empty sequence in derivation step 'before'/'after'")
        if any(t == "" for t in (*before_toks, *after_toks)):
            raise ValueError("Empty token in derivation step 'before'/'after'")
        if any(any(ch.isspace() for ch in t) for t in (*before_toks, *after_toks)):
            raise ValueError("Illegal whitespace in derivation step 'before'/'after'")
        note_str = _require_str(d, "note", required=False, default="")
        if note_str and (not note_str.strip() or note_str != note_str.strip()):
            raise ValueError(f"Illegal whitespace in derivation step 'note': {note_str!r}")
        deriv_steps.append(
            DerivationStep(
                rule_id=rule_id,
                before=before_toks,
                after=after_toks,
                note=note_str,
            )
        )
    return LexiconEntry(
        word=_require_str(obj, "word"),
        period=Period(_require_str(obj, "period")),
        ipa_primary=_require_str(obj, "ipa_primary"),
        ipa_variants=_require_str_list(obj, "ipa_variants"),
        ipa_tokens=_require_str_list(obj, "ipa_tokens"),
        ea_ir=_require_str_list(obj, "ea_ir"),
        lexical_sets=_require_str_list(obj, "lexical_sets"),
        flags=_require_str_list(obj, "flags"),
        source=_require_str(obj, "source", required=False, default=""),
        derivation=tuple(deriv_steps),
    )


def write_canonical_json(
    entries: Sequence[LexiconEntry],
    path: Path,
    *,
    include_derivation: bool = False,
) -> int:
    """Write a structured canonical JSON lexicon with period metadata."""
    periods = {e.period for e in entries}
    if len(periods) > 1:
        raise ValueError(f"Refusing to mix periods in one JSON file: {periods}")
    period_str = next(iter(periods)).value if periods else "empty"
    ordered = sorted(entries, key=lambda e: e.word)
    _validate_unique_entries(ordered, f"write_canonical_json:{path.name}")
    payload = {
        "schema_version": "1.0.0",
        "dialect": "Traditional East Anglian",
        "period": period_str,
        "entry_count": len(ordered),
        "entries": [
            _entry_to_dict(e, include_derivation=include_derivation) for e in ordered
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return len(ordered)


def read_canonical_json(path: Path) -> tuple[LexiconEntry, ...]:
    """Read and strictly validate a single-period structured canonical JSON lexicon."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        raw_text = handle.read()
    if any(_is_ctrl(ch) and ch not in ("\n", "\r", "\t") for ch in raw_text):
        raise ValueError(f"Illegal control character in canonical JSON {path}")
    if "\r" in raw_text.replace("\r\n", "\n"):
        raise ValueError(f"Illegal carriage-return control character in canonical JSON {path}")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Canonical JSON root must be an object in {path}")
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError(f"Canonical JSON 'entries' must be a list in {path}")
    if "period" not in data:
        raise ValueError(f"Missing required 'period' header in canonical JSON {path}")
    declared_period = data["period"]
    if not isinstance(declared_period, str):
        raise ValueError(f"Canonical JSON 'period' must be a string in {path}")
    if declared_period != "empty":
        # Validate period header even when entries list is empty (M9)
        Period(declared_period)
    if declared_period == "empty" and raw_entries:
        raise ValueError(f"Contradictory period='empty' on non-empty JSON lexicon {path}")
    if "entry_count" not in data:
        raise ValueError(f"Missing required 'entry_count' header in canonical JSON {path}")
    declared_count = data["entry_count"]
    if (
        isinstance(declared_count, bool)
        or not isinstance(declared_count, int)
        or declared_count != len(raw_entries)
    ):
        raise ValueError(
            f"entry_count mismatch in JSON {path}: declared {declared_count!r}, "
            f"actual {len(raw_entries)}"
        )
    entries: list[LexiconEntry] = []
    seen_periods: set[Period] = set()
    seen_words: set[str] = set()
    for idx, item in enumerate(raw_entries):
        entry = _dict_to_entry(item)
        seen_periods.add(entry.period)
        if len(seen_periods) > 1:
            raise ValueError(f"Mixed periods in JSON {path}: {seen_periods}")
        if declared_period and declared_period != "empty" and entry.period.value != declared_period:
            raise ValueError(
                f"Entry period {entry.period.value!r} mismatches file period "
                f"{declared_period!r} in {path}"
            )
        _validate_entry_ipa(entry, f"{path}[{idx}]")
        if entry.word in seen_words:
            raise ValueError(f"Duplicate headword {entry.word!r} in JSON {path}[{idx}]")
        seen_words.add(entry.word)
        entries.append(entry)
    return tuple(entries)


def write_canonical_jsonl(
    entries: Sequence[LexiconEntry],
    path: Path,
    *,
    include_derivation: bool = True,
) -> int:
    """Write streaming JSONL canonical lexicon (one record per line, optional derivation traces)."""
    periods = {e.period for e in entries}
    if len(periods) > 1:
        raise ValueError(f"Refusing to mix periods in one JSONL file: {periods}")
    ordered = sorted(entries, key=lambda e: e.word)
    _validate_unique_entries(ordered, f"write_canonical_jsonl:{path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in ordered:
            handle.write(
                json.dumps(
                    _entry_to_dict(entry, include_derivation=include_derivation),
                    ensure_ascii=False,
                )
                + "\n"
            )
    return len(ordered)


def read_canonical_jsonl(path: Path) -> tuple[LexiconEntry, ...]:
    """Read and strictly validate a single-period streaming JSONL canonical lexicon."""
    out: list[LexiconEntry] = []
    seen_periods: set[Period] = set()
    seen_words: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            if raw_line.endswith("\r\n"):
                body = raw_line[:-2]
            elif raw_line.endswith("\n"):
                body = raw_line[:-1]
            else:
                body = raw_line
            if any(_is_ctrl(ch) and ch != "\t" for ch in body):
                raise ValueError(f"Illegal control character in JSONL {path}:{lineno}")
            line = body.strip(" \t")
            if not line:
                continue
            entry = _dict_to_entry(json.loads(line))
            seen_periods.add(entry.period)
            if len(seen_periods) > 1:
                raise ValueError(f"Mixed periods in JSONL {path}:{lineno}: {seen_periods}")
            _validate_entry_ipa(entry, f"{path}:{lineno}")
            if entry.word in seen_words:
                raise ValueError(f"Duplicate headword {entry.word!r} in JSONL {path}:{lineno}")
            seen_words.add(entry.word)
            out.append(entry)
    return tuple(out)
