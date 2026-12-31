"""Tests for Kokoro-82M (Misaki en-GB), Coqui TTS VITS, and NVIDIA Magpie/NeMo adapters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ea_ipa.export.coqui_vits import (
    COQUI_ALLOWED_CHARS,
    export_coqui_vits,
    format_coqui_ipa,
)
from ea_ipa.export.magpie_nemo import (
    export_magpie_nemo,
    format_nemo_ipa_tokens,
    read_magpie_nemo_dict,
)
from ea_ipa.export.neural_tts import (
    KOKORO_82M_GB_ALLOWED_CHARS,
    export_neural_projected,
    project_ipa_string,
)
from ea_ipa.ipa_validate import tokenize_ipa
from ea_ipa.schema import LexiconEntry, Period


def _entry(
    word: str,
    period: Period,
    ipa: str,
    variants: tuple[str, ...] = (),
    lex_sets: tuple[str, ...] = (),
) -> LexiconEntry:
    return LexiconEntry(
        word=word,
        period=period,
        ipa_primary=ipa,
        ipa_variants=variants,
        ipa_tokens=tokenize_ipa(ipa, period),
        ea_ir=(),
        lexical_sets=lex_sets,
        flags=(),
        source="curated",
        derivation=(),
    )


def _sample_entries(period: Period) -> list[LexiconEntry]:
    if period == Period.EARLY19:
        return [
            _entry("church", period, "tʃɐtʃ", (), ("NURSE_CHK",)),
            _entry("daze", period, "deːz", (), ("FACE_I",)),
            _entry("days", period, "dæɪz", (), ("FACE_II",)),
            _entry("moan", period, "mʊun", (), ("GOAT_I",)),
            _entry("mown", period, "mʌʊn", (), ("GOAT_II",)),
            _entry("village", period, "ˈwɪlədʒ", (), ("KIT",)),
            _entry("bottle", period, "ˈbɑtl̩", (), ("LOT",)),
        ]
    return [
        _entry("church", period, "tʃɐtʃ", ("tʃɜːtʃ",), ("NURSE_CHK",)),
        _entry("daze", period, "deːz", (), ("FACE_I",)),
        _entry("days", period, "dæɪz", (), ("FACE_II",)),
        _entry("moan", period, "mʊun", (), ("GOAT_I",)),
        _entry("mown", period, "mʌʊn", (), ("GOAT_II",)),
        _entry("village", period, "ˈvɪlədʒ", ("ˈwɪlədʒ",), ("KIT",)),
        _entry("water", period, "ˈwɔːʔə", (), ("THOUGHT",)),
        _entry("paper", period, "ˈpeːˀpə", (), ("FACE_I",)),
        _entry("bottle", period, "ˈbɑʔl̩", (), ("LOT",)),
    ]


def test_kokoro_82m_gb_misaki_symbols_and_contrasts(tmp_path: Path) -> None:
    for period in (Period.EARLY19, Period.LATE19_EARLY20):
        entries = _sample_entries(period)
        lex_p, rep_p, report = export_neural_projected(
            entries, period, "kokoro_82m_gb", tmp_path / period.value
        )
        assert lex_p.exists() and rep_p.exists()
        assert report.total_entries == len(entries)
        data = json.loads(lex_p.read_text(encoding="utf-8"))
        lex = data["lexicon"]
        # Misaki single-char affricates and British FACE I/II & GOAT I/II contrast preservation
        assert lex["church"] == "ʧʌʧ"
        assert lex["daze"] == "dɛːz"
        assert lex["days"] == "dAz"
        assert lex["daze"] != lex["days"]
        assert lex["moan"] == "muːn"
        assert lex["mown"] == "mQn"
        assert lex["moan"] != lex["mown"]
        # Every emitted character must belong to hexgrad/Kokoro-82M British vocab
        for word, proj in lex.items():
            illegal = set(proj) - KOKORO_82M_GB_ALLOWED_CHARS
            assert not illegal, f"{word}: OOV Kokoro-82M chars {illegal!r} in {proj!r}"


def test_kokoro_82m_gb_no_oov_on_complex_clusters() -> None:
    for ipa in ("ˈkæəʌʊt", "ˈkɑɪə", "ˈbɑʔʃɑʔ", "ˈdʒɒɪfəl", "ˈmɛʉθ"):
        proj, _ = project_ipa_string(ipa, Period.LATE19_EARLY20, "kokoro_82m_gb")
        assert not (set(proj) - KOKORO_82M_GB_ALLOWED_CHARS), proj


def test_coqui_vits_near_zero_loss_export_and_characters_config(tmp_path: Path) -> None:
    for period in (Period.EARLY19, Period.LATE19_EARLY20):
        entries = _sample_entries(period)
        lex_p, chars_p, rep_p, report = export_coqui_vits(
            entries, period, tmp_path / period.value
        )
        assert lex_p.exists() and chars_p.exists() and rep_p.exists()
        lex = json.loads(lex_p.read_text(encoding="utf-8"))["lexicon"]
        # Core East Anglian vowel contrasts preserved ZERO-LOSS in Coqui IPAPhonemes
        assert lex["church"]["ipa"] == "tʃɐtʃ"
        assert lex["daze"]["ipa"] == "deːz"
        assert lex["days"]["ipa"] == "dæɪz"
        assert lex["moan"]["ipa"] == "mʊun"
        assert lex["mown"]["ipa"] == "mʌʊn"
        if period == Period.LATE19_EARLY20:
            assert lex["water"]["ipa"] == "ˈwɔːʔə"
            assert lex["paper"]["ipa"] == "ˈpeːʔpə"
            assert lex["bottle"]["ipa"] == "ˈbɑʔəl"
        else:
            assert lex["bottle"]["ipa"] == "ˈbɑtəl"
        chars_cfg = json.loads(chars_p.read_text(encoding="utf-8"))["characters"]
        assert chars_cfg["characters_class"] == "TTS.tts.utils.text.characters.IPAPhonemes"
        assert report.used_characters == chars_cfg["characters"]
        for entry in lex.values():
            assert not (set(entry["ipa"]) - COQUI_ALLOWED_CHARS)
            for v in entry["variants"]:
                assert not (set(v) - COQUI_ALLOWED_CHARS)


def test_coqui_vits_guards_period_and_duplicates(tmp_path: Path) -> None:
    e = _sample_entries(Period.EARLY19)[0]
    with pytest.raises(ValueError, match="Period mismatch"):
        export_coqui_vits([e], Period.LATE19_EARLY20, tmp_path)
    with pytest.raises(ValueError, match="Duplicate headword"):
        export_coqui_vits([e, e], Period.EARLY19, tmp_path)
    out, norms = format_coqui_ipa("ˈbɑʔʃɑʔ", Period.LATE19_EARLY20)
    assert out == "ˈbɑʔʃɑʔ" and norms == []


def test_magpie_nemo_export_and_round_trip(tmp_path: Path) -> None:
    for period in (Period.EARLY19, Period.LATE19_EARLY20):
        entries = _sample_entries(period)
        dict_p, phones_p, nim_p, rep_p, report = export_magpie_nemo(
            entries, period, tmp_path / period.value
        )
        assert dict_p.exists() and phones_p.exists() and nim_p.exists() and rep_p.exists()
        assert report.total_entries == len(entries)
        rt = read_magpie_nemo_dict(dict_p)
        assert len(rt) == len(entries)
        for e in entries:
            key = e.word.upper()
            assert key in rt
            assert rt[key][0] == format_nemo_ipa_tokens(e.ipa_primary, period)
            if e.ipa_variants:
                assert len(rt[key]) == 1 + len(e.ipa_variants)
        nim = json.loads(nim_p.read_text(encoding="utf-8"))
        assert nim["entry_count"] == len(entries)
        assert set(nim["custom_dictionary"].keys()) == {e.word for e in entries}


def test_magpie_nemo_guards_period_and_duplicates(tmp_path: Path) -> None:
    e = _sample_entries(Period.EARLY19)[0]
    with pytest.raises(ValueError, match="Period mismatch"):
        export_magpie_nemo([e], Period.LATE19_EARLY20, tmp_path)
    with pytest.raises(ValueError, match="Duplicate headword"):
        export_magpie_nemo([e, e], Period.EARLY19, tmp_path)
