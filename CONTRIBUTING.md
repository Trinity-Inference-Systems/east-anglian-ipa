# Contributing

Pronunciations in `dist/` are generated deterministically from `src/ea_ipa/` and `data/tables/`. Do not hand-edit files in `dist/`.

## Adding dialect words, place names, or overrides

1. Pick the right table under `data/tables/`:
   - `dialect_lexis_and_toponyms.tsv`: Traditional East Anglian vocabulary and place names (requires an explicit EA-IR string and a published source citation such as Forby 1830, Trudgill 2004/2021, Ellis 1889, or SED Vol. 3).
   - `short_u_goat_goose.tsv`: East Anglian Short `/ʊ/` inclusions and exclusions.
   - `short_nurse_checked.tsv`: Checked `[ɐ]` vs open `[ɜː]` `NURSE` entries.
   - `face_goat_exceptions.tsv`: Historical `FACE I/II` and `GOAT I/II` overrides.
   - `l_loss_old.tsv`, `w_loss.tsv`, `short_vowel_shifts.tsv`, `forby_paragoge.tsv`: lexical sets for specific historical rules.
2. Add at least one hand-checked benchmark row to `data/gold/tea_early19_gold.tsv` and `data/gold/tea_late19_early20_gold.tsv`.
3. Verify the trace with `uv run ea-ipa trace <word>`.

## Dialect guardrails

This project targets Traditional East Anglian only. Do not add forms from modern dedialectalised Norfolk, Suffolk, urban Norwich, Estuary English, or RP (`[ʋ]`, dark `[ɫ]`, HAPPY-tensing, TH-fronting, urban `/h/`-dropping). Keep `tea_early19` and `tea_late19_early20` strictly separated.

## Before opening a PR or MR

```bash
uv run ruff check src tests scripts
uv run mypy src tests scripts
uv run pytest
```
