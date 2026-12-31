# east-anglian-ipa

Rule-based IPA pronunciation dictionaries for Traditional East Anglian, built for neural TTS engines and forced aligners.

Traditional East Anglian is the historic dialect of Norfolk, Suffolk, northern Essex, and eastern Cambridgeshire. Most speech in the region has levelled toward modern Norfolk, Suffolk, or urban Norwich accents, and stock British English TTS models only produce RP or Southern Standard British English. This project was built to digitally preserve Traditional East Anglian in a machine-readable IPA format that neural speech systems can train on, align against, and synthesize from.

Every entry is compiled deterministically from British English and rhotic reference lexicons through ordered phonological rules and cited lexical tables, with no LLM-generated IPA. Phonological rules follow Peter Trudgill (1974, 2004, 2021) and Robert Forby (1830), cross-checked with A. J. Ellis (1889) and the Survey of English Dialects (Vol. 3). Features of modern Norwich, Estuary English, or RP (`[ʋ]`, dark `[ɫ]`, HAPPY-tensing, TH-fronting, urban `/h/`-dropping, merged `FACE` and `GOAT`) are excluded by rule and checked by the validator.

## Periods

The compiler builds two separate lexicons and does not combine them:

- `tea_early19` (~1780-1830, Forby): primary prevocalic `/v/ -> [w]` (*village* `ˈwɪlədʒ`, *very* `ˈwɛɹə`), unmerged `NEAR` (`[ɪə]`) and `SQUARE` (`[ɛə]`), no triphthong smoothing (*player* `ˈplæɪə`, *fire* `ˈfɒɪə`), oral voiceless stops without glottaling (*water* `ˈwɔːtə`, *paper* `ˈpeːpə`), and active Forby paragoge (*gown* `ɡɛʉn`, variant `ɡɛʉnd`).
- `tea_late19_early20` (~1880-1920, Trudgill / Ellis / SED): stressed triphthong smoothing (*player* `plæː`, *fire* `faː`, *going* `ɡɔːn` / `ɡɜːn`, *doing* `dɜːn`), post-vocalic `/t/ -> [ʔ]` and `/p, k/ -> [ˀp, ˀk]` (*water* `ˈwɔːʔə`, *paper* `ˈpeːˀpə`), `/v/ -> [w]` kept as a conservative alternate alongside `[v]`, and emerging `NEAR`/`SQUARE` `[ɛː]` and checked `NURSE` `[ɜː]` variants.

Both periods keep the core Traditional East Anglian phonology: the seventh short vowel `[ɐ]` in closed `NURSE` syllables (*church* `tʃɐtʃ`), unmerged `FACE I/II` (`[eː]` vs `[æɪ]`) and `GOAT I/II` (`[ʊu]` vs `[ʌʊ]`), East Anglian Short `/ʊ/` (*boat*, *home*, *road*, *roof*), fronted `GOOSE` (`[ʉː]`), backed `PRICE` (`[ɒɪ]`), fronted `MOUTH` (`[ɛʉ]`), unrounded `LOT` (`[ɑ]`) vs long `CLOTH` (`[ɔː]`), schwa in all unstressed syllables including `HAPPY` (`[ə]`), total yod-dropping (*music* `ˈmʉːzək`), `/h/`-retention, clear `[l]` in all positions, `/l/`-loss in *old/cold* (`[ʌʊd]`), and alveolar `-ing` (`[ən]`).

See `docs/PHONOLOGY.md` for the full phoneme inventory, Wells lexical set table, and rule order (`R01-R10`).

## Examples

| Word | `tea_early19` | `tea_late19_early20` | Notes |
|---|---|---|---|
| `daze` / `days` | `deːz` / `dæɪz` | `deːz` / `dæɪz` | `FACE I / II` split |
| `moan` / `mown` | `mʊun` / `mʌʊn` | `mʊun` / `mʌʊn` | `GOAT I / II` split |
| `boat` / `home` | `bʊt` / `hʊm` | `bʊʔ` / `hʊm` | Short `/ʊ/` |
| `church` | `tʃɐtʃ` | `tʃɐtʃ` (`tʃɜːtʃ`) | Checked `NURSE` `[ɐ]` |
| `village` | `ˈwɪlədʒ` | `ˈvɪlədʒ` (`ˈwɪlədʒ`) | Prevocalic `/v/ -> [w]` |
| `water` / `paper` | `ˈwɔːtə` / `ˈpeːpə` | `ˈwɔːʔə` / `ˈpeːˀpə` | Glottaling and reinforcement |
| `player` / `fire` | `ˈplæɪə` / `ˈfɒɪə` | `plæː` / `faː` | Smoothing |
| `going` / `doing` | `ˈɡʊuən` / `ˈdʉːən` | `ɡɔːn` (`ɡɜːn`) / `dɜːn` | Smoothing, alveolar `-ing` |
| `music` / `beauty` | `ˈmʉːzək` / `ˈbʉːtə` | `ˈmʉːzəˀk` / `ˈbʉːʔə` | Yod-dropping, `HAPPY [ə]` |
| `old` / `cold` | `ʌʊd` / `kʌʊd` | `ʌʊd` / `kʌʊd` | Historical `/l/`-loss |
| `norwich` / `wymondham` | `ˈnɑɹədʒ` / `ˈwɪndəm` | `ˈnɑɹədʒ` / `ˈwɪndəm` | Local toponyms |
| `mawther` / `squit` / `bor` | `ˈmɔːðə` / `skwɪt` / `bɜː` | `ˈmɔːðə` / `skwɪʔ` / `bɜː` | Dialect lexis |

## Usage

Requires Python 3.12+ and `uv`.

```bash
uv sync --extra dev

# Download and SHA-256 verify the UK/CMU seed lexicons into data/raw/
uv run python scripts/fetch_seed_lexicons.py

# Print the EA-IR lift and rule derivation for a single word
uv run ea-ipa trace church
uv run ea-ipa trace water

# Build both period lexicons, audit reports, and speech adapters into dist/
uv run ea-ipa build --out dist --adapters

# Package compressed release archives + SHA256SUMS.txt into releases/
uv run python scripts/package_releases.py

# Run tests and static checks
uv run pytest
uv run ruff check src tests
uv run mypy src tests
```

## Outputs

`ea-ipa build --out dist --adapters` writes separate files for each period:

- `dist/canonical/`: TSV, JSON, and JSONL lexicons with primary IPA, variants, token sequences, lexical sets, and rule traces.
- `dist/adapters/neural_tts/native/`: full canonical IPA and `phoneme_id_map.json` for training or fine-tuning a dialect model without losing contrasts.
- `dist/adapters/neural_tts/kokoro_82m_gb/`: mapped to `hexgrad/Kokoro-82M` Misaki British English (`lang_code='b'`) symbols (`A, I, Q, W, Y, ʧ, ʤ`) with a collapse report.
- `dist/adapters/coqui_vits/`: Coqui TTS `IPAPhonemes` lexicon (keeping East Anglian vowel contrasts intact) plus a `characters.json` config block.
- `dist/adapters/magpie_nemo/`: NeMo `IpaG2p` `dict.txt` and `phonemes.txt` for Magpie-TTS fine-tuning, plus a stock-projected NIM `custom_dictionary` JSON.
- `dist/adapters/neural_tts/kokoro_gb/`, `piper_en_gb/`: stock British checkpoint projections with per-phoneme collapse reports.
- `dist/adapters/mfa/`: Montreal Forced Aligner `.dict` files and phone lists.
- `dist/adapters/espeak_ng/`: bijective custom dialect list and `phspec.json`.
- `dist/audit/`: per-period phoneme histograms, split ratios, validation counts, and `period_diff.json`.

Compiled dictionaries (~258 MB uncompressed) are excluded from git history and distributed as compressed `.tar.gz` release archives (one per period) or built locally with `ea-ipa build`.

## Data and scope

Each period compiles 67,378 entries from Britfone, `ipa-dict` (`en_UK`), and CMUdict (used for rhoticity and historical vowel cross-checks), plus 67 curated East Anglian dialect words and place names in `data/tables/`. That covers a broad base vocabulary, not all of English. Rare loanwords, unlisted place names, and sub-regional forms can still fall out of distribution; overrides go in `data/tables/*.tsv` and hand-checked benchmark entries live in `data/gold/*.tsv`.

## Repository layout

- `src/ea_ipa/`: ingestor, EA-IR lifter, ordered rule engine (`R01-R10`), period profiles, post-lexical sandhi module, validator, audit scripts, and export adapters.
- `data/tables/`: cited TSV lexical tables (short `/ʊ/`, checked `NURSE`, `FACE`/`GOAT` exceptions, `/l/`-loss, `/w/`-loss, short-vowel raising, Forby paragoge, dialect lexis and toponyms).
- `data/gold/`: hand-verified benchmark pronunciations (108 early, 111 late).
- `data/raw/manifest.json`: pinned URLs, licenses, and SHA-256 hashes for the upstream seed lexicons.
- `docs/`: phonological reference (`PHONOLOGY.md`).
- `scripts/`: seed lexicon downloader and release archive packager.
- `tests/`: unit, group, property-based (`hypothesis`), adapter round-trip, and regression tests.

## Licensing

- Source code (`src/`, `scripts/`, `tests/`): MIT License (`LICENSE`).
- Curated dialect tables, gold benchmarks, and compiled lexicons (`data/tables/`, `data/gold/`, `dist/`): Creative Commons Attribution 4.0 International (`LICENSE-DATA`).
- Upstream seed lexicons (`Britfone`, `ipa-dict`, `CMUdict`): see `THIRD_PARTY_NOTICES.md`.

## Sources

- Forby, R. (1830). *The Vocabulary of East Anglia* (2 vols.). London: J. B. Nichols and Son.
- Ellis, A. J. (1889). *On Early English Pronunciation, Part V: The Existing Phonology of English Dialects*. London: Trübner & Co.
- Orton, H., & Tilling, P. M. (Eds.). (1969-1971). *Survey of English Dialects (B): The Basic Material, Vol. 3: The East Midland Counties and East Anglia*. Leeds: E. J. Arnold.
- Trudgill, P. (1974). *The Social Differentiation of English in Norwich*. Cambridge University Press.
- Trudgill, P. (2004). *The Norfolk Dialect*. Derby: Breedon Books.
- Trudgill, P. (2021). *East Anglian English*. De Gruyter Mouton.
