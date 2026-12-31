# Traditional East Anglian Phonology Reference

This document summarizes the phonological system encoded by `ea-ipa` for both historical periods (`tea_early19` and `tea_late19_early20`). All rules and lexical splits follow Peter Trudgill (1974, 2004, 2021) and Robert Forby (1830), cross-checked with A. J. Ellis (1889) and the Survey of English Dialects (Vol. 3).

## Dialect boundaries

Traditional East Anglian is treated here as its own dialect, separate from modern Norfolk, Suffolk, and urban Norwich speech. The validator (`src/ea_ipa/ipa_validate.py`) explicitly rejects modern Norwich, Estuary English, and RP symbols:

- No labiodental `[ʋ]` (modern Norwich `/r/` realization)
- No velarized dark `[ɫ]` (Traditional East Anglian uses clear `[l]` in all positions)
- No RP merged diphthongs (`[eɪ]`, `[əʊ]`, `[aɪ]`, `[aʊ]`, `[ʊə]`) or monophthongal `[iː]`, `[uː]`, `[ɑː]`
- No standalone rounded `LOT` `[ɒ]` (unrounded `[ɑ]` in `LOT`, long `[ɔː]` in `CLOTH`)
- No HAPPY-tensing (all unstressed syllables reduce to `[ə]`)
- No TH-fronting (`[θ, ð]` remain dental)
- No urban Norwich `/h/`-dropping (initial `/h/` is retained in lexical words)
- Strict non-rhoticity in citation forms, with linking and intrusive `/r/` handled at the phrase layer (`src/ea_ipa/postlex.py`)

## Period split

Two periods are compiled separately and never combined:

| Feature | `tea_early19` (~1780-1830) | `tea_late19_early20` (~1880-1920) |
|---|---|---|
| Prevocalic `/v/` | Primary `[w]` (`village` `ˈwɪlədʒ`, `seven` `ˈsɛwən`) | Primary `[v]`, conservative `[w]` variant |
| `NEAR` vs `SQUARE` | Strictly unmerged (`[ɪə]` vs `[ɛə]`; `[ɛː]` forbidden) | Primary unmerged, emerging `[ɛː]` variant |
| Checked `NURSE` `[ɐ]` | `[ɐ]` (`church` `tʃɐtʃ`) | Primary `[ɐ]`, emerging `[ɜː]` variant |
| Stressed smoothing | Absent (`[æː]` forbidden; `player` `ˈplæɪə`) | Active (`player` `plæː`, `fire` `faː`, `doing` `dɜːn`, `going` `ɡɔːn ~ ɡɜːn`) |
| Glottaling / reinforcement | Absent (`ʔ, ˀp, ˀt, ˀk` forbidden) | Active post-vocalic `/t/ -> [ʔ]` and `/p, k/ -> [ˀp, ˀk]` |
| Forby paragoge | Active variant (`gown` `ɡɛʉn ~ ɡɛʉnd`) | Archaic alternate variant |

## Wells lexical set realizations

### Checked short vowels (7-vowel system)

Traditional East Anglian has a seventh checked short vowel `[ɐ]` in closed `NURSE` syllables (historically ME `/ir, ur/` before a tautosyllabic consonant).

| Lexical set | EA-IR | IPA | Examples |
|---|---|---|---|
| `KIT` | `KIT` | `ɪ` | *bit* `bɪt` / `bɪʔ` |
| `DRESS` | `DRESS` / `DRESS_RAISED` | `ɛ` / `ɪ` | *bed* `bɛd`; *head* `hɪd`, *get* `ɡɪt` / `ɡɪʔ`, *yes* `jɪs` |
| `TRAP` | `TRAP` / `TRAP_RAISED` | `æ` / `ɛ` | *cat* `kæt` / `kæʔ`; *apple* `ˈɛpl̩`, *catch* `kɛtʃ` |
| `LOT` | `LOT` | `ɑ` | *lot* `lɑt` / `lɑʔ`, *top* `tɑp` / `tɑˀp` |
| `STRUT` | `STRUT` | `ʌ` | *cup* `kʌp` / `kʌˀp` |
| `FOOT` | `FOOT` | `ʊ` | *foot* `fʊt` / `fʊʔ` |
| `NURSE` (closed) | `NURSE_CHK` | `ɐ` | *church* `tʃɐtʃ`, *bird* `bɐd`, *first* `fɐst` |
| East Anglian Short `/ʊ/` | `SHORT_U` | `ʊ` | *boat* `bʊt` / `bʊʔ`, *home* `hʊm`, *road* `ɹʊd`, *roof* `ɹʊf` |

### Long vowels and diphthongs

| Lexical set | EA-IR | IPA | Examples |
|---|---|---|---|
| `FLEECE` | `FLEECE` | `ɪi` | *see* `sɪi`, *beet* `bɪit` / `bɪiʔ` |
| `GOOSE` | `GOOSE` | `ʉː` | *goose* `ɡʉːs`, *music* `ˈmʉːzək` / `ˈmʉːzəˀk` |
| `FACE I` (ME `/aː/`) | `FACE_I` | `eː` | *daze* `deːz`, *made* `meːd`, *face* `feːs` |
| `FACE II` (ME `/ai/`) | `FACE_II` | `æɪ` | *days* `dæɪz`, *maid* `mæɪd`, *rain* `ɹæɪn` |
| `GOAT I` (ME `/ɔː/`) | `GOAT_I` | `ʊu` | *moan* `mʊun`, *nose* `nʊuz`, *sole* `sʊul` |
| `GOAT II` (ME `/ɔu/`) | `GOAT_II` | `ʌʊ` | *mown* `mʌʊn`, *know* `nʌʊ`, *soul* `sʌʊl`, *old* `ʌʊd` |
| `PRICE` | `PRICE` | `ɒɪ` | *price* `pɹɒɪs`, *night* `nɒɪt` / `nɒɪʔ` |
| `MOUTH` | `MOUTH` | `ɛʉ` | *mouth* `mɛʉθ`, *house* `hɛʉs` |
| `CHOICE` | `CHOICE` | `ɔɪ` | *choice* `tʃɔɪs`, *boy* `bɔɪ` |
| `START` / `BATH` / `PALM` | `START` / `BATH` / `PALM` | `aː` | *bath* `baːθ`, *start* `staːt` / `staːʔ` |
| `CLOTH` / `THOUGHT` / `NORTH` / `FORCE` | `CLOTH` / `THOUGHT` / ... | `ɔː` | *off* `ɔːf`, *office* `ˈɔːfəs`, *thought* `θɔːt` / `θɔːʔ` |
| `NURSE` (open / ME `/er/`) | `NURSE_OPEN` | `ɜː` | *fur* `fɜː`, *stir* `stɜː`, *herb* `hɜːb` |
| `NEAR` | `NEAR` | `ɪə` (`ɛː` late var.) | *near* `nɪə`, *beer* `bɪə` |
| `SQUARE` | `SQUARE` | `ɛə` (`ɛː` late var.) | *square* `skwɛə`, *care* `kɛə` |
| `CURE` | `CURE` | `ɜː` | *pure* `pɜː`, *sure* `ʃɜː`, *jury* `ˈdʒɜːɹə` |

### Unstressed vowels

Traditional East Anglian neutralizes unstressed syllables to schwa `[ə]`:
- `HAPPY`, `COMMA`, `LETTER`, `WEAK_KIT`, `WEAK_U`, and unstressed `-ow` (*window* `ˈwɪndə`, *borrowing* `ˈbɑɹəwən`) map to `[ə]`.
- Unstressed `/ɪə/` hiatus (*easier*, *media*, *brilliance*) maps to `UNSTRESSED_IA` `[ɪə]`.

## Ordered rule pipeline (`src/ea_ipa/rules.py`)

Each entry is first lifted from `(orthography, en-UK IPA, CMUdict)` into an explicit intermediate representation (`EA-IR`) in `src/ea_ipa/lift.py`, then passed through deterministic ordered rules:

1. `R01_w_loss`: Historical `/w/`-loss initially before `/ʊ/` (*woman*, *wood*, *wool*) and medially in unstressed syllables (*forward*, *backward*, *edward*, *norwich*). Runs before `R03` so `/v/ -> [w]` does not feed `/w/`-loss.
2. `R02_total_yod_drop`: Total yod-dropping after all consonants before `GOOSE` / `CURE` / `WEAK_U` (*music* `ˈmʉːzək`, *beauty* `ˈbʉːtə`, *tune* `tʉːn`, *view* `wʉː` / `vʉː`). Runs before `R03` so *view* feeds `/v/ -> [w]`.
3. `R03_vw_merger` (primary in `tea_early19`, variant in `tea_late19_early20`): Prevocalic `/v/ -> [w]`; before syllabic `[l̩, n̩]` expands to `[wəl, wən]` (*navelwort*, *seven*). Coda `/v/` (*five*, *love*) stays `[v]`.
4. `R04_l_loss_old`: Deletes historical `L_OLD` before `/d/` in *old, cold, told, fold, hold, sold, bold, gold, scold* (`[ʌʊd]`).
5. `R05_non_rhotic_coda_r`: Deletes citation-form post-vocalic `R_CODA` (preserved in EA-IR for phrase-level linking `/r/` in `postlex.py`).
6. `R06_alveolar_ing`: Unstressed `-ing/-ings/-ingly` (`NG_UNSTRESSED`) realizes as alveolar `[n]`.
7. `R07a_syllabic_lateral` / `R07b_syllabic_nasal`: Post-obstruent coda/pre-consonantal clear `[l̩]` and coronal `[n̩]`.
8. `R08_realize_segments`: Maps EA-IR tokens to period-valid IPA tokens (`NURSE_CHK` falls back to `[ɜː]` if open or unstressed).
9. `R09_smoothing` (`tea_late19_early20` only): Contracts stressed `V + ə` sequences (`æɪə -> æː`, `ɒɪə / ɛʉə -> aː`, `ɔɪə -> ɔː`, `ɪiə -> ɪə`, `ʉːə / ʌʊə / ʊuə -> ɜː`, local *going(s)* `ɡʊuən -> ɡɔːn ~ ɡɜːn`).
10. `R10_glottalization` (`tea_late19_early20` only): Post-vocalic non-foot-initial `/t/ -> [ʔ]` and `/p, k/ -> [ˀp, ˀk]` (using U+02C0 so `ˀp` never collides with `ʔ + p`).

## Speech adapter trade-offs

- **Zero-loss formats (`canonical/`, `neural_tts/native/`, `mfa/`, `espeak_ng/`, `magpie_nemo/*_dict.txt`):** Keep the full Traditional East Anglian contrast set intact. Use these for training new voices, fine-tuning, or forced alignment.
- **Near-zero-loss (`coqui_vits/`):** Coqui `IPAPhonemes` natively contains every Traditional East Anglian vowel and `[ʔ]`. Only `ˀC -> ʔC` and `l̩/n̩ -> əl/ən` are normalized (`0` OOV characters).
- **Stock checkpoint projections (`kokoro_82m_gb`, `kokoro_gb`, `piper_en_gb`, `magpie_nemo/*_nim_custom_dict.json`):** Lossy projections onto pretrained British/English model vocabularies so entries can be auditioned on stock weights immediately. Every projected export ships with a `*_loss_report.json` listing exact token collapse counts.
