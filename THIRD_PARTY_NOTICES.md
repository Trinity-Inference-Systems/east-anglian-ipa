# Third-Party Notices

This toolchain compiles Traditional East Anglian IPA lexicons by lifting and
transforming three open-licensed reference pronunciation dictionaries. Raw
copies are not committed to git; run `scripts/fetch_seed_lexicons.py` to
download and SHA-256 verify them against `data/raw/manifest.json`.

## Britfone (`britfone.main.3.0.1.csv`)
- Source: https://github.com/JoseLlarena/Britfone
- License: MIT License
- Role: Primary British English (RP/SSBE) IPA seed lexicon (preserves `CURE` `ʊə`).

## ipa-dict (`en_UK.txt`)
- Source: https://github.com/open-dict-data/ipa-dict
- License: MIT License
- Role: Broad-coverage British English (`en_UK`) IPA fallback lexicon.

## CMU Pronouncing Dictionary (`cmudict.dict`)
- Source: https://github.com/cmusphinx/cmudict
- License: BSD-2-Clause License
- Role: Rhotic North American ARPABET structural cross-check for underlying `/r/`, `TRAP`/`BATH`, `LOT`/`CLOTH`, and `CURE`.

## Dialectology Authorities
Curated lexical sets, historical splits, dialect words, and place names in
`data/tables/` and `data/gold/` are compiled from published descriptive work:
- Forby, R. (1830). *The Vocabulary of East Anglia* (2 vols.). London: J. B. Nichols and Son.
- Ellis, A. J. (1889). *On Early English Pronunciation, Part V*. London: Trübner & Co.
- Orton, H., & Tilling, P. M. (Eds.). (1969-1971). *Survey of English Dialects (B): Vol. 3, The East Midland Counties and East Anglia*. Leeds: E. J. Arnold.
- Trudgill, P. (1974). *The Social Differentiation of English in Norwich*. Cambridge University Press.
- Trudgill, P. (2004). *The Norfolk Dialect*. Derby: Breedon Books.
- Trudgill, P. (2021). *East Anglian English*. De Gruyter Mouton.
