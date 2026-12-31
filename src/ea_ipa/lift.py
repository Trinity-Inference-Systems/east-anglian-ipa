"""Deterministic metaphonemic lifter: (orthography, en-UK IPA, CMUdict) -> EA-IR.

Zero LLM generation: every historical split, lexical exception, stress re-anchoring,
positional compound-span resolution, vowel-aligned rhotic lookup, and phonotactic
disambiguation is computed strictly from deterministic rules + cited curated tables,
with explicit structured ambiguity logging.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ea_ipa.ingest import RawLexiconRecord
from ea_ipa.ipa_validate import validate_eair
from ea_ipa.schema import EAIR_CONSONANTS, EAIR_VOWELS, SYLLABIC_L_PRECEDERS
from ea_ipa.tables import CuratedTables

# Valid English onset clusters (Maximal Onset Principle for stress re-anchoring).
# ("S", "F") is allowed dynamically only for Greek 'sph-' loans so *transfer, crossfire*
# split cleanly as S + F.
_VALID_ONSET_2: frozenset[tuple[str, str]] = frozenset(
    {
        ("P", "R"), ("B", "R"), ("T", "R"), ("D", "R"), ("K", "R"), ("G", "R"),
        ("F", "R"), ("TH", "R"), ("SH", "R"),
        ("P", "L"), ("B", "L"), ("K", "L"), ("G", "L"), ("F", "L"), ("S", "L"),
        ("T", "W"), ("D", "W"), ("K", "W"), ("G", "W"), ("TH", "W"), ("S", "W"),
        ("S", "P"), ("S", "T"), ("S", "K"), ("S", "M"), ("S", "N"),
        # Consonants + yod /j/ (incl. SH/ZH/JH/CH/R+Y for *assures, abjure, luxurious, glomerulus*)
        ("P", "Y"), ("B", "Y"), ("T", "Y"), ("D", "Y"), ("K", "Y"), ("G", "Y"),
        ("F", "Y"), ("V", "Y"), ("M", "Y"), ("N", "Y"), ("L", "Y"), ("H", "Y"),
        ("S", "Y"), ("Z", "Y"), ("TH", "Y"), ("SH", "Y"), ("ZH", "Y"), ("JH", "Y"),
        ("CH", "Y"), ("R", "Y"),
    }
)

_VALID_ONSET_3: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("S", "P", "R"), ("S", "T", "R"), ("S", "K", "R"),
        ("S", "P", "L"), ("S", "K", "L"), ("S", "K", "W"),
        ("S", "P", "Y"), ("S", "T", "Y"), ("S", "K", "Y"),
        ("F", "L", "Y"), ("B", "L", "Y"), ("P", "L", "Y"),
        ("K", "L", "Y"), ("G", "L", "Y"), ("S", "L", "Y"),
    }
)

_STOP_CONSONANTS: frozenset[str] = frozenset({"P", "B", "T", "D", "K", "G"})
_SCHWA_EAIR: frozenset[str] = frozenset({"COMMA", "LETTER", "HAPPY", "WEAK_KIT", "WEAK_U"})

_UK_CONSONANT_MAP: dict[str, str] = {
    "p": "P",
    "b": "B",
    "t": "T",
    "d": "D",
    "k": "K",
    "ɡ": "G",
    "g": "G",
    "f": "F",
    "v": "V",
    "θ": "TH",
    "ð": "DH",
    "s": "S",
    "z": "Z",
    "ʃ": "SH",
    "ʒ": "ZH",
    "h": "H",
    "tʃ": "CH",
    "dʒ": "JH",
    "m": "M",
    "n": "N",
    "ŋ": "NG",
    "l": "L",
    "ɹ": "R",
    "r": "R",
    "w": "W",
    "j": "Y",
    # Rare loanword consonants (logged as foreign_consonant_normalized)
    "x": "K",
    "ɬ": "L",
}

_UK_VOWEL_SET: frozenset[str] = frozenset(
    {
        "iː", "ɑː", "ɔː", "uː", "ɜː", "eɪ", "aɪ", "ɔɪ", "aʊ", "əʊ", "oʊ",
        "ɪə", "iə", "ɛə", "eə", "ʊə", "uə", "ɛː", "æː",
        "ɪ", "ɛ", "e", "æ", "a", "ʌ", "ɐ", "ɒ", "ʊ", "ə", "i", "u", "ɔ", "ɑ",
        "ɑ̃", "ɔ̃", "ɛ̃", "æ̃", "œ̃",
    }
)

# Orthography patterns for deterministic FACE / GOAT / NURSE / CURE splitting
_FACE_II_RE = re.compile(r"(eigh|ai|ay|ei|ey)")
_FACE_I_RE = re.compile(
    r"(a[bcdfghjklmnpqrstvwxz]e|a[bcdfghjklmnpqrstvwxz]ing\b"
    r"|ation|able|age|ate|ace|ade|ake|ale|ame|ane|ape|ase|ave|aze)"
)
_LATIN_GREEK_HIATUS_FACE_I_RE = re.compile(
    r"(deit|deif|deis|theis|spontanei|homogenei|heterogenei|simultanei|contemporanei|corporei|reif"
    r"|aic(s|al|ally)?$|aism(s)?$|(?<!w)aist(s)?$|^dais(es)?$|laity$)"
)
# Exclude 'w' from _GOAT_I_RE so *owe, mowed, lower, flamethrower* never map to GOAT_I!
# Restrict 'oll' in _GOAT_II_RE to coda position so intervocalic *apollo, corolla* stay GOAT_I.
_GOAT_II_RE = re.compile(r"(ough|ow|oul|oll(?![aeiouy])|old|olt)")
_GOAT_I_RE = re.compile(r"(oa|oe|o[bcdfghjklmnpqrstvxz]e|over)")
_NURSE_CHK_SPELL_RE = re.compile(r"(ir|ur|yr|wor)")
_NURSE_OPEN_SPELL_RE = re.compile(r"(ear|er|err)")
_LOCAL_CURE_RE = re.compile(r"(ure|uri[aeio]|our|oor|eur|ureaux)")
_CURE_FROM_THOUGHT_RE = re.compile(r"((?<![ao])ur|gourm)")
_FLUOR_CURE_RE = re.compile(r"fluor")
_LOCAL_HIATUS_U_RE = re.compile(r"(uel|ual|uet|uent|uant|uid|uin|ua)")
_LOCAL_EWAR_HIATUS_RE = re.compile(r"(ewar|ewer|rewery)")
_R_FINAL_ENDINGS: tuple[str, ...] = (
    "er", "ar", "or", "re", "our", "ur", "ir", "yr", "eur", "hr", "rr",
)
_UNSTRESSED_IA_R_ENDINGS: tuple[str, ...] = ("ier", "ear", "ior", "ere", "ir", "eur", "iar")

# Productive 2-character English prefixes for compound left-morpheme validation (H2, M3, M4)
_VALID_2CHAR_PREFIXES: frozenset[str] = frozenset(
    {"up", "in", "on", "un", "re", "by", "de", "ac", "be", "co", "ex", "t-"}
)

# Transparent smoothable compound heads where ipa_dict omits secondary stress 'ˌ' (M7/M6)
_SMOOTHABLE_COMPOUND_HEADS: tuple[str, ...] = (
    "payer", "payers", "paying", "player", "players", "layer", "layers", "laying",
    "flower", "flowers", "fire", "fires", "fired", "tower", "towers", "power", "powers",
    "shower", "showers", "mower", "mowers", "thrower", "throwers",
    "grower", "growers", "growing", "blower", "blowers", "blowing",
    "sower", "sowers", "rower", "rowers",
    "goer", "goers", "going", "goings", "seeing", "being", "beings",
    "doing", "doings", "doer", "doers", "sayer", "sayers",
    "buying", "flying", "dying", "lying", "trying", "crying",
    "drying", "frying", "tying", "viewing", "toeing", "screwing",
    "wiring", "wired", "firing", "hiring", "hired", "tiring", "tired",
    "dryer", "dryers", "fryer", "fryers", "buyer", "buyers",
    "flyer", "flyers", "flier", "fliers",
    "crier", "criers", "liar", "liars", "wire", "wires", "tire", "tires",
    "tyre", "tyres", "hire", "hires", "pyre", "pyres", "lyre", "lyres",
    "spire", "spires", "mire", "mires", "mired", "choir", "choirs",
    "hour", "hours", "flour", "sour",
)

_NON_SMOOTHABLE_COMPOUNDS: frozenset[str] = frozenset(
    {
        "allying", "flambeing", "saltire", "saltires", "samphire",
        "sapphire", "sapphires", "satire", "satires", "tangoing",
        "torpedoing", "borrower", "borrowers", "narrower",
    }
)
_SMOOTHABLE_HEAD_INITIAL_CONS: dict[str, str] = {
    "b": "B", "c": "K", "d": "D", "f": "F", "g": "G", "h": "H",
    "l": "L", "m": "M", "p": "P", "r": "R", "s": "S", "t": "T", "v": "V", "w": "W",
}

# Final -ee words that genuinely take unstressed HAPPY [ə] (all other -ee take FLEECE [ɪi])
_UNSTRESSED_EE_HAPPY: frozenset[str] = frozenset(
    {
        "coffee", "coffees", "toffee", "toffees",
        "committee", "committees", "subcommittee", "subcommittees",
        "yankee", "yankees", "milwaukee", "ayscoughfee",
    }
)

# Curated monomorphemic unstressed -ow stems that reduce to [ə] (COMMA) in TEA
# (Forby 1830; Trudgill 2004, 2021). Lexical compounds (-flow, -show, -bow, -row, -crow...)
# are excluded so *airflow, crossbow, rainbows, elbows, scarecrow* stay GOAT_II [ʌʊ].
_UNSTRESSED_OW_STEMS: frozenset[str] = frozenset(
    {
        "window", "yellow", "fellow", "mellow", "bellow", "follow", "hollow",
        "swallow", "wallow", "fallow", "tallow", "sallow", "hallow", "mallow",
        "shallow", "gallow", "gallows", "callow", "pillow", "willow", "billow", "minnow",
        "winnow", "shadow", "meadow", "widow", "arrow", "barrow", "farrow",
        "harrow", "marrow", "narrow", "sparrow", "yarrow", "borrow", "sorrow",
        "morrow", "tomorrow", "burrow", "furrow", "bungalow", "furlough", "thorough", "borough",
    }
)
_UNSTRESSED_OW_SUFFIXES: tuple[str, ...] = (
    "", "s", "ed", "est", "ly", "ness", "ful", "ship", "ships", "hood", "hoods",
    "sill", "sills", "pane", "panes", "less", "like", "'s",
)
_UNSTRESSED_OW_PREFIXES: tuple[str, ...] = ("", "un", "re", "over", "out", "fore", "under")

# Productive Germanic compound heads for East Anglian Short /ʊ/ (suffix & prefix compounds)
_SHORT_U_SUFFIX_ROOTS: frozenset[str] = frozenset(
    {
        "home", "road", "boat", "stone", "coat", "bone", "roof", "room", "broom",
        "spoon", "moon", "noon", "boot", "root", "hoof", "tooth", "proof",
        "smoke", "post", "oak", "folk", "throat", "toad", "suppose",
        "broken", "spoken", "spoke", "most",
    }
)
_SHORT_U_PREFIX_COMPOUNDS: dict[str, frozenset[str]] = {
    "home": frozenset({
        "land", "lands", "town", "towns", "stead", "steads", "ward", "wards",
        "work", "works", "worker", "workers", "made", "sick", "spun", "coming",
        "less", "body", "brew", "grown", "room", "owner", "owners", "page",
        "school", "stretch", "girl", "girls", "maker", "makers", "making",
        "boy", "boys",
    }),
    "road": frozenset({
        "way", "ways", "side", "sides", "block", "blocks", "map", "maps", "worthy",
        "show", "shows", "work", "works", "house", "bed", "runner", "kill",
        "hog", "hogs", "ster", "sters",
    }),
    "boat": frozenset({"house", "man", "men", "load", "loads", "yard", "builder"}),
    "stone": frozenset({
        "work", "wall", "ware", "cold", "dead", "deaf", "mason", "cutter", "cutters",
        "washed", "fish", "fly", "flies", "crop", "crops", "chat", "chats",
    }),
    "coat": frozenset({"tail", "tails", "hanger", "rack", "room"}),
    "bone": frozenset({"dry", "head", "meal", "yard", "fire", "less", "shaker", "shakers"}),
    "roof": frozenset({"top", "tops", "line", "tree", "work", "less"}),
    "room": frozenset({"mate", "mates", "ful"}),
    "broom": frozenset({"stick", "sticks"}),
    "spoon": frozenset({"ful", "fuls", "bill", "feed", "fed", "drift", "drifts"}),
    "moon": frozenset({
        "light", "beam", "lit", "shine", "rise", "walk", "scape", "stone", "less",
        "fish", "struck", "raker", "rakers",
    }),
    "noon": frozenset({"day", "tide", "time"}),
    "boot": frozenset({
        "lace", "laces", "leg", "strap", "camp", "black", "maker", "less", "jack", "jacks",
    }),
    "root": frozenset({"stock", "beer", "less", "let", "lets", "like"}),
    "tooth": frozenset({"ache", "brush", "paste", "pick", "less", "mark", "some"}),
    "smoke": frozenset({"house", "screen", "stack", "less", "room"}),
    "post": frozenset({
        "man", "men", "woman", "women", "box", "card", "cards", "code", "codes",
        "mark", "marks", "master", "mistress", "mistresses", "office", "bag", "haste",
        "horn", "chaise",
    }),
    "oak": frozenset({"wood", "tree", "leaf", "land"}),
    "folk": frozenset({
        "lore", "lorist", "lorists", "song", "songs", "tale", "tales", "music", "way", "dance",
    }),
    "throat": frozenset({"ache"}),
    "toad": frozenset({"stool", "stools", "fish", "flax"}),
    "whole": frozenset({
        "some", "sale", "sales", "meal", "hearted", "heartedly", "heartedness",
        "food", "foods", "grain", "grains", "wheat",
    }),
    "proof": frozenset({"read", "reads", "reader", "readers", "reading", "sheet", "sheets"}),
    "oat": frozenset({"meal", "cake", "cakes", "bran", "milk", "field", "fields"}),
    "goose": frozenset({
        "berry", "berries", "bump", "bumps", "flesh", "gog", "gogs", "neck", "necks",
        "step", "steps", "stepping", "stepped", "herd",
    }),
    "spoke": frozenset({
        "sman", "smen", "speople", "sperson", "spersons", "swoman", "swomen", "shave", "shaves",
    }),
    "broken": frozenset({"heart", "hearted", "heartedly", "down"}),
}
_SHORT_U_NON_INFLECT_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "broker", "brokers", "broking", "bothy", "bothies", "homer", "homers",
        "homered", "homering", "toady", "toadies", "toadying", "toadied",
        "coati", "coatis", "booty", "bootie", "booties", "bootee", "bootees",
        "booth", "booths", "oakum", "trombone", "trombones", "cheroot", "cheroots",
        "bandicoot", "bandicoots", "poster", "posters", "postage", "postal",
        "postern", "posthumous", "posthumously", "postlude", "postmodern",
        "postmodernism", "postmortem", "postmortems", "postnatal", "postnatally",
        "postpartum", "postscript", "postgraduate", "postgraduates",
        "homeopath", "homeopaths", "homeopathic", "homeopathy",
        "spoonerism", "spoonerisms", "bridegroom", "bridegrooms",
        "mushroom", "mushrooms", "mushroomed", "mushrooming",
        "freebooter", "freebooters", "cooper", "coopers", "hooper", "hoopers",
        "marylebone",
    }
)
_SHORT_U_IRREGULAR_DERIVS: frozenset[str] = frozenset(
    {
        "stony", "stoney", "stonier", "stoniest", "bony", "boney", "bonier", "boniest",
        "smoky", "smokey", "smokier", "smokiest", "smokiness", "sooty", "hooves", "wholeness",
        "homelier", "homeliest", "homeliness", "folksy", "folksier", "folksiest", "folksiness",
    }
)

# Traditional Wells CLOTH lexical set (Wells 1982 §2.2.6; Trudgill 2004, 2021)
_CLOTH_FOLLOWING_CONSONANTS: frozenset[str] = frozenset({"F", "TH", "S"})
_CLOTH_STEMS: frozenset[str] = frozenset(
    {
        # Before /f/
        "off", "offal", "cough", "trough", "soft", "soften", "softer", "softest", "softly",
        "softness", "loft", "lofty", "croft", "oft", "often", "coffee", "toffee",
        "coffin", "coffer", "office", "officer", "official", "offer", "scoff", "doff", "waffle",
        # Before /θ/
        "cloth", "broth", "froth", "moth", "sloth", "wroth", "betroth", "troth",
        # Before /s/
        "cross", "across", "loss", "moss", "boss", "toss", "gloss", "floss", "dross",
        "cost", "costly", "frost", "frosty", "lost", "gospel", "gossamer", "blossom",
        "sausage",
        # Before /g, ŋ/
        "dog", "bog", "fog", "frog", "hog", "log", "clog", "flog", "grog", "jog",
        "slog", "smog", "long", "along", "belong", "oblong", "prolong", "strong",
        "wrong", "song", "gong", "thong", "throng", "tong", "tongs", "prong",
        # Gone
        "gone", "bygone", "forgone", "outgone",
    }
)
_CLOTH_SUFFIX_ROOTS: frozenset[str] = frozenset(
    {
        "dog", "cloth", "off", "cross", "frost", "long", "strong", "wrong", "song",
        "soft", "cost", "loft", "moss", "boss", "loss", "toss", "coffee", "cough",
        "fog", "frog", "hog", "log", "clog", "moth", "broth", "gone",
    }
)
_CLOTH_PREFIX_COMPOUNDS: dict[str, frozenset[str]] = {
    "dog": frozenset({
        "house", "houses", "fish", "fight", "fights", "food", "cart", "sled", "sleds",
        "wood", "tag", "tags", "day", "days", "leg", "pile", "paddle", "sitter",
        "walk", "walker", "catcher", "collar", "bowl", "ear", "eared", "gone",
        "tooth", "teeth", "face", "like", "sbody", "ged", "gedly", "gedness",
    }),
    "soft": frozenset({
        "ware", "wood", "ball", "boil", "boiled", "spoken", "heart", "hearted",
        "drink", "shell", "soap", "spot",
    }),
    "cross": frozenset({
        "walk", "walks", "word", "words", "road", "roads", "bow", "bows", "fire",
        "hair", "hairs", "bar", "beam", "breed", "bred", "check", "cut", "examine", "hatch",
        "head", "heads", "over", "patch", "patches", "piece", "reference", "section", "town",
        "wind", "wise", "stitch", "dress", "country", "eyed", "way", "ways",
    }),
    "coffee": frozenset({"house", "shop", "pot", "cup", "bean", "maker", "cake", "table", "break"}),
    "cloth": frozenset({"bound", "work"}),
    "off": frozenset({
        "shore", "side", "line", "load", "beat", "cast", "colour", "color", "cut",
        "hand", "key", "limit", "limits", "print", "put", "road", "season", "set",
        "shoot", "spring", "springs", "stage", "track", "white", "ish", "screen",
    }),
    "long": frozenset({
        "bow", "boat", "hand", "horn", "house", "jump", "life", "line", "live",
        "lived", "range", "run", "shore", "shoreman", "shoremen", "shot", "sighted",
        "standing", "term", "time", "winded", "ship", "ships", "ways", "ish",
    }),
    "strong": frozenset({"arm", "box", "hold", "holds", "man", "men", "room", "ish"}),
    "wrong": frozenset({"doer", "doing", "doings", "headed"}),
    "frost": frozenset({"bite", "bitten", "work"}),
    "cost": frozenset({"cutting", "effective", "free", "less"}),
    "loss": frozenset({"leader"}),
    "moss": frozenset({"back", "grown"}),
    "fog": frozenset({"bank", "bound", "horn", "lamp", "light"}),
    "frog": frozenset({"fish", "hopper", "hoppers", "man", "men", "march", "spawn"}),
    "hog": frozenset({"tie", "tied", "tying", "wash", "wild", "weed", "shead"}),
    "log": frozenset({"book", "books", "jam", "jams", "cabin", "wood"}),
    "moth": frozenset({"ball", "balls", "eaten", "proof"}),
    "song": frozenset({
        "bird", "birds", "book", "writer", "writing", "ster", "sters", "stress", "stresses",
    }),
    "toss": frozenset({"pot", "pots"}),
    "along": frozenset({"side"}),
    "prong": frozenset({"horn", "horns"}),
    "bog": frozenset({"bean", "beans", "land", "lands", "oak", "trotter", "trotters"}),
    "coffer": frozenset({"dam", "dams"}),
}
_LOT_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "goth", "gothic", "ostrich", "oscar", "osprey", "phosphor", "phosphorus",
        "phosphate", "sophomore", "imposter", "impostor", "apostate", "apostle",
        "posture", "costume", "possible", "impossible", "impossibility", "fossil",
        "docile", "nostril", "hostage", "hostile", "hostel", "hospital", "mosque",
        "prostate", "prostrate", "roster", "rostrum", "cosmos", "cosmic", "dossier",
        "gossip", "posse", "colossus", "colossal", "moscow", "bosnia", "boston",
        "dosage", "jostle", "oscillate", "ostensible", "ostentatious", "osteopath",
        "prosecute", "prosper", "prostitute", "bosphorus", "foster",
        "dogma", "dogmas", "dogmatic", "dogmatically", "dogmatism",
        "brothel", "brothels", "boggle", "boggled", "boggles", "bogle", "boggart",
        "behemoth", "behemoths", "costa", "costal", "anopheles", "claustrophobia",
        "blog", "blogs", "catalog", "catalogs", "analog", "analogs",
        "dialog", "dialogs", "monolog", "monologs", "epilog", "epilogs",
        "prolog", "prologs", "travelog", "travelogs",
        "ionosphere", "isosceles", "kiosk", "kiosks", "dos", "profligate", "profligacy",
        "stroganoff",
    }
)
_LOT_PREFIX_GUARDS: tuple[str, ...] = (
    "wa", "qua", "squa", "os", "impos", "apos", "cos", "hos", "fos", "nos",
    "mos", "pos", "pros", "ros", "goth", "phosph", "soph", "claust", "anoph",
)

# Short open-syllable & Latinate -cur/-fer NURSE_OPEN roots that must NEVER prefix-match
# closed syllables (*curb, curve, furnace, blurb, sirloin, incursion, first, burn, whirl*)!
_NURSE_OPEN_SHORT_NO_PREFIX: frozenset[str] = frozenset(
    {
        "fur", "her", "sir", "stir", "blur", "purr", "cur", "were",
        "fir", "slur", "spur", "whir", "whirr", "bur", "burr", "lour",
    }
)
# Only real open verb stems (NOT pronoun "her"!) for prefixed suffix match (*bestirred*) (H4)
_NURSE_OPEN_PREFIXED_ROOTS: frozenset[str] = frozenset(
    {"fur", "stir", "blur", "purr", "cur", "slur", "spur", "whir"}
)
_NURSE_OPEN_LATIN_NO_PREFIX: frozenset[str] = frozenset(
    {
        "occur", "recur", "concur", "incur", "demur",
        "defer", "infer", "prefer", "refer", "transfer", "confer",
    }
)

# Non-etymological /l/-loss exclusions (Dutch *polder*, US *mold*, *cuckold*, *wold*, *scaffold*)
_L_LOSS_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "polder", "polders", "mold", "molds", "molded", "molding", "moldy",
        "cuckold", "cuckolds", "cuckolded", "cuckolding", "cuckoldry",
        "wold", "wolds", "kobold", "kobolds",
        "scaffold", "scaffolds", "scaffolded", "scaffolding",
        "threshold", "thresholds",
    }
)

# Lexical noun compounds ending in -ring/-string/-spring/-wing/-swing/-king/-plaything
# that retain velar [ŋ] rather than participle alveolar [ən] (M3)
_LEXICAL_ING_NOUNS: frozenset[str] = frozenset(
    {
        "earring", "earrings", "keyring", "keyrings", "bullring", "bullrings",
        "nosering", "noserings", "signetring", "slipring",
        "bowstring", "bowstrings", "drawstring", "drawstrings",
        "shoestring", "shoestrings", "hamstring", "hamstrings",
        "heartstring", "heartstrings",
        "headspring", "headsprings", "mainspring", "mainsprings",
        "wellspring", "wellsprings", "handspring", "handsprings",
        "bedspring", "bedsprings", "offspring", "offsprings", "dayspring",
        "lapwing", "lapwings", "redwing", "redwings", "waxwing", "waxwings",
        "clearwing", "clearwings", "lacewing", "lacewings", "batwing", "batwings",
        "gullwing", "gullwings",
        "backswing", "backswings", "downswing", "downswings",
        "upswing", "upswings", "outswing", "inswing",
        "plaything", "playthings", "viking", "vikings",
        "peking", "nanking", "chungking", "beijing",
        "restring", "restrings",
        "forewing", "forewings", "hindwing", "hindwings",
    }
)
# Standalone lexical -ing heads preserved on hyphenated compounds (*x-wing, o-ring, key-ring,
# g-string, left-wing, well-spring, sea-king*) (P31-M1)
_LEXICAL_ING_HEADS: frozenset[str] = frozenset(
    {
        "wing", "wings", "ring", "rings", "string", "strings", "spring", "springs",
        "swing", "swings", "king", "kings", "thing", "things", "sling", "slings",
        "sting", "stings", "fling", "flings", "bling", "ling", "lings", "ping", "pings",
        "zing", "ding", "dings", "sing", "sings", "bring", "brings", "cling", "clings",
        "wring", "wrings",
    }
)


_LEXICAL_ING_HEAD_ONSETS: dict[str, tuple[tuple[str, ...], ...]] = {
    "wing": (("w",),),
    "wings": (("w",),),
    "ring": (("ɹ",), ("r",)),
    "rings": (("ɹ",), ("r",)),
    "string": (("s", "t", "ɹ"), ("s", "t", "r")),
    "strings": (("s", "t", "ɹ"), ("s", "t", "r")),
    "spring": (("s", "p", "ɹ"), ("s", "p", "r")),
    "springs": (("s", "p", "ɹ"), ("s", "p", "r")),
    "swing": (("s", "w"),),
    "swings": (("s", "w"),),
    "king": (("k",),),
    "kings": (("k",),),
    "thing": (("θ",),),
    "things": (("θ",),),
    "sling": (("s", "l"),),
    "slings": (("s", "l"),),
    "sting": (("s", "t"),),
    "stings": (("s", "t"),),
    "fling": (("f", "l"),),
    "flings": (("f", "l"),),
    "bling": (("b", "l"),),
    "ling": (("l",),),
    "lings": (("l",),),
    "ping": (("p",),),
    "pings": (("p",),),
    "zing": (("z",),),
    "ding": (("d",),),
    "dings": (("d",),),
    "sing": (("s",),),
    "sings": (("s",),),
    "bring": (("b", "ɹ"), ("b", "r")),
    "brings": (("b", "ɹ"), ("b", "r")),
    "cling": (("k", "l"),),
    "clings": (("k", "l"),),
    "wring": (("ɹ",), ("r",)),
    "wrings": (("ɹ",), ("r",)),
}


def _is_lexical_ing_word(word: str) -> bool:
    return word in _LEXICAL_ING_NOUNS or (
        "-" in word and word.rsplit("-", 1)[-1] in _LEXICAL_ING_HEADS
    )


def _is_lexical_ing_at(
    word: str, parsed: list[tuple[str, int]], ng_idx: int
) -> bool:
    """Return True if the ``ŋ`` at ``ng_idx`` belongs to a lexical *-ing* noun head (P31-M1/P32-H2).

    Handles both word-final and medial hyphenated heads (*x-wing-fighter, o-ring-seal,
    key-ring-holder, right-wing-press, cat-ring-tone, g-string-bikini*) while allowing
    true participial *-ing* later in the same word (*x-wing-flying, ring-fencing*) to
    reduce normally to alveolar ``[ən]``.
    """
    if word in _LEXICAL_ING_NOUNS:
        return True
    if "-" not in word or ng_idx < 2 or parsed[ng_idx - 1][0] != "ɪ":
        return False
    wlen = max(1, len(word))
    plen = max(1, len(parsed))
    ng_rel = (ng_idx + 1) / plen
    is_plural_z = ng_idx + 1 < len(parsed) and parsed[ng_idx + 1][0] == "z"
    offset = 0
    for part in word.split("-"):
        end_pos = offset + len(part)
        if part in _LEXICAL_ING_HEADS:
            part_plural = part.endswith("s")
            if part_plural == is_plural_z and abs(end_pos / wlen - ng_rel) <= 0.30:
                for onset in _LEXICAL_ING_HEAD_ONSETS[part]:
                    start_i = ng_idx - 1 - len(onset)
                    if start_i >= 0 and tuple(
                        parsed[k][0] for k in range(start_i, ng_idx - 1)
                    ) == onset:
                        return True
        offset = end_pos + 1
    return False
# Verified Germanic KIT compound heads for restoring missing ipa_dict 'ˌ' (P9-H2/P10-H1)
# Lexical -ing noun heads (*ring, string, spring, wing, swing, thing, king*) are excluded here
# because they are handled exclusively by `_LEXICAL_ING_NOUNS` (never firing on *-ering/-ouring*).
_GERMANIC_KIT_HEADS: frozenset[str] = frozenset(
    {
        "fish", "sick", "smith", "mill", "hill", "stick", "print", "skin", "pit",
        "bill", "pin", "bridge", "strip", "lift", "wig", "shit", "kick",
        "pick", "lit", "fit", "lid", "wind", "chill", "ship", "spin", "still",
        "sister", "tick", "rid", "ridden", "win", "winner", "give", "giver",
        "written", "bit", "kit", "sit", "slip", "whip", "clip", "trip", "grip",
        "drip", "flip", "chip", "tip", "lip", "hip", "dip", "rip",
        "list", "fist", "mist", "twist", "wrist", "women",
        "fill", "finch", "script", "children", "finger", "limb", "bitten",
        "slinger", "slinging", "dinger", "shift", "wink", "link", "kill", "killer",
        "drift", "mint", "thrift", "flint", "winter", "film", "river", "built",
        "silver", "brick", "width", "fix", "bin", "wit", "witness", "spit",
        "build", "builder", "building", "digger", "prick", "skipper", "shrinker", "jinks",
        "kid", "rib", "lick", "nip", "with", "will", "chick", "fin",
    }
)
_UNAMBIGUOUS_KIT_HEADS: frozenset[str] = frozenset(
    {
        "fish", "sick", "smith", "mill", "hill", "stick", "print", "skin", "bridge",
        "strip", "lift", "shit", "kick", "pick", "chill", "ship", "spin", "still",
        "sister", "winner", "giver", "ridden", "written", "wind", "list", "women",
        "fill", "finch", "script", "children", "finger", "limb", "bitten",
        "slinger", "slinging", "dinger", "shift", "wink", "link", "kill", "killer",
        "drift", "mint", "thrift", "flint", "winter", "film", "river", "built",
        "silver", "brick", "width", "fix",
        "build", "builder", "building", "digger", "prick", "skipper", "shrinker", "jinks",
        "chick",
    }
)
# Verified extra left morphemes for short/ambiguous Germanic KIT heads (*hairpin, tiepin,
# fleapit, cesspit, duckbill, bullwhip, cowslip, gymslip, payslip, harelip, floodlit, spotlit,
# starlit, torchlit, toolkit, eyewitness, titbits, dimwits, lynchpin, tenpin, ninepins,
# stickpin, wingtip, earwig, spareribs, godwit, peewit, hijinks, forthwith, freewill,
# dabchick, bowfin*) (P14-H2/P15-M1/P16-M3)
_KIT_COMPOUND_EXTRA_LEFTS: frozenset[str] = frozenset(
    {
        "hair", "tie", "flea", "cess", "lynch", "linch", "ten", "nine", "turn",
        "bull", "coach", "cow", "gym", "pay", "hare", "flood", "spot", "star",
        "torch", "tool", "eye", "tit", "dim", "spoon", "way", "sand",
        "ear", "wing", "stick", "spare", "god", "pee", "hi", "forth",
        "free", "dab", "bow",
    }
)
# Non-fish '-f + -ish' adjectives must NEVER match compound head 'fish' (P10-H1/P13-H1)
_NON_FISH_F_ISH_PREFIXES: tuple[str, ...] = (
    "dwarfish", "oafish", "offish", "standoffish", "stiffish",
    "selfish", "unselfish", "wolfish", "raffish",
)
# Non-compound / unstressed-toponym exclusions for expanded KIT heads (P13-H1/P14-H2/P24-M3)
_KIT_HEAD_NON_COMPOUND_EXCLUSIONS: dict[str, frozenset[str]] = {
    "bridge": frozenset({"cambridge", "redbridge"}),
    "chill": frozenset({"churchill"}),
    "mint": frozenset({"varmint", "varmints"}),
    "finger": frozenset({"wharfinger", "wharfingers"}),
    "bin": frozenset({"bobbin", "bobbins"}),
    "fin": frozenset({"puffin", "puffins"}),
    "tick": frozenset({"politicking"}),
}
_VESSEL_SHIP_LEFTS: frozenset[str] = frozenset(
    {
        "air", "steam", "war", "space", "flag", "battle", "star", "gun",
        "long", "light", "troop", "mother", "sister", "cargo", "cruise",
        "merchant", "pirate", "ghost",
    }
)
_KIT_WEAK_SUFFIX_EXCLUDES: tuple[str, ...] = (
    "ism", "isms", "ist", "ists", "ive", "ives", "icle", "icles",
)
_PHANTOM_IST_COMPOUND_KEEP: tuple[str, ...] = (
    "checklist", "checklists", "blacklist", "blacklists", "shortlist", "shortlists",
    "playlist", "playlists", "waitlist", "waitlists", "wishlist", "wishlists",
)
_PHANTOM_IVE_COMPOUND_KEEP: tuple[str, ...] = (
    "live", "lives", "lively", "drive", "drives", "give", "gives", "dive", "dives",
    "hive", "hives",
)
_PHANTOM_IT_COMPOUND_KEEP: tuple[str, ...] = (
    "sit", "sits", "lit", "shit", "shits", "bit", "bits", "kit", "kits",
    "pit", "pits", "fit", "fits", "hit", "hits", "wit", "wits",
    "slit", "split", "spit", "grit", "knit",
)

# CURE words patterning with THOUGHT [ɔː] rather than NURSE [ɜː]
_CURE_THOUGHT_WORDS: frozenset[str] = frozenset(
    {
        "poor", "poorer", "poorest", "poorly", "poorness", "poorhouse",
        "moor", "moors", "moore", "moored", "mooring", "moorings", "moorland", "moorlands",
        "boor", "boors", "boorish", "boorishly", "boorishness",
        "boer", "boers",
        "tour", "tours", "tourist", "tourists", "tourism", "touring", "toured",
        "tournament", "tournaments", "tourney", "tourneys", "tourmaline", "tournedos",
        "spoor", "spoors",
        "your", "yours", "yourself", "yourselves", "gourd", "gourds",
        "bourn", "bourne", "bournemouth",
    }
)
_CURE_THOUGHT_SUFFIXES: tuple[str, ...] = (
    "tour", "tours", "poor", "moor", "moors", "moore", "bourn", "bourne",
)

# Transparent -s/-x compound left-morphemes whose final /s/ must NOT be stolen into onset
# clusters (*postcard, taxpayer, waxwork, horsepower, spacecraft, businessman, expat*) (H3)
_S_X_COMPOUND_LEFTS: tuple[str, ...] = (
    "business", "congress", "service", "lattice", "course", "horse", "house", "space",
    "piece", "place", "sauce", "mince", "trans", "glass", "grass", "cross", "press", "dress",
    "class", "brass", "pass", "post", "news", "face", "race", "base", "case", "nose", "rose",
    "close", "mouse", "voice", "else", "volks", "juris",
    "tax", "wax", "box", "fox", "six", "sex", "mix", "fix", "bus", "gas",
    "ice", "cess", "mis", "dis", "dys", "ex",
)
# Genuine Greek sph- roots that permit ('S', 'F') onset clusters (never cross-morpheme s|ph
# like *phosphoric, blaspheme*, dysphasia/dysphonia/dysphoria*) (P26-M1)
_GREEK_SPH_ONSET_RE = re.compile(r"(?:^sph|^asph|spher|sphinct|sphinx|sphygm|sphagn|sphen)")
# Opaque Latinate/monomorphemic dis+C stems that keep standard MOP s+C onsets (P11-H4/P12-M1)
_OPAQUE_DIS_PREFIXES: tuple[str, ...] = (
    "discern", "discipl", "discoed", "discograph", "discoid", "discree", "discrep", "discret",
    "discrim", "discurs", "discus", "diskette", "dispar", "dispatch",
    "dispel", "dispens", "dispers", "display", "disport", "dispos",
    "disput", "disquisit", "distaff", "distal", "distend", "distens",
    "distil", "distinct", "distinguish", "distort", "distract", "distrait",
    "distraught", "distress", "distribut", "disturb",
)
_COMPOUND_Y_HEADS: tuple[str, ...] = (
    "yard", "yards", "year", "years", "yellow", "yoke", "yoked", "yokes",
    "yield", "yielded", "yielding", "yields", "young", "youth", "youths",
)
_COMPOUND_Y_LEFTS: frozenset[str] = frozenset(
    {
        "court", "back", "barn", "church", "dock", "farm", "grave", "junk", "lumber",
        "rail", "school", "ship", "stock", "vine", "wood", "un", "non", "pre", "mid",
        "half", "full", "ten", "two", "new", "old", "last", "next", "good", "bad",
    }
)

# Verified compound left morphemes & right heads for stress re-anchoring (C1 & C2)
# Requiring BOTH a verified left morpheme AND a verified right head eliminates all 109
# false complex-onset splits (*betray, surprise, decline, waterproof, celebrate, o'clock*).
_COMPOUND_LEFT_MORPHEMES: frozenset[str] = frozenset(
    {
        "gate", "net", "foot", "hot", "flat", "night", "light", "out", "boat", "coat",
        "boot", "root", "post", "heart", "short", "fast", "soft", "cat", "hat", "pot",
        "nut", "sweat", "sweet", "court", "pit", "sit", "wet", "set", "cut", "shut",
        "street", "sheet", "bed", "head", "hand", "side", "dead", "land", "wood",
        "wind", "food", "blood", "road", "good", "hard", "mid", "red", "gold", "cold",
        "old", "hold", "fold", "back", "black", "book", "check", "kick", "lock",
        "pick", "break", "work", "dark", "rock", "stock", "pack", "track", "truck",
        "clock", "dock", "shock", "duck", "milk", "silk", "folk", "brick",
        "art", "basket", "bright", "broad", "craft", "field", "fret", "leg", "salt",
        "dog", "log", "fog",
        "bog", "pig", "big", "bag", "top", "tip", "lip", "cup", "up", "step", "stop",
        "shop", "ship", "tap", "map", "cap", "lap", "gap", "hip", "pop", "drop",
        "crop", "flip", "slip", "whip", "clip", "pub", "sub", "club", "hub", "tub",
        "web", "cab", "lab", "tab", "bob", "job", "off", "half", "self", "wolf",
        "golf", "calf", "roof", "proof", "hoof", "beef", "leaf", "safe", "life",
        "wife", "knife", "house", "horse", "news", "bus", "gas", "glass", "grass",
        "cross", "press", "dress", "class", "brass", "pass", "mass", "miss", "dis",
        "mis", "trans", "ice", "face", "space", "place", "race", "base", "case",
        "nose", "rose", "close", "mouse", "bath", "path", "math", "cloth", "moth",
        "birth", "earth", "north", "south", "mouth", "tooth", "youth", "health",
        "wealth", "wash", "cash", "flash", "crash", "trash", "fish", "dish", "wish",
        "bush", "push", "rush", "pipe", "air", "sun", "sea", "day", "fire",
        "snow", "rain", "home", "school", "show", "play", "tea", "store", "war",
        "green", "blue", "white", "high", "low", "wide", "deep", "long", "strong",
        "ground", "sound", "round", "pound", "bound", "front", "point", "joint",
        "paint", "print", "plant", "chest", "west", "east", "best", "rest", "test",
        "guest", "first", "last", "past", "cast", "vast", "dust", "rust", "must",
        "trust", "crust", "just", "list", "mist", "fist", "wrist", "twist", "ghost",
        "host", "most", "cost", "lost", "frost", "worth", "guess", "jobs",
        "like", "note", "state", "credit", "hundred", "entrance", "lace", "spade",
        "bat", "hook", "cock", "ad", "lug", "ward", "cart", "heat", "tight", "beet",
        "chat", "cloak", "sick", "cook", "walk", "park", "part", "straight", "knit",
        "neck", "chick", "knot", "teak", "quick", "scrap", "fork", "oak", "strap", "sleep",
        "code", "brat", "knock", "bike", "cake", "make", "type", "bread", "nit",
        "buck", "shirt", "lack", "band", "whole", "hood", "cuff", "god", "forth", "fund",
        "luke", "muck",
    }
)
# Singular/base compound heads only (never list redundant -s plurals like "lines" -> "liness"!)
_COMPOUND_W_HEADS: tuple[str, ...] = (
    "way", "work", "worked", "working", "worker", "worm", "word", "ward", "ware",
    "wash", "watch", "watchman", "watchmen", "water", "wave", "wear", "week", "weight",
    "weigh", "walk", "walker", "well", "west", "wheel", "while", "wide", "width", "wife", "wig",
    "wild", "will", "win", "winner", "wind", "wing", "wink", "winter", "wire", "wise", "wish",
    "wit", "with", "witness", "whip", "woman", "women", "wood", "woodsman", "woodsmen", "wool",
    "world", "worn", "worth", "worthy", "weed", "wurst", "waist", "wad", "wheat", "warm",
)
_COMPOUND_R_HEADS: tuple[str, ...] = (
    "room", "rest", "ride", "rider", "ridden", "ring", "rise", "road", "roach", "roar", "robe",
    "rock", "roll", "roof", "root", "rope", "rose", "round", "route", "row",
    "rule", "run", "runner", "running", "rush", "rate", "raise", "raised", "ray",
    "race", "rage", "rake", "ran", "range", "rank", "reach", "read", "reader", "ready",
    "real", "rear",
    "red", "reef", "reel", "rend", "rent", "rib", "rich", "ridge", "rigger", "right", "rim", "rip",
    "river",
    # Silent-w 'wr-' heads (*typewriting, typewriter, scriptwriter, shipwright, shipwreck*)
    "write", "writer", "writing", "written", "wright", "wreck",
)
_COMPOUND_L_HEADS: tuple[str, ...] = (
    "line", "land", "ladder", "life", "light", "like", "link", "list", "lit", "live", "load",
    "lock", "lodge", "log", "long", "look", "loop", "loose", "lord", "lore", "loss", "lot",
    "loud", "love", "low", "loyal", "luck", "lump", "lunch", "lustre", "luster", "lash", "last",
    "late", "law", "lay",
    "lead", "leaf", "leak", "lean", "leap", "learn", "lease", "least", "leave",
    "led", "left", "leg", "lend", "length", "let", "level", "lid", "lie", "lift",
    "limb", "lime", "limp", "lip", "label", "labelled", "labeled", "labelling", "labeling",
)
_NON_COMPOUND_ONSET_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "betray", "betrays", "betrayed", "betraying", "betrayal",
        "portray", "portrays", "portrayed", "portraying", "portrayal", "portrait",
        "display", "displays", "displayed", "displaying",
        "bestride", "bestrides", "bestrode", "bestridden", "bestriding",
        "sublime", "sublimer", "sublimest", "sublimely", "sublimity", "subliminal",
        "sublimate", "subliming",
        "attract", "contract", "detract", "distract", "extract", "protract", "retract", "subtract",
        "hatred", "hatreds",
        "castrate", "castrated", "castrates", "castrating", "castration",
        "nitrate", "nitrated", "nitrates", "nitrating",
        "restring", "restrings", "restringing",
        "cartridge", "cartridges", "partridge", "partridges",
    }
)

# Verified phrasal-verb compound stems + particle-vowel guards (eliminates all 150 C2 bugs!)
_PHRASAL_LEFT_STEMS: frozenset[str] = frozenset(
    {
        "pick", "back", "check", "kick", "lock", "look", "make", "mark", "mock",
        "shake", "start", "wake", "walk", "hook", "break", "build", "clean", "close",
        "cover", "cut", "fed", "grown", "hang", "hold", "lay", "line", "mix", "pass",
        "pin", "pop", "push", "round", "run", "set", "shut", "sign", "sit", "slip",
        "smash", "stand", "step", "stick", "stir", "stop", "sum", "take", "tie",
        "touch", "tune", "turn", "wash", "wind", "wrap", "black", "burn", "buy",
        "cook", "cop", "drop", "dug", "fade", "fall", "find", "freak", "hand",
        "hide", "knock", "pay", "phase", "play", "pull", "read", "roll", "rub",
        "sell", "shoot", "shout", "sold", "spin", "strike", "throw", "time", "try",
        "watch", "white", "wipe", "work", "worn", "log", "drive", "lead", "live",
        "opt", "plug", "trade", "weigh", "blast", "cast", "face", "lift", "rip",
        "send", "show", "tip", "write", "left", "sleep", "get", "give", "go", "put",
        "stow", "far", "fly", "sneak", "stay", "tear", "meet", "let", "cock",
        "stake", "link", "print", "cross",
    }
)
# Transparent vowel-initial compound heads (*weekend, stomachache, backache, heartache,
# headache, toothache, bookend, shuteye, buckeye, goldeneye, flatiron, gridiron, pineapple,
# landowner, homeowner, teenage, battleaxe, pickaxe, eastenders, wheatear*):
# tuple of (head_forms, verified_lefts, expected_uk_vowels, expected_eair_vowels) (P16-M1/P17-M2)
_VOWEL_HEAD_COMPOUNDS: tuple[
    tuple[tuple[str, ...], frozenset[str], frozenset[str], frozenset[str]], ...
] = (
    (
        ("ache", "aches"),
        frozenset({"back", "belly", "ear", "head", "heart", "stomach", "tooth"}),
        frozenset({"eɪ"}),
        frozenset({"FACE_I", "FACE_II"}),
    ),
    (
        ("end", "ends", "ender", "enders"),
        frozenset({"book", "east", "week", "dead", "rear", "deep", "tail", "far"}),
        frozenset({"ɛ", "e"}),
        frozenset({"DRESS"}),
    ),
    (
        ("eye", "eyes"),
        frozenset({
            "buck", "dead", "fish", "golden", "pink", "shut", "sock", "black", "bulls",
            "cats", "birds", "wall", "pop", "ox", "red",
        }),
        frozenset({"aɪ"}),
        frozenset({"PRICE"}),
    ),
    (
        ("iron", "irons"),
        frozenset({"flat", "grid", "cast"}),
        frozenset({"aɪ"}),
        frozenset({"PRICE"}),
    ),
    (
        ("ear", "ears"),
        frozenset({"wheat"}),
        frozenset({"ɪə", "iə"}),
        frozenset({"NEAR"}),
    ),
    (
        ("apple", "apples"),
        frozenset({"pine", "crab", "thorn", "may", "road", "custard", "star", "love", "oak"}),
        frozenset({"æ", "a"}),
        frozenset({"TRAP", "TRAP_RAISED"}),
    ),
    (
        ("owner", "owners"),
        frozenset({"land", "home", "car", "ship", "gun", "shop", "house", "boat"}),
        frozenset({"əʊ", "oʊ"}),
        frozenset({"GOAT_I", "GOAT_II"}),
    ),
    (
        ("age", "ager", "agers"),
        frozenset({"teen", "preteen"}),
        frozenset({"eɪ"}),
        frozenset({"FACE_I", "FACE_II"}),
    ),
    (
        ("axe", "axes"),
        frozenset({"battle", "pick", "broad", "pole", "hand", "ice", "fire", "war"}),
        frozenset({"æ", "a"}),
        frozenset({"TRAP"}),
    ),
)
_PARTICLE_EXPECTED_VOWELS: dict[str, frozenset[str]] = {
    "up": frozenset({"STRUT"}),
    "ups": frozenset({"STRUT"}),
    "out": frozenset({"MOUTH"}),
    "outs": frozenset({"MOUTH"}),
    "off": frozenset({"CLOTH", "LOT"}),
    "offs": frozenset({"CLOTH", "LOT"}),
    "in": frozenset({"KIT"}),
    "ins": frozenset({"KIT"}),
    "on": frozenset({"LOT", "CLOTH"}),
    "ons": frozenset({"LOT", "CLOTH"}),
    "over": frozenset({"GOAT_I"}),
    "overs": frozenset({"GOAT_I"}),
    "away": frozenset({"COMMA"}),
}


_PARTICLE_EXPECTED_UK_VOWELS: dict[str, frozenset[str]] = {
    "up": frozenset({"ʌ", "ɐ"}),
    "ups": frozenset({"ʌ", "ɐ"}),
    "out": frozenset({"aʊ"}),
    "outs": frozenset({"aʊ"}),
    "off": frozenset({"ɒ", "ɔː"}),
    "offs": frozenset({"ɒ", "ɔː"}),
    "in": frozenset({"ɪ"}),
    "ins": frozenset({"ɪ"}),
    "on": frozenset({"ɒ"}),
    "ons": frozenset({"ɒ"}),
    "over": frozenset({"əʊ", "oʊ"}),
    "overs": frozenset({"əʊ", "oʊ"}),
}
_DIMINUTIVE_LET_ALLOWLIST: frozenset[str] = frozenset(
    {"outlet", "outlets", "inlet", "inlets", "sublet", "sublets"}
)


def _is_verified_compound_left(left: str) -> bool:
    """Match verified compound left morpheme directly or with productive prefix (M1/M3)."""
    if left in _COMPOUND_LEFT_MORPHEMES:
        return True
    for pfx in ("un", "non", "re", "over", "under", "mis", "anti", "counter"):
        if left.startswith(pfx) and left[len(pfx) :] in _COMPOUND_LEFT_MORPHEMES:
            return True
    return False


def _match_w_r_l_y_compound_boundary(
    word: str,
    last_c: str,
    rel_pos: float,
    *,
    max_dist: float = 0.22,
    exclude_diminutive_let: bool = False,
) -> bool:
    """Check if ``word`` splits into a verified left morpheme + W/R/L/Y head near ``rel_pos``."""
    if word in _NON_COMPOUND_ONSET_EXCEPTIONS:
        return False
    word_len = max(1, len(word))
    if last_c == "Y":
        for yhead in _COMPOUND_Y_HEADS:
            if word.endswith(yhead) and len(word) > len(yhead) + 1:
                left = word[: -len(yhead)]
                if (
                    left in _COMPOUND_Y_LEFTS or _is_verified_compound_left(left)
                ) and abs(len(left) / word_len - rel_pos) <= max_dist:
                    return True
        return False
    heads: tuple[str, ...] = ()
    if last_c == "W":
        heads = _COMPOUND_W_HEADS
    elif last_c == "R":
        heads = _COMPOUND_R_HEADS
    elif last_c == "L":
        heads = _COMPOUND_L_HEADS
    for head in heads:
        if exclude_diminutive_let and head == "let" and word not in _DIMINUTIVE_LET_ALLOWLIST:
            continue
        forms: list[str] = [
            head + hsuf
            for hsuf in (
                "", "s", "es", "ed", "ing", "ings", "ingly", "er", "ers", "ern", "erly",
                "ness", "ious", "iously",
            )
            if not (head.endswith("s") and hsuf in ("s", "es"))
        ]
        if head.endswith("e") and len(head) >= 3:
            forms.extend(
                head[:-1] + hsuf
                for hsuf in ("ed", "ing", "ings", "er", "ers", "ist", "ists", "ic")
            )
            if head.endswith("ge"):
                forms.extend(head + hsuf for hsuf in ("ous", "ously", "ousness"))
        if head.endswith("y") and len(head) >= 4:
            forms.extend(head[:-1] + hsuf for hsuf in ("iness", "ier", "iest", "ily"))
        if (
            len(head) >= 3
            and head[-1] not in "aeiouywx"
            and head[-2] in "aeiou"
            and head[-3] not in "aeiou"
        ):
            forms.extend(head + head[-1] + hsuf for hsuf in ("ed", "ing", "er", "ers"))
        for full_h in forms:
            if word.endswith(full_h) and len(word) > len(full_h) + 1:
                left = word[: -len(full_h)]
                left_ok = (
                    _is_valid_compound_left(left)
                    if head in {"woman", "women"}
                    else _is_verified_compound_left(left)
                )
                if left_ok and abs(len(left) / word_len - rel_pos) <= max_dist:
                    return True
    return False


@dataclass(frozen=True, slots=True)
class LiftResult:
    """Output of deterministic lifting from raw UK + CMUdict into EA-IR."""

    word: str
    ea_ir: tuple[str, ...]
    lexical_sets: tuple[str, ...]
    ambiguities: tuple[str, ...]
    source: str
    flags: frozenset[str] = frozenset()


def _has_vowel_letter(s: str) -> bool:
    return any(ch in "aeiouy" for ch in s)


def _is_valid_compound_left(left: str) -> bool:
    """Return True if ``left`` is a plausible compound prefix (2-char prefix or >=3 with vowel)."""
    return left in _VALID_2CHAR_PREFIXES or (len(left) >= 3 and _has_vowel_letter(left))


def _local_window(word: str, rel_pos: float, radius: float = 0.32) -> str:
    """Return the local orthographic substring centered at ``rel_pos``."""
    n = len(word)
    if n == 0:
        return ""
    center = rel_pos * n
    half = max(2.0, radius * n)
    lo = max(0, int(center - half))
    hi = min(n, int(center + half) + 1)
    return word[lo:hi]


def _lookup_stem(
    word: str,
    table: frozenset[str] | dict[str, str],
    *,
    suffixes: tuple[str, ...] = (
        "s", "es", "ed", "ing", "ings", "ingly", "er", "ers", "est", "y", "ly",
        "ie", "ies", "ied", "ier", "iest", "ily", "iness", "ness",
        "ful", "fully", "fulness", "less", "able", "ably", "ered", "ering", "ery",
    ),
) -> str | None:
    """Check exact word, contractions, irregular plurals, or regular inflections."""
    if word in table:
        return word
    if word == "hooves" and "hoof" in table:
        return "hoof"
    if word == "wolves" and "wolf" in table:
        return "wolf"
    if word.endswith("n't") and word[:-3] in table:
        return word[:-3]
    if word.endswith("'s") and word[:-2] in table:
        return word[:-2]
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            stem = word[: -len(suffix)]
            if stem in table:
                return stem
            if (stem + "e") in table:
                return stem + "e"
            if len(stem) >= 2 and stem[-1] == stem[-2] and stem[:-1] in table:
                return stem[:-1]
            if suffix in ("ies", "ied", "ier", "iest", "ily", "iness") and (stem + "y") in table:
                return stem + "y"
    return None


def _match_positional_root(
    word: str,
    rel_pos: float,
    roots: frozenset[str] | dict[str, str],
    *,
    max_dist: float = 0.28,
    min_root_len: int = 3,
    allow_prefix: bool = True,
    require_left_vowel: bool = False,
) -> str | None:
    """Find a compound root matching as prefix/suffix/morpheme near ``rel_pos``."""
    word_len = max(1, len(word))
    best_dist = max_dist + 1.0
    best_root: str | None = None
    for root in roots:
        if len(root) < min_root_len or len(root) >= word_len:
            continue
        match_span: tuple[int, int] | None = None
        if allow_prefix and word.startswith(root):
            match_span = (0, len(root))
        else:
            for suf in (
                "", "s", "es", "ed", "ing", "ings", "er", "ers", "est", "y", "ly",
                "ies", "able", "ably", "ered", "ering", "ery",
            ):
                if word.endswith(root + suf) and len(word) > len(root) + len(suf):
                    start = len(word) - len(root) - len(suf)
                    if require_left_vowel and not _is_valid_compound_left(word[:start]):
                        continue
                    match_span = (start, start + len(root))
                    break
        if match_span is None:
            continue
        center = (match_span[0] + match_span[1]) / (2.0 * word_len)
        dist = abs(center - rel_pos)
        if dist <= max_dist and dist < best_dist:
            best_dist = dist
            best_root = root
    return best_root


def _extract_cmu_vowels(cmu_phones: tuple[str, ...] | None) -> list[tuple[str, bool, int]]:
    """Extract ``(arpabet_base, followed_by_r, stress_digit)`` tuples for each vowel in CMUdict."""
    if not cmu_phones:
        return []
    out: list[tuple[str, bool, int]] = []
    n = len(cmu_phones)
    for idx, p in enumerate(cmu_phones):
        if p and p[0] in {"A", "E", "I", "O", "U"}:
            st = int(p[-1]) if p[-1] in {"0", "1", "2"} else 0
            base = p.rstrip("012")
            has_r = base == "ER" or (idx + 1 < n and cmu_phones[idx + 1] == "R")
            out.append((base, has_r, st))
    return out


def _cmu_vowel_at(
    cmu_vowels: list[tuple[str, bool, int]], vowel_ord: int, total_uk_vowels: int
) -> tuple[str | None, bool, int]:
    """Return vowel-aligned ``(arpabet_base, followed_by_r, stress_digit)`` for ``vowel_ord``."""
    if not cmu_vowels:
        return None, False, 0
    if len(cmu_vowels) == total_uk_vowels:
        return cmu_vowels[vowel_ord]
    if total_uk_vowels <= 1:
        return cmu_vowels[0]
    idx = round(vowel_ord * (len(cmu_vowels) - 1) / (total_uk_vowels - 1))
    idx = max(0, min(len(cmu_vowels) - 1, idx))
    return cmu_vowels[idx]


def _resolve_positional_span(
    word: str,
    rel_pos: float,
    re_a: re.Pattern[str],
    label_a: str,
    re_b: re.Pattern[str],
    label_b: str,
) -> str | None:
    """Pick whichever orthographic match lies closest to the vowel's fractional position."""
    word_len = max(1, len(word))
    candidates: list[tuple[float, str]] = []
    for m in re_a.finditer(word):
        center = (m.start() + m.end()) / (2.0 * word_len)
        candidates.append((abs(center - rel_pos), label_a))
    for m in re_b.finditer(word):
        center = (m.start() + m.end()) / (2.0 * word_len)
        candidates.append((abs(center - rel_pos), label_b))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _matches_unstressed_ow_stem(
    word: str,
    rel_pos: float,
    *,
    allow_hiatus_suffix: bool = False,
    stress: int = 0,
) -> bool:
    """Return True if ``rel_pos`` aligns to the ``-ow/-ough`` of a curated unstressed -ow stem.

    Handles bare stems, inflections, left-compounded heads (*bedfellow, eyeshadow,
    marshmallow, wheelbarrow*), and right-compounded stems (*pillowcase, arrowhead,
    marrowbone, sparrowhawk, swallowtail, yellowlegs, meadowland*) (M2/P10-H4).
    """
    allowed_sufs = (
        (*_UNSTRESSED_OW_SUFFIXES, "ing", "ings", "er", "ers", "y")
        if allow_hiatus_suffix
        else _UNSTRESSED_OW_SUFFIXES
    )
    word_len = max(1, len(word))
    # 1. Exact / prefixed stem + suffix or right-compound tail (*pillowcase, arrowhead...*)
    for pref in _UNSTRESSED_OW_PREFIXES:
        if pref and not word.startswith(pref):
            continue
        rest = word[len(pref) :]
        for stem in _UNSTRESSED_OW_STEMS:
            if not rest.startswith(stem):
                continue
            tail = rest[len(stem) :]
            is_right_compound = (
                tail not in allowed_sufs
                and stress == 0
                and not pref
                and not allow_hiatus_suffix
                and stem.endswith("ow")
                and len(tail) >= 3
                and _has_vowel_letter(tail)
                and not tail.startswith(("ing", "er", "y"))
            )
            if tail in allowed_sufs or is_right_compound:
                ow_end = len(pref) + len(stem)
                ow_start = max(0, ow_end - 2)
                center = (ow_start + ow_end) / (2.0 * word_len)
                max_d = 0.15 if is_right_compound else 0.35
                if abs(center - rel_pos) <= max_d:
                    return True
    # 2. Left-compounded -ow heads (*bedfellow, schoolfellows, eyeshadow, marshmallow, wheelbarrow*)
    for stem in _UNSTRESSED_OW_STEMS:
        if len(stem) < 6:
            continue
        for suf in ("", "s", "ed"):
            full_s = stem + suf
            if word.endswith(full_s) and len(word) > len(full_s) + 2:
                left = word[: -len(full_s)]
                if _is_valid_compound_left(left):
                    ow_end = len(word) - len(suf)
                    ow_start = max(0, ow_end - 2)
                    center = (ow_start + ow_end) / (2.0 * word_len)
                    if abs(center - rel_pos) <= 0.28:
                        return True
    return False


def _is_unstressed_ow_target(
    word: str, rel_pos: float, stress: int, next_is_vowel: bool
) -> bool:
    """Return True if an ``əʊ`` token is a genuine unstressed TEA ``-ow`` reducing to [ə]."""
    if stress == 1 or next_is_vowel:
        return False
    return _matches_unstressed_ow_stem(word, rel_pos, allow_hiatus_suffix=False, stress=stress)


def _hyphen_part_at(
    word: str,
    rel_pos: float,
    v_ord: int | None = None,
    total_vowels: int | None = None,
) -> tuple[str, float] | None:
    """Return ``(part, local_rel_pos)`` for the hyphen segment aligned with a vowel (P33)."""
    if "-" not in word:
        return None
    parts = word.split("-")
    if v_ord is not None and total_vowels is not None and total_vowels > 0:
        syls = [_estimate_part_syllables(p) for p in parts]
        if sum(syls) == total_vowels:
            acc = 0
            for part, s in zip(parts, syls, strict=True):
                if v_ord < acc + s:
                    local_rel = (v_ord - acc + 0.5) / max(1, s)
                    return part, min(1.0, max(0.0, local_rel))
                acc += s
    wlen = max(1, len(word))
    pos_char = rel_pos * wlen
    offset = 0
    best_part: str | None = None
    best_start = 0
    best_dist = float("inf")
    for part in parts:
        end = offset + len(part)
        if offset <= pos_char <= end:
            local_rel = (pos_char - offset) / max(1, len(part))
            return part, min(1.0, max(0.0, local_rel))
        dist = min(abs(pos_char - offset), abs(pos_char - end))
        if dist < best_dist:
            best_dist = dist
            best_part = part
            best_start = offset
        offset = end + 1
    if best_part is None:
        return None
    local_rel = (pos_char - best_start) / max(1, len(best_part))
    return best_part, min(1.0, max(0.0, local_rel))


def _matches_short_u(
    word: str,
    rel_pos: float,
    tables: CuratedTables,
    *,
    v_ord: int | None = None,
    total_vowels: int | None = None,
) -> bool:
    """Check East Anglian Short /ʊ/ inclusion while strictly enforcing ``short_u_exclude``.

    Priority order (fixes C4 & H4):
    1. Hyphenated component delegation (*home-made, boat-load, u-boat, roof-top*) (P33-H2)
    2. Non-etymological exclusions (*broker, booth, trombone, postage, homeopath...*) -> False
    3. Exact/stem ``short_u_exclude`` (*foam, load, coal, hole, fool, school...*) -> False
    4. Exact/stem ``short_u_include`` (*whole, wholes, homes, roads, boats, hooves...*) -> True
       (beats compound substring *hole* inside *whole*!)
    5. Positional compound ``short_u_exclude`` (*boatload -> load*, *keyhole -> hole*) -> False
    6. Verified prefix compounds (*homeland, postman, wholemeal*) & vowel-bearing suffix
       compounds (*bedroom, bathroom, steamboat, raincoat*, never *soak/cloak/croak/groom*) -> True
    """
    hinfo = _hyphen_part_at(word, rel_pos, v_ord, total_vowels)
    if hinfo is not None:
        hpart, hrel = hinfo
        if hpart:
            # Distinguish Latin prefix *post-* ('after': post-war, post-ipo, post-ya)
            # from postal/pole noun *post* (*post-box, post-office, lamp-post*) (P33-H2)
            if hpart == "post" and word.startswith("post-"):
                right_seg = word[5:].split("-", 1)[0]
                return right_seg in _SHORT_U_PREFIX_COMPOUNDS["post"]
            return _matches_short_u(hpart, hrel, tables)
    if word in _SHORT_U_NON_INFLECT_EXCLUSIONS:
        return False
    if word in _SHORT_U_IRREGULAR_DERIVS:
        return True
    if word in tables.short_u_exclude or _lookup_stem(word, tables.short_u_exclude) is not None:
        return False
    if word in tables.short_u_include:
        return True
    # Noun/verb/adj inflections (blocks *broker, homer, cooper, hooper, bothy, booty, toady*)
    if (
        _lookup_stem(
            word,
            tables.short_u_include,
            suffixes=(
                "s", "es", "ed", "ing", "ings", "ly", "ness",
                "er", "ers", "y", "ys", "ier", "iest", "iness", "en",
            ),
        )
        is not None
    ):
        return True
    if word == "supposedly":
        return True
    if (
        _match_positional_root(
            word, rel_pos, tables.short_u_exclude, max_dist=0.25, require_left_vowel=True
        )
        is not None
    ):
        return False

    # Verified prefix compounds (incl. un- prefix & inflected tails: *unwholesome, boathouses*)
    word_len = max(1, len(word))
    for pfx in ("", "un"):
        if pfx and not word.startswith(pfx):
            continue
        rest_w = word[len(pfx) :]
        for root, tails in _SHORT_U_PREFIX_COMPOUNDS.items():
            if rest_w.startswith(root):
                tail = rest_w[len(root) :]
                matched_tail = tail in tails
                if not matched_tail:
                    for tsuf in ("s", "es", "ed", "ing", "er", "ers", "ness"):
                        if tail.endswith(tsuf) and len(tail) > len(tsuf) + 2:
                            base_t = tail[: -len(tsuf)]
                            if (
                                base_t in tails
                                or (base_t + "e") in tails
                                or (
                                    len(base_t) >= 2
                                    and base_t[-1] == base_t[-2]
                                    and base_t[:-1] in tails
                                )
                            ):
                                matched_tail = True
                                break
                if matched_tail:
                    center = (len(pfx) + len(root) / 2.0) / word_len
                    if abs(center - rel_pos) <= 0.28:
                        return True

    # Suffix compounds requiring a genuine left morpheme (incl. silent-e drop & compound tails)
    for root in _SHORT_U_SUFFIX_ROOTS:
        for suf in (
            "", "s", "es", "ed", "ing", "ings", "ly", "ness",
            "ful", "fuls", "er", "ers", "man", "men",
        ):
            rforms = (
                (root + suf, root[:-1] + suf)
                if (root.endswith("e") and suf in ("ed", "ing", "ings", "er", "ers"))
                else (root + suf,)
            )
            for rfull in rforms:
                if word.endswith(rfull) and len(word) > len(rfull):
                    start = len(word) - len(rfull)
                    left = word[:start]
                    if root == "room" and left in {
                        "g", "brideg", "ung", "reg", "overg", "wellg"
                    }:
                        continue
                    if _is_valid_compound_left(left) or (root == "most" and left in {"al", "ut"}):
                        center = (start + start + len(root)) / (2.0 * word_len)
                        if abs(center - rel_pos) <= 0.28:
                            return True
    return False


def _matches_l_loss_old(
    word: str,
    rel_pos: float,
    tables: CuratedTables,
    *,
    v_ord: int | None = None,
    total_vowels: int | None = None,
) -> bool:
    """Check whether ``word`` at ``rel_pos`` is in ``l_loss_old`` (M1/M3/M4/P33-H3)."""
    hinfo = _hyphen_part_at(word, rel_pos, v_ord, total_vowels)
    if hinfo is not None:
        hpart, hrel = hinfo
        if hpart:
            return _matches_l_loss_old(hpart, hrel, tables)
    if word in _L_LOSS_EXCLUSIONS or word.endswith(("wold", "wolds")):
        return False
    if word in tables.l_loss_old or _lookup_stem(word, tables.l_loss_old) is not None:
        return True
    if word in {"olden", "oldish", "oldster", "oldsters"} or (
        rel_pos <= 0.55
        and word.startswith(
            ("old-", "cold-", "gold", "holdout", "holdall", "holdfast", "coldfield", "foldaway")
        )
    ):
        return True
    # Exclude bare "old" from compound suffix loop (prevents *polder, mold, cuckold, wold*)
    for root in ("cold", "told", "fold", "hold", "sold", "bold", "gold", "scold"):
        for suf in (
            "", "s", "ed", "ing", "ings", "er", "ers", "est",
            "en", "ened", "ens", "ening", "ish", "ster", "sters",
        ):
            if word.endswith(root + suf) and len(word) > len(root) + len(suf):
                return True
    return False


def _classify_face(
    word: str,
    rel_pos: float,
    is_monosyllabic: bool,
    next_cons: str,
    tables: CuratedTables,
    ambiguities: list[str],
) -> str:
    # 1. Exact or inflectional override
    stem = _lookup_stem(word, tables.face_goat_overrides)
    if stem is not None:
        override = tables.face_goat_overrides[stem]
        if override in {"FACE_I", "FACE_II"}:
            return override

    # 2. Positional compound override (*daybreak, jailbreak, breakaway, chamberlain*)
    face_overrides = {
        k: v for k, v in tables.face_goat_overrides.items() if v in {"FACE_I", "FACE_II"}
    }
    comp_root = _match_positional_root(word, rel_pos, face_overrides, max_dist=0.24, min_root_len=4)
    if comp_root is not None:
        return face_overrides[comp_root]

    # 3. Latin/Greek e-i and a-i hiatus (*deity, atheist, archaic, prosaic, mosaic, dais, laity*)
    if _LATIN_GREEK_HIATUS_FACE_I_RE.search(word):
        return "FACE_I"

    # 3b. Latinate -ate/-ated/-ating/-ation suffix before T/SH (*caffeinated* -> FACE_I) (M2)
    if (
        not is_monosyllabic
        and next_cons in {"T", "SH"}
        and re.search(r"at(e|ed|es|ing|ion)", _local_window(word, rel_pos, radius=0.28))
    ):
        return "FACE_I"

    word_len = max(1, len(word))
    ii_matches = [
        m
        for m in _FACE_II_RE.finditer(word)
        if not (m.group(0) == "ei" and word.endswith(("eeing", "ueing")))
    ]
    if not is_monosyllabic:
        # Proximity gate: distant ai/ay/ei/ey in another syllable cannot hijack an earlier 'a'
        ii_matches = [
            m
            for m in ii_matches
            if abs((m.start() + m.end()) / (2.0 * word_len) - rel_pos) <= 0.30
        ]
    has_ii = bool(ii_matches)
    has_i = bool(_FACE_I_RE.search(word))

    if has_ii and not has_i:
        return "FACE_II"
    if has_i and not has_ii:
        return "FACE_I"
    if has_ii and has_i:
        resolved = _resolve_positional_span(
            word, rel_pos, _FACE_II_RE, "FACE_II", _FACE_I_RE, "FACE_I"
        )
        ambiguities.append(f"face_dual_orthography:{word}")
        return resolved or "FACE_II"
    if "a" in word:
        return "FACE_I"
    ambiguities.append(f"face_unusual_spelling:{word}")
    return "FACE_I"


def _classify_goat(
    word: str,
    rel_pos: float,
    is_stressed: bool,
    is_monosyllabic: bool,
    stress: int,
    next_is_vowel: bool,
    next_cons: str,
    before_l_d: bool,
    mouth_positions: tuple[float, ...],
    lot_positions: tuple[float, ...],
    tables: CuratedTables,
    ambiguities: list[str],
    allow_short_u: bool = True,
    v_ord: int | None = None,
    total_vowels: int | None = None,
) -> str:
    # 1. Genuine unstressed -ow (*window, borrow, tomorrow, meadows, fellowships*) -> COMMA
    if _is_unstressed_ow_target(word, rel_pos, stress, next_is_vowel):
        return "COMMA"

    # 1b. *going(s/ly/ness)* and hyphenated/suffixed *-going-* compounds (*thoroughgoing-man,
    #     slow-going-man, thoroughgoingly, outgoingness, easygoingness*) -> GOAT_I (P33-H5/P34-L1)
    hinfo = _hyphen_part_at(word, rel_pos, v_ord, total_vowels)
    go_target = hinfo[0] if hinfo is not None else word
    go_rel = hinfo[1] if hinfo is not None else rel_pos
    for m_go in re.finditer(r"goings?(?=$|-|ly$|ness(?:es)?$)", go_target):
        if go_target[: m_go.end()].endswith(
            ("tangoing", "tangoings", "embargoing", "embargoings", "cargoing", "cargoings")
        ):
            continue
        go_center = (m_go.start() + 1.5) / max(1, len(go_target))
        if abs(go_center - go_rel) <= 0.25 or go_target in {
            "going", "goings", "goingly", "goingness", "goingnesses"
        }:
            return "GOAT_I"

    # 2. Historical /l/-loss before /d/ (*old, cold, told, year-old, sold-out*) -> GOAT_II (P33-H3)
    if before_l_d and _matches_l_loss_old(
        word, rel_pos, tables, v_ord=v_ord, total_vowels=total_vowels
    ):
        return "GOAT_II"

    # 3. East Anglian Short /ʊ/ shortening (GOAT words), honoring short_u_exclude & *whole*
    #    Checked SHORT_U cannot occur in open hiatus before/after schwa (P17-H2.1)
    if allow_short_u and (is_stressed or rel_pos >= 0.40) and _matches_short_u(
        word, rel_pos, tables, v_ord=v_ord, total_vowels=total_vowels
    ):
        return "SHORT_U"

    # 4. Explicit / positional / hyphenated face_goat_overrides (incl. 3-letter *sew*) (P33-M3)
    if hinfo is not None:
        hstem = _lookup_stem(hinfo[0], tables.face_goat_overrides)
        if hstem is not None:
            hoverride = tables.face_goat_overrides[hstem]
            if hoverride in {"GOAT_I", "GOAT_II", "THOUGHT"}:
                return hoverride
    stem = _lookup_stem(word, tables.face_goat_overrides)
    if stem is not None:
        override = tables.face_goat_overrides[stem]
        if override in {"GOAT_I", "GOAT_II", "THOUGHT"}:
            return override

    goat_overrides = {
        k: v
        for k, v in tables.face_goat_overrides.items()
        if v in {"GOAT_I", "GOAT_II", "THOUGHT"}
    }
    comp_root = _match_positional_root(word, rel_pos, goat_overrides, max_dist=0.24, min_root_len=4)
    if comp_root is not None:
        return goat_overrides[comp_root]
    # 3-letter GOAT_II root *sew* in prefixed/hyphenated forms (*oversew, resew, unsew, sew-on*),
    # never matching medial 'sew' in *rosewater/rosewood* (P33-M3)
    for m_sew in re.finditer(
        r"(?:^|(?<=over)|(?<=re)|(?<=un)|(?<=out)|(?<=hand)|(?<=top)|(?<=whip)|(?<=-))"
        r"sew(?:s|ed|ing|n)?(?=$|-)",
        word,
    ):
        sew_center = (m_sew.start() + 1.5) / max(1, len(word))
        if abs(sew_center - rel_pos) <= 0.25:
            return "GOAT_II"

    # 5. Orthographic splitting with proximity gate, MOUTH 'ow' exclusion, & cross-morpheme o|w
    #    guard (*nowhere, microwaves/d/ing/able*) (M1)
    word_len = max(1, len(word))
    ii_matches: list[re.Match[str]] = []
    for m in _GOAT_II_RE.finditer(word):
        center = (m.start() + m.end()) / (2.0 * word_len)
        # Cross-morpheme *no|where*, *micro|wave* (pronounced onset W without geminate 'oww'
        # or hyphenated 'ow-w' like *glowworm/glow-worm/snow-white/low-water*) stays GOAT_I (P34-H2)
        if m.group(0) == "ow" and next_cons == "W" and "oww" not in word and "ow-w" not in word:
            continue
        if not is_monosyllabic and abs(center - rel_pos) > 0.30:
            continue
        if m.group(0) == "ow" and mouth_positions:
            dist_self = abs(center - rel_pos)
            if any(abs(center - mp) < dist_self for mp in mouth_positions):
                continue
        # Guard *moldova*: 'old' belonging to an earlier LOT vowel cannot hijack later GOAT_I (M2)
        if m.group(0) in {"old", "olt", "oll"} and lot_positions:
            dist_self = abs(center - rel_pos)
            if any(abs(center - lp) < dist_self for lp in lot_positions):
                continue
        ii_matches.append(m)

    i_matches = list(_GOAT_I_RE.finditer(word))
    has_ii = bool(ii_matches)
    has_i = bool(i_matches)

    if has_ii and not has_i:
        return "GOAT_II"
    if has_i and not has_ii:
        return "GOAT_I"
    if has_ii and has_i:
        candidates: list[tuple[float, str]] = []
        for m in ii_matches:
            candidates.append((abs((m.start() + m.end()) / (2.0 * word_len) - rel_pos), "GOAT_II"))
        for m in i_matches:
            candidates.append((abs((m.start() + m.end()) / (2.0 * word_len) - rel_pos), "GOAT_I"))
        candidates.sort(key=lambda item: item[0])
        ambiguities.append(f"goat_dual_orthography:{word}")
        return candidates[0][1]
    return "GOAT_I"


def _classify_nurse(
    word: str,
    rel_pos: float,
    has_following_consonant: bool,
    tables: CuratedTables,
    ambiguities: list[str],
    *,
    v_ord: int | None = None,
    total_vowels: int | None = None,
) -> str:
    # 1. Exact, hyphen-component, or inflectional match in curated NURSE tables (P33-H1)
    if word in tables.nurse_checked_include:
        return "NURSE_CHK"
    if word in tables.nurse_checked_exclude:
        return "NURSE_OPEN"

    hinfo = _hyphen_part_at(word, rel_pos, v_ord, total_vowels)
    if hinfo is not None:
        hpart, _hrel = hinfo
        if (
            hpart in tables.nurse_checked_include
            or _lookup_stem(hpart, tables.nurse_checked_include) is not None
        ):
            return "NURSE_CHK"
        if (
            hpart in tables.nurse_checked_exclude
            or _lookup_stem(hpart, tables.nurse_checked_exclude) is not None
        ):
            return "NURSE_OPEN"

    stem_inc = _lookup_stem(word, tables.nurse_checked_include)
    if stem_inc is not None:
        return "NURSE_CHK"
    stem_exc = _lookup_stem(word, tables.nurse_checked_exclude)
    if stem_exc is not None:
        return "NURSE_OPEN"

    # 2. Compound match for NURSE_CHK (e.g. *furthermore, furthermost, furtherance, caseworkers*)
    if word.startswith("further"):
        return "NURSE_CHK"
    comp_inc = _match_positional_root(
        word, rel_pos, tables.nurse_checked_include, max_dist=0.26, require_left_vowel=True
    )
    if comp_inc is not None:
        return "NURSE_CHK"

    # 3. Compound match for NURSE_OPEN: NEVER prefix-match short open roots (*cur, fur, blur,
    #    sir, stir, fir, bur...*) and NEVER match pronoun "her" onto agentive *-her* (*lurcher*)!
    #    Also require positional alignment near rel_pos so final suffixes cannot hijack stem V!
    word_len = max(1, len(word))
    for open_root in _NURSE_OPEN_PREFIXED_ROOTS:
        for suf in ("", "s", "ed", "ing"):
            matched_len = 0
            if word.endswith(open_root + "r" + suf):
                matched_len = len(open_root) + 1 + len(suf)
            elif word.endswith(open_root + suf):
                matched_len = len(open_root) + len(suf)
            if matched_len and len(word) > matched_len + 1:
                start = len(word) - matched_len
                # Center on the r-vowel of open_root (e.g. 'ir' in 'bestirred')
                center = (start + len(open_root) - 0.5) / word_len
                if abs(center - rel_pos) <= 0.25:
                    return "NURSE_OPEN"
    long_nurse_exc = (
        tables.nurse_checked_exclude - _NURSE_OPEN_SHORT_NO_PREFIX - _NURSE_OPEN_LATIN_NO_PREFIX
    )
    comp_exc = _match_positional_root(
        word, rel_pos, long_nurse_exc, max_dist=0.24, require_left_vowel=True
    )
    if comp_exc is not None:
        return "NURSE_OPEN"

    # French -eur loans (*entrepreneurs, chauffeurs, connoisseurs, voyeurs*) stay NURSE_OPEN (H4)
    if "eur" in _local_window(word, rel_pos, radius=0.28):
        return "NURSE_OPEN"

    if not has_following_consonant:
        return "NURSE_OPEN"

    has_chk = bool(_NURSE_CHK_SPELL_RE.search(word))
    has_open = bool(_NURSE_OPEN_SPELL_RE.search(word))

    if has_chk and not has_open:
        return "NURSE_CHK"
    if has_open and not has_chk:
        return "NURSE_OPEN"
    if has_chk and has_open:
        resolved = _resolve_positional_span(
            word, rel_pos, _NURSE_CHK_SPELL_RE, "NURSE_CHK", _NURSE_OPEN_SPELL_RE, "NURSE_OPEN"
        )
        ambiguities.append(f"nurse_dual_orthography:{word}")
        return resolved or "NURSE_CHK"
    ambiguities.append(f"nurse_unusual_spelling:{word}")
    return "NURSE_OPEN"


def _classify_cloth_or_lot(
    word: str,
    rel_pos: float,
    effective_stressed: bool,
    next_cons: str,
    cmu_v: str | None,
    *,
    v_ord: int | None = None,
    total_vowels: int | None = None,
) -> str:
    """Distinguish Traditional East Anglian long CLOTH [ɔː] from unrounded LOT [ɑ] (H1/P34-M1)."""
    hinfo = _hyphen_part_at(word, rel_pos, v_ord, total_vowels)
    if hinfo is not None:
        hpart, hrel = hinfo
        if hpart:
            return _classify_cloth_or_lot(
                hpart, hrel, effective_stressed, next_cons, cmu_v
            )
    if word in _LOT_EXCLUSIONS or _lookup_stem(word, _LOT_EXCLUSIONS) is not None:
        return "LOT"
    if word.endswith(("ology", "ologies", "ologer", "ologers", "alog", "alogs", "alogue")):
        return "LOT"

    # 1. Exact or inflectional stem in curated Wells CLOTH table (require CLOTH-compatible
    #    following consonant so pre-/b/ LOT in *oblong/oblongs* stays [ɑ]!) (M1)
    if (
        next_cons in {"F", "TH", "S", "G", "NG", "N"}
        and (word in _CLOTH_STEMS or _lookup_stem(word, _CLOTH_STEMS) is not None)
    ):
        return "CLOTH"

    # 2. Verified prefix compounds (incl. regular tail inflections & hyphenated *long-term*) (M3)
    word_len = max(1, len(word))
    for root, tails in _CLOTH_PREFIX_COMPOUNDS.items():
        if word.startswith(root + "-"):
            center = len(root) / (2.0 * word_len)
            if abs(center - rel_pos) <= 0.28:
                return "CLOTH"
        if word.startswith(root):
            tail = word[len(root) :]
            matched_tail = tail in tails
            if not matched_tail:
                for tsuf in ("s", "es", "ed", "ing", "er", "ers"):
                    if tail.endswith(tsuf) and len(tail) >= len(tsuf) + 2:
                        base_tail = tail[: -len(tsuf)]
                        if (
                            base_tail in tails
                            or (base_tail + "e") in tails
                            or (
                                len(base_tail) >= 2
                                and base_tail[-1] == base_tail[-2]
                                and base_tail[:-1] in tails
                            )
                        ):
                            matched_tail = True
                            break
            if matched_tail:
                center = len(root) / (2.0 * word_len)
                if abs(center - rel_pos) <= 0.28:
                    return "CLOTH"

    # 3. Suffix compounds requiring valid left morpheme (no -y -> blocks -ology!) (M5/P10-H1/P20-L1)
    for root in _CLOTH_SUFFIX_ROOTS:
        for suf in (
            "", "s", "es", "ed", "ing", "ings", "er", "ers", "est", "ly", "ish", "able", "ably",
        ):
            matched_len = 0
            if word.endswith(root + suf) and len(word) > len(root) + len(suf):
                matched_len = len(root) + len(suf)
            elif (
                suf in ("ed", "ing", "er", "ers")
                and word.endswith(root + root[-1] + suf)
                and len(word) > len(root) + 1 + len(suf)
            ):
                matched_len = len(root) + 1 + len(suf)
            if matched_len:
                start = len(word) - matched_len
                if _is_valid_compound_left(word[:start]):
                    center = (start + start + len(root)) / (2.0 * word_len)
                    if abs(center - rel_pos) <= 0.28:
                        return "CLOTH"

    # 4. General Wells CLOTH environment (tight orthographic 'o' check, no 'au'/'aw')
    if (
        effective_stressed
        and next_cons in _CLOTH_FOLLOWING_CONSONANTS
        and not word.startswith(_LOT_PREFIX_GUARDS)
    ):
        tight_win = _local_window(word, rel_pos, radius=0.16)
        if cmu_v == "AO" and "o" in tight_win and "au" not in tight_win and "aw" not in tight_win:
            return "CLOTH"
        if word.endswith(
            (
                "off", "offs", "oth", "oths", "oss", "osses", "ossed", "ossing",
                "ost", "osts", "osted", "osting", "oft",
            )
        ):
            return "CLOTH"

    return "LOT"


def _is_syllabic_l_at(tokens: list[str], idx: int) -> bool:
    """Return True if ``tokens[idx]`` is L in R07a syllabic [l̩] context (peeking past R_CODA)."""
    if idx <= 0 or idx >= len(tokens) or tokens[idx] != "L":
        return False
    prev_idx = idx - 1
    while prev_idx >= 0 and tokens[prev_idx] in {"R_CODA", "L_OLD"}:
        prev_idx -= 1
    if prev_idx < 0 or tokens[prev_idx] not in SYLLABIC_L_PRECEDERS:
        return False
    n = len(tokens)
    nxt_idx = idx + 1
    while nxt_idx < n and tokens[nxt_idx] in {"STRESS1", "STRESS2", "SYL", "R_CODA", "L_OLD"}:
        nxt_idx += 1
    nxt_tok = tokens[nxt_idx] if nxt_idx < n else None
    return nxt_tok is None or (nxt_tok in EAIR_CONSONANTS and nxt_tok not in {"Y", "R"})


def _count_syllabic_l_nuclei(tokens: list[str]) -> int:
    """Count coda/pre-consonantal L tokens R07a converts into syllabic [l̩] (M2/P17-H2.2)."""
    return sum(1 for idx in range(len(tokens)) if _is_syllabic_l_at(tokens, idx))


_SILENT_H_HYPHEN_PREFIXES: tuple[str, ...] = (
    "hour", "honest", "honour", "honor", "heir", "homage",
)
# Phoneme signatures of English vowel-initial letter names (/ɛf, eɪtʃ, ɛl, ɛm, ɛn, ɑː, ɛs, ɛks/)
# for unambiguous hyphenated initialism detection (*x-ray, h-bomb, s-curve, fbi, mri, sms, std,
# sql, spca, flc, llc*) without false positives on *fjord, svengali, sri, mrs* (P29-M2/P30-M2).
_LETTER_NAME_PHONEMES: dict[str, tuple[tuple[str, ...], ...]] = {
    "f": (("DRESS", "F"),),
    "h": (("FACE_I", "CH"), ("FACE_II", "CH")),
    "l": (("DRESS", "L"),),
    "m": (("DRESS", "M"),),
    "n": (("DRESS", "N"),),
    "r": (("START",), ("PALM",)),
    "s": (("DRESS", "S"),),
    "x": (("DRESS", "K", "S"),),
}
# First EA-IR token of each English vowel letter name (/eɪ, iː, aɪ, əʊ, juː, waɪ/) to verify
# vowel-2nd-char initialisms (*RAF, SAS, SOS, MA, FA, SUV, LAN, RAM, SED*) without matching
# regular words like *member* (P31-M2).
_VOWEL_LETTER_NAME_FIRST: dict[str, frozenset[str]] = {
    "a": frozenset({"FACE_I", "FACE_II"}),
    "e": frozenset({"FLEECE"}),
    "i": frozenset({"PRICE"}),
    "o": frozenset({"GOAT_I", "GOAT_II"}),
    "u": frozenset({"Y", "GOOSE"}),
    "y": frozenset({"W"}),
}
_VALID_INITIAL_DIGRAPHS: frozenset[str] = frozenset(
    {
        "bl", "br", "ch", "cl", "cr", "cz", "dh", "dr", "dw", "dz", "fl", "fr",
        "gh", "gl", "gn", "gr", "gw", "kh", "kl", "kn", "kr", "kv", "kw", "pf",
        "ph", "pl", "pn", "pr", "ps", "qu", "rh", "sc", "sf", "sh", "sk", "sl",
        "sm", "sn", "sp", "sq", "sr", "st", "sv", "sw", "th", "tr", "ts", "tw",
        "vl", "wh", "wr", "zl", "zv",
    }
)
_SYLLABIC_OBSTRUENT_LETTERS: frozenset[str] = frozenset("bcdfgkpstvxz")
_ISLE_EXCEPTIONS: frozenset[str] = frozenset(
    {"isle", "isles", "isled", "aisle", "aisles", "aisled"}
)
_ARGUE_EXCEPTIONS: frozenset[str] = frozenset({"argue", "argues", "argued", "ague", "agues"})
_SILENT_E_DERIV_SUFFIXES: tuple[str, ...] = (
    "lessness", "lessly", "ments", "ment", "less", "fully", "ful",
    "nesses", "ness", "teenth", "teens", "teen", "ly", "ty",
    "some", "somes", "ship", "ships", "hood", "hoods", "ward", "wards", "wise", "like",
)
_SILENT_E_COMPOUND_LEFTS: frozenset[str] = frozenset(
    {
        "afore", "bake", "bare", "base", "bite", "blade", "bone", "bore", "brake", "brave",
        "breeze", "bride", "bridge", "cake", "care", "case", "cave", "cease", "chance",
        "change", "charge", "cheese", "choice", "chrome", "close", "code", "cone", "core",
        "course", "cruise", "cube", "curve", "dance", "dare", "date", "dive", "dodge", "dome",
        "dove", "drive", "edge", "else", "eye", "face", "fare", "fence", "file", "fine",
        "fire", "five", "flame", "force", "fore", "forge", "frame", "freeze", "fringe",
        "fuse", "game", "gate", "globe", "glove", "goose", "grace", "grade", "grave",
        "grease", "guide", "hate", "hedge", "here", "hide", "hinge", "hire", "hive", "hole",
        "home", "hope", "horse", "house", "ice", "judge", "juice", "kite", "lace", "lake",
        "large", "late", "lease", "ledge", "life", "line", "live", "lodge", "lone", "loose",
        "lounge", "love", "make", "mile", "mine", "mode", "mole", "more", "mouse", "move",
        "name", "nerve", "nine", "noise", "nose", "note", "nurse", "one", "pace", "page",
        "paste", "pave", "peace", "phase", "phone", "piece", "pile", "pine", "pipe", "place",
        "plate", "please", "pole", "police", "price", "prize", "purse", "quote", "race",
        "rage", "range", "rare", "rate", "rice", "ride", "ridge", "rise", "role", "rope",
        "rose", "rule", "safe", "sage", "sale", "sales", "save", "scale", "scare", "scene",
        "scope", "score", "sense", "serve", "shade", "shake", "shame", "share", "shave",
        "shore", "side", "site", "size", "skate", "slave", "slice", "slide", "slope", "smile",
        "smoke", "snake", "sole", "some", "source", "space", "spare", "spice", "spoke",
        "spokes", "sponge", "square", "stage", "state", "states", "stone", "store", "stove",
        "stripe", "stroke", "style", "take", "tale", "taste", "there", "tide", "tile", "time",
        "tire", "tone", "trace", "trade", "trades", "tube", "tune", "twelve", "type", "use",
        "valve", "verse", "voice", "vote", "wage", "wake", "ware", "waste", "wave", "wedge",
        "whale", "where", "white", "whole", "wide", "wine", "wire", "wise", "zone",
    }
)
_SILENT_E_COMPOUND_RIGHTS: frozenset[str] = frozenset(
    {
        "back", "backs", "bag", "bags", "band", "bands", "bar", "bars", "base", "bases",
        "bed", "beds", "bird", "birds", "board", "boards", "boat", "boats", "book", "books",
        "box", "boxes", "cap", "caps", "car", "cars", "card", "cards", "care", "cat", "cats",
        "coat", "coats", "craft", "crafts", "dog", "dogs", "driver", "drivers", "end", "ends",
        "field", "fields", "fighter", "fighters", "fire", "fires", "fish", "fly", "flies",
        "front", "fronts", "guard", "guards", "gun", "guns", "hat", "hats", "head", "heads",
        "hill", "hills", "holder", "holders", "hole", "holes", "hook", "hooks", "house",
        "houses", "keeper", "keepers", "land", "lands", "light", "lights", "line", "lines",
        "lock", "locks", "made", "mail", "maker", "makers", "man", "mark", "marks", "mate",
        "mates", "meal", "meals", "men", "mentioned", "mill", "mills", "mine", "mines",
        "note", "notes", "owner", "owners", "pack", "packs", "pad", "pads", "park", "parks",
        "part", "parts", "path", "paths", "piece", "pieces", "pipe", "pipes", "place",
        "places", "plan", "plans", "plate", "plates", "play", "player", "players", "plays",
        "port", "ports", "post", "posts", "power", "powers", "print", "prints", "proof",
        "rail", "rails", "road", "roads", "rock", "rocks", "roll", "rolls", "roof", "roofs",
        "room", "rooms", "rope", "ropes", "rule", "rules", "run", "runs", "said", "sail",
        "sails", "sale", "sales", "scale", "screen", "screens", "seat", "seats", "set",
        "sets", "shaft", "shafts", "shape", "shapes", "share", "shares", "shed", "sheds",
        "sheet", "sheets", "shelf", "shell", "shells", "shift", "shifts", "shoe", "shoes",
        "shop", "shops", "shot", "shots", "show", "shows", "side", "sides", "sign", "signs",
        "site", "sites", "size", "sizes", "skin", "skins", "slide", "slides", "smith",
        "smiths", "smoke", "space", "spaces", "span", "spans", "speed", "speeds", "spot",
        "spots", "spring", "springs", "square", "squares", "stack", "stacks", "staff",
        "stage", "stages", "stair", "stairs", "stand", "stands", "star", "stars", "start",
        "starts", "state", "states", "station", "stations", "step", "steps", "stick",
        "sticks", "stock", "stocks", "stone", "stones", "stop", "stops", "store", "stores",
        "storm", "storms", "stove", "stoves", "stream", "streams", "street", "streets",
        "strike", "strikes", "string", "strings", "strip", "strips", "stroke", "strokes",
        "style", "styles", "suit", "suits", "table", "tables", "tag", "tags", "tail", "tails",
        "take", "takes", "talk", "talks", "tank", "tanks", "tape", "tapes", "task", "tasks",
        "team", "teams", "test", "tests", "text", "texts", "thing", "things", "thought",
        "thoughts", "tide", "tides", "tile", "tiles", "time", "times", "tool", "tools",
        "top", "tops", "tour", "tours", "tower", "towers", "town", "towns", "track", "tracks",
        "trade", "trades", "trail", "trails", "train", "trains", "trap", "traps", "tree",
        "trees", "trip", "trips", "truck", "trucks", "tube", "tubes", "tune", "tunes",
        "turn", "turns", "type", "types", "view", "views", "voice", "voices", "walk", "walks",
        "wall", "walls", "ware", "wares", "wash", "watch", "watches", "water", "waters",
        "wave", "waves", "way", "ways", "wear", "web", "webs", "weed", "weeds", "week",
        "weeks", "weight", "weights", "well", "wells", "wheel", "wheels", "wide", "wife",
        "wind", "winds", "wine", "wines", "wing", "wings", "wire", "wires", "woman", "women",
        "wood", "woods", "word", "words", "work", "worker", "workers", "works", "world",
        "worlds", "worm", "worms", "worth", "wrap", "wraps", "wreck", "wrecks", "writer",
        "writers", "yard", "yards", "zone", "zones",
    }
)
_PRONOUNCED_FINAL_E_WORDS: frozenset[str] = frozenset(
    {
        "acme", "acne", "adobe", "agave", "anemone", "anime", "apache", "apostrophe",
        "attache", "cafe", "canape", "catastrophe", "cliche", "communique", "consomme",
        "coyote", "epitome", "expose", "fiance", "finale", "flambe", "forte", "frappe",
        "guacamole", "hyperbole", "kamikaze", "karaoke", "karate", "latte", "machete",
        "macrame", "melee", "ombre", "peyote", "posse", "protege", "puree", "recipe",
        "resume", "risque", "sake", "saute", "sesame", "simile", "souffle", "strophe",
        "syncope", "tamale", "ukulele", "vigilante", "yosemite",
    }
)


def _estimate_part_syllables(part: str) -> int:
    """Estimate syllable count of a single hyphen-separated chunk (P30-H1/P31-H1/P32-H1)."""
    nfkd = unicodedata.normalize("NFKD", part.lower())
    has_accented_final_e = nfkd.endswith(("e\u0301", "e\u0301s", "e\u0308", "e\u0308s"))
    chars: list[str] = []
    for ch in nfkd:
        if ch == "\u0308":
            # Diaeresis (e.g. *naïve, noël, coöperate*) explicitly splits a vowel hiatus
            if chars:
                chars.insert(-1, "_")
        elif not unicodedata.combining(ch) and ("a" <= ch <= "z"):
            chars.append(ch)
    raw_split = "".join(chars)
    letters = raw_split.replace("_", "")
    if not letters:
        return 0
    if len(letters) == 1:
        return 3 if letters == "w" else 1
    if not any(ch in "aeiouy" for ch in letters):
        if letters in {"mr", "mrs", "ms", "dr", "st", "jr", "sr"}:
            return 2 if letters == "mrs" else 1
        return sum(3 if ch == "w" else 1 for ch in letters)
    if (
        len(letters) <= 4
        and letters[0] not in "aeiouy"
        and letters[1] not in "aeiouy"
        and letters[:2] not in _VALID_INITIAL_DIGRAPHS
    ):
        return sum(3 if ch == "w" else 1 for ch in letters)
    # Derivational silent-e stems (*pavement, statement, homeless, useful, wholesome*) (P31-H1)
    for suf in _SILENT_E_DERIV_SUFFIXES:
        if letters.endswith(suf) and len(letters) > len(suf) + 2:
            stem = letters[: -len(suf)]
            if (
                stem.endswith("e")
                and len(stem) >= 3
                and stem[-2] not in "aeiouy"
                and not (
                    stem.endswith(("le", "re"))
                    and stem[-3] in _SYLLABIC_OBSTRUENT_LETTERS
                    and stem not in _ISLE_EXCEPTIONS
                )
                and any(ch in "aeiouy" for ch in stem[:-1])
            ):
                return _estimate_part_syllables(stem) + _estimate_part_syllables(suf)
    # Unhyphenated silent-e compounds (*lifeboat, housework, warehouse, pipeline*) (P32-H1)
    for split_i in range(3, len(letters) - 2):
        if letters[split_i - 1] in {"e", "s"}:
            left_c = letters[:split_i]
            right_c = letters[split_i:]
            if left_c in _SILENT_E_COMPOUND_LEFTS and right_c in _SILENT_E_COMPOUND_RIGHTS:
                return _estimate_part_syllables(left_c) + _estimate_part_syllables(right_c)
    groups = re.findall(r"[aeiouy]+", raw_split)
    count = len(groups)
    is_silent_gue_que = (
        letters.endswith(("gue", "que", "gues", "ques", "gued", "qued"))
        and letters not in _ARGUE_EXCEPTIONS
    )
    is_syllabic_le_re = (
        (
            len(letters) >= 3
            and letters.endswith(("le", "re"))
            and letters[-3] in _SYLLABIC_OBSTRUENT_LETTERS
            and letters not in _ISLE_EXCEPTIONS
        )
        or (
            len(letters) >= 4
            and letters.endswith(("les", "res"))
            and letters[-4] in _SYLLABIC_OBSTRUENT_LETTERS
            and letters not in _ISLE_EXCEPTIONS
        )
        or (
            len(letters) >= 4
            and letters.endswith(("led", "red"))
            and letters[-4] in _SYLLABIC_OBSTRUENT_LETTERS
            and letters not in _ISLE_EXCEPTIONS
        )
        or letters.endswith(("chre", "chres", "chred"))
    )
    is_non_sibilant_silent_es = letters.endswith("es") and (
        is_silent_gue_que
        or (
            len(letters) >= 4
            and letters[-3] not in "aeiouy"
            and not letters.endswith(("ses", "zes", "xes", "ches", "shes", "ces", "ges"))
            and not is_syllabic_le_re
        )
    )
    is_pronounced_final_e = (
        has_accented_final_e
        or letters in _PRONOUNCED_FINAL_E_WORDS
        or (letters.endswith("s") and letters[:-1] in _PRONOUNCED_FINAL_E_WORDS)
    )
    if count > 1 and not is_pronounced_final_e and (
        (
            letters.endswith("e")
            and (
                is_silent_gue_que
                or (letters[-2] not in "aeiouy" and not is_syllabic_le_re)
            )
        )
        or is_non_sibilant_silent_es
        or (
            letters.endswith("ed")
            and (
                is_silent_gue_que
                or (
                    len(letters) >= 4
                    and letters[-3] not in "aeiouy"
                    and not letters.endswith(("ted", "ded"))
                    and not is_syllabic_le_re
                )
            )
        )
    ):
        count -= 1
    if letters.endswith("ically") and count > 2:
        count -= 1
    if letters.endswith(
        ("thm", "thms", "ism", "isms", "asm", "asms", "osm", "osms", "ysm", "ysms")
    ):
        count += 1
    return max(1, count)


def _phoneme_matches_right_start(ph: str, right: str) -> bool:
    """Return True if EA-IR consonant ``ph`` can spell the start of hyphenated ``right``."""
    if ph == "P":
        return right.startswith("p")
    if ph == "B":
        return right.startswith("b")
    if ph == "T":
        return right.startswith(("t", "pt", "cz"))
    if ph == "D":
        return (
            right.startswith("d")
            or right == "w"
            or (right.startswith("w") and len(right) >= 2 and right[1] not in "aeiouyhr")
        )
    if ph == "K":
        return right.startswith(("k", "c", "q", "ch", "kh"))
    if ph == "G":
        return right.startswith(("g", "gh"))
    if ph == "F":
        return right.startswith(("f", "ph"))
    if ph == "V":
        return right.startswith("v")
    if ph in {"TH", "DH"}:
        return right.startswith("th")
    if ph == "S":
        return (
            right.startswith(("s", "ps", "sc", "ce", "ci", "cy", "ts"))
            or right == "c"
            or (right.startswith("c") and len(right) >= 2 and right[1] not in "aeiouyhrl")
        )
    if ph == "Z":
        return right.startswith(("z", "x", "cz", "ts"))
    if ph == "SH":
        return right.startswith(("sh", "ch", "sc", "su", "s"))
    if ph == "ZH":
        return right.startswith(("g", "j", "z"))
    if ph == "H":
        return right.startswith(("h", "wh"))
    if ph == "CH":
        return right.startswith(("ch", "c", "t"))
    if ph == "JH":
        return right.startswith(("j", "g", "d"))
    if ph == "M":
        return right.startswith("m")
    if ph == "N":
        return right.startswith(("n", "kn", "gn", "pn", "mn"))
    if ph == "L":
        return right.startswith("l")
    if ph == "R":
        return right.startswith(("r", "wr", "rh"))
    if ph == "W":
        return right.startswith(("w", "o", "wh")) or right == "y"
    if ph == "Y":
        return right.startswith(("y", "u", "eu", "ew"))
    return False


def _is_valid_hyphen_onset(cand: list[str], right: str) -> bool:
    """Return True if ``cand`` is a phonotactically valid English onset for hyphenated ``right``."""
    if not cand:
        return False
    core = cand
    if len(cand) >= 2 and cand[-1] == "Y" and not right.startswith("y"):
        core = cand[:-1]
    if len(core) == 1:
        return core[0] not in {"NG", "NG_UNSTRESSED", "R_CODA", "L_OLD", "W_DROP"}
    if len(core) == 2:
        pair = (core[0], core[1])
        return (
            pair in _VALID_ONSET_2
            or (pair == ("S", "F") and _GREEK_SPH_ONSET_RE.search(right) is not None)
            or (pair == ("S", "V") and right.startswith("sv"))
            or (pair == ("S", "R") and right.startswith("sr"))
            or (pair == ("T", "S") and right.startswith(("ts", "cz", "tz")))
            or (
                pair[0] == "SH"
                and pair[1] in {"W", "N", "L", "M", "T", "P"}
                and right.startswith(("sch", "sh"))
            )
            or (pair == ("SH", "P") and right.startswith("sp"))
            or (pair == ("SH", "T") and right.startswith("st"))
            or (pair == ("P", "F") and right.startswith("pf"))
            or (pair == ("K", "V") and right.startswith("kv"))
            or (pair == ("K", "N") and right.startswith("kn"))
            or (pair == ("V", "L") and right.startswith("vl"))
            or (pair == ("Z", "L") and right.startswith("zl"))
            or (pair == ("Z", "V") and right.startswith("zv"))
            or (pair == ("D", "Z") and right.startswith("dz"))
        )
    if len(core) == 3:
        triple = (core[0], core[1], core[2])
        return triple in _VALID_ONSET_3 or (
            triple in {("SH", "T", "R"), ("SH", "P", "R")}
            and right.startswith(("sch", "sh", "st", "sp"))
        )
    return False


# Complete EA-IR & UK-IPA letter-name tables for exact initialism parsing (P33-M1/L1)
_EAIR_LETTER_NAMES: dict[str, tuple[tuple[str, ...], ...]] = {
    "a": (("FACE_I",), ("FACE_II",)),
    "b": (("B", "FLEECE"),),
    "c": (("S", "FLEECE"),),
    "d": (("D", "FLEECE"),),
    "e": (("FLEECE",),),
    "f": (("DRESS", "F"),),
    "g": (("JH", "FLEECE"),),
    "h": (("FACE_I", "CH"), ("FACE_II", "CH")),
    "i": (("PRICE",),),
    "j": (("JH", "FACE_I"), ("JH", "FACE_II")),
    "k": (("K", "FACE_I"), ("K", "FACE_II")),
    "l": (("DRESS", "L"),),
    "m": (("DRESS", "M"),),
    "n": (("DRESS", "N"),),
    "o": (("GOAT_I",), ("GOAT_II",)),
    "p": (("P", "FLEECE"),),
    "q": (("K", "Y", "GOOSE"), ("K", "GOOSE")),
    "r": (("START",), ("PALM",)),
    "s": (("DRESS", "S"),),
    "t": (("T", "FLEECE"),),
    "u": (("Y", "GOOSE"), ("GOOSE",)),
    "v": (("V", "FLEECE"),),
    "w": (("D", "STRUT", "B", "COMMA", "L", "Y", "GOOSE"), ("D", "STRUT", "B", "L", "Y", "GOOSE")),
    "x": (("DRESS", "K", "S"),),
    "y": (("W", "PRICE"),),
    "z": (("Z", "DRESS", "D"), ("Z", "FLEECE")),
}
_UK_LETTER_NAMES: dict[str, tuple[tuple[str, ...], ...]] = {
    "a": (("eɪ",),),
    "b": (("b", "iː"),),
    "c": (("s", "iː"),),
    "d": (("d", "iː"),),
    "e": (("iː",),),
    "f": (("ɛ", "f"),),
    "g": (("dʒ", "iː"),),
    "h": (("eɪ", "tʃ"),),
    "i": (("aɪ",),),
    "j": (("dʒ", "eɪ"),),
    "k": (("k", "eɪ"),),
    "l": (("ɛ", "l"),),
    "m": (("ɛ", "m"),),
    "n": (("ɛ", "n"),),
    "o": (("əʊ",), ("oʊ",)),
    "p": (("p", "iː"),),
    "q": (("k", "j", "uː"), ("k", "uː")),
    "r": (("ɑː",), ("ɑː", "ɹ")),
    "s": (("ɛ", "s"),),
    "t": (("t", "iː"),),
    "u": (("j", "uː"), ("uː",)),
    "v": (("v", "iː"),),
    "w": (("d", "ʌ", "b", "ə", "l", "j", "uː"), ("d", "ʌ", "b", "l", "j", "uː")),
    "x": (("ɛ", "k", "s"),),
    "y": (("w", "aɪ"),),
    "z": (("z", "ɛ", "d"), ("z", "iː")),
}


def _match_letter_initialism_at(
    part: str,
    tokens: list[str],
    start_i: int,
    *,
    require_end: bool,
) -> tuple[set[int], int] | None:
    """Match ``part`` (optional plural/possessive ``s``/``'s``) letter-by-letter (P33-M1/H3)."""
    want_s = False
    base = part
    if base.endswith("'s") and len(base) >= 4:
        base = base[:-2]
        want_s = True
    elif base.endswith("s") and len(base) >= 4 and not base.endswith("ss"):
        # Try matching base without trailing 's' only if full-word match fails later
        pass
    if not (2 <= len(base) <= 6 and base.isalpha()):
        return None
    n = len(tokens)
    skip_toks = {"STRESS1", "STRESS2", "R_CODA", "L_OLD"}

    def _dfs(ch_i: int, tok_i: int, starts: list[int]) -> tuple[set[int], int] | None:
        while tok_i < n and tokens[tok_i] in skip_toks:
            tok_i += 1
        if ch_i == len(base):
            if want_s:
                if tok_i >= n or tokens[tok_i] not in {"Z", "S"}:
                    return None
                tok_i += 1
                while tok_i < n and tokens[tok_i] in skip_toks:
                    tok_i += 1
            if require_end and tok_i != n:
                return None
            return set(starts), tok_i
        if tok_i >= n:
            return None
        sigs = _EAIR_LETTER_NAMES.get(base[ch_i])
        if not sigs:
            return None
        for sig in sigs:
            t_cur = tok_i
            ok = True
            for want in sig:
                while t_cur < n and tokens[t_cur] in skip_toks:
                    t_cur += 1
                if t_cur >= n or tokens[t_cur] != want:
                    ok = False
                    break
                t_cur += 1
            if ok:
                res = _dfs(ch_i + 1, t_cur, [*starts, tok_i])
                if res is not None:
                    return res
        return None

    return _dfs(0, start_i, [])


def _letter_initialism_boundaries(
    part: str, tokens: list[str], start_i: int = 0, *, require_end: bool = True
) -> set[int] | None:
    """Return letter-start indices if ``tokens[start_i:]`` spells ``part`` letter-by-letter."""
    hit = _match_letter_initialism_at(part, tokens, start_i, require_end=require_end)
    if hit is not None:
        return hit[0]
    if part.endswith("s") and not part.endswith("'s") and len(part) >= 4:
        hit_pl = _match_letter_initialism_at(
            part[:-1] + "'s", tokens, start_i, require_end=require_end
        )
        if hit_pl is not None:
            return hit_pl[0]
    return None


def _is_uk_o_initialism(tail_seg: str, res: list[tuple[str, int]], o_idx: int) -> bool:
    """Return True if ``tail_seg`` ending in ``-o(s/'s)`` is a spelled initialism (P33-L1/H3)."""
    base = tail_seg
    if base.endswith("'s"):
        base = base[:-2]
    elif base.endswith("s") and len(base) >= 3:
        base = base[:-1]
    if base == "kayo":
        return True
    if not (2 <= len(base) <= 5 and base.endswith("o") and base.isalpha()):
        return False
    prefix = base[:-1]
    raw_toks = [t for t, _s in res[:o_idx]]

    def _match_back(ch_i: int, end_i: int) -> bool:
        if ch_i < 0:
            return True
        sigs = _UK_LETTER_NAMES.get(prefix[ch_i])
        if not sigs:
            return False
        for sig in sigs:
            k = len(sig)
            if (
                end_i >= k
                and tuple(raw_toks[end_i - k : end_i]) == sig
                and _match_back(ch_i - 1, end_i - k)
            ):
                return True
        return False

    return _match_back(len(prefix) - 1, len(raw_toks))


def _max_onset_len_for_word(
    word: str,
    cons_span: list[str],
    stress_tok: str,
    cons_start: int,
    stress_idx: int,
    total_len: int,
    next_vowel: str | None,
    tokens: list[str],
) -> int:
    """Determine onset length respecting Maximal Onset, hyphens, and verified compounds (C1/C2)."""
    rel_pos = (cons_start + stress_idx) / (2.0 * max(1, total_len))
    word_len = max(1, len(word))

    # 1. Explicit hyphen boundary (*ice-cream, mother-in-law, stoke-on-trent*) — require exact
    #    syllable-count alignment (allowing internal vowel hiatus inside left parts like
    #    *diet-aid, quiet-area, poem-ending, fuel-oil* while blocking cross-hyphen hiatus
    #    *re-establish* and later medial syllables *non-retaliatory*) (P30-H1/P30-M1/P31-H1).
    if "-" in word:
        prev_toks = tokens[:cons_start]
        n_vowels_before = sum(
            1 for t in prev_toks if t in EAIR_VOWELS
        ) + _count_syllabic_l_nuclei(prev_toks)
        hiatus_pairs = 0
        last_was_v = False
        last_v_pos = -1
        for p_idx, p_tok in enumerate(prev_toks):
            if p_tok in EAIR_VOWELS:
                if last_was_v:
                    hiatus_pairs += 1
                last_was_v = True
                last_v_pos = p_idx
            elif p_tok not in {"R_CODA", "L_OLD", "STRESS1", "STRESS2"}:
                last_was_v = False

        hyphen_candidates: list[tuple[float, int]] = []
        for idx, ch in enumerate(word):
            if ch != "-" or abs(idx / word_len - rel_pos) > 0.28:
                continue
            left_part = word[:idx]
            right_head = word[idx + 1 :].split("-", 1)[0]
            left_tail = left_part.rsplit("-", 1)[-1]
            left_ends_silent_e = (
                len(left_tail) >= 4
                and left_tail.endswith("e")
                and left_tail not in _PRONOUNCED_FINAL_E_WORDS
                and (
                    left_tail[-2] not in "aeiouy"
                    or (
                        left_tail.endswith(("gue", "que"))
                        and left_tail not in _ARGUE_EXCEPTIONS
                    )
                )
            )
            cross_hyphen_hiatus = (
                hiatus_pairs > 0
                and bool(left_part)
                and bool(right_head)
                and left_part[-1] in "aeiouy"
                and not left_ends_silent_e
                and right_head[0] in "aeiou"
                and last_v_pos == len(prev_toks) - 1
                and not (len(cons_span) == 1 and cons_span[0] in {"R", "Y", "W"})
            )
            eff_hiatus = hiatus_pairs - (1 if cross_hyphen_hiatus else 0)
            est_left = sum(_estimate_part_syllables(p) for p in left_part.split("-"))
            if (n_vowels_before - eff_hiatus) <= est_left <= n_vowels_before:
                hyphen_candidates.append((abs(idx / word_len - rel_pos), idx))
        if hyphen_candidates:
            _dist, best_h = min(hyphen_candidates, key=lambda item: (item[0], item[1]))
            right = word[best_h + 1 :].split("-", 1)[0]
            if right:
                after_stress = tuple(tokens[stress_idx + 1 : stress_idx + 8])
                is_letter_initialism = False
                if right[0] in _LETTER_NAME_PHONEMES:
                    for sig in _LETTER_NAME_PHONEMES[right[0]]:
                        if after_stress[: len(sig)] != sig:
                            continue
                        if len(right) == 1 or right[1] not in "aeiouy":
                            is_letter_initialism = True
                            break
                        # 2nd char is a vowel (*RAF, SAS, SOS, MA, FA, SUV, LAN, RAM, SED, XY*):
                        # verify the following phoneme matches that vowel's letter name (P31-M2/M1)
                        k_nxt = len(sig)
                        skip_set = {"STRESS1", "STRESS2", "R_CODA", "L_OLD"}
                        if right[0] == "r":
                            skip_set = skip_set | {"R"}
                        while k_nxt < len(after_stress) and after_stress[k_nxt] in skip_set:
                            k_nxt += 1
                        if (
                            k_nxt < len(after_stress)
                            and after_stress[k_nxt] in _VOWEL_LETTER_NAME_FIRST[right[1]]
                        ):
                            is_letter_initialism = True
                            break
                is_vowel_right = (
                    right[0] in "aeiou"
                    or (right[0] == "y" and len(right) >= 2 and right[1] not in "aeiouy")
                    or (right.startswith(_SILENT_H_HYPHEN_PREFIXES) and "H" not in cons_span)
                    or is_letter_initialism
                )
                if is_vowel_right:
                    # Preserve glide onsets (u/eu -> Y, one/once -> W) and linking R (P27-H1)
                    if cons_span[-1] == "Y":
                        if len(cons_span) >= 2 and cons_span[-2] == "R":
                            return 2
                        return 1
                    if cons_span[-1] in {"R", "W"}:
                        return 1
                    return 0
                # Phoneme-driven hyphen onset: longest valid English onset in cons_span
                # whose initial phoneme matches `right`'s spelling (P28-M2/P30-M3/P31-L2/P32-M1).
                # Also match consonant-initial letter names (*Y* -> W+PRICE in *cat-ya/post-ya*,
                # *C* -> S+FLEECE, *W* -> D+STRUT+B). If no consonant matches a consonant-initial
                # `right` (e.g. elided *cul-de-sac*), fall through to standard MOP (P30-H1).
                for k in range(min(len(cons_span), 4), 0, -1):
                    cand = cons_span[-k:]
                    if not _is_valid_hyphen_onset(cand, right):
                        continue
                    is_cons_letter_init = len(cand) == 1 and (
                        (cand[0] == "W" and right.startswith("y") and next_vowel == "PRICE")
                        or (cand[0] == "S" and right.startswith("c") and next_vowel == "FLEECE")
                        or (
                            cand[0] == "D"
                            and right.startswith("w")
                            and after_stress[:2] == ("STRUT", "B")
                        )
                    )
                    if _phoneme_matches_right_start(cand[0], right) or is_cons_letter_init:
                        return k

    # 1b. Exact unhyphenated, possessive/plural, & left/right hyphenated initialisms (*vhf, mho,
    #     hl, asap, eff, ssh, lm..ss, ufo's, ex-cfo, ex-cfos, vhf-radio, vhf-uhf, sms-text,
    #     nfl-game, nhl-playoff*): never let MOP steal a preceding letter's coda (P33-M1/P34-H3).
    if sum(1 for t in tokens if t in {"STRESS1", "STRESS2"}) >= 2:
        init_bounds: set[int] = set()
        if "-" not in word:
            b_full = _letter_initialism_boundaries(word, tokens, 0, require_end=True)
            if b_full is not None:
                init_bounds.update(b_full)
        else:
            h_parts = word.split("-")
            # Left-most hyphen part (*vhf-radio, vhf-uhf, sms-text, nfl-game, nhl-playoff*)
            b_left = _letter_initialism_boundaries(h_parts[0], tokens, 0, require_end=False)
            if b_left is not None:
                init_bounds.update(b_left)
            # Right-most hyphen part (*ex-cfo, ex-cfos, non-ngos, vhf-uhf, non-cnn*)
            for start_i in range(len(tokens)):
                b_right = _letter_initialism_boundaries(
                    h_parts[-1], tokens, start_i, require_end=True
                )
                if b_right is not None:
                    init_bounds.update(b_right)
                    break
        if init_bounds:
            if stress_idx + 1 in init_bounds:
                return 0
            cand_starts = [b for b in init_bounds if cons_start <= b < stress_idx]
            if cand_starts:
                return stress_idx - max(cand_starts)

    # 2. Verified phrasal-verb vowel-initial particle (*pickup, checkout, kickoff, login,
    #    stakeout, linkup, printout*) (C2) & transparent vowel-initial compound heads
    #    (*weekend, stomachache, backache, heartache, headache, bookend, shuteye, flatiron,
    #    eastenders, wheatear*) (P10-H5/P15-M2/P16-M1). Never strand non-rhotic R in coda!
    if stress_tok == "STRESS2" and next_vowel is not None and cons_span[-1] != "R":
        for vheads, vlefts, _uk_vs, eair_vs in _VOWEL_HEAD_COMPOUNDS:
            if next_vowel not in eair_vs:
                continue
            for vh in vheads:
                if word.endswith(vh) and len(word) > len(vh) + 1:
                    vleft = word[: -len(vh)].rstrip("-")
                    if vleft in vlefts and abs(len(vleft) / word_len - rel_pos) <= 0.24:
                        return 0
        for part, expected_vowels in _PARTICLE_EXPECTED_VOWELS.items():
            if (
                next_vowel in expected_vowels
                and word.endswith(part)
                and len(word) > len(part) + 1
            ):
                left = word[: -len(part)]
                boundary = len(left) / word_len
                # Match tolerance (0.24) with inject_s2 so *checkup(s), shakeup, buildup, roundup*
                # never steal coda stops into the particle onset (H2)
                if left in _PHRASAL_LEFT_STEMS and abs(boundary - rel_pos) <= 0.24:
                    return 0

    # 3. Verified W-, R-, L-, Y-initial compound heads (incl. inflections & prefixes:
    #    *uproots, uploaded, outreaches, misleads, courtyard, unyoked, hardwired, untrustworthy*)
    if len(cons_span) >= 2 and _match_w_r_l_y_compound_boundary(
        word, cons_span[-1], rel_pos, max_dist=0.22
    ):
        return 1

    # 3b. Transparent -s/-x & prefixed ex-/trans-/dis-/mis- compound boundary (*excuse, exquisite,
    #     inexpensive, unexplainable, textile, postcard, taxpayer, spacecraft, businessman, expat,
    #     mistranslation, nondisclosure, rediscover, undisclosed, undismayed, unmistakable*)
    #     Keep final /s/ of left morpheme in coda, and apply MOP to the remaining onset after S!
    if len(cons_span) >= 2 and "S" in cons_span[:-1]:
        s_boundary_found = False
        s_candidates: list[tuple[int, str, tuple[str, ...]]] = [(0, word, _S_X_COMPOUND_LEFTS)]
        for outer_pfx in ("un", "non", "re", "mis", "in", "pre"):
            if word.startswith(outer_pfx) and len(word) > len(outer_pfx) + 4:
                s_candidates.append(
                    (len(outer_pfx), word[len(outer_pfx) :], ("trans", "dis", "mis"))
                )
        for pfx_len, sub_word, s_lefts in s_candidates:
            for s_left in s_lefts:
                if sub_word.startswith(s_left) and len(sub_word) > len(s_left) + 1:
                    if s_left == "post" and "T" in cons_span:
                        # 'post' ends in /t/, so only split after /s/ when /t/ elides (*postcard*),
                        # never splitting Latinate *posterior, posterity, postillion* as pos|t
                        continue
                    if s_left == "gas" and sub_word.startswith("gastr"):
                        # Greek gastro- stem (*gastritis, gastronomy*) keeps onset 'stɹ' (P10-H5)
                        continue
                    if s_left == "dis" and sub_word.startswith(_OPAQUE_DIS_PREFIXES):
                        # Opaque Latinate dis+C stems (*display, distinct, disturb, indiscreet,
                        # predispose, redistribute*) keep MOP (P11-H4/P25-M1)
                        continue
                    right = sub_word[len(s_left) :]
                    if right[0] == "s":
                        continue
                    # Distant vowel-following prefix (*dis-establish, trans-ubstantiation*) cannot
                    # supply the S of a later S+C cluster (unless orthographic u/eu -> Y) (P24-L1)
                    if right[0] in "aeiou" and cons_span[-1] != "Y":
                        continue
                    boundary = (pfx_len + len(s_left)) / word_len
                    if abs(boundary - rel_pos) <= 0.22:
                        s_boundary_found = True
                        break
            if s_boundary_found:
                break
        # Also catch medial/prefixed 'x' (/ks/) & 'discount*' boundaries (*inexpensive, textile*)
        if (
            not s_boundary_found
            and word.startswith("discount")
            and abs(3 / word_len - rel_pos) <= 0.22
        ):
            s_boundary_found = True
        if not s_boundary_found and "x" in word:
            for x_idx, ch in enumerate(word):
                if ch == "x" and x_idx + 1 < word_len and word[x_idx + 1] != "s":
                    if word[x_idx + 1] in "aeiou" and cons_span[-1] != "Y":
                        continue
                    boundary = (x_idx + 1) / word_len
                    if abs(boundary - rel_pos) <= 0.22:
                        s_boundary_found = True
                        break
        if s_boundary_found:
            s_idx = cons_span[:-1].index("S")
            after_s = cons_span[s_idx + 1 :]
            if len(after_s) >= 3 and tuple(after_s[-3:]) in _VALID_ONSET_3:
                return 3
            if len(after_s) >= 2 and (
                tuple(after_s[-2:]) in _VALID_ONSET_2 or after_s[-1] == "Y"
            ):
                return 2
            return 1

    # 4. Standard Maximal Onset Principle (allow S+F only in genuine Greek 'sph-' roots) (P26-M1)
    if len(cons_span) >= 3 and tuple(cons_span[-3:]) in _VALID_ONSET_3:
        return 3
    if len(cons_span) >= 2:
        pair = (cons_span[-2], cons_span[-1])
        if pair in _VALID_ONSET_2 or (
            pair == ("S", "F") and _GREEK_SPH_ONSET_RE.search(word) is not None
        ):
            return 2
    return 1


def _reanchor_stress_to_onset(tokens: list[str], word: str) -> list[str]:
    """Move vowel-adjacent STRESS1/STRESS2 left onto syllable onset via compound-aware MOP."""
    vowel_count = sum(1 for t in tokens if t in EAIR_VOWELS)
    syllabic_l_count = _count_syllabic_l_nuclei(tokens)
    total_syllables = vowel_count + syllabic_l_count

    if total_syllables <= 1:
        return [t for t in tokens if t not in {"STRESS1", "STRESS2"}]

    out = list(tokens)

    # Demote multiple primary stresses (e.g. ipa_dict 'auctioneer') so only the last is STRESS1
    p_positions = [i for i, t in enumerate(out) if t == "STRESS1"]
    if len(p_positions) > 1:
        for pos in p_positions[:-1]:
            out[pos] = "STRESS2"

    # Safety fallback if syllabic-L made a 1-vowel word polysyllabic without STRESS1 (P17-H2.3)
    if "STRESS1" not in out:
        s2_positions = [i for i, t in enumerate(out) if t == "STRESS2"]
        if s2_positions:
            s2_pos = s2_positions[-1]
            out[s2_pos] = "STRESS1"
            if s2_pos + 1 < len(out) and out[s2_pos + 1] in _SCHWA_EAIR:
                out[s2_pos + 1] = "STRUT"
        else:
            first_full = next(
                (i for i, t in enumerate(out) if t in EAIR_VOWELS and t not in _SCHWA_EAIR),
                None,
            )
            target_v = (
                first_full
                if first_full is not None
                else next((i for i, t in enumerate(out) if t in EAIR_VOWELS), 0)
            )
            if target_v < len(out) and out[target_v] in _SCHWA_EAIR:
                out[target_v] = "STRUT"
            out.insert(target_v, "STRESS1")

    idx = 0
    while idx < len(out):
        if out[idx] in {"STRESS1", "STRESS2"}:
            stress_tok = out[idx]
            cons_start = idx
            while cons_start > 0 and out[cons_start - 1] in EAIR_CONSONANTS:
                # Never pull stress left across a syllabic-context L (prevents ˈ...l̩) (P17-H2.4)
                if _is_syllabic_l_at(out, cons_start - 1):
                    break
                cons_start -= 1
            cons_span = out[cons_start:idx]
            if not cons_span:
                idx += 1
                continue

            next_v = out[idx + 1] if idx + 1 < len(out) and out[idx + 1] in EAIR_VOWELS else None
            if cons_start == 0:
                onset_len = len(cons_span)
            else:
                onset_len = _max_onset_len_for_word(
                    word, cons_span, stress_tok, cons_start, idx, len(out), next_v, out
                )

            target_pos = idx - onset_len
            # Avoid stranding an implicit t.ʃ/d.ʒ dot to the left of STRESS (P17-H2.4)
            left_surv_idx = [
                j for j in range(cons_start, target_pos) if out[j] not in {"R_CODA", "L_OLD"}
            ]
            for p_i in range(len(left_surv_idx) - 1):
                if (out[left_surv_idx[p_i]], out[left_surv_idx[p_i + 1]]) in {
                    ("T", "SH"),
                    ("D", "ZH"),
                }:
                    target_pos = left_surv_idx[p_i + 1]
                    break
            if target_pos != idx:
                del out[idx]
                out.insert(target_pos, stress_tok)
                # Collapse any remaining onset-internal synthetic T+SH / D+ZH after stress mark
                # so join_ipa_tokens_safely never emits illegal ˈt.ʃV / ˈd.ʒV
                k_fix = target_pos + 1
                while k_fix < idx:
                    if out[k_fix] in {"T", "D"}:
                        nxt_s = k_fix + 1
                        while nxt_s <= idx and out[nxt_s] in {"R_CODA", "L_OLD"}:
                            nxt_s += 1
                        if nxt_s <= idx and (out[k_fix], out[nxt_s]) in {
                            ("T", "SH"),
                            ("D", "ZH"),
                        }:
                            out[k_fix] = "CH" if out[k_fix] == "T" else "JH"
                            del out[nxt_s]
                            idx -= 1
                            continue
                    k_fix += 1
        idx += 1

    dedup: list[str] = []
    for tok in out:
        if tok in {"STRESS1", "STRESS2"} and dedup and dedup[-1] in {"STRESS1", "STRESS2"}:
            continue
        dedup.append(tok)
    return dedup


def _clean_phantom_ipa_dict_suffix_stress(
    word: str, uk_source: str, parsed: list[tuple[str, int]]
) -> list[tuple[str, int]]:
    """Strip phantom secondary stress ``ˌ`` placed on weak derivational/inflectional suffixes.

    Strips ``-ism(s)/-ysm(s)`` and abstract non-vessel ``-ship(s)`` across BOTH ``britfone``
    and ``ipa_dict_en_uk``, and strips ipa-dict-specific phantom ``ˌi``/``ˌɪ`` on ``-y/-ey/-ies``,
    ``-ing(s/ly)``, and weak suffixes ``-ist(s)/-yst(s)/-ive(s/ly/ness)/-in(s)/-ine(s)/-is/-ice(s)/
    -ises/-it(s/ed/ing/er/or/e)/-id(s)/-ed(ly)/-ic(s)/-ryman/-rymen`` (P9-H1/P10-H2).
    """
    if not parsed:
        return parsed
    has_primary = any(s == 1 for _t, s in parsed)
    if not has_primary:
        return parsed
    res = list(parsed)
    # 0a. Repair documented upstream Britfone & ipa_dict_en_uk primary-stress shift and
    #     missing-schwa corruptions (P33-L2/P34-H1)
    if uk_source == "britfone" and word == "linguist" and res == [
        ("l", 0), ("ɪ", 0), ("ŋ", 0), ("g", 0), ("w", 0), ("ɪ", 1), ("s", 0), ("t", 0)
    ]:
        res = [("l", 0), ("ɪ", 1), ("ŋ", 0), ("g", 0), ("w", 0), ("ɪ", 0), ("s", 0), ("t", 0)]
    elif uk_source == "ipa_dict_en_uk":
        _ipa_dict_repairs: dict[
            str, tuple[list[tuple[str, int]], list[tuple[str, int]]]
        ] = {
            "easygoing": (
                [("iː", 0), ("z", 0), ("ɪ", 1), ("ɡ", 0), ("əʊ", 0), ("ɪ", 0), ("ŋ", 0)],
                [("iː", 2), ("z", 0), ("ɪ", 0), ("ɡ", 0), ("əʊ", 1), ("ɪ", 0), ("ŋ", 0)],
            ),
            "innings": (
                [("ɪ", 0), ("n", 0), ("n", 0), ("ɪ", 1), ("ŋ", 0), ("z", 0)],
                [("ɪ", 1), ("n", 0), ("ɪ", 0), ("ŋ", 0), ("z", 0)],
            ),
            "reburying": (
                [("ɹ", 0), ("ɪ", 0), ("b", 0), ("ɹ", 0), ("ɪ", 0), ("ɪ", 1), ("ŋ", 0)],
                [("ɹ", 0), ("iː", 2), ("b", 0), ("ɛ", 1), ("ɹ", 0), ("ɪ", 0), ("ɪ", 0), ("ŋ", 0)],
            ),
            "liven": (
                [("l", 0), ("aɪ", 1), ("v", 0), ("n", 0)],
                [("l", 0), ("aɪ", 1), ("v", 0), ("ə", 0), ("n", 0)],
            ),
            "livened": (
                [("l", 0), ("aɪ", 1), ("v", 0), ("n", 0), ("d", 0)],
                [("l", 0), ("aɪ", 1), ("v", 0), ("ə", 0), ("n", 0), ("d", 0)],
            ),
            "livens": (
                [("l", 0), ("aɪ", 1), ("v", 0), ("n", 0), ("z", 0)],
                [("l", 0), ("aɪ", 1), ("v", 0), ("ə", 0), ("n", 0), ("z", 0)],
            ),
            "achingly": (
                [("ɐ", 0), ("tʃ", 0), ("ɪ", 0), ("ŋ", 0), ("l", 0), ("i", 1)],
                [("eɪ", 1), ("k", 0), ("ɪ", 0), ("ŋ", 0), ("l", 0), ("i", 0)],
            ),
            "revery": (
                [("ɹ", 0), ("ɪ", 0), ("v", 0), ("ə", 0), ("ɹ", 0), ("i", 1)],
                [("ɹ", 0), ("ɛ", 1), ("v", 0), ("ə", 0), ("ɹ", 0), ("i", 0)],
            ),
            "reveries": (
                [("ɹ", 0), ("ɪ", 0), ("v", 0), ("ə", 0), ("ɹ", 0), ("i", 1), ("z", 0)],
                [("ɹ", 0), ("ɛ", 1), ("v", 0), ("ə", 0), ("ɹ", 0), ("i", 0), ("z", 0)],
            ),
            "bindery": (
                [("b", 0), ("aɪ", 0), ("n", 0), ("d", 0), ("ə", 0), ("ɹ", 0), ("i", 1)],
                [("b", 0), ("aɪ", 1), ("n", 0), ("d", 0), ("ə", 0), ("ɹ", 0), ("i", 0)],
            ),
            "chlorosis": (
                [("k", 0), ("l", 0), ("ɔː", 2), ("ɹ", 0), ("əʊ", 0), ("s", 0), ("i", 1), ("z", 0)],
                [("k", 0), ("l", 0), ("ɔː", 0), ("ɹ", 0), ("əʊ", 1), ("s", 0), ("ɪ", 0), ("s", 0)],
            ),
            "commies": (
                [("k", 0), ("ə", 0), ("m", 0), ("ɪ", 1), ("z", 0)],
                [("k", 0), ("ɒ", 1), ("m", 0), ("i", 0), ("z", 0)],
            ),
            "conic": (
                [("k", 0), ("ə", 0), ("n", 0), ("ɪ", 1), ("k", 0)],
                [("k", 0), ("ɒ", 1), ("n", 0), ("ɪ", 0), ("k", 0)],
            ),
            "impious": (
                [("ɪ", 0), ("m", 0), ("p", 0), ("ɪ", 0), ("ə", 1), ("s", 0)],
                [("ɪ", 1), ("m", 0), ("p", 0), ("ɪ", 0), ("ə", 0), ("s", 0)],
            ),
            "innit": (
                [("ɪ", 0), ("n", 0), ("n", 0), ("ɪ", 1), ("t", 0)],
                [("ɪ", 1), ("n", 0), ("ɪ", 0), ("t", 0)],
            ),
            "nonce": (
                [("n", 0), ("ɒ", 2), ("n", 0), ("s", 0), ("iː", 1)],
                [("n", 0), ("ɒ", 1), ("n", 0), ("s", 0)],
            ),
            "ingle": (
                [("ɪ", 0), ("n", 0), ("ɡ", 0), ("l", 0), ("iː", 1)],
                [("ɪ", 1), ("ŋ", 0), ("ɡ", 0), ("ə", 0), ("l", 0)],
            ),
        }
        repair = _ipa_dict_repairs.get(word)
        if repair is not None and res == repair[0]:
            res = list(repair[1])
    p_idx = next((idx for idx, (_t, s) in enumerate(res) if s == 1), 0)

    # 0. Across BOTH Britfone and ipa_dict_en_uk: weak '-ism(s)/-ysm(s)', abstract '-ship(s)',
    #    weak '-ic(s)' (*politics, lunatic, heretic*), and Britfone phantom 'ˌɪ'/'ˌiː' on
    #    *hospital(s), perfect, sundays* (P10-H2/P11-H3)
    for idx in range(p_idx + 1, len(res)):
        tail_toks = tuple(t for t, _s in res[idx + 1 :])
        if word == "sundays" and res[idx] == ("iː", 2) and tail_toks == ("z",):
            res[idx] = ("ɪ", 0)
            continue
        # Strip phantom post-primary 'ˌəʊ(z)' on unstressed trochaic '-o/-os/-oes' nouns
        # (*potato, tomato, tobacco, photo(s), mexico, monaco, calico, portico, cargo...*)
        # so R10 trochaic glottaling & singular/plural stress stay consistent (P18-M1).
        # Preserve genuine monosyllabic hyphenated heads (*cat-ro, back-lo, yes-no, no-go,
        # so-so, say-so, semi-pro, touch-and-go, to-and-fro*) and spelled-out -O initialisms
        # (*ex-cfo, post-ipo, non-ngo, anti-ufo, non-gmo, cat-cto, ufo, kayo*) (P32-M2/P33-L1).
        tail_seg = word.rsplit("-", 1)[-1]
        is_mono_hyphen_o_head = "-" in word and _estimate_part_syllables(tail_seg) <= 1
        if (
            res[idx] in {("əʊ", 2), ("oʊ", 2)}
            and tail_toks in {(), ("z",), ("s",)}
            and word.endswith(("o", "os", "oes"))
            and not word.endswith(("outgo", "outgoes"))
            and not is_mono_hyphen_o_head
            and not _is_uk_o_initialism(tail_seg, res, idx)
        ):
            res[idx] = (res[idx][0], 0)
            continue
        if res[idx] != ("ɪ", 2):
            continue
        if (
            word.endswith(("ism", "isms", "ysm", "ysms"))
            and tail_toks in {("z", "ə", "m"), ("z", "ə", "m", "z")}
        ):
            res[idx] = ("ɪ", 0)
        elif (
            word.endswith(("ship", "ships"))
            and tail_toks in {("p",), ("p", "s")}
            and idx > 0
            and res[idx - 1][0] == "ʃ"
        ):
            ship_left = word[:-5] if word.endswith("ships") else word[:-4]
            if ship_left not in _VESSEL_SHIP_LEFTS:
                res[idx] = ("ɪ", 0)
        elif (
            (
                (word.endswith("ic") and tail_toks == ("k",))
                or (word.endswith("ics") and tail_toks == ("k", "s"))
            )
            and not word.startswith("picnic")
        ) or (
            word in {"hospital", "hospitals"}
            and tail_toks in {("t", "ə", "l"), ("t", "ə", "l", "z")}
        ) or (word == "perfect" and tail_toks == ("k", "t")):
            res[idx] = ("ɪ", 0)

    if uk_source != "ipa_dict_en_uk":
        return res

    # 1. Strip ALL post-primary phantom ˌi in ipa_dict_en_uk: short 'i' (without 'ː') exclusively
    #    transcribes weak HAPPY/hiatus vowels (*cobwebby, remedied, remedying, anemones, facsimile,
    #    sesame, acropolis, calamari, nuclei, slipperier*), never lexical FLEECE (P12-H1)
    for idx in range(p_idx + 1, len(res)):
        if res[idx] == ("i", 2):
            res[idx] = ("i", 0)
    # 1b. Strip phantom ˌuː on unstressed '-tʃˌuːəl'/'-ʒˌuːəl' (-ual) in ipa_dict_en_uk so
    #     R09_smoothing never falsely collapses *spirituals/spiritually/audiovisual/subtextual*
    #     (preserving genuine compounds *evildoers, interviewers, microbrewery*) (P12-H2)
    if "ual" in word:
        for idx in range(p_idx + 1, len(res) - 2):
            if (
                res[idx] == ("uː", 2)
                and idx > 0
                and res[idx - 1][0] in {"tʃ", "ʒ"}
                and res[idx + 1] == ("ə", 0)
                and res[idx + 2][0] == "l"
            ):
                res[idx] = ("uː", 0)
    # 1b2. Strip phantom post-primary ˌəʊ on unstressed '-oing'/'-oid(s)' in ipa_dict_en_uk
    #      (*radioing, cardioid*) so R09_smoothing never collapses them (preserving *-going*)
    #      (P30-L1)
    if (
        (word.endswith("oing") and not word.endswith(("going", "doing")))
        or word.endswith(("oid", "oids"))
    ):
        for idx in range(p_idx + 1, len(res) - 1):
            if res[idx] in {("əʊ", 2), ("oʊ", 2)} and res[idx + 1][0] in {"ɪ", "ə"}:
                res[idx] = (res[idx][0], 0)
    # 1c. Strip phantom ˌiə / ˌɪə on unstressed Latinate/ordinal hiatus suffixes in
    #     ipa_dict_en_uk (*seventieth, hyperthermia, militiaman, equestrianism, memorialised,
    #     parochialism, luxuriant, remediable, heterogeneous, ytterbium, arboreal, cerulean*)
    #     so they lift to UNSTRESSED_IA instead of NEAR (no spurious [ɛː] variants!) (P13-H2)
    hiatus_ia_suffixes = (
        "ieth", "ia", "iaman", "iamen", "ialism", "ialised", "ialises", "ialising",
        "ianism", "ianised", "iant", "iantly", "iable", "eous", "ium", "eal", "ean",
    )
    if word.endswith(hiatus_ia_suffixes):
        for idx in range(p_idx + 1, len(res)):
            if res[idx] in {("iə", 2), ("ɪə", 2)}:
                res[idx] = (res[idx][0], 0)
    # 1d. Strip phantom ˌnɛs(ɪz) on weak '-ness(es)' (9 words: *bounciness, governess,
    #     marchioness*) and neutralize post-primary s + (ˌ)ʌ on weak '-some(s/ly/ness)'
    #     (excluding Greek '-osome(s)') in ipa_dict_en_uk to schwa [ə] (P13-H4/P14-H3)
    some_tails: frozenset[tuple[str, ...]] = frozenset(
        {
            ("m",),
            ("m", "z"),
            ("m", "l", "i"),
            ("m", "l", "ɪ"),
            ("m", "n", "ə", "s"),
        }
    )
    for idx in range(p_idx + 1, len(res)):
        tail_toks = tuple(t for t, _s in res[idx + 1 :])
        if (
            res[idx] == ("ɛ", 2)
            and word.endswith(("ness", "nesses"))
            and idx > 0
            and res[idx - 1][0] == "n"
            and tail_toks in {("s",), ("s", "ɪ", "z")}
        ) or (
            res[idx] in {("ʌ", 0), ("ʌ", 2)}
            and word.endswith(("some", "somes", "somely", "someness"))
            and not word.endswith(("osome", "osomes"))
            and idx > 0
            and res[idx - 1][0] == "s"
            and tail_toks in some_tails
        ):
            res[idx] = ("ə", 0)
    # 2. Word-final ˌɪz on -ies (*embassies, epiphanies, miseries, refineries*) (P10-H2)
    if (
        word.endswith("ies")
        and len(res) >= 2
        and res[-2] == ("ɪ", 2)
        and res[-1][0] == "z"
    ):
        res[-2] = ("ɪ", 0)
    # 3. Phantom ˌɪŋ on -ing / -ings / -ingly participles (*galloping, pedalling, frustratingly*)
    if not _is_lexical_ing_word(word):
        if word.endswith("ing") and len(res) >= 2 and res[-2] == ("ɪ", 2) and res[-1][0] == "ŋ":
            res[-2] = ("ɪ", 0)
        elif (
            word.endswith("ings")
            and len(res) >= 3
            and res[-3] == ("ɪ", 2)
            and res[-2][0] == "ŋ"
            and res[-1][0] == "z"
        ):
            res[-3] = ("ɪ", 0)
        elif (
            word.endswith("ingly")
            and len(res) >= 4
            and res[-4] == ("ɪ", 2)
            and res[-3][0] == "ŋ"
            and res[-2][0] == "l"
            and res[-1][0] in {"i", "ɪ"}
        ):
            res[-4] = ("ɪ", 0)
    # 4. Phantom ˌɪ on weak non-compound suffixes in ipa_dict_en_uk (P9-H1/P10-H2)
    weak_suf_specs: tuple[tuple[str, tuple[tuple[str, ...], ...]], ...] = (
        ("ist", (("s", "t"),)),
        ("ists", (("s", "t", "s"),)),
        ("yst", (("s", "t"),)),
        ("ysts", (("s", "t", "s"),)),
        ("ive", (("v",),)),
        ("ives", (("v", "z"),)),
        ("ively", (("v", "l", "i"), ("v", "l", "ɪ"))),
        ("iveness", (("v", "n", "ə", "s"),)),
        ("in", (("n",),)),
        ("ins", (("n", "z"),)),
        ("ine", (("n",),)),
        ("ines", (("n", "z"),)),
        ("eigns", (("n", "z"),)),
        ("women", (("n",),)),
        ("is", (("s",),)),
        ("ice", (("s",),)),
        ("ices", (("s", "ɪ", "z"),)),
        ("ises", (("s", "ɪ", "z"),)),
        ("iles", (("z",),)),
        ("it", (("t",),)),
        ("its", (("t", "s"),)),
        ("ite", (("t",),)),
        ("ites", (("t", "s"),)),
        ("ket", (("t",),)),
        ("ited", (("t", "ɪ", "d"),)),
        ("itted", (("t", "ɪ", "d"),)),
        ("iting", (("t", "ɪ", "ŋ"),)),
        ("itting", (("t", "ɪ", "ŋ"),)),
        ("iter", (("t", "ɐ"), ("t", "ə"))),
        ("iters", (("t", "ə", "z"),)),
        ("itor", (("t", "ɐ"), ("t", "ə"))),
        ("itors", (("t", "ə", "z"),)),
        ("id", (("d",),)),
        ("ids", (("d", "z"),)),
        ("ed", (("d",),)),
        ("edly", (("d", "l", "i"), ("d", "l", "ɪ"))),
        ("ined", (("n", "d"),)),
        ("ining", (("n", "ɪ", "ŋ"),)),
        ("rick", (("k",),)),
        ("ricks", (("k", "s"),)),
        ("tick", (("k",),)),
        ("ticking", (("k", "ɪ", "ŋ"),)),
        ("ivism", (("v", "ɪ", "z", "ə", "m"),)),
        ("itism", (("t", "ɪ", "z", "ə", "m"),)),
        ("icist", (("s", "ɪ", "s", "t"),)),
        ("icists", (("s", "ɪ", "s", "t", "s"),)),
        ("inist", (("n", "ɪ", "s", "t"),)),
        ("iment", (("m", "ə", "n", "t"),)),
        ("iments", (("m", "ə", "n", "t", "s"),)),
        ("age", (("dʒ",),)),
        ("ege", (("dʒ",),)),
        ("nym", (("m",),)),
        ("nyms", (("m", "z"),)),
        ("inth", (("n", "θ"),)),
        ("inths", (("n", "θ", "s"),)),
        ("isk", (("s", "k"),)),
        ("isks", (("s", "k", "s"),)),
        ("isked", (("s", "k", "t"),)),
        ("ind", (("n", "d"),)),
        ("inds", (("n", "d", "z"),)),
        ("dish", (("ʃ",),)),
        ("dishes", (("ʃ", "ɪ", "z"),)),
        ("dil", (("l",),)),
        ("dils", (("l", "z"),)),
        ("cil", (("l",),)),
        ("cils", (("l", "z"),)),
        ("ik", (("k",),)),
        ("iks", (("k", "s"),)),
        ("yx", (("k", "s"),)),
        ("ict", (("k", "t"),)),
        ("icts", (("k", "t", "s"),)),
        ("itz", (("t", "s"),)),
        ("ryman", (("m", "ə", "n"),)),
        ("rymen", (("m", "ɛ", "n"),)),
        ("circuitous", (("t", "ə", "s"),)),
        ("gobbledygook", (("ɡ", "ʊ", "k"),)),
        ("humiliatingly", (("eɪ", "t", "ɪ", "ŋ", "l", "i"),)),
    )
    for idx in range(p_idx + 1, len(res)):
        if res[idx] != ("ɪ", 2):
            continue
        # Weak -y- seam in *policy* compounds (*policyholder(s), policymakers*) (P12-H3)
        if word.startswith("policy") and idx > 0 and res[idx - 1][0] == "s":
            res[idx] = ("ɪ", 0)
            continue
        tail_toks = tuple(t for t, _s in res[idx + 1 :])
        for suf, expected_tails in weak_suf_specs:
            if not (word.endswith(suf) and tail_toks in expected_tails):
                continue
            # Never strip secondary stress from a standalone hyphenated compound head
            # (*cave-in, move-in, love-in, phone-in, built-in, post-it, deep-dish*) (P31-M1)
            if word.endswith("-" + suf):
                break
            if suf in {"ist", "ists"} and word.endswith(_PHANTOM_IST_COMPOUND_KEEP):
                break
            if suf in {"ive", "ives", "ively"} and word.endswith(_PHANTOM_IVE_COMPOUND_KEEP):
                break
            if (
                suf in {"it", "its"}
                and word.endswith(_PHANTOM_IT_COMPOUND_KEEP)
                and not word.endswith(("rabbit", "rabbits", "whatchamacallit"))
            ):
                break
            if suf in {"iter", "iters"} and word.endswith(("sitter", "sitters")):
                break
            if suf in {"tick", "ticking"} and word.endswith(("stick", "sticking")):
                break
            res[idx] = ("ɪ", 0)
            break
    return res


def _promote_missing_primary_stress(
    word: str, parsed: list[tuple[str, int]], vowel_indices: list[int]
) -> list[tuple[str, int]]:
    """Promote stressless / secondary-only polysyllables BEFORE vowel mapping (C3 & M7).

    Fixes *ninja* (`ˈnɪndʒə` not `ˈnəndʒə`), *inference* (`ˈɪnfɹəns` not `ˈənfɹəns`),
    and *nominee* (`ˌnɑməˈnɪi` not `ˈnɑmənə`).
    """
    if len(vowel_indices) <= 1:
        return parsed
    if any(parsed[i][1] == 1 for i in vowel_indices):
        return parsed

    res = list(parsed)
    # Special case: Britfone -ee words (*nominee*) with missing primary stress -> final -ee
    if word.endswith(("ee", "ees")) and word not in _UNSTRESSED_EE_HAPPY:
        last_v = vowel_indices[-1]
        if res[last_v][0] in {"i", "iː"}:
            res[last_v] = (res[last_v][0], 1)
            return res

    s2_vowels = [i for i in vowel_indices if res[i][1] == 2]
    if s2_vowels:
        target = s2_vowels[-1]
        res[target] = (res[target][0], 1)
        return res

    # Promote first non-schwa vowel (or first vowel if all are schwa like *mhm*)
    non_schwa = [i for i in vowel_indices if res[i][0] not in {"ə", "ɐ"}]
    target = non_schwa[0] if non_schwa else vowel_indices[0]
    res[target] = (res[target][0], 1)
    return res


def lift_word(
    record: RawLexiconRecord,
    tables: CuratedTables,
) -> LiftResult:
    """Deterministically lift a raw aligned UK+CMUdict entry into EA-IR metaphonemes."""
    word = record.word.lower()
    uk = record.uk_tokens
    cmu_vowels = _extract_cmu_vowels(record.cmu_phones)
    ambiguities: list[str] = []
    flags: set[str] = set()

    # Step 1: Parse raw UK tokens into (token, stress_level) pairs
    parsed: list[tuple[str, int]] = []
    pending_stress = 0
    for tok in uk:
        if tok == "ˈ":
            pending_stress = 1
            continue
        if tok == "ˌ":
            pending_stress = 2
            continue
        if tok in {"ː", "ʲ", "̃"}:
            ambiguities.append(f"stray_modifier_dropped:{tok}")
            continue
        if tok in _UK_VOWEL_SET:
            parsed.append((tok, pending_stress))
            pending_stress = 0
        else:
            parsed.append((tok, 0))

    parsed = _clean_phantom_ipa_dict_suffix_stress(word, record.uk_source, parsed)

    vowel_indices = [i for i, (t, _s) in enumerate(parsed) if t in _UK_VOWEL_SET]

    # Handle vowelless clitics/interjections (*'s, 've, sh, shh, psst, hm, mm*) cleanly (P20-H1)
    if not vowel_indices:
        clitic_ir: list[str] = []
        for tok, _s in parsed:
            c_sym = _UK_CONSONANT_MAP.get(tok)
            if c_sym is None:
                raise ValueError(f"Unmapped vowelless consonant {tok!r} in {word!r}")
            # Strict non-rhoticity: vowelless r/ɹ is never prevocalic -> R_CODA
            if c_sym == "R":
                c_sym = "R_CODA"
            clitic_ir.append(c_sym)
        if not any(c not in {"R_CODA", "L_OLD"} for c in clitic_ir):
            raise ValueError(
                f"No surviving segments in vowelless entry {word!r}: {uk!r}"
            )
        clitic_tuple = tuple(clitic_ir)
        ir_errs = validate_eair(clitic_tuple)
        if ir_errs:
            raise RuntimeError(f"Lifter produced invalid vowelless EA-IR for {word!r}: {ir_errs}")
        flags.add("vowelless_interjection")
        ambiguities.append(f"vowelless_entry:{word}")
        return LiftResult(
            word=word,
            ea_ir=clitic_tuple,
            lexical_sets=(),
            ambiguities=tuple(ambiguities),
            source=record.uk_source,
            flags=frozenset(flags),
        )

    # Step 1.5: Ensure every polysyllabic entry has primary stress BEFORE vowel mapping (C3/M7)
    parsed = _promote_missing_primary_stress(word, parsed, vowel_indices)

    is_monosyllabic = len(vowel_indices) == 1
    last_vowel_idx = vowel_indices[-1]
    primary_vowel_idx = next(
        (i for i in vowel_indices if parsed[i][1] == 1),
        vowel_indices[0],
    )
    total_parsed = max(1, len(parsed))
    total_uk_vowels = len(vowel_indices)
    vowel_ord_map = {p_idx: ord_i for ord_i, p_idx in enumerate(vowel_indices)}
    mouth_positions = tuple(
        (i + 0.5) / total_parsed for i, (t, _s) in enumerate(parsed) if t == "aʊ"
    )
    lot_positions = tuple(
        (i + 0.5) / total_parsed for i, (t, _s) in enumerate(parsed) if t in {"ɒ", "ɑ"}
    )

    # Step 2: Map each token to EA-IR with deterministic phonological + orthographic splitting
    ir: list[str] = []
    lex_sets: list[str] = []
    skip_next = False
    added_bare_l_commas = 0

    for i, (tok, stress) in enumerate(parsed):
        if skip_next:
            skip_next = False
            continue

        effective_stressed = stress > 0 or (is_monosyllabic and tok in _UK_VOWEL_SET)
        rel_pos = (i + 0.5) / total_parsed

        # Consonants
        if tok not in _UK_VOWEL_SET:
            c_sym = _UK_CONSONANT_MAP.get(tok)
            if c_sym is None:
                raise ValueError(f"Unmapped UK consonant {tok!r} in {word!r}")
            if tok in {"x", "ɬ"}:
                ambiguities.append(f"foreign_consonant_normalized:{tok}->{c_sym}")

            # C3: Strict non-rhoticity — handle silent Greek 'rh' (*arrhythmia, pyrrhic*),
            # and map non-prevocalic 'r'/'ɹ' (*marquis, murres, justiciar, sclera*) to R_CODA!
            if c_sym == "R":
                nxt_tok = parsed[i + 1][0] if i + 1 < len(parsed) else None
                if nxt_tok == "h" and "rh" in word:
                    # Drop silent Greek 'h' ONLY when 'R' is genuinely prevocalic (P18-H1.1)
                    after_h = parsed[i + 2][0] if i + 2 < len(parsed) else None
                    is_rh_prevoc = (after_h in _UK_VOWEL_SET) or (
                        after_h == "j"
                        and i + 3 < len(parsed)
                        and parsed[i + 3][0] in {"uː", "u", "ʊ", "ʊə", "uə"}
                    )
                    if is_rh_prevoc:
                        ir.append("R")
                        skip_next = True
                        continue
                    c_sym = "R_CODA"
                else:
                    is_prevoc_r = (nxt_tok in _UK_VOWEL_SET) or (
                        nxt_tok == "j"
                        and i + 2 < len(parsed)
                        and parsed[i + 2][0] in {"uː", "u", "ʊ", "ʊə", "uə"}
                    )
                    if not is_prevoc_r:
                        c_sym = "R_CODA"

            if c_sym == "W":
                is_init_w_loss = (
                    i == 0
                    and i + 1 < len(parsed)
                    and parsed[i + 1][0] in {"ʊ", "uː", "u"}
                    and not word.startswith("wolfram")
                    and (
                        _lookup_stem(word, tables.w_loss_initial) is not None
                        or word.startswith(("wood", "wool", "woman", "wolf", "would"))
                    )
                )
                # Unstressed -ward(s) /w/-drop: post-consonantal or after monophthong [ɔː, ə]
                # only (NEVER *greensward*, *rearward*, *skyward*, *wayward*, *seaward*) (M2)
                is_unstr_ward = (
                    i > 0
                    and not word.endswith("sward")
                    and word.endswith(("ward", "wards", "wardly", "wardness"))
                    and i + 1 < len(parsed)
                    and parsed[i + 1][0] in {"ə", "ɐ"}
                    and parsed[i + 1][1] == 0
                    and parsed[i - 1][0]
                    not in {
                        "iː", "eɪ", "aɪ", "ɔɪ", "aʊ", "əʊ", "oʊ",
                        "ɪə", "iə", "ɛə", "eə", "ʊə", "uə", "uː",
                    }
                )
                is_unstr_w_loss = i > 0 and (
                    _lookup_stem(word, tables.w_loss_unstressed) is not None
                    or is_unstr_ward
                )
                if is_init_w_loss or is_unstr_w_loss:
                    c_sym = "W_DROP"

            if (
                c_sym == "L"
                and i > 0
                and parsed[i - 1][0] in {"əʊ", "oʊ"}
                and i + 1 < len(parsed)
                and parsed[i + 1][0] == "d"
                and _matches_l_loss_old(
                    word,
                    i / total_parsed,
                    tables,
                    v_ord=vowel_ord_map.get(i - 1),
                    total_vowels=total_uk_vowels,
                )
            ):
                c_sym = "L_OLD"
            elif (
                c_sym == "L"
                and "-" in word
                and bool(ir)
                and ir[-1] in SYLLABIC_L_PRECEDERS
                and i + 1 < len(parsed)
                and parsed[i + 1][0] in _UK_VOWEL_SET
                and parsed[i + 1][1] in {1, 2}
            ):
                # Bare syllabic 'l' on a hyphenated -Cle left part before a VOWEL-initial right
                # part (*apple-act, people-aid, middle-aged, bottle-opener*) expands to COMMA L so
                # the obstruent + L stays in the left word's syllable. Require right part to be
                # vowel-initial so -Cle + Cl- onsets (*middle-class, double-click, battle-plan,
                # apple-blossom, double-glazed*) are NEVER split with epenthetic [ə] (P33-H4/C1).
                l_rel = (i + 1) / total_parsed
                wlen_l = max(1, len(word))
                for h_i, h_ch in enumerate(word):
                    if (
                        h_ch == "-"
                        and h_i + 1 < wlen_l
                        and word[h_i + 1] in "aeiou"
                        and abs(h_i / wlen_l - l_rel) <= 0.28
                    ):
                        lt = word[:h_i].rsplit("-", 1)[-1]
                        if (
                            len(lt) >= 3
                            and lt.endswith("le")
                            and lt[-3] in _SYLLABIC_OBSTRUENT_LETTERS
                            and lt not in _ISLE_EXCEPTIONS
                        ):
                            ir.append("COMMA")
                            added_bare_l_commas += 1
                            break

            # Unstressed -ing / -ings / -ingly & medial -ing- compounds -> NG_UNSTRESSED (M3/M5)
            # Also require preceding EA-IR vowel to be unstressed WEAK_KIT/COMMA/UNSTRESSED_IA
            # so stressed KIT + NG_UNSTRESSED (*ˌɹɪn*) is impossible while *-ying/-eying/-ieing*
            # (*carrying, copying, studying, worryingly*) get alveolar [ɪən] (P10-H1/P11-H1)
            if (
                c_sym == "NG"
                and not is_monosyllabic
                and not _is_lexical_ing_at(word, parsed, i)
                and i > 0
                and parsed[i - 1][0] in {"ɪ", "ə"}
                and parsed[i - 1][1] == 0
                and bool(ir)
                and ir[-1] in {"WEAK_KIT", "COMMA", "UNSTRESSED_IA"}
            ):
                is_ing = word.endswith("ing") and i == len(parsed) - 1
                is_ings = (
                    word.endswith("ings")
                    and i == len(parsed) - 2
                    and parsed[i + 1][0] == "z"
                )
                is_ingly = (
                    word.endswith("ingly")
                    and i == len(parsed) - 3
                    and parsed[i + 1][0] == "l"
                    and parsed[i + 2][0] in {"i", "ɪ"}
                )
                nxt_after_ng = parsed[i + 1][0] if i + 1 < len(parsed) else ""
                is_hyphen_part_ing = False
                if "-" in word:
                    wlen_ng = max(1, len(word))
                    ng_rel_pos = (i + 1) / max(1, len(parsed))
                    h_off = 0
                    for h_part in word.split("-"):
                        h_end = h_off + len(h_part)
                        if (
                            h_part.endswith("ing")
                            and h_part not in _LEXICAL_ING_HEADS
                            and abs(h_end / wlen_ng - ng_rel_pos) <= 0.25
                        ) or (
                            h_part.endswith("ings")
                            and h_part not in _LEXICAL_ING_HEADS
                            and nxt_after_ng == "z"
                            and abs((h_end - 1) / wlen_ng - ng_rel_pos) <= 0.25
                        ):
                            is_hyphen_part_ing = True
                            break
                        h_off = h_end + 1
                is_medial_ing = any(
                    pat in word
                    for pat in (
                        "ingness", "ingful", "ingless",
                        "ingmen", "ingman", "ingbird", "ingbone",
                    )
                )
                if is_ing or is_ings or is_ingly or is_hyphen_part_ing or is_medial_ing:
                    c_sym = "NG_UNSTRESSED"
            elif (
                c_sym == "NG"
                and not _is_lexical_ing_at(word, parsed, i)
                and word.endswith(("ying", "aing"))
                and i == len(parsed) - 1
                and i > 0
                and parsed[i - 1][0] in {"aɪ", "eɪ"}
            ):
                # Compressed diphthong+ŋ participle variants (*trying* tɹˈaɪŋ, *sambaing*) (M7)
                c_sym = "NG_UNSTRESSED"

            ir.append(c_sym)
            continue

        # Vowel-aligned CMUdict lookup (H2, H8, P9-H2)
        v_ord = vowel_ord_map[i]
        eff_v_ord = v_ord + added_bare_l_commas
        eff_total_vowels = total_uk_vowels + added_bare_l_commas
        cmu_v, cmu_r, cmu_st = _cmu_vowel_at(cmu_vowels, v_ord, total_uk_vowels)

        has_following_cons = any(
            parsed[j][0] not in _UK_VOWEL_SET for j in range(i + 1, len(parsed))
        )
        next_is_vowel = i + 1 < len(parsed) and parsed[i + 1][0] in _UK_VOWEL_SET
        next_cons = (
            _UK_CONSONANT_MAP.get(parsed[i + 1][0], "")
            if i + 1 < len(parsed) and parsed[i + 1][0] not in _UK_VOWEL_SET
            else ""
        )
        prev_cons = (
            _UK_CONSONANT_MAP.get(parsed[i - 1][0], "")
            if i > 0 and parsed[i - 1][0] not in _UK_VOWEL_SET
            else ""
        )
        is_final_v = i == last_vowel_idx
        local_win = _local_window(word, rel_pos)

        # H6/M1: Collapse unstressed ɪ/i + ə/ɐ/ɪ/i AND unstressed iː + ə/ɐ hiatus
        # (*easier, medias, dahlia, brilliance, oriel, vitriol*) into UNSTRESSED_IA [ɪə]
        if (
            not effective_stressed
            and i + 1 < len(parsed)
            and parsed[i + 1][1] == 0
            and (
                (tok in {"ɪ", "i"} and parsed[i + 1][0] in {"ə", "ɐ", "ɪ", "i"})
                or (tok == "iː" and parsed[i + 1][0] in {"ə", "ɐ"})
            )
        ):
            nxt_tok = parsed[i + 1][0]
            nxt_is_final = (i + 1) == last_vowel_idx
            nxt_has_cons = any(
                parsed[j][0] not in _UK_VOWEL_SET for j in range(i + 2, len(parsed))
            )
            ir.append("UNSTRESSED_IA")
            lex_sets.append("UNSTRESSED_IA")
            if (
                nxt_is_final
                and not nxt_has_cons
                and nxt_tok in {"ə", "ɐ"}
                and word.endswith(_R_FINAL_ENDINGS)
            ):
                ir.append("R_CODA")
            skip_next = True
            continue

        # Emit stress marker immediately before vowel (re-anchored to onset in Step 4)
        # Restore missing secondary stress on verified transparent compounds when upstream
        # dictionaries omit 'ˌ': (1) smoothable heads (H3), (2) phrasal-verb particles (H1),
        # (3) verified W/R/L/Y compound heads (H1), and (4) curated lexical -ing nouns (H2).
        emitted_stress = False
        if stress == 1:
            ir.append("STRESS1")
            emitted_stress = True
        else:
            inject_s2 = stress == 2
            # (4) Curated lexical -ing nouns (*earring, bowstring, lapwing, offsprings*) and
            #     word-final or medial hyphenated lexical -ing heads (*x-wing, o-ring, key-ring,
            #     g-string, x-wing-fighter, right-wing-press, cat-ring-tone*) (H2/P31-M1/P32-H2)
            if (
                not inject_s2
                and tok == "ɪ"
                and i + 1 < len(parsed)
                and parsed[i + 1][0] == "ŋ"
                and (i > primary_vowel_idx or ("-" in word and i > 0))
                and _is_lexical_ing_at(word, parsed, i + 1)
            ):
                inject_s2 = True
            if not inject_s2 and i > primary_vowel_idx:
                # (1) Smoothable compound heads (*sunflower, bonfire, taxpayers*) with onset-cons
                #     & non-compound guards (*tangoing, torpedoing, sapphires, satire, allying*)
                if (
                    record.uk_source == "ipa_dict_en_uk"
                    and word not in _NON_SMOOTHABLE_COMPOUNDS
                    and rel_pos >= 0.45
                    and next_is_vowel
                    and parsed[i + 1][0] in {"ə", "ɐ", "ɪ"}
                    and tok in {"eɪ", "aɪ", "aʊ", "ɔɪ", "iː", "uː", "əʊ"}
                ):
                    onset_cons_set: set[str] = set()
                    k_on = i - 1
                    while k_on >= 0 and parsed[k_on][0] not in _UK_VOWEL_SET:
                        mapped_c = _UK_CONSONANT_MAP.get(parsed[k_on][0])
                        if mapped_c:
                            onset_cons_set.add(mapped_c)
                        k_on -= 1
                    for h in _SMOOTHABLE_COMPOUND_HEADS:
                        if word.endswith(h) and len(word) > len(h) + 1:
                            if h.startswith("sh"):
                                exp_c: str | None = "SH"
                            elif h.startswith("th"):
                                exp_c = "TH"
                            elif h.startswith("ch"):
                                exp_c = "K"
                            else:
                                exp_c = _SMOOTHABLE_HEAD_INITIAL_CONS.get(h[0])
                            if exp_c is None or exp_c in onset_cons_set:
                                inject_s2 = True
                                break
                # (2) Phrasal-verb compounds (*backups, checkouts, pickups, setups, meetup*)
                #     Note: Britfone encodes STRUT as 'ɐ', whereas ipa_dict uses 'ɐ' for schwa!
                if not inject_s2 and tok != "ə" and (
                    tok != "ɐ" or record.uk_source == "britfone"
                ):
                    wlen = max(1, len(word))
                    for part, exp_uk_vs in _PARTICLE_EXPECTED_UK_VOWELS.items():
                        if tok in exp_uk_vs and word.endswith(part) and len(word) > len(part) + 1:
                            left = word[: -len(part)].rstrip("-")
                            if (
                                left in _PHRASAL_LEFT_STEMS
                                and abs((len(left) + 0.5) / wlen - rel_pos) <= 0.24
                            ):
                                inject_s2 = True
                                break
                # (2b) Transparent vowel-initial compound heads (*backache, heartache, headache,
                #      toothache, bookend, weekender, shuteye, buckeye, flatiron*) (P16-M1)
                if not inject_s2 and tok not in {"ə", "ɐ"}:
                    wlen = max(1, len(word))
                    for vheads, vlefts, uk_vs, _eair_vs in _VOWEL_HEAD_COMPOUNDS:
                        if tok not in uk_vs:
                            continue
                        for vh in vheads:
                            if word.endswith(vh) and len(word) > len(vh) + 1:
                                vleft = word[: -len(vh)].rstrip("-")
                                if (
                                    vleft in vlefts
                                    and abs((len(vleft) + 1.0) / wlen - rel_pos) <= 0.24
                                ):
                                    inject_s2 = True
                                    break
                        if inject_s2:
                            break
                # (3) Verified W/R/L/Y compound heads (*courtyards, gateways, pipelines,
                #     uploads, checklists, blacklists, shoplift*)
                if (
                    not inject_s2
                    and tok not in {"ə", "ɐ"}
                    and prev_cons in {"W", "R", "L", "Y"}
                    and i >= 2
                    and parsed[i - 2][0] not in _UK_VOWEL_SET
                    and _match_w_r_l_y_compound_boundary(
                        word,
                        prev_cons,
                        (i - 1) / total_parsed,
                        max_dist=0.22,
                        exclude_diminutive_let=True,
                    )
                ):
                    inject_s2 = True
                # (4b) *picnic* inflections (*picnics, picnicked, picnicking, picnickers*) retain
                #      stressed KIT matching Britfone *picnic* [ˈpɪˀkˌnɪˀk] (P16-M3)
                if (
                    not inject_s2
                    and word.startswith("picnic")
                    and tok == "ɪ"
                    and prev_cons == "N"
                    and i + 1 < len(parsed)
                    and parsed[i + 1][0] == "k"
                ):
                    inject_s2 = True
                # (5) Transparent Germanic KIT compound heads (*homesick, blacksmith, goldfish,
                #     footprint, broomstick, cockpit, drawbridge, windmill, outfits, blowfish,
                #     reprint, hammersmith, bandwidth, landfill, goldfinch, schoolchildren*)
                #     where upstream dictionaries omit 'ˌ' (P9-H2/P13-H1)
                if (
                    not inject_s2
                    and tok == "ɪ"
                    and not (
                        word.endswith(_KIT_WEAK_SUFFIX_EXCLUDES)
                        and not word.endswith(_PHANTOM_IST_COMPOUND_KEEP)
                    )
                ):
                    has_cmu_ih2 = cmu_v == "IH" and cmu_st == 2
                    kit_heads = _GERMANIC_KIT_HEADS
                    if word.endswith("women") and len(word) > 5:
                        # Preserve stressed plural stem [ˌwɪmən] on *-swomen* compounds (P11-H5)
                        kit_heads = kit_heads | frozenset({"women"})
                    if kit_heads:
                        wlen = max(1, len(word))
                        kit_onset_cons: set[str] = set()
                        k_on2 = i - 1
                        while k_on2 >= 0 and parsed[k_on2][0] not in _UK_VOWEL_SET:
                            mc = _UK_CONSONANT_MAP.get(parsed[k_on2][0])
                            if mc:
                                kit_onset_cons.add(mc)
                            k_on2 -= 1
                        for khead in kit_heads:
                            if word in _KIT_HEAD_NON_COMPOUND_EXCLUSIONS.get(khead, frozenset()):
                                continue
                            # Verify onset consonant matches khead so 'hip' NEVER matches '-ship'!
                            if khead.startswith("sh"):
                                exp_kc: str | None = "SH"
                            elif khead.startswith("th"):
                                exp_kc = "TH"
                            elif khead.startswith("ch"):
                                exp_kc = "CH"
                            elif khead.startswith("wr"):
                                exp_kc = "R"
                            elif khead.startswith("wh"):
                                exp_kc = "W"
                            elif khead[0] == "k" and khead.startswith("kn"):
                                exp_kc = "N"
                            else:
                                exp_kc = _SMOOTHABLE_HEAD_INITIAL_CONS.get(khead[0])
                            if exp_kc is not None and exp_kc not in kit_onset_cons:
                                continue
                            kforms: list[str] = [
                                khead + ksuf
                                for ksuf in (
                                    "", "s", "es", "ed", "ing", "er", "ers", "ness", "nesses",
                                )
                            ]
                            if (
                                len(khead) >= 3
                                and khead[-1] not in "aeiouywx"
                                and khead[-2] in "aeiou"
                                and khead[-3] not in "aeiou"
                            ):
                                kforms.extend(
                                    khead + khead[-1] + ksuf for ksuf in ("ed", "ing", "er", "ers")
                                )
                            # Short/ambiguous heads without CMU IH2 require a verified compound
                            # left morpheme (blocks *bobbin, rabbit, pulpit, terrapin*) (P14-H2)
                            unambig_or_ih2 = has_cmu_ih2 or khead in _UNAMBIGUOUS_KIT_HEADS
                            for kfull in kforms:
                                if word.endswith(kfull) and len(word) > len(kfull) + 1:
                                    kleft = word[: -len(kfull)].rstrip("-")
                                    if khead == "ship" and kleft not in _VESSEL_SHIP_LEFTS:
                                        continue
                                    if khead == "fish" and word.startswith(
                                        _NON_FISH_F_ISH_PREFIXES
                                    ):
                                        continue
                                    if khead == "fit" and kleft in {
                                        "bene", "pro", "for", "counter", "sur", "com"
                                    }:
                                        continue
                                    left_ok = (
                                        (
                                            _is_valid_compound_left(kleft)
                                            or kleft in _KIT_COMPOUND_EXTRA_LEFTS
                                        )
                                        if unambig_or_ih2
                                        else (
                                            _is_verified_compound_left(kleft)
                                            or kleft in _KIT_COMPOUND_EXTRA_LEFTS
                                        )
                                    )
                                    if left_ok:
                                        # Anchor kcenter on 1st syllable of khead (P15-M1)
                                        kcenter = (len(kleft) + min(len(khead), 4) / 2.0) / wlen
                                        if abs(kcenter - rel_pos) <= 0.24:
                                            inject_s2 = True
                                            break
                            if inject_s2:
                                break
                # (6) Transparent NEAR compound heads (*reindeer, footgear, headgear, wheatear*)
                if (
                    not inject_s2
                    and tok in {"ɪə", "iə"}
                    and word.endswith(("deer", "deers", "gear", "gears", "wheatear", "wheatears"))
                    and rel_pos >= 0.50
                ):
                    inject_s2 = True
            if inject_s2:
                ir.append("STRESS2")
                emitted_stress = True
                effective_stressed = True

        v_sym: str
        add_r_coda = False

        if tok == "ɪ":
            v_sym = "KIT" if effective_stressed else "WEAK_KIT"

        elif tok in {"ɛ", "e"}:
            is_first_vowel = not any(t in EAIR_VOWELS for t in ir)
            hinfo_dr = _hyphen_part_at(word, rel_pos, eff_v_ord, eff_total_vowels)
            dr_part = hinfo_dr[0] if hinfo_dr is not None else ""
            has_dress_raise = (
                _lookup_stem(word, tables.dress_raised) is not None
                or (bool(dr_part) and _lookup_stem(dr_part, tables.dress_raised) is not None)
                or (is_first_vowel and word.startswith("twenty-"))
                or (is_first_vowel and word in {"getaway", "getaways", "getup", "getups"})
                or any(
                    word.startswith(p)
                    and len(word) > len(p) + 2
                    and _lookup_stem(word[len(p) :], tables.dress_raised) is not None
                    for p in ("un", "pre", "re", "be", "mis", "for", "unfor", "al", "a")
                )
            )
            if (
                effective_stressed
                and word != "chester"
                and dr_part != "chester"
                and has_dress_raise
            ):
                v_sym = "DRESS_RAISED"
            else:
                v_sym = "DRESS"

        elif tok in {"æ", "a"}:
            is_first_vowel = not any(t in EAIR_VOWELS for t in ir)
            hinfo_tr = _hyphen_part_at(word, rel_pos, eff_v_ord, eff_total_vowels)
            tr_part = hinfo_tr[0] if hinfo_tr is not None else ""
            has_trap_raise = (
                _lookup_stem(word, tables.trap_raised) is not None
                or (bool(tr_part) and _lookup_stem(tr_part, tables.trap_raised) is not None)
                or (is_first_vowel and word.startswith("carriage"))
                or any(
                    word.startswith(p)
                    and len(word) > len(p) + 2
                    and _lookup_stem(word[len(p) :], tables.trap_raised) is not None
                    for p in ("un", "pre", "re", "be", "mis", "under", "fore")
                )
            )
            if (effective_stressed or word == "foregather") and has_trap_raise:
                v_sym = "TRAP_RAISED"
            else:
                v_sym = "TRAP"

        elif tok == "ʌ":
            v_sym = "STRUT"

        elif tok == "ɐ":
            if record.uk_source == "britfone":
                v_sym = "STRUT"
            elif effective_stressed:
                # C3: Upstream stressed ɐ (*enure*) is NEVER stressed schwa [ˈə]!
                if _LOCAL_CURE_RE.search(local_win) or word.endswith("ure"):
                    v_sym = "CURE"
                    add_r_coda = True
                else:
                    v_sym = "STRUT"
            else:
                is_weak_u_ure = prev_cons == "Y" and (
                    word.endswith(("ure", "ures", "ured", "uring")) or word.startswith("tureen")
                )
                is_r_final = (
                    is_final_v
                    and not has_following_cons
                    and word.endswith(_R_FINAL_ENDINGS)
                    and not (word.endswith("re") and prev_cons == "R")
                )
                if is_weak_u_ure:
                    v_sym = "WEAK_U"
                    if is_r_final:
                        add_r_coda = True
                else:
                    # H1: Only emit LETTER on genuine r-final schwas (NEVER non-rhotic *armada*!)
                    v_sym = "LETTER" if is_r_final else "COMMA"
                    if is_r_final:
                        add_r_coda = True

        elif tok == "ɒ":
            v_sym = _classify_cloth_or_lot(
                word,
                rel_pos,
                effective_stressed,
                next_cons,
                cmu_v,
                v_ord=eff_v_ord,
                total_vowels=eff_total_vowels,
            )

        elif tok == "ʊ":
            prev_seg = next((t for t in reversed(ir) if t not in {"STRESS1", "STRESS2"}), None)
            short_u_hiatus_blocked = prev_seg in _SCHWA_EAIR or (
                next_is_vowel and parsed[i + 1][0] in {"ə", "ɐ", "ɪ", "i"}
            )
            if (
                effective_stressed
                and not short_u_hiatus_blocked
                and _matches_short_u(
                    word, rel_pos, tables, v_ord=eff_v_ord, total_vowels=eff_total_vowels
                )
            ):
                v_sym = "SHORT_U"
            elif prev_seg in _SCHWA_EAIR:
                # Guard against synthetic/hiatus ə + (ˈ)ʊ emitting RP merged GOAT 'əʊ'
                v_sym = "GOOSE"
            elif next_is_vowel and parsed[i + 1][0] in {"ə", "ɐ", "ɪ", "i"}:
                # Checked short /ʊ/ cannot occur in open hiatus before schwa (avoids RP ʊə)
                v_sym = "GOOSE"
            elif not effective_stressed and next_is_vowel:
                v_sym = "GOOSE"
            elif not effective_stressed and prev_cons == "Y":
                v_sym = "WEAK_U"
            else:
                v_sym = "FOOT"

        elif tok == "ə":
            if stress > 0:
                # C3: Upstream stressed ˈə (*adversity, ahem, mhm, impious*) -> NURSE or STRUT
                if (
                    cmu_r
                    or any(pat in local_win for pat in ("er", "ir", "ur", "ear"))
                ) and next_cons != "R":
                    v_sym = _classify_nurse(
                        word,
                        rel_pos,
                        has_following_cons,
                        tables,
                        ambiguities,
                        v_ord=eff_v_ord,
                        total_vowels=eff_total_vowels,
                    )
                    add_r_coda = True
                else:
                    v_sym = "STRUT"
            else:
                is_weak_u_ure = (
                    prev_cons == "Y"
                    and (
                        word.endswith(("ure", "ures", "ured", "uring"))
                        or word.startswith("tureen")
                    )
                )
                is_r_final = (
                    is_final_v
                    and not has_following_cons
                    and word.endswith(_R_FINAL_ENDINGS)
                    and not (word.endswith("re") and prev_cons == "R")
                )
                if is_weak_u_ure:
                    v_sym = "WEAK_U"
                    if is_r_final:
                        add_r_coda = True
                else:
                    v_sym = "LETTER" if is_r_final else "COMMA"
                    if is_r_final:
                        add_r_coda = True

        elif tok == "i":
            is_unstressed_ee = word in _UNSTRESSED_EE_HAPPY or (
                "-" in word and word.rsplit("-", 1)[-1] in _UNSTRESSED_EE_HAPPY
            )
            if (
                is_final_v
                and (
                    (word.endswith(("ee", "ees")) and not is_unstressed_ee)
                    or word.endswith("-be")
                )
            ):
                # M7/H6: Unstressed -ee (*employee, nominee, goatee, refugee*) & *-be* -> FLEECE
                v_sym = "FLEECE"
            elif is_final_v and not has_following_cons and not effective_stressed:
                v_sym = "HAPPY"
            elif effective_stressed:
                v_sym = "FLEECE"
            else:
                v_sym = "WEAK_KIT"

        elif tok == "iː":
            # H6/C2/M1/P30-L2: Prevent upstream RP HAPPY-tensed unstressed iː (*toffees, obituaries,
            # yeses, twenty-five, copyright*, ladyboy, volleyball, sub-committee, iced-coffee*)
            # from leaking FLEECE [ɪi], WITHOUT destroying lexical FLEECE in *-es* nouns!
            is_unstressed_ee_long = word in _UNSTRESSED_EE_HAPPY or (
                "-" in word and word.rsplit("-", 1)[-1] in _UNSTRESSED_EE_HAPPY
            )
            is_happy_tensed_leak = not effective_stressed and (
                is_unstressed_ee_long
                or word == "yeses"
                or (is_final_v and word.endswith("y") and not word.endswith("key"))
                or (
                    is_final_v
                    and not has_following_cons
                    and word.endswith("i")
                    and not word.endswith("ski")
                )
                or (
                    is_final_v
                    and has_following_cons
                    and word.endswith("is")
                    and not word.endswith("skis")
                )
                or (
                    is_final_v
                    and word.endswith("ies")
                    and word
                    not in {
                        "series", "species", "facies", "caries", "rabies",
                        "scabies", "congeries", "miniseries",
                    }
                )
                or (
                    not is_final_v
                    and (
                        "y-" in word
                        or (
                            record.uk_source == "britfone"
                            and word.startswith(("copy", "lady", "volley", "poly"))
                        )
                    )
                )
            )
            if is_happy_tensed_leak:
                v_sym = "HAPPY" if (is_final_v and not has_following_cons) else "WEAK_KIT"
            else:
                v_sym = "FLEECE"

        elif tok in {"uː", "u"}:
            prev_seg = next((t for t in reversed(ir) if t not in {"STRESS1", "STRESS2"}), None)
            short_u_hiatus_blocked = prev_seg in _SCHWA_EAIR or (
                next_is_vowel and parsed[i + 1][0] in {"ə", "ɐ", "ɪ", "i"}
            )
            is_short_u = (
                (effective_stressed or rel_pos >= 0.40)
                and not short_u_hiatus_blocked
                and _matches_short_u(
                    word, rel_pos, tables, v_ord=eff_v_ord, total_vowels=eff_total_vowels
                )
            )
            v_sym = "SHORT_U" if is_short_u else "GOOSE"

        elif tok == "ɑː":
            if cmu_r and next_cons != "R":
                v_sym = "START"
                add_r_coda = True
            elif cmu_v == "AE":
                v_sym = "BATH"
            elif (
                (cmu_v is None and "ar" in local_win)
                or (
                    is_final_v
                    and not has_following_cons
                    and word.endswith(("oir", "oire", "ar", "rr"))
                )
            ) and next_cons != "R":
                v_sym = "START"
                add_r_coda = True
            else:
                v_sym = "PALM"

        elif tok in {"ɔː", "ɔ"}:
            is_cure_thought = word in _CURE_THOUGHT_WORDS or (
                rel_pos >= 0.45 and word.endswith(_CURE_THOUGHT_SUFFIXES)
            )
            # C1: Recover modern-RP CURE->THOUGHT merger back to Traditional East Anglian
            # CURE [ɜː] across ALL post-yod, post-palatal, and post-liquid stems
            # (*sure, ensure, insure, lure, mature, jury, plural, rural, gourmet, couture...*)!
            # Run regex on full `word` (never sliced local_win!) + require CMU != AO + proximity
            # so *aurora, inaugurated, purported, churchwarden, rapporteur* stay [ɔː].
            cure_max_dist = 0.28 if prev_cons == "Y" else 0.24
            has_aligned_ur = bool(prev_cons) and cmu_v != "AO" and any(
                is_monosyllabic
                or abs((m.start() + m.end()) / (2.0 * len(word)) - rel_pos) <= cure_max_dist
                for m in _CURE_FROM_THOUGHT_RE.finditer(word)
            )
            has_aligned_fluor = bool(prev_cons) and any(
                abs((m.start() + m.end()) / (2.0 * len(word)) - rel_pos) <= cure_max_dist
                for m in _FLUOR_CURE_RE.finditer(word)
            )
            is_cure_from_rp = not is_cure_thought and (
                (cmu_v == "UH" and cmu_r) or has_aligned_ur or has_aligned_fluor
            )
            if is_cure_from_rp:
                v_sym = "CURE"
                add_r_coda = True
            elif is_cure_thought:
                v_sym = "CURE_THOUGHT"
                add_r_coda = True
            elif (
                cmu_r
                or (
                    is_final_v
                    and not has_following_cons
                    and word.endswith(
                        ("saur", "aur", "ur", "ure", "or", "ore", "oar", "oor", "our", "er")
                    )
                )
                or (
                    cmu_v is None
                    and any(p in local_win for p in ("or", "oar", "oor", "our", "war", "quar"))
                )
            ):
                v_sym = "NORTH"
                add_r_coda = True
            else:
                v_sym = "THOUGHT"

        elif tok == "ɜː":
            # C2: Checked 7th short vowel [ɐ] is strictly CLOSED-SYLLABLE stressed-only
            # (NEVER before intervocalic /r/ like *whirring, furriness, stirringly, pleura*!)
            has_r_evidence = cmu_r or "r" in local_win or "r" in word
            if effective_stressed:
                if next_cons == "R":
                    v_sym = "NURSE_OPEN"
                else:
                    v_sym = _classify_nurse(
                        word,
                        rel_pos,
                        has_following_cons,
                        tables,
                        ambiguities,
                        v_ord=eff_v_ord,
                        total_vowels=eff_total_vowels,
                    )
                if has_r_evidence:
                    add_r_coda = True
            elif next_cons == "R":
                v_sym = "COMMA"
            else:
                # M4: Classify post-primary closed-syllable NURSE (*upsurge, windsurf, suburb,
                # nocturne, falkirk, bratwurst, knockwurst*) via _classify_nurse instead of
                # dumping everything outside the 39-root table into NURSE_OPEN [ɜː]!
                is_post_primary_chk = (
                    i > primary_vowel_idx
                    and has_following_cons
                    and word not in {"yogurt", "yogurts"}
                    and (
                        _match_positional_root(
                            word,
                            rel_pos,
                            tables.nurse_checked_include,
                            max_dist=0.28,
                            require_left_vowel=True,
                        )
                        is not None
                        or _classify_nurse(
                            word,
                            rel_pos,
                            has_following_cons,
                            tables,
                            ambiguities,
                            v_ord=v_ord,
                            total_vowels=total_uk_vowels,
                        )
                        == "NURSE_CHK"
                    )
                )
                if is_post_primary_chk:
                    ir.append("STRESS2")
                    v_sym = "NURSE_CHK"
                    if has_r_evidence:
                        add_r_coda = True
                elif i < primary_vowel_idx:
                    v_sym = "COMMA"
                else:
                    v_sym = "NURSE_OPEN"
                    if has_r_evidence:
                        add_r_coda = True

        elif tok == "eɪ":
            v_sym = _classify_face(word, rel_pos, is_monosyllabic, next_cons, tables, ambiguities)

        elif tok in {"əʊ", "oʊ"}:
            prev_seg = next((t for t in reversed(ir) if t not in {"STRESS1", "STRESS2"}), None)
            short_u_hiatus_blocked = prev_seg in _SCHWA_EAIR or (
                next_is_vowel and parsed[i + 1][0] in {"ə", "ɐ", "ɪ", "i"}
            )
            before_l_d = (
                i + 2 < len(parsed)
                and parsed[i + 1][0] == "l"
                and parsed[i + 2][0] == "d"
            )
            v_sym = _classify_goat(
                word,
                rel_pos,
                effective_stressed,
                is_monosyllabic,
                stress,
                next_is_vowel,
                next_cons,
                before_l_d,
                mouth_positions,
                lot_positions,
                tables,
                ambiguities,
                allow_short_u=not short_u_hiatus_blocked,
                v_ord=eff_v_ord,
                total_vowels=eff_total_vowels,
            )
            # Drop Britfone phantom secondary stress on unstressed -ow (*borrow, borrowing*)
            if (
                emitted_stress
                and ir
                and ir[-1] == "STRESS2"
                and (
                    v_sym == "COMMA"
                    or (
                        next_is_vowel
                        and _matches_unstressed_ow_stem(word, rel_pos, allow_hiatus_suffix=True)
                    )
                )
            ):
                ir.pop()

        elif tok == "aɪ":
            v_sym = "PRICE"

        elif tok == "ɔɪ":
            v_sym = "CHOICE"
            if is_final_v and not has_following_cons and word.endswith("oir"):
                add_r_coda = True

        elif tok == "aʊ":
            v_sym = "MOUTH"

        elif tok in {"ɪə", "iə"}:
            # French loan *mien* (/miːn/) is mis-transcribed as 'iə' in ipa_dict_en_uk (P26-M2)
            if word == "mien":
                v_sym = "FLEECE"
            else:
                # M4/P10-M2: Transparent NEAR compounds (*ionosphere, magnetosphere, reindeer,
                # footgear, headgear, shakespeare, greybeard, wheatear, cashmere, hereafter,
                # hereto, herewith*) stay NEAR so late19 emits [ɛː] variant
                is_near_compound = (
                    rel_pos >= 0.45
                    and word.endswith(
                        (
                            "sphere", "spheres", "deer", "deers", "gear", "gears",
                            "speare", "speares", "beard", "beards", "wheatear", "wheatears",
                            "cashmere", "cashmeres",
                        )
                    )
                ) or (word.startswith("here") and rel_pos < 0.45 and len(word) > 4)
                # Non-NEAR Greek/Romance/German/Latinate hiatus (*geo-, pian-, -ianis-, vehem-,
                # leot-, leonine, peon-, -iano, pimient-, iamb-, wien-, ripieno, indium,
                # christiana/christiania*, learned -ean(s)/-oea(s)/-aea(s)/final -ia(s),
                # *chorea, barathea, trachea, urea, spirea, colosseum*) never merges to [ɛː]
                # (P17-M3/P18-M2/P21-M2/P26-M2)
                is_non_near_hiatus = (
                    (word.startswith("geo") and not word.startswith("georg"))
                    or word.startswith(
                        ("pian", "vehem", "leot", "peon", "pimient", "iamb", "wien")
                    )
                    or word in {
                        "leonine", "ripieno", "indium", "christiania",
                        "chorea", "barathea", "trachea", "urea", "spirea", "colosseum",
                    }
                    or word.endswith(
                        (
                            "iano", "ianos", "ean", "eans",
                            "oea", "oeas", "oeal", "oeals", "aea", "aeas",
                            "iatry", "iatries",
                        )
                    )
                    or (is_final_v and word.endswith(("ia", "ias")))
                    or "ianis" in word
                    or "ianiz" in word
                )
                if (effective_stressed or is_near_compound) and not is_non_near_hiatus:
                    v_sym = "NEAR"
                    has_local_r = (
                        cmu_r
                        or is_near_compound
                        or (
                            is_final_v
                            and not has_following_cons
                            and bool(cmu_vowels)
                            and cmu_vowels[-1][1]
                            and word.endswith(_R_FINAL_ENDINGS)
                        )
                        or (
                            cmu_v is None
                            and "r" in local_win
                            and not (is_final_v and word.endswith(("ea", "ia")))
                        )
                    )
                    if has_local_r:
                        add_r_coda = True
                else:
                    v_sym = "UNSTRESSED_IA"
                    # M5/M6: R-final UNSTRESSED_IA (*barrier, carrier, courier, foliar,
                    # overfamiliar*)
                    if (
                        is_final_v
                        and not has_following_cons
                        and (cmu_r or word.endswith(_UNSTRESSED_IA_R_ENDINGS))
                    ):
                        add_r_coda = True

        elif tok in {"ɛə", "eə", "ɛː"}:
            v_sym = "SQUARE"
            if (
                cmu_r
                or (
                    is_final_v
                    and not has_following_cons
                    and (
                        (bool(cmu_vowels) and cmu_vowels[-1][1] and word.endswith(_R_FINAL_ENDINGS))
                        or word.endswith(("are", "air", "ear", "ere", "eir", "ar", "er", "or"))
                    )
                )
                or (cmu_v is None and "r" in local_win)
            ):
                add_r_coda = True

        elif tok in {"ʊə", "uə"}:
            is_cure_thought = word in _CURE_THOUGHT_WORDS or (
                rel_pos >= 0.45 and word.endswith(_CURE_THOUGHT_SUFFIXES)
            )
            if is_cure_thought:
                v_sym = "CURE_THOUGHT"
                add_r_coda = True
            elif not effective_stressed:
                if _LOCAL_CURE_RE.search(local_win):
                    v_sym = "CURE"
                    if cmu_r or "r" in local_win:
                        add_r_coda = True
                else:
                    # M6: Preserve LETTER + R_CODA on final -ar/-er (*jaguar*)
                    is_r_fin = (
                        is_final_v and not has_following_cons and word.endswith(_R_FINAL_ENDINGS)
                    )
                    tail_sym = "LETTER" if is_r_fin else "COMMA"
                    ir.append("GOOSE")
                    ir.append(tail_sym)
                    lex_sets.append("GOOSE")
                    lex_sets.append(tail_sym)
                    if is_r_fin:
                        ir.append("R_CODA")
                    continue
            elif _LOCAL_EWAR_HIATUS_RE.search(local_win):
                # M1: *steward, stewart, brewery* are GOOSE+LETTER hiatus (NOT CURE [ɜː]!)
                ir.append("GOOSE")
                ir.append("LETTER")
                lex_sets.append("GOOSE")
                lex_sets.append("LETTER")
                if next_cons != "R":
                    ir.append("R_CODA")
                continue
            elif (
                _LOCAL_HIATUS_U_RE.search(local_win)
                and not _LOCAL_CURE_RE.search(local_win)
                and not cmu_r
            ):
                ir.append("GOOSE")
                ir.append("COMMA")
                lex_sets.append("GOOSE")
                lex_sets.append("COMMA")
                continue
            else:
                v_sym = "CURE"
                if cmu_r or "r" in local_win:
                    add_r_coda = True

        elif tok == "æː":
            v_sym = "TRAP"
            ambiguities.append(f"rare_vowel_normalized:{tok}->TRAP")

        elif tok == "ɑ":
            v_sym = "LOT"

        elif tok in {"ɑ̃", "ɔ̃", "ɛ̃", "æ̃", "œ̃"}:
            nasal_map = {"ɑ̃": "LOT", "ɔ̃": "LOT", "ɛ̃": "TRAP", "æ̃": "TRAP", "œ̃": "STRUT"}
            v_sym = nasal_map[tok]
            ambiguities.append(f"french_nasal_normalized:{tok}->{v_sym}+N")
            ir.append(v_sym)
            ir.append("N")
            lex_sets.append(v_sym)
            continue

        else:
            raise ValueError(f"Unmapped UK vowel {tok!r} in {word!r}")

        ir.append(v_sym)
        lex_sets.append(v_sym)
        if add_r_coda and next_cons != "R":
            ir.append("R_CODA")

    # Step 2.5: Prevent any residual adjacent schwa-realizing EA-IR symbols (H6/P19-H3)
    # and prevent checked /ʊ/ (FOOT/SHORT_U) adjacent to any schwa (RP ʊə / əʊ) (P17-H2.1/P19-H3),
    # peeking past doomed non-rhotic R_CODA / L_OLD!
    dedup_ir: list[str] = []
    for tok in ir:
        if tok in _SCHWA_EAIR:
            prev_s_idx = next(
                (
                    j
                    for j in range(len(dedup_ir) - 1, -1, -1)
                    if dedup_ir[j] not in {"R_CODA", "L_OLD"}
                ),
                None,
            )
            if prev_s_idx is not None and dedup_ir[prev_s_idx] in _SCHWA_EAIR:
                if tok == "LETTER":
                    dedup_ir[prev_s_idx] = "LETTER"
                continue
        dedup_ir.append(tok)
    for k, tok in enumerate(dedup_ir):
        if tok in {"FOOT", "SHORT_U"}:
            prev_t = next(
                (
                    t
                    for t in reversed(dedup_ir[:k])
                    if t not in {"STRESS1", "STRESS2", "R_CODA", "L_OLD"}
                ),
                None,
            )
            nxt_t = next(
                (
                    t
                    for t in dedup_ir[k + 1 :]
                    if t not in {"STRESS1", "STRESS2", "R_CODA", "L_OLD"}
                ),
                None,
            )
            if prev_t in _SCHWA_EAIR or nxt_t in _SCHWA_EAIR:
                dedup_ir[k] = "GOOSE"
    ir = dedup_ir

    # Step 3: Collapse word-final post-stop COMMA + L on orthographic -le/-les words
    if (
        len(ir) >= 3
        and word.endswith(("le", "les"))
        and not word.endswith(("ful", "fully"))
    ):
        if ir[-2:] == ["COMMA", "L"] and ir[-3] in _STOP_CONSONANTS:
            del ir[-2]
        elif (
            len(ir) >= 4
            and ir[-3:] == ["COMMA", "L", "Z"]
            and ir[-4] in _STOP_CONSONANTS
        ):
            del ir[-3]

    # Step 4: Re-anchor stress markers from pre-vowel to syllable onset via compound-aware MOP
    anchored = tuple(_reanchor_stress_to_onset(ir, word))

    errs = validate_eair(anchored)
    if errs:
        raise RuntimeError(f"Lifter produced invalid EA-IR for {word!r}: {errs}")

    return LiftResult(
        word=word,
        ea_ir=anchored,
        # Derive lexical_sets from final anchored EA-IR after Step 2.5 / Step 3 rewrites (P22-L2)
        lexical_sets=tuple(dict.fromkeys(t for t in anchored if t in EAIR_VOWELS)),
        ambiguities=tuple(dict.fromkeys(ambiguities)),
        source=record.uk_source,
        flags=frozenset(flags),
    )


def lift_all_variants(
    record: RawLexiconRecord,
    tables: CuratedTables,
) -> tuple[LiftResult, ...]:
    """Lift primary plus all distinct UK pronunciation variants (e.g., homographs *bass, read*).

    Filters out H-dropped weak-form alternates (e.g. Britfone *him* ``ɪm``) so Traditional
    East Anglian remains strictly /h/-retentive across both primary and variant entries (L3).
    """
    primary = lift_word(record, tables)
    results: list[LiftResult] = [primary]
    seen_ir: set[tuple[str, ...]] = {primary.ea_ir}
    word_lower = record.word.lower()
    primary_has_init_h = bool(
        primary.ea_ir
        and (
            primary.ea_ir[0] == "H"
            or (
                len(primary.ea_ir) >= 2
                and primary.ea_ir[0] in {"STRESS1", "STRESS2"}
                and primary.ea_ir[1] == "H"
            )
        )
    )

    for alt_toks in record.uk_all_prons:
        if alt_toks == record.uk_tokens:
            continue
        alt_rec = RawLexiconRecord(
            word=record.word,
            uk_source=record.uk_source,
            uk_tokens=alt_toks,
            uk_all_prons=record.uk_all_prons,
            cmu_phones=record.cmu_phones,
        )
        alt_lifted = lift_word(alt_rec, tables)
        # L3: Never leak an H-dropped weak form when primary retains initial /h/ (*him* 'ɪm')
        if primary_has_init_h and word_lower.startswith("h"):
            alt_has_init_h = bool(
                alt_lifted.ea_ir
                and (
                    alt_lifted.ea_ir[0] == "H"
                    or (
                        len(alt_lifted.ea_ir) >= 2
                        and alt_lifted.ea_ir[0] in {"STRESS1", "STRESS2"}
                        and alt_lifted.ea_ir[1] == "H"
                    )
                )
            )
            if not alt_has_init_h:
                continue
        if alt_lifted.ea_ir not in seen_ir:
            seen_ir.add(alt_lifted.ea_ir)
            results.append(alt_lifted)
    return tuple(results)
