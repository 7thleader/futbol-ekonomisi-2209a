"""Pure-stdlib Turkish/European text normalization, club canonicalization, and parsers."""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from src.data.config import (
    FC25_POS_TO_CANONICAL_SUB,
    TM_POS_TO_GROUP,
    TM_SUB_POS_TO_CANONICAL,
)

# Explicit pre-NFKD transliteration for characters that NFKD does not decompose to ASCII
CHAR_TRANSLATION_TABLE: dict[int, str] = str.maketrans(
    {
        "İ": "i",
        "I": "i",
        "ı": "i",
        "Ş": "s",
        "ş": "s",
        "Ğ": "g",
        "ğ": "g",
        "Ç": "c",
        "ç": "c",
        "Ö": "o",
        "ö": "o",
        "Ü": "u",
        "ü": "u",
        "Ø": "o",
        "ø": "o",
        "Æ": "ae",
        "æ": "ae",
        "Œ": "oe",
        "œ": "oe",
        "ß": "ss",
        "Ł": "l",
        "ł": "l",
        "Đ": "d",
        "đ": "d",
        "Ð": "d",
        "ð": "d",
        "Þ": "th",
        "þ": "th",
        "Ħ": "h",
        "ħ": "h",
        "Ŋ": "n",
        "ŋ": "n",
    }
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_HEIGHT_CM_RE = re.compile(r"(\d{3})\s*cm", re.IGNORECASE)
_WEIGHT_KG_RE = re.compile(r"(\d{2,3})\s*kg", re.IGNORECASE)

# Sporting & legal affixes stripped during club canonicalization
_CLUB_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "fc",
        "cf",
        "sc",
        "ac",
        "as",
        "ss",
        "ssc",
        "us",
        "uc",
        "sv",
        "vfb",
        "vfl",
        "sk",
        "jk",
        "fk",
        "rc",
        "rcd",
        "ud",
        "cd",
        "sd",
        "ca",
        "ogc",
        "osc",
        "aj",
        "rb",
        "tsg",
        "fsv",
        "bsc",
        "tsv",
        "afc",
        "cfc",
        "spor",
        "kulubu",
        "jimnastik",
        "futbol",
        "dernegi",
        "calcio",
        "bc",
        "de",
        "del",
        "la",
        "le",
        "les",
        "los",
        "st",
        "sco",
        "hsc",
        "acf",
        "fussballclub",
        "football",
        "club",
        "associazione",
        "sportiva",
        "societa",
        "1",
        "04",
        "05",
        "07",
        "1846",
        "1848",
        "1899",
        "1907",
        "1909",
        "1913",
        "1922",
        "1967",
        "a",
        "p",
        "s",
    }
)

# Curated club canonicalization map for Big-5 & Trendyol Süper Lig variations across TM/FC25/FBref
CLUB_ALIAS_MAP: dict[str, str] = {
    # Premier League
    "man utd": "manchester united",
    "man united": "manchester united",
    "manchester utd": "manchester united",
    "man city": "manchester city",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "wolves": "wolverhampton wanderers",
    "wolverhampton": "wolverhampton wanderers",
    "brighton": "brighton hove albion",
    "brighton and hove albion": "brighton hove albion",
    "west ham": "west ham united",
    "newcastle": "newcastle united",
    "newcastle utd": "newcastle united",
    "nottm forest": "nottingham forest",
    "nott m forest": "nottingham forest",
    "nott ham forest": "nottingham forest",
    "leicester": "leicester city",
    "ipswich": "ipswich town",
    "afc bournemouth": "bournemouth",
    # La Liga
    "atletico madrid": "atletico madrid",
    "atletico de madrid": "atletico madrid",
    "club atletico madrid": "atletico madrid",
    "athletic club": "athletic bilbao",
    "athletic club bilbao": "athletic bilbao",
    "betis": "real betis",
    "real betis balompie": "real betis",
    "celta": "celta vigo",
    "celta vigo": "celta vigo",
    "celta de vigo": "celta vigo",
    "espanyol": "espanyol barcelona",
    "rcd espanyol": "espanyol barcelona",
    "alaves": "deportivo alaves",
    "d alaves": "deportivo alaves",
    "valladolid": "real valladolid",
    "r valladolid": "real valladolid",
    "leganes": "leganes",
    "rayo vallecano": "rayo vallecano",
    "real sociedad": "real sociedad",
    "las palmas": "las palmas",
    # Bundesliga
    "bayern munich": "bayern munich",
    "bayern munchen": "bayern munich",
    "fc bayern munchen": "bayern munich",
    "dortmund": "borussia dortmund",
    "gladbach": "borussia monchengladbach",
    "m gladbach": "borussia monchengladbach",
    "borussia m gladbach": "borussia monchengladbach",
    "leverkusen": "bayer leverkusen",
    "bayer 04 leverkusen": "bayer leverkusen",
    "leipzig": "leipzig",
    "rb leipzig": "leipzig",
    "rasenballsport leipzig": "leipzig",
    "ein frankfurt": "eintracht frankfurt",
    "eint frankfurt": "eintracht frankfurt",
    "frankfurt": "eintracht frankfurt",
    "mainz": "mainz",
    "mainz 05": "mainz",
    "stuttgart": "stuttgart",
    "freiburg": "freiburg",
    "wolfsburg": "wolfsburg",
    "augsburg": "augsburg",
    "hoffenheim": "hoffenheim",
    "heidenheim": "heidenheim",
    "bochum": "bochum",
    "werder bremen": "werder bremen",
    "union berlin": "union berlin",
    "st pauli": "pauli",
    "sankt pauli": "pauli",
    "holstein kiel": "holstein kiel",
    # Serie A (including EA FC 25 unlicensed club aliases!)
    "inter": "internazionale",
    "inter milan": "internazionale",
    "internazionale milano": "internazionale",
    "lombardia": "internazionale",
    "lombardia fc": "internazionale",
    "milan": "milan",
    "ac milan": "milan",
    "milano": "milan",
    "milano fc": "milan",
    "bergamo": "atalanta",
    "bergamo calcio": "atalanta",
    "atalanta": "atalanta",
    "latium": "lazio",
    "lazio": "lazio",
    "roma": "roma",
    "napoli": "napoli",
    "juventus": "juventus",
    "fiorentina": "fiorentina",
    "bologna": "bologna",
    "torino": "torino",
    "udinese": "udinese",
    "hellas verona": "verona",
    "verona": "verona",
    "genoa": "genoa",
    "cagliari": "cagliari",
    "empoli": "empoli",
    "lecce": "lecce",
    "monza": "monza",
    "parma": "parma",
    "como": "como",
    "venezia": "venezia",
    # Ligue 1 (including EA FC 25 OM/OL abbreviations!)
    "paris sg": "paris saint germain",
    "psg": "paris saint germain",
    "paris s g": "paris saint germain",
    "om": "olympique marseille",
    "marseille": "olympique marseille",
    "olympique de marseille": "olympique marseille",
    "ol": "olympique lyon",
    "lyon": "olympique lyon",
    "olympique lyonnais": "olympique lyon",
    "monaco": "monaco",
    "lille": "lille",
    "losc lille": "lille",
    "nice": "nice",
    "lens": "lens",
    "rennes": "stade rennais",
    "stade rennais": "stade rennais",
    "brest": "stade brestois",
    "stade brestois 29": "stade brestois",
    "reims": "stade reims",
    "stade de reims": "stade reims",
    "strasbourg": "strasbourg",
    "rc strasbourg alsace": "strasbourg",
    "toulouse": "toulouse",
    "nantes": "nantes",
    "montpellier": "montpellier",
    "auxerre": "auxerre",
    "angers": "angers",
    "le havre": "havre",
    "saint etienne": "saint etienne",
    "st etienne": "saint etienne",
    # Trendyol Süper Lig
    "galatasaray": "galatasaray",
    "fenerbahce": "fenerbahce",
    "besiktas": "besiktas",
    "trabzonspor": "trabzonspor",
    "basaksehir": "istanbul basaksehir",
    "rams basaksehir": "istanbul basaksehir",
    "istanbul basaksehir": "istanbul basaksehir",
    "medipol basaksehir": "istanbul basaksehir",
    "goztepe": "goztepe",
    "samsunspor": "samsunspor",
    "eyupspor": "eyupspor",
    "ikas eyupspor": "eyupspor",
    "konyaspor": "konyaspor",
    "tumas konyaspor": "konyaspor",
    "rizespor": "caykur rizespor",
    "caykur rizespor": "caykur rizespor",
    "alanyaspor": "alanyaspor",
    "corendon alanyaspor": "alanyaspor",
    "antalyaspor": "antalyaspor",
    "onvo antalyaspor": "antalyaspor",
    "kasimpasa": "kasimpasa",
    "kayserispor": "kayserispor",
    "bellona kayserispor": "kayserispor",
    "gaziantep": "gaziantep",
    "sivasspor": "sivasspor",
    "net global sivasspor": "sivasspor",
    "hatayspor": "hatayspor",
    "atakas hatayspor": "hatayspor",
    "bodrum": "bodrum",
    "bodrumspor": "bodrum",
    "sipay bodrum": "bodrum",
    "adana demirspor": "adana demirspor",
}

# FIFA 3-letter code -> canonical English country name (used for FBref `Nation` column)
FIFA_CODE_TO_COUNTRY: dict[str, str] = {
    "ENG": "England",
    "ESP": "Spain",
    "FRA": "France",
    "GER": "Germany",
    "ITA": "Italy",
    "TUR": "Turkey",
    "BRA": "Brazil",
    "ARG": "Argentina",
    "POR": "Portugal",
    "NED": "Netherlands",
    "BEL": "Belgium",
    "CRO": "Croatia",
    "URU": "Uruguay",
    "COL": "Colombia",
    "MAR": "Morocco",
    "SEN": "Senegal",
    "NGA": "Nigeria",
    "CIV": "Cote d'Ivoire",
    "CMR": "Cameroon",
    "ALG": "Algeria",
    "TUN": "Tunisia",
    "EGY": "Egypt",
    "GHA": "Ghana",
    "MLI": "Mali",
    "GUI": "Guinea",
    "COD": "DR Congo",
    "USA": "United States",
    "MEX": "Mexico",
    "CAN": "Canada",
    "JPN": "Japan",
    "KOR": "Korea, South",
    "AUS": "Australia",
    "SUI": "Switzerland",
    "AUT": "Austria",
    "DEN": "Denmark",
    "SWE": "Sweden",
    "NOR": "Norway",
    "POL": "Poland",
    "SRB": "Serbia",
    "UKR": "Ukraine",
    "CZE": "Czech Republic",
    "SVK": "Slovakia",
    "SVN": "Slovenia",
    "HUN": "Hungary",
    "ROU": "Romania",
    "GRE": "Greece",
    "SCO": "Scotland",
    "WAL": "Wales",
    "IRL": "Ireland",
    "NIR": "Northern Ireland",
    "FIN": "Finland",
    "ISL": "Iceland",
    "BIH": "Bosnia-Herzegovina",
    "ALB": "Albania",
    "MKD": "North Macedonia",
    "MNE": "Montenegro",
    "KVX": "Kosovo",
    "GEO": "Georgia",
    "ARM": "Armenia",
    "ECU": "Ecuador",
    "CHI": "Chile",
    "PAR": "Paraguay",
    "PER": "Peru",
    "VEN": "Venezuela",
    "JAM": "Jamaica",
    "CRC": "Costa Rica",
    "UZB": "Uzbekistan",
    "IRN": "Iran",
}

TOP10_FIFA_NATIONS: frozenset[str] = frozenset(
    {
        "argentina",
        "france",
        "spain",
        "england",
        "brazil",
        "belgium",
        "netherlands",
        "portugal",
        "italy",
        "germany",
        "colombia",
        "uruguay",
        "croatia",
    }
)

_CONMEBOL: frozenset[str] = frozenset(
    {
        "argentina",
        "brazil",
        "uruguay",
        "colombia",
        "chile",
        "ecuador",
        "paraguay",
        "peru",
        "venezuela",
        "bolivia",
    }
)
_CAF: frozenset[str] = frozenset(
    {
        "morocco",
        "senegal",
        "nigeria",
        "cote d ivoire",
        "ivory coast",
        "cameroon",
        "algeria",
        "tunisia",
        "egypt",
        "ghana",
        "mali",
        "guinea",
        "dr congo",
        "congo",
        "burkina faso",
        "gabon",
        "gambia",
        "angola",
        "cape verde",
        "south africa",
        "togo",
        "benin",
        "zimbabwe",
        "zambia",
        "guinea bissau",
        "comoros",
        "madagascar",
        "equatorial guinea",
        "mozambique",
        "kenya",
        "libya",
        "mauritania",
        "sierra leone",
        "central african republic",
        "tanzania",
        "uganda",
    }
)
_CONCACAF: frozenset[str] = frozenset(
    {
        "united states",
        "mexico",
        "canada",
        "jamaica",
        "costa rica",
        "panama",
        "honduras",
        "haiti",
        "trinidad and tobago",
        "suriname",
        "curacao",
        "guadeloupe",
        "martinique",
        "dominican republic",
        "el salvador",
        "grenada",
        "guatemala",
    }
)
_AFC_OFC: frozenset[str] = frozenset(
    {
        "japan",
        "korea south",
        "south korea",
        "australia",
        "iran",
        "uzbekistan",
        "iraq",
        "saudi arabia",
        "qatar",
        "jordan",
        "syria",
        "indonesia",
        "new zealand",
        "china",
        "philippines",
        "palestine",
        "lebanon",
    }
)


def fold_ascii(text: str | None) -> str:
    """Fold Turkish and European diacritics to clean lowercase ASCII using stdlib only."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).strip()
    if not s:
        return ""
    s = s.translate(CHAR_TRANSLATION_TABLE)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = s.replace("-", " ").replace("'", " ").replace("’", " ").replace(".", " ")
    s = _NON_ALNUM_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def normalize_person_name(name: str | None) -> str:
    """Canonical ASCII person name for RapidFuzz matching."""
    return fold_ascii(name)


def normalize_club_name(club: str | None) -> str:
    """Canonicalize club name across Transfermarkt, FC25, and FBref."""
    raw = fold_ascii(club)
    if not raw:
        return ""
    if raw in CLUB_ALIAS_MAP:
        return CLUB_ALIAS_MAP[raw]
    tokens = [tok for tok in raw.split() if tok not in _CLUB_STOP_TOKENS]
    cleaned = " ".join(tokens) if tokens else raw
    return CLUB_ALIAS_MAP.get(cleaned, cleaned)


def normalize_nationality(nat: str | None) -> str:
    """Normalize country name or FBref 'eng ENG' code to lowercase ASCII country string."""
    if nat is None or (isinstance(nat, float) and np.isnan(nat)):
        return ""
    s = str(nat).strip()
    if not s:
        return ""
    # Handle FBref format like 'eng ENG' or 'tr TUR'
    parts = s.split()
    if len(parts) == 2 and parts[1].isupper() and len(parts[1]) == 3:
        mapped = FIFA_CODE_TO_COUNTRY.get(parts[1], parts[1])
        return fold_ascii(mapped)
    norm = fold_ascii(s)
    aliases = {
        "turkiye": "turkey",
        "tuerkiye": "turkey",
        "korea republic": "korea south",
        "south korea": "korea south",
        "ivory coast": "cote d ivoire",
        "czechia": "czech republic",
        "bosnia herzegovina": "bosnia herzegovina",
        "republic of ireland": "ireland",
        "usa": "united states",
        "holland": "netherlands",
    }
    return aliases.get(norm, norm)


def get_confederation(nationality: str | None) -> str:
    """Map nationality to FIFA confederation bucket (UEFA/CONMEBOL/CAF/CONCACAF/AFC_OFC)."""
    n = normalize_nationality(nationality)
    if not n:
        return "UNKNOWN"
    if n in _CONMEBOL:
        return "CONMEBOL"
    if n in _CAF:
        return "CAF"
    if n in _CONCACAF:
        return "CONCACAF"
    if n in _AFC_OFC:
        return "AFC_OFC"
    return "UEFA"


def is_top10_fifa_nation(nationality: str | None) -> int:
    """Return 1 if player holds elite top-tier football nation passport, else 0."""
    return int(normalize_nationality(nationality) in TOP10_FIFA_NATIONS)


def parse_fc25_height_cm(val: str | float | None) -> float:
    """Parse EA FC 25 height string like '182cm / 6\\'0\"' -> 182.0."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    m = _HEIGHT_CM_RE.search(str(val))
    if m:
        return float(m.group(1))
    try:
        v = float(val)
        return v if 140.0 <= v <= 220.0 else np.nan
    except (ValueError, TypeError):
        return np.nan


def parse_fc25_weight_kg(val: str | float | None) -> float:
    """Parse EA FC 25 weight string like '75kg / 165lb' -> 75.0."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    m = _WEIGHT_KG_RE.search(str(val))
    if m:
        return float(m.group(1))
    try:
        v = float(val)
        return v if 45.0 <= v <= 120.0 else np.nan
    except (ValueError, TypeError):
        return np.nan


def map_tm_position_group(position: str | None, sub_position: str | None) -> str:
    """Map Transfermarkt position/sub_position to canonical {GK, DEF, MID, FWD}."""
    if position in TM_POS_TO_GROUP:
        return TM_POS_TO_GROUP[position]
    if sub_position == "Goalkeeper":
        return "GK"
    if sub_position in {"Centre-Back", "Left-Back", "Right-Back"}:
        return "DEF"
    if sub_position in {
        "Defensive Midfield",
        "Central Midfield",
        "Attacking Midfield",
        "Left Midfield",
        "Right Midfield",
    }:
        return "MID"
    if sub_position in {"Left Winger", "Right Winger", "Centre-Forward", "Second Striker"}:
        return "FWD"
    return "MID"


def map_canonical_sub_pos(
    sub_position: str | None,
    position_group: str | None,
    fc25_pos: str | None = None,
) -> str:
    """Map Transfermarkt sub_position (with FC25 fallback) to 10 canonical tactical codes."""
    if sub_position in TM_SUB_POS_TO_CANONICAL:
        return TM_SUB_POS_TO_CANONICAL[sub_position]
    if fc25_pos in FC25_POS_TO_CANONICAL_SUB:
        return FC25_POS_TO_CANONICAL_SUB[fc25_pos]
    fallback = {"GK": "GK", "DEF": "CB", "MID": "CM", "FWD": "ST"}
    return fallback.get(position_group or "", "CM")
