"""TTS-only Formula 1 pronunciation mapping.

Edit PRONUNCIATION_MAP below to fine-tune how drivers, circuits, teams, and F1
acronyms are spoken by the TTS engine. On-screen captions always keep the
original accurate spelling and are never modified by this module.
"""

from __future__ import annotations

import re

# Case-insensitive whole-word pronunciation replacements applied ONLY right before TTS.
PRONUNCIATION_MAP: dict[str, str] = {
    # Acronyms & F1 shorthand
    "DRS": "D R S",
    "ERS": "E R S",
    "FIA": "F I A",
    "MGU-H": "M G U H",
    "MGU-K": "M G U K",
    "F1": "F one",
    "Q1": "Q one",
    "Q2": "Q two",
    "Q3": "Q three",
    "GP": "Grand Prix",
    "DNF": "D N F",
    "DNS": "D N S",
    "SC": "safety car",
    "VSC": "virtual safety car",
    "ECU": "E C U",
    # Drivers & Paddock Figures
    "Ricciardo": "Ri-car-doh",
    "Leclerc": "Luh-clair",
    "Verstappen": "Ver-stappen",
    "Tsunoda": "Tsoo-noh-dah",
    "Piastri": "Pee-ahs-tree",
    "Hulkenberg": "Hool-ken-berg",
    "Hülkenberg": "Hool-ken-berg",
    "Bortoleto": "Bor-toh-leh-toh",
    "Antonelli": "An-toh-nel-lee",
    "Gasly": "Gaz-lee",
    "Ocon": "Oh-con",
    "Albon": "Al-bon",
    "Sainz": "Signs",
    "Colapinto": "Co-la-pin-to",
    "Hadjar": "Had-jar",
    "Bearman": "Bear-man",
    "Lawson": "Law-son",
    "Bottas": "Bot-tahs",
    "Guanyu": "Gwan-yoo",
    "Zhou": "Joe",
    "Perez": "Peh-rez",
    "Pérez": "Peh-rez",
    "Schumacher": "Shoo-mah-ker",
    "Raikkonen": "Rye-kuh-nen",
    "Räikkönen": "Rye-kuh-nen",
    "Kubica": "Koo-bee-tsah",
    "Piquet": "Pee-kay",
    "Wolff": "Wolf",
    "Vasseur": "Vah-sur",
    "Steiner": "Sty-ner",
    "Briatore": "Bree-ah-toh-ray",
    "Tifosi": "Tee-foh-zee",
    "Porpoising": "Por-pus-ing",
    # Circuits & Teams
    "Monza": "Mon-zah",
    "Imola": "Ee-moh-lah",
    "Spa-Francorchamps": "Spah Fron-kor-shahn",
    "Spa": "Spah",
    "Nürburgring": "Noor-burg-ring",
    "Nurburgring": "Noor-burg-ring",
    "Suzuka": "Soo-zoo-kah",
    "Zandvoort": "Zahnd-vort",
    "Bahrain": "Bah-rain",
    "Jeddah": "Jed-ah",
    "Yas Marina": "Yahs Ma-ree-nah",
    "Sakhir": "Sa-keer",
    "Baku": "Bah-koo",
    "Interlagos": "In-ter-lah-gohs",
    "Monaco": "Mon-a-co",
    "Silverstone": "Sil-ver-stone",
    "Maranello": "Ma-ra-nel-lo",
    "AlphaTauri": "Al-fa Tow-ree",
    "Sauber": "Sow-ber",
    "Renault": "Reh-no",
}


def _compile_pronunciation_regex(mapping: dict[str, str]) -> tuple[re.Pattern[str], dict[str, str]]:
    """Build a single-pass case-insensitive whole-word regex sorted longest-key-first."""
    lower_lookup = {k.lower(): v for k, v in mapping.items() if k and v}
    keys_sorted = sorted(lower_lookup.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in keys_sorted) + r")\b",
        flags=re.IGNORECASE,
    )
    return pattern, lower_lookup


_DEFAULT_PATTERN, _DEFAULT_LOOKUP = _compile_pronunciation_regex(PRONUNCIATION_MAP)


def apply_pronunciation_map(
    text: str,
    mapping: dict[str, str] | None = None,
) -> str:
    """Apply TTS-only whole-word pronunciation fixes without altering partial words.

    Examples:
        "Leclerc opens DRS in F1 at Spa" -> "Luh-clair opens D R S in F one at Spah"
        "spacecraft score GPS"           -> "spacecraft score GPS" (unchanged)
    """
    raw = str(text or "")
    if not raw:
        return ""

    if mapping is None:
        pattern, lookup = _DEFAULT_PATTERN, _DEFAULT_LOOKUP
    else:
        if not mapping:
            return raw
        pattern, lookup = _compile_pronunciation_regex(mapping)

    return pattern.sub(lambda m: lookup.get(m.group(0).lower(), m.group(0)), raw)
