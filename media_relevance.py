"""Segment-by-segment F1 entity extraction, ordered query builders, and strict relevance gate.

Ensures every video clip and fallback photo closely matches the narrator's exact topic, era/year,
driver, team, and circuit—blocking wrong-era 80s/90s clips, off-topic stock footage, and Goodwood
handshake fallbacks before anything is downloaded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Canonical F1 Drivers: canonical_name -> tuple of lowercase match aliases (surname + full name)
DRIVER_ALIASES: dict[str, tuple[str, ...]] = {
    "Max Verstappen": ("max verstappen", "verstappen"),
    "Lewis Hamilton": ("lewis hamilton", "hamilton"),
    "Charles Leclerc": ("charles leclerc", "leclerc"),
    "Sebastian Vettel": ("sebastian vettel", "vettel"),
    "Lando Norris": ("lando norris", "norris"),
    "Oscar Piastri": ("oscar piastri", "piastri"),
    "George Russell": ("george russell", "russell"),
    "Carlos Sainz": ("carlos sainz", "sainz"),
    "Fernando Alonso": ("fernando alonso", "alonso"),
    "Sergio Perez": ("sergio perez", "sergio pérez", "perez", "pérez"),
    "Kimi Raikkonen": ("kimi raikkonen", "kimi räikkönen", "raikkonen", "räikkönen"),
    "Daniel Ricciardo": ("daniel ricciardo", "ricciardo"),
    "Nico Rosberg": ("nico rosberg", "rosberg"),
    "Jenson Button": ("jenson button", "button"),
    "Valtteri Bottas": ("valtteri bottas", "bottas"),
    "Yuki Tsunoda": ("yuki tsunoda", "tsunoda"),
    "Pierre Gasly": ("pierre gasly", "gasly"),
    "Esteban Ocon": ("esteban ocon", "ocon"),
    "Alex Albon": ("alex albon", "alexander albon", "albon"),
    "Lance Stroll": ("lance stroll", "stroll"),
    "Nico Hulkenberg": ("nico hulkenberg", "nico hülkenberg", "hulkenberg", "hülkenberg"),
    "Kimi Antonelli": ("kimi antonelli", "andrea kimi antonelli", "antonelli"),
    "Oliver Bearman": ("oliver bearman", "ollie bearman", "bearman"),
    "Liam Lawson": ("liam lawson", "lawson"),
    "Franco Colapinto": ("franco colapinto", "colapinto"),
    "Isack Hadjar": ("isack hadjar", "hadjar"),
    "Gabriel Bortoleto": ("gabriel bortoleto", "bortoleto"),
    "Zhou Guanyu": ("zhou guanyu", "guanyu zhou", "zhou"),
    "Kevin Magnussen": ("kevin magnussen", "magnussen"),
    "Michael Schumacher": ("michael schumacher", "schumacher"),
    "Ayrton Senna": ("ayrton senna", "senna"),
    "Alain Prost": ("alain prost", "prost"),
    "Niki Lauda": ("niki lauda", "lauda"),
    "James Hunt": ("james hunt", "hunt"),
    "Jackie Stewart": ("jackie stewart", "stewart"),
    "Mika Hakkinen": ("mika hakkinen", "mika häkkinen", "hakkinen", "häkkinen"),
    "Nigel Mansell": ("nigel mansell", "mansell"),
    "David Coulthard": ("david coulthard", "coulthard"),
    "Rubens Barrichello": ("rubens barrichello", "barrichello"),
    "Felipe Massa": ("felipe massa", "massa"),
    "Mark Webber": ("mark webber", "webber"),
    "Romain Grosjean": ("romain grosjean", "grosjean"),
    "Martin Brundle": ("martin brundle", "brundle"),
    "Francois Cevert": ("francois cevert", "françois cevert", "cevert"),
    "Jacques Villeneuve": ("jacques villeneuve", "gilles villeneuve", "villeneuve"),
    "Nelson Piquet": ("nelson piquet", "piquet"),
    "Juan Manuel Fangio": ("juan manuel fangio", "fangio"),
    "Jim Clark": ("jim clark",),
    "Damon Hill": ("damon hill", "graham hill"),
    "Mario Andretti": ("mario andretti", "andretti"),
    "Juan Pablo Montoya": ("juan pablo montoya", "montoya"),
    "Robert Kubica": ("robert kubica", "kubica"),
    "Gerhard Berger": ("gerhard berger", "berger"),
    "Jean Alesi": ("jean alesi", "alesi"),
    "Didier Pironi": ("didier pironi", "pironi"),
    "Giancarlo Fisichella": ("giancarlo fisichella", "fisichella"),
    "Pastor Maldonado": ("pastor maldonado", "maldonado"),
    "Kamui Kobayashi": ("kamui kobayashi", "kobayashi"),
    "Antonio Giovinazzi": ("antonio giovinazzi", "giovinazzi"),
    "Mick Schumacher": ("mick schumacher",),
    "Nicholas Latifi": ("nicholas latifi", "latifi"),
    "John Surtees": ("john surtees", "surtees"),
    "Jack Brabham": ("jack brabham", "brabham"),
    "Stirling Moss": ("stirling moss", "moss"),
    "Bruce McLaren": ("bruce mclaren",),
    "Phil Hill": ("phil hill",),
    "Alberto Ascari": ("alberto ascari", "ascari"),
    "Nino Farina": ("giuseppe farina", "nino farina", "farina"),
    "Mike Hawthorn": ("mike hawthorn", "hawthorn"),
    "Jochen Rindt": ("jochen rindt", "rindt"),
    "Emerson Fittipaldi": ("emerson fittipaldi", "fittipaldi"),
    "Jody Scheckter": ("jody scheckter", "scheckter"),
    "Alan Jones": ("alan jones",),
    "Keke Rosberg": ("keke rosberg",),
    "Denny Hulme": ("denny hulme", "hulme"),
    "Ronnie Peterson": ("ronnie peterson",),
}

# Canonical F1 Teams: canonical_name -> tuple of lowercase match aliases
TEAM_ALIASES: dict[str, tuple[str, ...]] = {
    "Ferrari": ("scuderia ferrari", "ferrari"),
    "Red Bull": ("red bull racing", "red bull"),
    "McLaren": ("mclaren",),
    "Mercedes": ("mercedes-amg", "mercedes"),
    "Aston Martin": ("aston martin",),
    "Williams": ("williams racing", "williams"),
    "Alpine": ("alpine",),
    "Haas": ("haas",),
    "Sauber": ("kick sauber", "stake sauber", "bmw sauber", "sauber"),
    "Renault": ("renault",),
    "AlphaTauri": ("alphatauri", "alpha tauri"),
    "Toro Rosso": ("toro rosso",),
    "Racing Bulls": ("racing bulls", "vcarb"),
    "Lotus": ("lotus",),
    "Brabham": ("brabham",),
    "Benetton": ("benetton",),
    "Brawn": ("brawn gp", "brawn"),
    "Jordan": ("jordan",),
    "Tyrrell": ("tyrrell",),
    "Alfa Romeo": ("alfa romeo",),
    "Force India": ("force india",),
    "Racing Point": ("racing point",),
    "Audi": ("audi",),
    "Cadillac": ("cadillac",),
    "Honda": ("honda",),
    "Toyota": ("toyota",),
    "Jaguar": ("jaguar",),
    "Minardi": ("minardi",),
    "Arrows": ("arrows",),
    "Ligier": ("ligier",),
    "Cooper": ("cooper climax", "cooper-climax", "cooper"),
    "Maserati": ("maserati",),
    "Vanwall": ("vanwall",),
    "Matra": ("matra",),
    "Surtees": ("surtees",),
}

# Canonical Events & Tracks: canonical_label -> tuple of lowercase match aliases
EVENT_TRACK_ALIASES: dict[str, tuple[str, ...]] = {
    "Singapore Grand Prix": ("singapore grand prix", "singapore gp", "marina bay", "singapore"),
    "Monaco Grand Prix": ("monaco grand prix", "monaco gp", "monte carlo", "monaco"),
    "Italian Grand Prix Monza": ("italian grand prix", "monza", "italian gp"),
    "British Grand Prix Silverstone": ("british grand prix", "silverstone", "british gp"),
    "Belgian Grand Prix Spa": ("belgian grand prix", "spa-francorchamps", "spa francorchamps", "spa", "belgian gp"),
    "Japanese Grand Prix Suzuka": ("japanese grand prix", "suzuka", "japanese gp"),
    "Brazilian Grand Prix Interlagos": ("brazilian grand prix", "sao paulo grand prix", "interlagos", "brazilian gp"),
    "Imola Grand Prix": ("emilia romagna grand prix", "san marino grand prix", "imola"),
    "Dutch Grand Prix Zandvoort": ("dutch grand prix", "zandvoort", "dutch gp"),
    "Bahrain Grand Prix": ("bahrain grand prix", "sakhir", "bahrain"),
    "Saudi Arabian Grand Prix": ("saudi arabian grand prix", "jeddah", "saudi"),
    "Australian Grand Prix": ("australian grand prix", "melbourne", "albert park", "adelaide", "australian gp"),
    "Canadian Grand Prix": ("canadian grand prix", "montreal", "gilles villeneuve", "canadian gp"),
    "United States Grand Prix": ("united states grand prix", "us grand prix", "sebring", "austin", "cota", "circuit of the americas"),
    "Miami Grand Prix": ("miami grand prix", "miami gp", "miami"),
    "Las Vegas Grand Prix": ("las vegas grand prix", "las vegas gp", "las vegas"),
    "Azerbaijan Grand Prix Baku": ("azerbaijan grand prix", "baku", "azerbaijan gp"),
    "Qatar Grand Prix": ("qatar grand prix", "lusail", "losail", "qatar"),
    "Abu Dhabi Grand Prix": ("abu dhabi grand prix", "yas marina", "abu dhabi"),
    "Hungarian Grand Prix": ("hungarian grand prix", "hungaroring", "budapest", "hungary"),
    "Austrian Grand Prix": ("austrian grand prix", "red bull ring", "spielberg", "austria"),
    "Spanish Grand Prix": ("spanish grand prix", "barcelona", "catalunya", "spanish gp"),
    "Mexican Grand Prix": ("mexican grand prix", "mexico city grand prix", "hermanos rodriguez", "mexico"),
    "Turkish Grand Prix": ("turkish grand prix", "istanbul park", "turkey", "turkish gp"),
    "Russian Grand Prix": ("russian grand prix", "sochi", "russian gp"),
    "German Grand Prix": ("german grand prix", "hockenheim", "nurburgring", "nürburgring"),
    "French Grand Prix": ("french grand prix", "paul ricard", "magny-cours", "magny cours"),
    "Malaysian Grand Prix": ("malaysian grand prix", "sepang", "malaysia"),
    "Chinese Grand Prix": ("chinese grand prix", "shanghai", "china"),
    "Watkins Glen Grand Prix": ("watkins glen",),
    "Indianapolis Grand Prix": ("indianapolis", "indy"),
    "Portuguese Grand Prix": ("portuguese grand prix", "portimao", "portimão", "estoril"),
    "Mugello Grand Prix": ("mugello", "tuscan grand prix"),
}

ACTION_KEYWORD_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pit stop", ("pit stop", "pit-stop", "pitstop", "pit lane", "pit wall", "undercut", "overcut", "box", "tire change", "tyre change", "mechanics")),
    ("crash", ("crash", "wreck", "collision", "smashed", "barrier", "wall", "impact", "fire", "explosion")),
    ("overtake", ("overtake", "overtook", "pass", "passed", "wheel-to-wheel", "wheel to wheel", "battle", "duel", "drs")),
    ("rain", ("rain", "monsoon", "wet", "spray", "storm", "aquaplane", "flooded")),
    ("podium", ("podium", "trophy", "champagne", "celebration", "victory", "winner", "checkered flag")),
    ("qualifying", ("qualifying", "pole position", "pole lap", "q1", "q2", "q3", "grid")),
    ("safety car", ("safety car", "virtual safety car", "vsc", "red flag", "restart")),
    ("spin", ("spin", "spun", "slide", "drift", "gravel")),
    ("cockpit", ("cockpit", "steering wheel", "visor", "helmet", "g-force", "onboard")),
    ("start", ("lights out", "race start", "starting grid", "formation lap", "launch")),
)

# Hard blocklist: Goodwood/handshake, non-F1 racing series, road/street cars, games, animations, diagrams
HARD_EXCLUDED_PATTERNS: tuple[str, ...] = (
    # Goodwood & handshake
    "goodwood",
    "handshake",
    "shaking hands",
    "shaking_hands",
    "festival of speed",
    "festival_of_speed",
    # Non-F1 racing series
    "nascar",
    "stock car",
    "stock_car",
    "daytona",
    "talladega",
    "cup series",
    "cup_series",
    "xfinity",
    "indycar",
    "indy 500",
    "indy_500",
    "indy500",
    "motogp",
    "moto gp",
    "moto_gp",
    "moto2",
    "moto3",
    "superbike",
    "wsbk",
    "motorcycle",
    "motorbike",
    "bike",
    "rider",
    "valentino rossi",
    "marc marquez",
    "pol espargaro",
    "espargaro",
    "stefan bradl",
    "bradl",
    "ducati",
    "yamaha",
    "kawasaki",
    "aprilia",
    "ktm",
    "repsol",
    "losail",
    "isle of man",
    "isle_of_man",
    "rally",
    "wrc",
    "drift",
    "drifting",
    "drag race",
    "drag_race",
    "drag racing",
    "drag_racing",
    "drag racer",
    "dragracer",
    "dragster",
    "lemans",
    "le mans",
    "le_mans",
    "24 hours",
    "24_hours",
    "wec",
    "gt3",
    "gt4",
    "touring car",
    "touring_car",
    "btcc",
    "dtm",
    "v8 supercar",
    "v8_supercar",
    "formula e",
    "formula_e",
    "formula-e",
    "formulae",
    "e-prix",
    "eprix",
    "formula 2",
    "formula_2",
    "f2",
    "formula 3",
    "formula_3",
    "f3",
    "formula 4",
    "formula_4",
    "formula 07",
    "formula_07",
    "formula drift",
    "formula_drift",
    "super formula",
    "super_formula",
    "formula ford",
    "formula_ford",
    "autodromo galvez",
    "autódromo gálvez",
    "galvez",
    "gálvez",
    "karting",
    "kart",
    "go-kart",
    "go kart",
    "gokart",
    "sprint car",
    "sprint_car",
    # Road / street cars (block normal Ferrari/McLaren/Mercedes road cars!)
    "street",
    "road",
    "sedan",
    "suv",
    "dealer",
    "showroom",
    "parking",
    "supercar",
    "coupe",
    "coupé",
    "convertible",
    "interior",
    "dashboard",
    "license plate",
    "license_plate",
    "civilian",
    "f355",
    "355 gts",
    "gts",
    "gtb",
    "spider",
    "spyder",
    "cabriolet",
    "roadster",
    # Toys, models, cartoons, logos, diagrams, SVG/maps, merch/paddock filler
    ".svg",
    "svg",
    "vector",
    "diagram",
    "layout",
    "map",
    "track map",
    "track_map",
    "circuit map",
    "circuit_map",
    "circuit_layout",
    "blueprint",
    "schematic",
    "outline",
    "logo",
    "icon",
    "flag",
    "chart",
    "infographic",
    "wiki map",
    "commons svg",
    "merch",
    "merchandise",
    "store",
    "shop",
    "boutique",
    "gift shop",
    "gift_shop",
    "souvenir",
    "t-shirt",
    "tshirt",
    "hoodie",
    "fan zone",
    "fan_zone",
    "hospitality",
    "paddock club",
    "paddock_club",
    "catering",
    "food",
    "crowd selfie",
    "empty pit",
    "airport",
    "press conference room",
    "walkway",
    "kiosk",
    "booth",
    "toy",
    "diecast",
    "die-cast",
    "miniature",
    "scale model",
    "scale_model",
    "model car",
    "model_car",
    "1:18",
    "1:43",
    "1_18",
    "1_43",
    "lego",
    "hot wheels",
    "hotwheels",
    "burago",
    "bburago",
    "minichamps",
    "tamiya",
    "revell",
    "playmobil",
    "funko",
    "rc car",
    "rc_car",
    "cartoon",
    "comic",
    "drawing",
    "sketch",
    "illustration",
    "vector",
    "clipart",
    "logo",
    "wordmark",
    "icon",
    "emblem",
    "badge",
    "coat of arms",
    "coat_of_arms",
    "flag",
    "map",
    "circuit layout",
    "circuit_layout",
    "track map",
    "track_map",
    "diagram",
    "chart",
    "graph",
    "signature",
    "autograph",
    "poster",
    "stamp",
    "ticket",
    "watermark",
    "shutterstock",
    "getty",
    "alamy",
    "istock",
    "silhouette",
    "pictogram",
    "schema",
    "layout",
    "livery template",
    "livery_template",
    "helmet design",
    "helmet_design",
    "animaci",
    "animation",
    "3d render",
    "cgi",
    "gameplay",
    "video game",
    "simulator",
    "sim racing",
    "assetto",
    "gran turismo",
    "friki",
    "podcast",
    "plaque",
    "monument",
    "statue",
    "memorial",
    "museum",
    "musée",
    "exhibition",
    "foyer",
    "petronas towers",
    "petronas_towers",
    "ilham aliyev",
    "opening ceremony",
    "grand prix de rome",
    "painting",
    "engraving",
    "lithograph",
    "bicycle",
    "cycling",
    "horse",
    "boat",
    "airplane",
    "train",
    "drone",
)

# Explicit F1-only whitelist: EVERY accepted photo/video candidate MUST contain at least one of these terms
EXPLICIT_F1_WHITELIST_TERMS: tuple[str, ...] = (
    "formula 1",
    "formula one",
    "f1",
    "grand prix",
    "f1 car",
    "formula 1 car",
    "fia formula one",
)

GENERIC_STANDALONE_QUERIES: set[str] = {
    "formula 1",
    "formula one",
    "f1",
    "race car",
    "racing car",
    "grand prix",
    "motorsport",
    "racing",
    "pit stop",
    "race track",
    "racing track",
    "f1 car",
    "formula 1 car",
    "formula 1 race car",
    "formula 1 race track",
    "formula 1 grand prix",
    "ferrari",
    "mercedes",
    "mclaren",
    "red bull",
    "williams",
    "renault",
    "alpine",
    "aston martin",
    "haas",
    "sauber",
}

YEAR_RE = re.compile(r"(?<!\d)(19[5-9]\d|20[0-3]\d)(?!\d)")


@dataclass
class SegmentEntities:
    year: int | None = None
    drivers: list[str] = field(default_factory=list)
    teams: list[str] = field(default_factory=list)
    event_or_track: str = ""
    action_keywords: list[str] = field(default_factory=list)
    # Topic-level inherited context (used for matching/fallbacks when segment omits explicit names)
    topic_year: int | None = None
    topic_drivers: list[str] = field(default_factory=list)
    topic_teams: list[str] = field(default_factory=list)
    topic_event_or_track: str = ""

    @property
    def effective_year(self) -> int | None:
        return self.year if self.year is not None else self.topic_year

    @property
    def all_drivers(self) -> list[str]:
        out: list[str] = []
        for d in self.drivers + self.topic_drivers:
            if d not in out:
                out.append(d)
        return out

    @property
    def all_teams(self) -> list[str]:
        out: list[str] = []
        for t in self.teams + self.topic_teams:
            if t not in out:
                out.append(t)
        return out

    @property
    def effective_event_or_track(self) -> str:
        return self.event_or_track or self.topic_event_or_track

    def to_dict(self) -> dict[str, Any]:
        return {
            "year": self.effective_year,
            "drivers": self.all_drivers,
            "teams": self.all_teams,
            "event_or_track": self.effective_event_or_track,
            "action_keywords": self.action_keywords,
        }


def extract_years_from_text(text: str) -> list[int]:
    """Return all unique 4-digit motorsport-era years (1950..2030) in text."""
    seen: list[int] = []
    for m in YEAR_RE.finditer(text or ""):
        y = int(m.group(1))
        if y not in seen:
            seen.append(y)
    return seen


def _match_canonical_dict(text: str, alias_map: dict[str, tuple[str, ...]]) -> list[str]:
    low = (text or "").lower()
    matches: list[tuple[int, str]] = []
    for canonical, aliases in alias_map.items():
        best_pos = -1
        for alias in aliases:
            m = re.search(r"\b" + re.escape(alias) + r"\b", low)
            if m:
                if best_pos == -1 or m.start() < best_pos:
                    best_pos = m.start()
        if best_pos >= 0:
            matches.append((best_pos, canonical))
    matches.sort(key=lambda x: x[0])
    return [name for _, name in matches]


def _extract_actions(text: str) -> list[str]:
    low = (text or "").lower()
    found: list[str] = []
    for canonical, triggers in ACTION_KEYWORD_MAP:
        for trig in triggers:
            if re.search(r"\b" + re.escape(trig) + r"\b", low):
                if canonical not in found:
                    found.append(canonical)
                break
    return found


def extract_segment_entities(
    *,
    segment_text: str = "",
    visual_query: str = "",
    fallback_query: str = "",
    topic_context: str = "",
) -> SegmentEntities:
    """Extract year, drivers, teams, event/track, and actions from a segment + overall video topic."""
    seg_blob = f"{segment_text} {visual_query} {fallback_query}".strip()
    topic_blob = str(topic_context or "").strip()

    seg_years = extract_years_from_text(seg_blob)
    topic_years = extract_years_from_text(topic_blob)

    seg_drivers = _match_canonical_dict(seg_blob, DRIVER_ALIASES)
    topic_drivers = _match_canonical_dict(topic_blob, DRIVER_ALIASES)

    seg_teams = _match_canonical_dict(seg_blob, TEAM_ALIASES)
    topic_teams = _match_canonical_dict(topic_blob, TEAM_ALIASES)

    seg_events = _match_canonical_dict(seg_blob, EVENT_TRACK_ALIASES)
    topic_events = _match_canonical_dict(topic_blob, EVENT_TRACK_ALIASES)

    actions = _extract_actions(seg_blob) or _extract_actions(topic_blob)

    return SegmentEntities(
        year=seg_years[0] if seg_years else (topic_years[0] if topic_years else None),
        drivers=seg_drivers,
        teams=seg_teams,
        event_or_track=seg_events[0] if seg_events else "",
        action_keywords=actions,
        topic_year=topic_years[0] if topic_years else None,
        topic_drivers=topic_drivers,
        topic_teams=topic_teams,
        topic_event_or_track=topic_events[0] if topic_events else "",
    )


def _clean_query(q: str) -> str:
    return re.sub(r"\s+", " ", q).strip()


def _is_generic_standalone(q: str) -> bool:
    norm = re.sub(r"[^a-z0-9\s]", " ", (q or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return (not norm) or (norm in GENERIC_STANDALONE_QUERIES)


def ensure_f1_query(query: str) -> str:
    """Guarantee every image/video search query explicitly includes 'Formula 1', 'F1', or 'Grand Prix'.

    Returns empty string if the query is generic/standalone (e.g., 'race car', 'Ferrari', 'pit stop').
    """
    q = _clean_query(query)
    if not q or _is_generic_standalone(q):
        return ""
    low = q.lower()
    if not any(
        re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", low)
        for term in ("formula 1", "formula one", "f1", "grand prix")
    ):
        q = f"{q} Formula 1"
    if _is_generic_standalone(q):
        return ""
    return q


def _normalize_metadata_text(raw: str) -> str:
    """Normalize metadata (splitting camelCase, underscores, and letter-digit joins) for accurate matching."""
    txt = re.sub(r"<[^>]+>", " ", str(raw or ""))
    # Split camelCase (e.g. DragRacer -> Drag Racer, IndyCar -> Indy Car)
    txt = re.sub(r"([a-z])([A-Z])", r"\1 \2", txt)
    # Split letter->digit boundaries for multi-digit numbers like Indy500 -> Indy 500 (keep F1/F2/F3/GT3 intact)
    txt = re.sub(r"([A-Za-z]{3,})(\d{2,})", r"\1 \2", txt)
    txt = txt.replace("_", " ").replace("-", " ").replace("/", " ")
    return re.sub(r"\s+", " ", txt).strip().lower()


def has_explicit_f1_term(metadata_text: str) -> bool:
    """Return True iff metadata contains an explicit F1 whitelist term."""
    low = (metadata_text or "").lower()
    for term in EXPLICIT_F1_WHITELIST_TERMS:
        if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", low):
            return True
    return False


def _short_event_label(event_or_track: str) -> str:
    """Keep concise searchable track/GP form (e.g. 'Singapore Grand Prix', 'Monza Grand Prix')."""
    return event_or_track.strip()


def build_photo_query_ladder(entities: SegmentEntities, extra_visual_query: str = "") -> list[str]:
    """Build exact-topic photo queries in strict priority order, never emitting generic standalone queries.

    Order:
      1. "{year} {event_or_track} {driver} {team}"
      2. "{year} {event_or_track} {driver}"
      3. "{year} {event_or_track}"
      4. "{driver} {team} {year} F1"
      5. "{driver} {team} F1"
    Followed by entity-anchored secondary queries for remaining drivers/teams/tracks.
    """
    year = str(entities.effective_year) if entities.effective_year else ""
    event = _short_event_label(entities.effective_event_or_track)
    drivers = entities.all_drivers
    teams = entities.all_teams
    primary_driver = drivers[0] if drivers else ""
    primary_team = teams[0] if teams else ""
    action = entities.action_keywords[0] if entities.action_keywords else ""

    queries: list[str] = []

    def _add(parts: list[str]) -> None:
        q = ensure_f1_query(" ".join(p for p in parts if p))
        if not q:
            return
        if q.lower() not in {x.lower() for x in queries}:
            queries.append(q)

    # 1. "{year} {event_or_track} {driver} {team}"
    if year and event and primary_driver and primary_team:
        _add([year, event, primary_driver, primary_team])
    # 2. "{year} {event_or_track} {driver}"
    if year and event and primary_driver:
        _add([year, event, primary_driver])
    # 3. "{year} {event_or_track}"
    if year and event:
        _add([year, event])
    # 4. "{driver} {team} {year} F1"
    if primary_driver and primary_team and year:
        _add([primary_driver, primary_team, year, "F1"])
    # 5. "{driver} {team} F1"
    if primary_driver and primary_team:
        _add([primary_driver, primary_team, "F1"])

    # Additional specific combinations for multi-driver segments or track+team+year
    if year and event and primary_team:
        _add([year, event, primary_team])
    if year and event and action:
        _add([year, event, action])
    for drv in drivers[1:3]:
        if year and event:
            _add([year, event, drv])
        if primary_team and year:
            _add([drv, primary_team, year, "F1"])
        elif year:
            _add([drv, year, "F1"])
        _add([drv, "F1"])
    if primary_driver and year:
        _add([primary_driver, year, "F1"])
    if primary_team and year:
        _add([primary_team, year, "F1"])
    if event and primary_driver:
        _add([event, primary_driver, "F1"])
    if event and primary_team:
        _add([event, primary_team, "F1"])
    if event:
        _add([event, "F1"])
    if primary_driver:
        _add([primary_driver, "F1"])
    if primary_team:
        _add([primary_team, "F1"])

    # If the original visual_query itself contains concrete entities (not generic), include it as backup
    if extra_visual_query and not _is_generic_standalone(extra_visual_query):
        ev_ent = extract_segment_entities(segment_text=extra_visual_query)
        if ev_ent.year or ev_ent.drivers or ev_ent.teams or ev_ent.event_or_track:
            _add([extra_visual_query])

    return queries


def build_tier3_topic_queries(entities: SegmentEntities) -> list[str]:
    """Build Tier 3 broader topic-accurate photo queries matching the video's main subject.

    Examples: "Jack Brabham F1", "Cooper Climax F1", "1959 Formula 1", "Jack Brabham Formula One".
    Never emits standalone generic queries ("Formula 1" alone, "race car") or Goodwood.
    """
    year = str(entities.effective_year) if entities.effective_year else ""
    event = _short_event_label(entities.effective_event_or_track)
    drivers = entities.all_drivers
    teams = entities.all_teams

    queries: list[str] = []

    def _add(parts: list[str]) -> None:
        q = ensure_f1_query(" ".join(p for p in parts if p))
        if not q:
            return
        if q.lower() not in {x.lower() for x in queries}:
            queries.append(q)

    for drv in drivers[:2]:
        _add([drv, "F1"])
        _add([drv, "Formula One"])
        if year:
            _add([year, drv])
    for tm in teams[:2]:
        if tm.lower() == "cooper":
            _add(["Cooper Climax F1"])
        _add([tm, "F1"])
        _add([tm, "Formula One"])
        if year:
            _add([year, tm, "F1"])
    if event:
        _add([event, "F1"])
        if year:
            _add([year, event])
    if year:
        _add([year, "Formula 1"])
        _add([year, "Formula One Grand Prix"])

    return queries


def build_video_search_queries(entities: SegmentEntities) -> list[str]:
    """Build strictly entity-anchored video queries (NEVER standalone 'Formula 1' / 'race car')."""
    year = str(entities.effective_year) if entities.effective_year else ""
    event = _short_event_label(entities.effective_event_or_track)
    primary_driver = entities.all_drivers[0] if entities.all_drivers else ""
    primary_team = entities.all_teams[0] if entities.all_teams else ""
    action = entities.action_keywords[0] if entities.action_keywords else ""

    queries: list[str] = []

    def _add(parts: list[str]) -> None:
        q = ensure_f1_query(" ".join(p for p in parts if p))
        if not q:
            return
        if q.lower() not in {x.lower() for x in queries}:
            queries.append(q)

    if year and event and primary_driver:
        _add([year, event, primary_driver])
    if year and event:
        _add([year, event])
    if primary_driver and primary_team and year:
        _add([primary_driver, primary_team, year, "F1"])
    if primary_team and action and year:
        _add([primary_team, action, year, "F1"])
    if event and action:
        _add([event, action])
    if primary_driver and primary_team:
        _add([primary_driver, primary_team, "F1"])
    if event:
        _add([event])
    if primary_driver:
        _add([primary_driver, "F1"])
    if primary_team and action:
        _add([primary_team, action, "F1"])
    elif primary_team:
        _add([primary_team, "F1"])
    if year:
        _add([year, "Formula 1"])
        _add([year, "Formula One Grand Prix"])

    return queries[:7]


def _entity_matches_metadata(entities: SegmentEntities, haystack_lower: str) -> list[str]:
    """Return list of matched specific entities (event/track, driver, team) found in candidate metadata."""
    matched: list[str] = []

    event = entities.effective_event_or_track
    if event:
        aliases = EVENT_TRACK_ALIASES.get(event, (event.lower(),))
        for al in aliases:
            if re.search(r"\b" + re.escape(al) + r"\b", haystack_lower):
                matched.append(f"event:{event}")
                break

    for drv in entities.all_drivers:
        aliases = DRIVER_ALIASES.get(drv, (drv.lower(),))
        for al in aliases:
            if re.search(r"\b" + re.escape(al) + r"\b", haystack_lower):
                matched.append(f"driver:{drv}")
                break

    for tm in entities.all_teams:
        aliases = TEAM_ALIASES.get(tm, (tm.lower(),))
        for al in aliases:
            if re.search(r"\b" + re.escape(al) + r"\b", haystack_lower):
                matched.append(f"team:{tm}")
                break

    return matched


def evaluate_media_candidate(
    *,
    title: str,
    url: str = "",
    description: str = "",
    tags: str = "",
    entities: SegmentEntities,
    media_type: str = "video",  # "video" or "photo"
    year_tolerance: int = 1,
) -> tuple[bool, str]:
    """Strict relevance gate applied BEFORE downloading any video clip or photo.

    Returns (accepted: bool, reason: str).
    - Hard blocklist: blocks Goodwood, handshake, Formula 07, other racing series, toys, diagrams, etc.
    - Hard Year Block: if segment/video has a specific year (e.g. 2019), REJECTS any candidate whose
      title/filename/description/tags mentions a different 4-digit year > ±year_tolerance off.
    - Hard Topic Match:
      * Video clips MUST match the specific event_or_track OR driver/team (no generic/unrelated footage!).
      * Photos MUST match at least one specific entity (event_or_track, driver, team, or target year).
    """
    title_str = str(title or "")
    url_str = str(url or "")
    desc_str = str(description or "")
    tags_str = str(tags or "")

    # Strip HTML tags from Wikimedia extmetadata descriptions
    clean_desc = re.sub(r"<[^>]+>", " ", desc_str)
    url_filename = url_str.split("?")[0].split("/")[-1]
    title_and_file = f"{title_str} {url_filename}"
    raw_full_meta = f"{title_and_file} {url_str} {clean_desc} {tags_str}".lower()
    norm_full_meta = _normalize_metadata_text(f"{title_and_file} {url_str} {clean_desc} {tags_str}")
    combined_meta = f"{raw_full_meta} {norm_full_meta}"

    # 1. Hard blacklist: non-F1 racing series (NASCAR, IndyCar, MotoGP, rally, GT, drag, F2/F3/FE, etc.),
    # road/street cars (street, road, sedan, coupe, supercar, f355, gts, etc.), Goodwood, handshake, logos, etc.
    for pat in HARD_EXCLUDED_PATTERNS:
        pat_re = r"(?<![a-z0-9])" + re.escape(pat) + r"(?![a-z0-9])"
        if re.search(pat_re, combined_meta):
            return False, f"excluded non-F1/road-car pattern '{pat}'"

    # 2. Strict F1-Only Whitelist: EVERY candidate MUST explicitly mention Formula 1 / Formula One / F1 / Grand Prix
    if not has_explicit_f1_term(combined_meta):
        return (
            False,
            "missing explicit F1 whitelist term (requires Formula 1 / Formula One / F1 / Grand Prix)",
        )

    # 3. Hard Year Block (±year_tolerance max when target year is known)
    tol = max(1, int(year_tolerance))
    target_year = entities.effective_year
    if target_year is not None:
        title_years = extract_years_from_text(title_and_file)
        desc_years = extract_years_from_text(f"{clean_desc} {tags_str}")

        if title_years:
            out_of_era = [y for y in title_years if abs(y - target_year) > tol]
            if out_of_era:
                return (
                    False,
                    f"hard year block: title has {out_of_era}, target is {target_year} (±{tol} max)",
                )
        elif desc_years:
            if not any(abs(y - target_year) <= tol for y in desc_years):
                return (
                    False,
                    f"hard year block: metadata has {desc_years[:3]}, target is {target_year} (±{tol} max)",
                )
            older_era = [y for y in desc_years if y < target_year - tol]
            if older_era and not any(y == target_year for y in desc_years):
                return (
                    False,
                    f"hard year block: wrong-era year {older_era[:2]} vs target {target_year}",
                )

    # 3.5. V9 Rival-Team Conflict Gate: if the segment/topic is about specific team(s) (e.g., Alpine),
    # REJECT any candidate tagged with a DIFFERENT rival F1 team (e.g., Red Bull, Ferrari)
    # unless that rival team is also mentioned in the segment/topic.
    if entities.all_teams:
        allowed_teams = {t.lower() for t in entities.all_teams}
        for canon_team, aliases in TEAM_ALIASES.items():
            if canon_team.lower() in allowed_teams:
                continue
            for alias in aliases:
                alias_re = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
                if re.search(alias_re, combined_meta):
                    return (
                        False,
                        f"rival team conflict: mentions '{canon_team}' (expected {entities.all_teams})",
                    )

    # 4. Hard Topic Match against segment/topic entities
    has_specific_entities = bool(
        entities.effective_event_or_track or entities.all_drivers or entities.all_teams
    )
    matched = _entity_matches_metadata(entities, combined_meta)
    year_hit = bool(target_year and target_year in extract_years_from_text(combined_meta))

    if media_type == "video":
        if not has_specific_entities:
            return False, "no specific entities available for strict video verification"
        if not matched:
            return (
                False,
                f"no topic match in video metadata (needed event={entities.effective_event_or_track!r}, "
                f"drivers={entities.all_drivers[:2]}, teams={entities.all_teams[:2]})",
            )
        return True, f"accepted F1 video ({', '.join(matched)})"

    # Photo relevance gate: accept if specific entity matched OR (exact target year + explicit F1 term)
    if has_specific_entities and not matched:
        if year_hit and has_explicit_f1_term(combined_meta):
            return True, f"accepted F1 photo (year:{target_year} F1)"
        return (
            False,
            f"no topic match in photo metadata (needed event={entities.effective_event_or_track!r}, "
            f"drivers={entities.all_drivers[:2]}, teams={entities.all_teams[:2]})",
        )

    return True, f"accepted F1 photo ({', '.join(matched) if matched else 'F1-verified'})"


def split_long_scenes_for_visuals(scenes: list[dict[str, Any]], max_words_per_segment: int = 24) -> list[dict[str, Any]]:
    """Ensure narration beats are concise 3-5s visual segments aligned to sentence/clause boundaries."""
    out: list[dict[str, Any]] = []
    for sc in scenes:
        nar = str(sc.get("narration") or sc.get("spoken_text") or "").strip()
        words = nar.split()
        if len(words) <= max_words_per_segment:
            out.append(sc)
            continue

        # Split long narration cleanly at sentence or clause boundaries
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|(?<=,|;|—)\s+", nar) if p.strip()]
        merged: list[str] = []
        buf = ""
        for p in parts:
            trial = f"{buf} {p}".strip() if buf else p
            if buf and len(trial.split()) > max_words_per_segment:
                merged.append(buf)
                buf = p
            else:
                buf = trial
        if buf:
            merged.append(buf)

        if len(merged) <= 1:
            out.append(sc)
            continue

        for idx, sub_nar in enumerate(merged):
            sub_sc = dict(sc)
            sub_sc["narration"] = sub_nar
            sub_sc["spoken_text"] = sub_nar
            if idx > 0:
                # Only show stat badge on first half of a split beat
                sub_sc["stat_badge"] = ""
                sub_sc["callout_badge"] = ""
            out.append(sub_sc)
    return out
