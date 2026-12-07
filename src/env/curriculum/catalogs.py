"""Public curriculum constants and internal seed-grounded catalogs.

Shared ontology constants are imported directly from :mod:`src.env.world.ontology`
so curriculum generation and :class:`~src.env.mini_world.MiniWorld` stay in lockstep.
"""

from __future__ import annotations

import re

from src.env.world.ontology import (
    SEED_AGENT_CONCEPTS,
    SEED_AGENT_NAMES,
    SEED_COLORS,
    SEED_NUMERALS_0_10,
    SEED_ROOMS,
    SPATIAL_REL_TO_CONCEPT,
    UNCOUNTABLE_CONCEPTS,
)
from src.representation.graph import EdgeType, Intent, Lang

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

VARIATION_TYPES: tuple[str, ...] = (
    "pro_drop",
    "topic_comment",
    "polysemy_homonym",
    "partial_unaccented_vi",
    "pragmatic_wrapper",
)
VALID_LEVELS: tuple[int, ...] = (0, 1, 2, 3)
CROSS_LINGUAL_DIRECTIONS: tuple[str, ...] = ("EN->EN", "VI->VI", "VI->EN", "EN->VI")

DEFAULT_NATURAL_VARIATION_RATE: float = 0.25
DEFAULT_UNKNOWN_RATE: float = 0.175
DEFAULT_CALIBRATION_SIZE: int = 300
DEFAULT_VARIATION_BOUNDS: tuple[float, float] = (0.20, 0.30)
DEFAULT_UNKNOWN_BOUNDS: tuple[float, float] = (0.15, 0.20)

DEFAULT_TRAIN_COUNTS: dict[int, int] = {0: 36, 1: 72, 2: 96, 3: 72}
DEFAULT_EVAL_ID_COUNTS: dict[int, int] = {0: 14, 1: 28, 2: 32, 3: 28}

# ---------------------------------------------------------------------------
# Shared ontology derivations (single source of truth: src.env.world.ontology)
# ---------------------------------------------------------------------------

_NUMERAL_CONCEPTS: tuple[tuple[int, str], ...] = tuple(enumerate(SEED_NUMERALS_0_10))
_SPATIAL_PREDS: tuple[str, ...] = tuple(SPATIAL_REL_TO_CONCEPT.values())
_UNCOUNTABLE_OBJS: frozenset[str] = UNCOUNTABLE_CONCEPTS
_ANIMATE_AGENTS: tuple[str, ...] = tuple(
    cid for cid in SEED_AGENT_CONCEPTS if cid != "CONCEPT:person"
)
_PROPER_NAMES: tuple[str, ...] = (*SEED_AGENT_NAMES, "Mai", "Khoa")

# ---------------------------------------------------------------------------
# Level 0-3 concept & predicate catalogs
# ---------------------------------------------------------------------------

_L0_COUNT_ITEMS: tuple[str, ...] = (
    "CONCEPT:apple",
    "CONCEPT:orange",
    "CONCEPT:book",
    "CONCEPT:key",
    "CONCEPT:pen",
    "CONCEPT:ball",
    "CONCEPT:cup",
    "CONCEPT:bowl",
    "CONCEPT:notebook",
    "CONCEPT:card",
    "CONCEPT:leaf",
    "CONCEPT:cat",
    "CONCEPT:dog",
    "CONCEPT:bird",
)

_L0_COUNT_LOCATIONS: tuple[str, ...] = (
    "CONCEPT:box",
    "CONCEPT:bag",
    "CONCEPT:cabinet",
    "CONCEPT:kitchen",
    "CONCEPT:bedroom",
    "CONCEPT:living_room",
    "CONCEPT:garden",
    "CONCEPT:room",
    "CONCEPT:fridge",
)

_L0_WORD_CONCEPTS: tuple[str, ...] = (
    *SEED_NUMERALS_0_10,
    "CONCEPT:cat",
    "CONCEPT:dog",
    "CONCEPT:bird",
    "CONCEPT:fish",
    "CONCEPT:mouse",
    "CONCEPT:cow",
    "CONCEPT:penguin",
    "CONCEPT:wolf",
    "CONCEPT:sheep",
    "CONCEPT:apple",
    "CONCEPT:orange",
    "CONCEPT:bread",
    "CONCEPT:rice",
    "CONCEPT:milk",
    "CONCEPT:water",
    "CONCEPT:coffee",
    "CONCEPT:key",
    "CONCEPT:book",
    "CONCEPT:notebook",
    "CONCEPT:pen",
    "CONCEPT:ball",
    "CONCEPT:clock",
    "CONCEPT:lamp",
    "CONCEPT:phone",
    "CONCEPT:computer",
    "CONCEPT:car",
    "CONCEPT:knife",
    "CONCEPT:box",
    "CONCEPT:bag",
    "CONCEPT:cabinet",
    "CONCEPT:bottle",
    "CONCEPT:cup",
    "CONCEPT:bowl",
    "CONCEPT:fridge",
    "CONCEPT:table",
    "CONCEPT:chair",
    "CONCEPT:bed",
    "CONCEPT:door",
    "CONCEPT:window",
    *SEED_ROOMS,
    "CONCEPT:garden",
    "CONCEPT:school",
    "CONCEPT:library",
    "CONCEPT:hospital",
    "CONCEPT:river",
    "CONCEPT:tree",
    "CONCEPT:sun",
    "CONCEPT:moon",
    "CONCEPT:red",
    "CONCEPT:blue",
    "CONCEPT:green",
    "CONCEPT:yellow",
    "CONCEPT:white",
    "CONCEPT:black",
    "CONCEPT:brown",
    "CONCEPT:big",
    "CONCEPT:small",
    "CONCEPT:tall",
    "CONCEPT:heavy",
    "CONCEPT:hot",
    "CONCEPT:cold",
    "CONCEPT:warm",
    "CONCEPT:sweet",
    "CONCEPT:round",
    "CONCEPT:hard",
    "CONCEPT:soft",
    "CONCEPT:bright",
    "CONCEPT:dark",
    "CONCEPT:fast",
    "CONCEPT:good",
    "CONCEPT:bad",
    "CONCEPT:new",
    "CONCEPT:old",
    *_ANIMATE_AGENTS,
)

_L0_NEG_ISA_PAIRS: tuple[tuple[str, str], ...] = (
    ("CONCEPT:penguin", "CONCEPT:fish"),
    ("CONCEPT:bat_animal", "CONCEPT:bird"),
    ("CONCEPT:cat", "CONCEPT:bird"),
    ("CONCEPT:dog", "CONCEPT:fish"),
    ("CONCEPT:apple", "CONCEPT:animal"),
    ("CONCEPT:book", "CONCEPT:fruit"),
    ("CONCEPT:key", "CONCEPT:food"),
    ("CONCEPT:box", "CONCEPT:animal"),
    ("CONCEPT:chair", "CONCEPT:container"),
    ("CONCEPT:water", "CONCEPT:animal"),
    ("CONCEPT:wolf", "CONCEPT:bird"),
    ("CONCEPT:cow", "CONCEPT:fish"),
    ("CONCEPT:lamp", "CONCEPT:fruit"),
    ("CONCEPT:clock", "CONCEPT:mammal"),
)

_L0_PROP_PAIRS: tuple[tuple[str, str, bool], ...] = (
    ("CONCEPT:apple", "CONCEPT:red", True),
    ("CONCEPT:apple", "CONCEPT:green", True),
    ("CONCEPT:apple", "CONCEPT:round", True),
    ("CONCEPT:apple", "CONCEPT:sweet", True),
    ("CONCEPT:orange", "CONCEPT:orange_color", True),
    ("CONCEPT:orange", "CONCEPT:round", True),
    ("CONCEPT:orange", "CONCEPT:sweet", True),
    ("CONCEPT:sun", "CONCEPT:hot", True),
    ("CONCEPT:sun", "CONCEPT:bright", True),
    ("CONCEPT:sun", "CONCEPT:big", True),
    ("CONCEPT:moon", "CONCEPT:bright", True),
    ("CONCEPT:moon", "CONCEPT:round", True),
    ("CONCEPT:fire", "CONCEPT:hot", True),
    ("CONCEPT:fire", "CONCEPT:bright", True),
    ("CONCEPT:ice", "CONCEPT:cold", True),
    ("CONCEPT:ice", "CONCEPT:hard", True),
    ("CONCEPT:water", "CONCEPT:wet", True),
    ("CONCEPT:milk", "CONCEPT:white", True),
    ("CONCEPT:rice", "CONCEPT:white", True),
    ("CONCEPT:sugar", "CONCEPT:sweet", True),
    ("CONCEPT:sugar", "CONCEPT:white", True),
    ("CONCEPT:bread", "CONCEPT:soft", True),
    ("CONCEPT:stone", "CONCEPT:hard", True),
    ("CONCEPT:wood", "CONCEPT:hard", True),
    ("CONCEPT:knife", "CONCEPT:sharp", True),
    ("CONCEPT:mouse", "CONCEPT:small", True),
    ("CONCEPT:cow", "CONCEPT:big", True),
    ("CONCEPT:tree", "CONCEPT:tall", True),
    ("CONCEPT:leaf", "CONCEPT:green", True),
    ("CONCEPT:leaf", "CONCEPT:light_weight", True),
    ("CONCEPT:day", "CONCEPT:bright", True),
    ("CONCEPT:night", "CONCEPT:dark", True),
    ("CONCEPT:fridge", "CONCEPT:cold", True),
    ("CONCEPT:key", "CONCEPT:small", True),
    ("CONCEPT:key", "CONCEPT:hard", True),
    ("CONCEPT:ball", "CONCEPT:round", True),
    ("CONCEPT:ice", "CONCEPT:hot", False),
    ("CONCEPT:fire", "CONCEPT:cold", False),
    ("CONCEPT:sun", "CONCEPT:dark", False),
    ("CONCEPT:stone", "CONCEPT:soft", False),
    ("CONCEPT:night", "CONCEPT:bright", False),
    ("CONCEPT:mouse", "CONCEPT:big", False),
)

_IRREGULAR_PLURAL_AGENTS: tuple[str, ...] = (
    "CONCEPT:child",
    "CONCEPT:man",
    "CONCEPT:woman",
    "CONCEPT:mouse",
    "CONCEPT:sheep",
    "CONCEPT:wolf",
    "CONCEPT:person",
)

_ACTION_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "CONCEPT:eat",
        (*_ANIMATE_AGENTS, "CONCEPT:cat", "CONCEPT:dog", "CONCEPT:mouse"),
        ("CONCEPT:apple", "CONCEPT:orange", "CONCEPT:bread", "CONCEPT:rice", "CONCEPT:fish"),
    ),
    (
        "CONCEPT:drink",
        (*_ANIMATE_AGENTS, "CONCEPT:cat", "CONCEPT:dog"),
        ("CONCEPT:water", "CONCEPT:milk", "CONCEPT:coffee", "CONCEPT:ice_water"),
    ),
    (
        "CONCEPT:read",
        _ANIMATE_AGENTS,
        ("CONCEPT:book", "CONCEPT:notebook", "CONCEPT:pocket_notebook"),
    ),
    (
        "CONCEPT:write",
        _ANIMATE_AGENTS,
        ("CONCEPT:book", "CONCEPT:notebook", "CONCEPT:word", "CONCEPT:name"),
    ),
    (
        "CONCEPT:open",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:box",
            "CONCEPT:bag",
            "CONCEPT:cabinet",
            "CONCEPT:door",
            "CONCEPT:window",
            "CONCEPT:fridge",
            "CONCEPT:book",
        ),
    ),
    (
        "CONCEPT:close",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:box",
            "CONCEPT:bag",
            "CONCEPT:cabinet",
            "CONCEPT:door",
            "CONCEPT:window",
            "CONCEPT:fridge",
        ),
    ),
    (
        "CONCEPT:clean",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:table",
            "CONCEPT:chair",
            "CONCEPT:cup",
            "CONCEPT:bowl",
            "CONCEPT:kitchen",
            "CONCEPT:room",
            "CONCEPT:window",
        ),
    ),
    (
        "CONCEPT:buy",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:apple",
            "CONCEPT:orange",
            "CONCEPT:bread",
            "CONCEPT:book",
            "CONCEPT:pen",
            "CONCEPT:lamp",
            "CONCEPT:phone",
            "CONCEPT:clock",
        ),
    ),
    (
        "CONCEPT:find",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:key",
            "CONCEPT:book",
            "CONCEPT:pen",
            "CONCEPT:ball",
            "CONCEPT:watch_obj",
            "CONCEPT:phone",
            "CONCEPT:card",
        ),
    ),
    (
        "CONCEPT:see",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:cat",
            "CONCEPT:dog",
            "CONCEPT:bird",
            "CONCEPT:tree",
            "CONCEPT:car",
            "CONCEPT:moon",
            "CONCEPT:bat_animal",
        ),
    ),
    (
        "CONCEPT:like",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:apple",
            "CONCEPT:orange",
            "CONCEPT:cat",
            "CONCEPT:dog",
            "CONCEPT:book",
            "CONCEPT:math",
            "CONCEPT:biology",
            "CONCEPT:coffee",
        ),
    ),
    (
        "CONCEPT:study",
        ("CONCEPT:student", "CONCEPT:child", "CONCEPT:friend"),
        ("CONCEPT:math", "CONCEPT:biology"),
    ),
    (
        "CONCEPT:teach",
        ("CONCEPT:teacher", "CONCEPT:man", "CONCEPT:woman"),
        ("CONCEPT:math", "CONCEPT:biology"),
    ),
    (
        "CONCEPT:cook",
        _ANIMATE_AGENTS,
        ("CONCEPT:rice", "CONCEPT:fish", "CONCEPT:food"),
    ),
    (
        "CONCEPT:make",
        _ANIMATE_AGENTS,
        ("CONCEPT:bread", "CONCEPT:coffee", "CONCEPT:box", "CONCEPT:table", "CONCEPT:chair"),
    ),
    (
        "CONCEPT:execute",
        ("CONCEPT:student", "CONCEPT:teacher", "CONCEPT:friend"),
        ("CONCEPT:program",),
    ),
    (
        "CONCEPT:kick",
        ("CONCEPT:child", "CONCEPT:student", "CONCEPT:friend"),
        ("CONCEPT:ball", "CONCEPT:stone"),
    ),
    (
        "CONCEPT:weigh",
        _ANIMATE_AGENTS,
        ("CONCEPT:apple", "CONCEPT:orange", "CONCEPT:box", "CONCEPT:bag", "CONCEPT:stone"),
    ),
    (
        "CONCEPT:discuss",
        _ANIMATE_AGENTS,
        ("CONCEPT:book", "CONCEPT:program", "CONCEPT:math", "CONCEPT:biology"),
    ),
    (
        "CONCEPT:look",
        _ANIMATE_AGENTS,
        ("CONCEPT:bird", "CONCEPT:moon", "CONCEPT:cat", "CONCEPT:clock", "CONCEPT:river"),
    ),
)

_INTRANSITIVE_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "CONCEPT:run",
        (*_ANIMATE_AGENTS, "CONCEPT:dog", "CONCEPT:cat", "CONCEPT:wolf"),
        ("CONCEPT:garden", "CONCEPT:field", "CONCEPT:road"),
    ),
    (
        "CONCEPT:sleep",
        (*_ANIMATE_AGENTS, "CONCEPT:cat", "CONCEPT:dog", "CONCEPT:mouse"),
        ("CONCEPT:bedroom", "CONCEPT:room", "CONCEPT:house"),
    ),
    (
        "CONCEPT:sit",
        (*_ANIMATE_AGENTS, "CONCEPT:cat", "CONCEPT:dog"),
        ("CONCEPT:kitchen", "CONCEPT:living_room", "CONCEPT:garden", "CONCEPT:library"),
    ),
    ("CONCEPT:fly", ("CONCEPT:bird", "CONCEPT:bat_animal"), ("CONCEPT:garden", "CONCEPT:field")),
    (
        "CONCEPT:swim",
        ("CONCEPT:fish", "CONCEPT:penguin", "CONCEPT:dog", "CONCEPT:child"),
        ("CONCEPT:river",),
    ),
    (
        "CONCEPT:crawl",
        ("CONCEPT:child", "CONCEPT:mouse", "CONCEPT:cat"),
        ("CONCEPT:room", "CONCEPT:garden"),
    ),
)

_MOTION_GOAL_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "CONCEPT:go",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:kitchen",
            "CONCEPT:bedroom",
            "CONCEPT:garden",
            "CONCEPT:school",
            "CONCEPT:library",
            "CONCEPT:hospital",
            "CONCEPT:bank_building",
            "CONCEPT:river_bank",
        ),
    ),
    ("CONCEPT:move", _ANIMATE_AGENTS, (*SEED_ROOMS, "CONCEPT:garden")),
)

_MOTION_SOURCE_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "CONCEPT:come",
        _ANIMATE_AGENTS,
        (
            "CONCEPT:house",
            "CONCEPT:school",
            "CONCEPT:library",
            "CONCEPT:kitchen",
            "CONCEPT:garden",
            "CONCEPT:hospital",
            "CONCEPT:bank_building",
        ),
    ),
)

_COMP_SPATIAL_ENTITIES: tuple[str, ...] = (
    "CONCEPT:cat",
    "CONCEPT:dog",
    "CONCEPT:bird",
    "CONCEPT:mouse",
    "CONCEPT:apple",
    "CONCEPT:orange",
    "CONCEPT:key",
    "CONCEPT:book",
    "CONCEPT:notebook",
    "CONCEPT:pen",
    "CONCEPT:ball",
    "CONCEPT:watch_obj",
    "CONCEPT:lamp",
    "CONCEPT:phone",
    "CONCEPT:cup",
    "CONCEPT:bowl",
    "CONCEPT:stone",
    "CONCEPT:card",
)

_COMP_CONTAINERS_IN: tuple[str, ...] = (
    "CONCEPT:box",
    "CONCEPT:bag",
    "CONCEPT:cabinet",
    *SEED_ROOMS,
    "CONCEPT:garden",
)

_COMP_SURFACES_OTHER: tuple[str, ...] = (
    "CONCEPT:table",
    "CONCEPT:chair",
    "CONCEPT:bed",
    "CONCEPT:box",
    "CONCEPT:cabinet",
    "CONCEPT:door",
    "CONCEPT:window",
    "CONCEPT:fridge",
)

_COMP_MOD_PROPS: tuple[str, ...] = (
    *SEED_COLORS,
    "CONCEPT:big",
    "CONCEPT:small",
    "CONCEPT:heavy",
    "CONCEPT:light_weight",
    "CONCEPT:new",
    "CONCEPT:old",
)

_COMP_ACTION_AGENTS: tuple[str, ...] = (
    "CONCEPT:student",
    "CONCEPT:teacher",
    "CONCEPT:doctor",
    "CONCEPT:friend",
    "CONCEPT:child",
    "CONCEPT:woman",
)

_COMP_ACTION_TRIPLES_BY_PRED: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "CONCEPT:find",
        (
            "CONCEPT:key",
            "CONCEPT:book",
            "CONCEPT:pen",
            "CONCEPT:ball",
            "CONCEPT:watch_obj",
            "CONCEPT:phone",
            "CONCEPT:card",
            "CONCEPT:lamp",
        ),
    ),
    (
        "CONCEPT:buy",
        (
            "CONCEPT:apple",
            "CONCEPT:orange",
            "CONCEPT:book",
            "CONCEPT:pen",
            "CONCEPT:ball",
            "CONCEPT:watch_obj",
            "CONCEPT:phone",
            "CONCEPT:lamp",
            "CONCEPT:cup",
            "CONCEPT:bowl",
        ),
    ),
    (
        "CONCEPT:open",
        (
            "CONCEPT:box",
            "CONCEPT:bag",
            "CONCEPT:cabinet",
            "CONCEPT:door",
            "CONCEPT:window",
            "CONCEPT:fridge",
        ),
    ),
    (
        "CONCEPT:close",
        (
            "CONCEPT:box",
            "CONCEPT:bag",
            "CONCEPT:cabinet",
            "CONCEPT:door",
            "CONCEPT:window",
            "CONCEPT:fridge",
        ),
    ),
    (
        "CONCEPT:clean",
        (
            "CONCEPT:box",
            "CONCEPT:table",
            "CONCEPT:chair",
            "CONCEPT:cup",
            "CONCEPT:bowl",
            "CONCEPT:kitchen",
            "CONCEPT:bedroom",
            "CONCEPT:window",
        ),
    ),
    (
        "CONCEPT:see",
        (
            "CONCEPT:cat",
            "CONCEPT:dog",
            "CONCEPT:bird",
            "CONCEPT:mouse",
            "CONCEPT:lamp",
            "CONCEPT:tree",
        ),
    ),
    (
        "CONCEPT:like",
        (
            "CONCEPT:cat",
            "CONCEPT:dog",
            "CONCEPT:apple",
            "CONCEPT:orange",
            "CONCEPT:book",
            "CONCEPT:garden",
        ),
    ),
    (
        "CONCEPT:eat",
        ("CONCEPT:apple", "CONCEPT:orange", "CONCEPT:bread", "CONCEPT:rice", "CONCEPT:fish"),
    ),
    (
        "CONCEPT:drink",
        ("CONCEPT:water", "CONCEPT:milk", "CONCEPT:coffee", "CONCEPT:ice_water"),
    ),
    (
        "CONCEPT:have",
        (
            "CONCEPT:key",
            "CONCEPT:book",
            "CONCEPT:notebook",
            "CONCEPT:pen",
            "CONCEPT:ball",
            "CONCEPT:watch_obj",
            "CONCEPT:phone",
            "CONCEPT:card",
        ),
    ),
)

# Parent ontology candidates for MLC nonce concepts (grounded in data/seed/concepts.json)
_MLC_PARENT_SPECS: tuple[tuple[str, str | None, tuple[str, ...]], ...] = (
    (
        "CONCEPT:mammal",
        "con",
        (
            "CONCEPT:small",
            "CONCEPT:big",
            "CONCEPT:fast",
            "CONCEPT:warm",
            "CONCEPT:brown",
            "CONCEPT:white",
            "CONCEPT:black",
        ),
    ),
    (
        "CONCEPT:bird",
        "con",
        (
            "CONCEPT:small",
            "CONCEPT:fast",
            "CONCEPT:blue",
            "CONCEPT:yellow",
            "CONCEPT:white",
            "CONCEPT:green",
        ),
    ),
    (
        "CONCEPT:fruit",
        "quả",
        (
            "CONCEPT:red",
            "CONCEPT:green",
            "CONCEPT:yellow",
            "CONCEPT:sweet",
            "CONCEPT:round",
            "CONCEPT:ripe",
        ),
    ),
    (
        "CONCEPT:container",
        "cái",
        (
            "CONCEPT:red",
            "CONCEPT:blue",
            "CONCEPT:big",
            "CONCEPT:small",
            "CONCEPT:heavy",
            "CONCEPT:light_weight",
            "CONCEPT:wooden",
        ),
    ),
    (
        "CONCEPT:object",
        "cái",
        (
            "CONCEPT:small",
            "CONCEPT:hard",
            "CONCEPT:light_weight",
            "CONCEPT:new",
            "CONCEPT:old",
            "CONCEPT:bright",
        ),
    ),
)

# Clean pronounceable syllable inventories for deterministic guaranteed-OOV nonce/OOV words
_EN_ONSETS: tuple[str, ...] = (
    "z",
    "v",
    "q",
    "k",
    "tr",
    "pl",
    "dr",
    "fr",
    "br",
    "gl",
    "kr",
    "pr",
    "sn",
    "bl",
    "th",
    "fl",
    "gr",
    "sk",
)
_EN_NUCLEI: tuple[str, ...] = ("i", "e", "o", "u", "a")
_EN_MID: tuple[str, ...] = ("b", "d", "l", "m", "n", "p", "r", "v", "z", "k", "t", "f", "g")
_EN_CODAS: tuple[str, ...] = (
    "or",
    "ex",
    "ik",
    "um",
    "en",
    "al",
    "ok",
    "ip",
    "un",
    "ar",
    "el",
    "oz",
)

_VI_ONSETS: tuple[str, ...] = (
    "p",
    "k",
    "z",
    "f",
    "w",
    "j",
    "b",
    "t",
    "g",
    "m",
    "r",
    "v",
    "l",
    "s",
)
_VI_VOWELS_NFC: tuple[str, ...] = ("ô", "ê", "ư", "ơ", "â", "ă", "à", "é", "ò", "ù")
_VI_PLAIN_VOWELS: tuple[str, ...] = ("a", "e", "i", "o", "u")
_VI_TAILS: tuple[str, ...] = (
    "rin",
    "lan",
    "vôn",
    "pôl",
    "kên",
    "tam",
    "bôk",
    "zên",
    "fôr",
    "mưl",
    "sôk",
    "gên",
)

_UNRENDERED_PLACEHOLDER_RE = re.compile(
    r"\{[^{}]*\}|\b(?:CONCEPT|FUNC|ENTITY|LITERAL):[A-Za-z0-9_]+"
)
_WORD_SPAN_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)

# Preferred wrappers that read naturally with their corresponding intent (verified against SQLite)
_NATURAL_WRAPPERS_BY_LANG_INTENT: dict[tuple[Lang, Intent], tuple[str, ...]] = {
    (Lang.VI, Intent.ASSERT): (
        "vi_wrap_da_a",
        "vi_wrap_a_polite",
        "vi_wrap_da",
        "vi_wrap_vang",
        "vi_wrap_nhe",
        "vi_wrap_nha",
        "vi_wrap_nhi",
        "vi_wrap_day",
        "vi_wrap_chu",
        "vi_wrap_thoi",
    ),
    (Lang.VI, Intent.ASK_WH): (
        "vi_wrap_da_a",
        "vi_wrap_a_polite",
        "vi_wrap_nay",
        "vi_wrap_ha",
        "vi_wrap_vay",
    ),
    (Lang.VI, Intent.ASK_YN): (
        "vi_wrap_da_a",
        "vi_wrap_a_polite",
        "vi_wrap_nay",
        "vi_wrap_nhi",
        "vi_wrap_ha",
        "vi_wrap_vay",
    ),
    (Lang.VI, Intent.ABSTAIN): (
        "vi_wrap_da_a",
        "vi_wrap_a_polite",
        "vi_wrap_da",
        "vi_wrap_thoi",
    ),
    (Lang.VI, Intent.COMMAND): (
        "vi_wrap_nhe",
        "vi_wrap_nha",
        "vi_wrap_nay",
    ),
    (Lang.VI, Intent.TEACH_FACT): (
        "vi_wrap_a_polite",
        "vi_wrap_nhe",
        "vi_wrap_day",
    ),
    (Lang.EN, Intent.ASSERT): (
        "en_wrap_well",
        "en_wrap_hey",
        "en_wrap_right",
    ),
    (Lang.EN, Intent.ASK_WH): (
        "en_wrap_hey",
        "en_wrap_please_suf",
    ),
    (Lang.EN, Intent.ASK_YN): (
        "en_wrap_hey",
        "en_wrap_please_suf",
    ),
    (Lang.EN, Intent.ABSTAIN): ("en_wrap_well",),
    (Lang.EN, Intent.COMMAND): (
        "en_wrap_please_pre",
        "en_wrap_please_suf",
        "en_wrap_hey",
    ),
    (Lang.EN, Intent.TEACH_FACT): (
        "en_wrap_please_pre",
        "en_wrap_well",
    ),
}

_VI_PRO_DROP_CONSTRUCTIONS: frozenset[str] = frozenset(
    {
        "vi_assert_location",
        "vi_assert_action",
        "vi_assert_put_transfer",
        "vi_assert_take_source",
        "vi_assert_possession",
        "vi_ask_wh_location",
        "vi_ask_wh_patient",
        "vi_ask_yn_action",
        "vi_ask_yn_possession",
        "vi_assert_because",
        "vi_assert_coord",
    }
)

_TOPIC_BLOCKED_ROLES: frozenset[EdgeType] = frozenset(
    {EdgeType.SOURCE, EdgeType.GOAL, EdgeType.RECIPIENT}
)
