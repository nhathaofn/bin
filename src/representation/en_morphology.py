"""English morphology (lemmatizer, inflector, indefinite article) backed by ``MemoryStore``.

Uses epoch-stamped read caching via :mod:`src.representation.surface_common` and keeps zero
references to ``Intent``, ``SemanticFrame``, ``BinGraph``, or ``EdgeType`` (Neural-First §3.1).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from src.representation.graph import PosTag
from src.representation.oov import normalize_nfc
from src.representation.surface_common import (
    cached_lookup_irregular_inflected,
    cached_lookup_irregular_lemma,
    collapse_whitespace,
)

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


_VOWELS = frozenset("aeiou")
_NO_DOUBLE_FINAL = frozenset("wxy")
_DOUBLE_KEEP_FINAL = frozenset("lsfz")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")
_ART_NUM_EXACT_RE = re.compile(r"^(?:8|11|18)(?:st|nd|rd|th)?$")
_ART_NUM_8X_RE = re.compile(r"^8\d+(?:st|nd|rd|th)?$")

_STRESSED_FINAL_TWO_SYL = frozenset(
    {
        "admit",
        "allot",
        "begin",
        "commit",
        "compel",
        "confer",
        "control",
        "defer",
        "emit",
        "equip",
        "excel",
        "expel",
        "forget",
        "occur",
        "omit",
        "patrol",
        "permit",
        "prefer",
        "propel",
        "rebel",
        "refer",
        "regret",
        "remit",
        "repel",
        "submit",
        "transfer",
        "transmit",
    }
)

NO_STRIP_EED_WORDS: frozenset[str] = frozenset(
    {
        "bleed",
        "breed",
        "exceed",
        "feed",
        "greed",
        "heed",
        "indeed",
        "need",
        "proceed",
        "reed",
        "seed",
        "speed",
        "steed",
        "succeed",
        "tweed",
        "weed",
    }
)

_PRONOUNCEABLE_A_ACRONYMS = frozenset({"nasa", "nato", "ram", "rom", "laser", "radar", "scuba"})

_NO_STRIP_S_WORDS = frozenset(
    {
        "is",
        "as",
        "us",
        "his",
        "has",
        "was",
        "this",
        "yes",
        "bus",
        "gas",
        "plus",
        "thus",
        "glass",
        "grass",
        "class",
        "pass",
        "less",
        "dress",
        "across",
        "chess",
        "moss",
        "loss",
        "boss",
        "cross",
    }
)

_AN_EXCEPTIONS = frozenset(
    {
        "hour",
        "hourly",
        "honest",
        "honestly",
        "honor",
        "honour",
        "honorable",
        "honourable",
        "heir",
        "heiress",
        "heirloom",
    }
)

_A_EXCEPTIONS_EXACT = frozenset(
    {
        "one",
        "once",
        "use",
        "used",
        "user",
        "users",
        "useful",
        "useless",
        "usual",
        "usually",
        "unit",
        "units",
        "united",
        "union",
        "unions",
        "unique",
        "unisex",
        "universe",
        "universal",
        "university",
        "universities",
        "uniform",
        "uniforms",
        "unicorn",
        "unicorns",
        "unicycle",
        "unanimous",
        "unilateral",
        "utensil",
        "utensils",
        "utility",
        "utilities",
        "utopia",
        "utopian",
        "ukulele",
        "uranium",
        "ubiquitous",
        "euro",
        "euros",
        "european",
        "europeans",
        "ewe",
        "eulogy",
        "euphemism",
        "ouija",
    }
)

_AN_ACRONYM_LETTERS = frozenset("aefhilmnorsx")

# Minimal built-in fallback used ONLY when ``store is None`` (or for closed aux forms).
# Regular nouns like "box" -> "boxes" are handled cleanly by the regular -xes rule.
_BUILTIN_IRREGULAR_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ("be", "VERB", "PRES_1SG", "am"),
    ("be", "VERB", "PRES_3SG", "is"),
    ("be", "VERB", "PRES_PL", "are"),
    ("be", "VERB", "PAST", "was"),
    ("be", "VERB", "PAST_PL", "were"),
    ("be", "VERB", "PAST_PART", "been"),
    ("be", "VERB", "PROG", "being"),
    ("have", "VERB", "PRES_3SG", "has"),
    ("have", "VERB", "PAST", "had"),
    ("have", "VERB", "PAST_PART", "had"),
    ("have", "VERB", "PROG", "having"),
    ("do", "VERB", "PRES_3SG", "does"),
    ("do", "VERB", "PAST", "did"),
    ("do", "VERB", "PAST_PART", "done"),
    ("go", "VERB", "PRES_3SG", "goes"),
    ("go", "VERB", "PAST", "went"),
    ("go", "VERB", "PAST_PART", "gone"),
    ("eat", "VERB", "PAST", "ate"),
    ("eat", "VERB", "PAST_PART", "eaten"),
    ("run", "VERB", "PAST", "ran"),
    ("run", "VERB", "PAST_PART", "run"),
    ("run", "VERB", "PROG", "running"),
    ("child", "NOUN", "PLURAL", "children"),
    ("man", "NOUN", "PLURAL", "men"),
    ("woman", "NOUN", "PLURAL", "women"),
    ("person", "NOUN", "PLURAL", "people"),
    ("mouse", "NOUN", "PLURAL", "mice"),
    ("sheep", "NOUN", "PLURAL", "sheep"),
    ("fish", "NOUN", "PLURAL", "fish"),
    ("deer", "NOUN", "PLURAL", "deer"),
    ("leaf", "NOUN", "PLURAL", "leaves"),
    ("knife", "NOUN", "PLURAL", "knives"),
    ("wolf", "NOUN", "PLURAL", "wolves"),
    ("foot", "NOUN", "PLURAL", "feet"),
    ("tooth", "NOUN", "PLURAL", "teeth"),
    ("goose", "NOUN", "PLURAL", "geese"),
    ("good", "ADJ", "COMP", "better"),
    ("good", "ADJ", "SUPER", "best"),
    ("bad", "ADJ", "COMP", "worse"),
    ("bad", "ADJ", "SUPER", "worst"),
    ("far", "ADJ", "COMP", "farther"),
    ("far", "ADJ", "SUPER", "farthest"),
)

_AUX_ONLY_FALLBACK: dict[tuple[str, str], str] = {
    (lemma, form_tag): infl
    for lemma, pos, form_tag, infl in _BUILTIN_IRREGULAR_ROWS
    if pos == "VERB" and lemma in {"be", "have", "do"}
}


def _has_vowel(stem: str) -> bool:
    return any(ch in "aeiouy" for ch in stem)


def _count_vowel_groups(word: str) -> int:
    return len(_VOWEL_GROUP_RE.findall(word))


def _should_double_final_consonant(lemma: str) -> bool:
    if len(lemma) < 3:
        return False
    c3, c2, c1 = lemma[-3], lemma[-2], lemma[-1]
    if c1 in _VOWELS or c1 in _NO_DOUBLE_FINAL:
        return False
    if c2 not in _VOWELS:
        return False
    if c3 in _VOWELS:
        if not (len(lemma) >= 4 and lemma[-4:-2] == "qu"):
            return False
    if lemma in _STRESSED_FINAL_TWO_SYL:
        return True
    return _count_vowel_groups(lemma) == 1


def _prefers_silent_e(stem: str) -> bool:
    """Heuristic ranking helper for whether ``stem + 'e'`` precedes bare ``stem``."""
    if len(stem) < 2:
        return False
    if stem[-1] in {"v", "c", "z"}:
        return True
    if len(stem) >= 3 and stem.endswith(
        ("bl", "pl", "tl", "dl", "gl", "kl", "fl", "cl", "nc", "rg")
    ):
        return True
    if (
        len(stem) >= 3
        and stem[-1] not in _VOWELS
        and stem[-1] not in {"w", "x", "y", "h"}
        and stem[-2] in _VOWELS
        and stem[-3] not in _VOWELS
        and _count_vowel_groups(stem) == 1
    ):
        return True
    return len(stem) == 2 and stem[0] in _VOWELS and stem[1] not in _VOWELS


class EnglishMorphology:
    """English lemmatizer & inflector backed by ``morphology_irregular`` in ``MemoryStore``."""

    def __init__(self, store: MemoryStore | None = None) -> None:
        self.store = store
        self._builtin_by_inflected: dict[str, list[tuple[str, str, str]]] = {}
        self._builtin_by_lemma: dict[tuple[str, str, str], str] = {}
        for lemma, pos, form_tag, infl in _BUILTIN_IRREGULAR_ROWS:
            self._builtin_by_inflected.setdefault(infl, []).append((lemma, pos, form_tag))
            self._builtin_by_lemma[(lemma, pos, form_tag)] = infl

    def reload(self) -> None:
        """No-op hook: epoch-stamped cache automatically tracks live SQLite mutations/packs."""

    def _lookup_irreg_lemma(
        self, word: str, pos_name: str | None
    ) -> list[tuple[str, str, str]]:
        if self.store is not None:
            return list(cached_lookup_irregular_lemma(self.store, word, pos_name))
        hits = self._builtin_by_inflected.get(word, [])
        if pos_name is None:
            return list(hits)
        return [h for h in hits if h[1] == pos_name]

    def _lookup_irreg_inflected(self, lemma: str, pos_name: str, form_tag: str) -> str | None:
        if self.store is not None:
            hit = cached_lookup_irregular_inflected(self.store, lemma, pos_name, form_tag)
            if hit is not None:
                return hit
            if pos_name == "VERB":
                return _AUX_ONLY_FALLBACK.get((lemma, form_tag))
            return None
        return self._builtin_by_lemma.get((lemma, pos_name, form_tag))

    def lemmatize_with_origin(
        self,
        word: str,
        pos_hint: PosTag | None = None,
    ) -> list[tuple[str, tuple[str, ...], bool]]:
        """Return ``(lemma, morph_tags, is_irregular)`` candidates using a single irregular lookup."""
        w = normalize_nfc(word).strip().lower()
        if not w or not any(ch.isalpha() for ch in w):
            return []

        pos_name: str | None = None
        if pos_hint in {PosTag.VERB, PosTag.NOUN, PosTag.ADJ}:
            pos_name = pos_hint.name

        results: list[tuple[str, tuple[str, ...], bool]] = []
        seen: set[tuple[str, tuple[str, ...]]] = set()
        irreg_lemmas: set[str] = set()

        def _add(lemma: str, tags: tuple[str, ...], is_irreg: bool = False) -> None:
            if not lemma:
                return
            key = (lemma, tags)
            if key not in seen:
                seen.add(key)
                results.append((lemma, tags, is_irreg))

        # 1. Irregular table first (highest priority, queried ONCE)
        for lemma, _pos, form_tag in self._lookup_irreg_lemma(w, pos_name):
            irreg_lemmas.add(lemma)
            _add(lemma, (form_tag,), True)

        # 2. Regular plural / 3sg present rules
        allow_noun = pos_hint in {None, PosTag.NOUN}
        allow_verb = pos_hint in {None, PosTag.VERB}
        allow_adj = pos_hint in {None, PosTag.ADJ, PosTag.ADV}

        def _add_reg(lemma: str, tags: tuple[str, ...]) -> None:
            if lemma and _has_vowel(lemma):
                _add(lemma, tags, lemma in irreg_lemmas)

        if (allow_noun or allow_verb) and len(w) > 2 and w not in _NO_STRIP_S_WORDS:
            if pos_hint == PosTag.NOUN:
                s_tags: tuple[str, ...] = ("PLURAL",)
            elif pos_hint == PosTag.VERB:
                s_tags = ("PRES_3SG",)
            else:
                s_tags = ("PRES_3SG", "PLURAL")

            if w == "quizzes":
                _add_reg("quiz", s_tags)
            elif len(w) > 3 and w.endswith("ies") and w[-4] not in _VOWELS:
                if len(w) == 4:
                    _add_reg(w[:-1], s_tags)
                else:
                    _add_reg(w[:-3] + "y", s_tags)
                    _add_reg(w[:-1], s_tags)
            elif len(w) > 3 and w.endswith("ves"):
                if allow_noun:
                    _add_reg(w[:-3] + "f", ("PLURAL",))
                    _add_reg(w[:-3] + "fe", ("PLURAL",))
                if allow_verb:
                    _add_reg(w[:-1], ("PRES_3SG",))
            elif len(w) > 3 and w.endswith(("ses", "xes", "zes", "ches", "shes", "oes")):
                if w.endswith("oes"):
                    if len(w) <= 5:
                        _add_reg(w[:-1], s_tags)
                        _add_reg(w[:-2], s_tags)
                    else:
                        _add_reg(w[:-2], s_tags)
                        _add_reg(w[:-1], s_tags)
                elif w.endswith("zzes") and len(w) > 4:
                    _add_reg(w[:-2], s_tags)
                    _add_reg(w[:-3], s_tags)
                else:
                    _add_reg(w[:-2], s_tags)
                    if w.endswith("ses"):
                        _add_reg(w[:-1], s_tags)
            elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
                _add_reg(w[:-1], s_tags)

        # 3. Regular past / past participle (-ed)
        if allow_verb and len(w) > 3 and w.endswith("ed"):
            ed_tags = ("PAST", "PAST_PART")
            if w.endswith("eed"):
                if w not in NO_STRIP_EED_WORDS and len(w) >= 5:
                    _add_reg(w[:-1], ed_tags)
            elif len(w) > 4 and w.endswith("ied") and w[-4] not in _VOWELS:
                _add_reg(w[:-3] + "y", ed_tags)
            elif w.endswith("cked") and len(w) > 4:
                _add_reg(w[:-3], ed_tags)
                _add_reg(w[:-2], ed_tags)
            else:
                stem = w[:-2]
                if _has_vowel(stem):
                    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
                        if stem[-1] in _DOUBLE_KEEP_FINAL:
                            _add_reg(stem, ed_tags)
                            _add_reg(stem[:-1], ed_tags)
                        else:
                            _add_reg(stem[:-1], ed_tags)
                            _add_reg(stem, ed_tags)
                    elif _prefers_silent_e(stem):
                        _add_reg(stem + "e", ed_tags)
                        _add_reg(stem, ed_tags)
                    else:
                        _add_reg(stem, ed_tags)
                        _add_reg(stem + "e", ed_tags)

        # 4. Regular progressive (-ing)
        if allow_verb and len(w) > 4 and w.endswith("ing"):
            ing_tags = ("PROG",)
            if w.endswith("ying") and len(w) >= 5 and w[-5] not in _VOWELS:
                stem_y = w[:-3]
                if len(stem_y) <= 2:
                    _add_reg(w[:-4] + "ie", ing_tags)
                    _add_reg(stem_y, ing_tags)
                else:
                    _add_reg(stem_y, ing_tags)
                    _add_reg(w[:-4] + "ie", ing_tags)
            elif w.endswith("cking") and len(w) > 5:
                _add_reg(w[:-4], ing_tags)
                _add_reg(w[:-3], ing_tags)
            else:
                stem = w[:-3]
                if _has_vowel(stem):
                    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
                        if stem[-1] in _DOUBLE_KEEP_FINAL:
                            _add_reg(stem, ing_tags)
                            _add_reg(stem[:-1], ing_tags)
                        else:
                            _add_reg(stem[:-1], ing_tags)
                            _add_reg(stem, ing_tags)
                    elif _prefers_silent_e(stem):
                        _add_reg(stem + "e", ing_tags)
                        _add_reg(stem, ing_tags)
                    else:
                        _add_reg(stem, ing_tags)
                        if not stem.endswith("e"):
                            _add_reg(stem + "e", ing_tags)

        # 5. Regular comparative / superlative (-er / -est)
        if allow_adj and len(w) > 4 and w.endswith("est"):
            sup_tags = ("SUPER",)
            if w.endswith("iest") and len(w) > 5 and w[-5] not in _VOWELS:
                _add_reg(w[:-4] + "y", sup_tags)
            else:
                stem = w[:-3]
                if _has_vowel(stem):
                    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
                        first = stem if stem[-1] in _DOUBLE_KEEP_FINAL else stem[:-1]
                        second = stem[:-1] if stem[-1] in _DOUBLE_KEEP_FINAL else stem
                        _add_reg(first, sup_tags)
                        _add_reg(second, sup_tags)
                    elif _prefers_silent_e(stem):
                        _add_reg(stem + "e", sup_tags)
                        _add_reg(stem, sup_tags)
                    else:
                        _add_reg(stem, sup_tags)
                        _add_reg(stem + "e", sup_tags)
        elif allow_adj and len(w) > 3 and w.endswith("er"):
            comp_tags = ("COMP",)
            if w.endswith("ier") and len(w) > 4 and w[-4] not in _VOWELS:
                _add_reg(w[:-3] + "y", comp_tags)
            else:
                stem = w[:-2]
                if _has_vowel(stem):
                    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
                        first = stem if stem[-1] in _DOUBLE_KEEP_FINAL else stem[:-1]
                        second = stem[:-1] if stem[-1] in _DOUBLE_KEEP_FINAL else stem
                        _add_reg(first, comp_tags)
                        _add_reg(second, comp_tags)
                    elif _prefers_silent_e(stem):
                        _add_reg(stem + "e", comp_tags)
                        _add_reg(stem, comp_tags)
                    else:
                        _add_reg(stem, comp_tags)
                        _add_reg(stem + "e", comp_tags)

        if not results:
            _add(w, (), False)

        return results

    def lemmatize(
        self,
        word: str,
        pos_hint: PosTag | None = None,
    ) -> list[tuple[str, tuple[str, ...]]]:
        """Return prioritized candidate ``(lemma, morph_tags)`` pairs for an English word."""
        return [(lem, tags) for lem, tags, _ in self.lemmatize_with_origin(word, pos_hint)]

    def inflect_verb(self, lemma: str, form_tag: str) -> str:
        """Inflect an English verb lemma (including phrasal verbs like ``'turn on'``)."""
        clean = collapse_whitespace(normalize_nfc(lemma)).lower()
        if not clean:
            return ""
        tag = form_tag.strip().upper()
        if tag in {"BASE", "INF", "BARE"}:
            return clean

        if " " in clean:
            head, tail = clean.split(" ", 1)
            return f"{self.inflect_verb(head, tag)} {tail}"

        irreg = self._lookup_irreg_inflected(clean, "VERB", tag)
        if irreg is not None:
            return irreg

        if tag in {"PRES_1SG", "PRES_PL"}:
            return clean

        if tag == "PAST_PL":
            irreg_past = self._lookup_irreg_inflected(clean, "VERB", "PAST")
            if irreg_past is not None:
                return irreg_past
            tag = "PAST"

        if tag == "PRES_3SG":
            if clean == "quiz":
                return "quizzes"
            if len(clean) >= 2 and clean.endswith("y") and clean[-2] not in _VOWELS:
                return clean[:-1] + "ies"
            if clean.endswith(("s", "x", "z", "ch", "sh", "o")):
                return clean + "es"
            return clean + "s"

        if tag in {"PAST", "PAST_PART"}:
            if len(clean) >= 2 and clean.endswith("y") and clean[-2] not in _VOWELS:
                return clean[:-1] + "ied"
            if clean.endswith("e"):
                return clean + "d"
            if len(clean) >= 2 and clean.endswith("c") and clean[-2] in _VOWELS:
                return clean + "ked"
            if _should_double_final_consonant(clean):
                return clean + clean[-1] + "ed"
            return clean + "ed"

        if tag == "PROG":
            if clean.endswith("ie"):
                return clean[:-2] + "ying"
            if clean.endswith("e") and clean != "be" and not clean.endswith(("ee", "oe", "ye")):
                return clean[:-1] + "ing"
            if len(clean) >= 2 and clean.endswith("c") and clean[-2] in _VOWELS:
                return clean + "king"
            if _should_double_final_consonant(clean):
                return clean + clean[-1] + "ing"
            return clean + "ing"

        raise ValueError(f"Unsupported English verb form_tag: {form_tag!r}")

    def inflect_noun(self, lemma: str, plural: bool = False) -> str:
        """Inflect an English noun lemma (compound head noun is inflected when plural)."""
        clean = collapse_whitespace(normalize_nfc(lemma)).lower()
        if not clean or not plural:
            return clean

        if " " in clean:
            prefix, head = clean.rsplit(" ", 1)
            return f"{prefix} {self.inflect_noun(head, plural=True)}"

        irreg = self._lookup_irreg_inflected(clean, "NOUN", "PLURAL")
        if irreg is not None:
            return irreg

        if clean == "quiz":
            return "quizzes"
        if len(clean) >= 2 and clean.endswith("y") and clean[-2] not in _VOWELS:
            return clean[:-1] + "ies"
        if clean.endswith(("s", "x", "z", "ch", "sh")):
            return clean + "es"
        return clean + "s"

    def choose_indefinite_article(self, next_word: str) -> str:
        """Choose ``'an'`` or ``'a'`` based on English onset sound & standard exceptions."""
        raw = normalize_nfc(next_word).strip().lstrip("\"'([{-–—")
        if not raw:
            return "a"
        first = raw.split()[0].rstrip("\"'.,!?;:)]}")
        if not first:
            return "a"
        lead = first.split("-", 1)[0] if "-" in first else first
        if not lead:
            lead = first

        low = lead.lower()
        if low in _PRONOUNCEABLE_A_ACRONYMS:
            return "a"
        if lead.isalpha() and (len(lead) == 1 or (lead.isupper() and len(lead) <= 5)):
            if low == "a":
                return "an"
            if lead.isupper() and low not in _A_EXCEPTIONS_EXACT:
                if low[0] == "u":
                    return "a"
                return "an" if low[0] in _AN_ACRONYM_LETTERS else "a"
            if len(lead) == 1:
                return "an" if low in _AN_ACRONYM_LETTERS else "a"

        if low in _AN_EXCEPTIONS:
            return "an"
        if low in _A_EXCEPTIONS_EXACT:
            return "a"
        if _ART_NUM_EXACT_RE.match(low) or _ART_NUM_8X_RE.match(low):
            return "an"
        return "an" if low[0] in _VOWELS else "a"


__all__ = [
    "EnglishMorphology",
    "NO_STRIP_EED_WORDS",
]
