"""Shared types and deterministic helpers for second-pass PII detectors."""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ======================================================================
# Public types
# ======================================================================


@dataclass(frozen=True)
class LLMFinding:
    """A single name or address span emitted by the LLM.

    ``start`` and ``end`` are character offsets into the text the
    detector was called with. ``lemma`` is the canonical form handed to
    ``PIIVaultStore.get_or_create_token`` as the identity key of an
    address. A person's name is keyed by ``same_name`` instead.
    """
    detector: str            # "llm" or "opf"
    start: int
    end: int
    placeholder: str         # "[PERSON_NAME]" | "[STREET_ADDRESS]"
    lemma: str               # canonical form for vault keying (addresses; names use same_name)


# Mapping from the LM's "type" field to the production placeholder syntax.
_TYPE_TO_PLACEHOLDER = {
    "PERSON_NAME": "[PERSON_NAME]",
    "STREET_ADDRESS": "[STREET_ADDRESS]",
}


# ======================================================================
# Name lemma normalization (pymorphy3 for RU, regex for EN)
# ======================================================================

# Lazy-init pymorphy3 analyzer — imported once on first use, ~200 ms cold.
_morph_analyzer = None
_morph_available = None


def _get_morph():
    global _morph_analyzer, _morph_available
    if _morph_available is None:
        try:
            import pymorphy3
            _morph_analyzer = pymorphy3.MorphAnalyzer()
            _morph_available = True
        except ImportError:
            _morph_available = False
            logger.info("pymorphy3 not installed; Russian name normalization disabled")
    return _morph_analyzer


_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")
_TITLE_RE = re.compile(r"^(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr)\.?\s+", re.IGNORECASE)
_POSSESSIVE_RE = re.compile(r"'s$")


def _normalize_person_lemma(span_text: str, lm_lemma: str) -> str:
    """Deterministic canonical form for a person name span.

    Russian (Cyrillic): split into words, run pymorphy3 on each,
    take normal_form (nominative), sort surname-first, lowercase, join.

    English (Latin): strip possessive 's, strip titles
    (Dr./Mr./Mrs./Ms./Prof.), lowercase, reorder "lastname firstname".

    Fallback: return lm_lemma unchanged (the LM's best guess).
    """
    text = span_text.strip()
    if not text:
        return lm_lemma

    # Russian path — pymorphy3
    if _CYRILLIC_RE.search(text):
        morph = _get_morph()
        if morph is None:
            return lm_lemma
        words = text.split()
        surnames = []
        non_surnames = []
        for word in words:
            parsed = morph.parse(word)[0]
            nf = parsed.normal_form
            if "Surn" in str(parsed.tag):
                surnames.append(nf)
            else:
                non_surnames.append(nf)
        # Canonical order: surnames first, then given names
        parts = surnames + non_surnames
        return " ".join(parts).lower()

    # English path — regex only
    text = _TITLE_RE.sub("", text)
    text = _POSSESSIVE_RE.sub("", text)
    words = text.split()
    if len(words) >= 2:
        # Reorder to "lastname firstname [middle ...]"
        parts = [words[-1]] + words[:-1]
    else:
        parts = words
    return " ".join(parts).lower()


# ======================================================================
# Name identity: one person, whatever form the name is typed in
# ======================================================================

# Words are split on spaces, commas and dots, so «И.П.» and «И. П.» are the same initials.
_NAME_WORD_SPLIT = re.compile(r"[\s,.]+")
# Stress marks (acute, grave) are not part of the word: «Ива́нов» is «Иванов».
_STRESS_RE = re.compile("[\u0300\u0301]")
_POSSESSIVE_WORD_RE = re.compile(r"['’]s$", re.IGNORECASE)
# Russian patronymic endings, for when pymorphy3 is absent.
_PATRONYMIC_RE = re.compile(r"(?:ович|евич|ьич|овн|евн|ичн)[а-я]{0,3}$")
# The board's gate for directory mode: lowercase Russian words, a hyphen inside a word.
_RUSSIAN_WORD_RE = re.compile(r"\b[а-яё]+(?:-[а-яё]+)*\b")
_GENDERS = frozenset({"masc", "femn"})
_morph_warned = False


def _strip_stress(word: str) -> str:
    if "\u0300" not in word and "\u0301" not in word:
        return word
    return unicodedata.normalize("NFC", _STRESS_RE.sub("", unicodedata.normalize("NFD", word)))


def _fold(word: str) -> str:
    return _strip_stress(word).casefold().replace("ё", "е")


@dataclass(frozen=True)
class NameWord:
    """One word of a name, with every nominative form it can stand for.

    ``forms`` holds the word case-folded with ё read as е and, for each
    pymorphy3 parse that is a singular noun or full adjective, that parse
    inflected to the nominative, keeping its gender. A plural reading is never
    turned into a singular one, and a short adjective, which has no case, is no
    reading. A word with ё is read in its е spelling too. ``nominative`` says the word as typed can already be a nominative
    (``gender`` is that reading's, when it has exactly one); a word with no
    singular noun or adjective parse counts as nominative of unknown gender, as
    rare surnames that pymorphy3 reads only as plurals and Latin words do.
    """

    folded: str
    forms: frozenset
    nominative: bool
    gender: str | None
    patronymic: bool


def _warn_no_morph() -> None:
    global _morph_warned
    if not _morph_warned:
        _morph_warned = True
        logger.warning("pymorphy3 is not installed: names are matched by letter case, ё and word order only")


def _name_word(word: str) -> NameWord:
    word = _strip_stress(word)
    folded = _fold(word)
    cyrillic = bool(_CYRILLIC_RE.search(word))
    morph = _get_morph() if cyrillic else None
    if morph is None:
        if cyrillic:
            _warn_no_morph()
        return NameWord(folded, frozenset({folded}), True, None, bool(_PATRONYMIC_RE.search(folded)))
    forms = {folded}
    singular = nominative = patronymic = False
    nominative_genders: set[str] = set()
    # ё is often typed as е, and pymorphy3 knows some surnames only in one spelling
    # («Карасёва» reads as a short adjective, «Карасева» as a surname): read both.
    spellings = [word] + ([word.replace("\u0451", "\u0435").replace("\u0401", "\u0415")]
                          if "\u0451" in word.casefold() else [])
    for parsed in (p for spelling in spellings for p in morph.parse(spelling)):
        grammemes = parsed.tag.grammemes
        if "Patr" in grammemes:
            patronymic = True
        if parsed.tag.POS not in ("NOUN", "ADJF") or "sing" not in grammemes:
            continue
        singular = True
        gender = grammemes & _GENDERS
        if "nomn" in grammemes:
            nominative = True
            nominative_genders |= gender
        inflected = parsed.inflect({"nomn", "sing"} | gender)
        if inflected is not None:
            forms.add(_fold(inflected.word))
    if not singular:
        nominative = True
    gender = next(iter(nominative_genders)) if len(nominative_genders) == 1 else None
    return NameWord(folded, frozenset(forms), nominative, gender, patronymic)


def name_forms(text: str, *, _cache: dict | None = None) -> tuple[NameWord, ...]:
    """One :class:`NameWord` per word of *text*, in the order typed.

    English titles (Dr, Mrs, ...) and a possessive are dropped, words are split
    on spaces and commas, and a trailing dot is dropped. ``_cache`` lets a
    caller that owns a session's names reuse parsed words; nothing is cached
    process-wide, so no raw name outlives its session here.
    """
    text = _TITLE_RE.sub("", (text or "").strip())
    words = []
    for raw in _NAME_WORD_SPLIT.split(text):
        raw = _POSSESSIVE_WORD_RE.sub("", raw).rstrip(".")
        if not raw:
            continue
        if _cache is None:
            words.append(_name_word(raw))
            continue
        word = _cache.get(raw)
        if word is None:
            word = _cache[raw] = _name_word(raw)
        words.append(word)
    return tuple(words)


def name_reads_nominative(words: tuple[NameWord, ...]) -> bool:
    """A name reads as a plain nominative when every word of it does."""
    return bool(words) and all(word.nominative for word in words)


def name_key(words: tuple[NameWord, ...]) -> str:
    """A name's exact identity key: its folded words, sorted, so any word order gives one key."""
    return "|".join(sorted(word.folded for word in words))


def _pair_all(left: list, right: list, fits) -> bool:
    """Every item of *left* pairs with a distinct item of *right* for which ``fits(item, other)``."""
    if len(left) > len(right):
        return False
    owner: dict[int, int] = {}

    def place(i: int, seen: set[int]) -> bool:
        # Move an earlier ambiguous pairing when its partner is needed here.
        for j, other in enumerate(right):
            if j in seen or not fits(left[i], other):
                continue
            seen.add(j)
            if j not in owner or place(owner[j], seen):
                owner[j] = i
                return True
        return False

    return all(place(i, set()) for i in range(len(left)))


def _set_aside_patronymic(a: tuple[NameWord, ...], b: tuple[NameWord, ...]):
    """Drop a patronymic present on one side only, while both names keep two words or more.

    The floor keeps a first name and patronymic («Иван Петрович») from joining
    a lone first name: a lone word never joins a full name.
    """
    in_a = [w for w in a if w.patronymic]
    in_b = [w for w in b if w.patronymic]
    if len(in_a) == 1 and not in_b and len(a) - 1 >= 2 and len(b) >= 2:
        return tuple(w for w in a if not w.patronymic), b
    if len(in_b) == 1 and not in_a and len(b) - 1 >= 2 and len(a) >= 2:
        return a, tuple(w for w in b if not w.patronymic)
    return a, b


def same_by_forms(a: tuple[NameWord, ...], b: tuple[NameWord, ...]) -> bool:
    """The words of two names pair by their forms, the plain-nominative rule aside.

    The known-value pass uses it to tell a person the nominative rule keeps apart
    from a known record («александра иванова» beside «Александр Иванов») from text
    that names nobody known.
    """
    a, b = _set_aside_patronymic(a, b)
    return len(a) == len(b) and _pair_all([w.forms for w in a], [w.forms for w in b],
                                          lambda x, y: not x.isdisjoint(y))


def _same_full(a: tuple[NameWord, ...], b: tuple[NameWord, ...]) -> bool:
    a, b = _set_aside_patronymic(a, b)
    if len(a) != len(b):
        return False
    a_nominative, b_nominative = name_reads_nominative(a), name_reads_nominative(b)
    if a_nominative and b_nominative:
        return sorted(w.folded for w in a) == sorted(w.folded for w in b)
    # A name that reads as a plain nominative stands only for itself.
    left = [frozenset({w.folded}) if a_nominative else w.forms for w in a]
    right = [frozenset({w.folded}) if b_nominative else w.forms for w in b]
    return _pair_all(left, right, lambda x, y: not x.isdisjoint(y))


def _words_of(name) -> tuple[NameWord, ...]:
    if isinstance(name, tuple) and all(isinstance(word, NameWord) for word in name):
        return name
    if isinstance(name, str):
        return name_forms(name)
    raise TypeError("same_name compares names given as text or as name_forms() tuples")


@dataclass(frozen=True)
class TypedName:
    """A typed name parsed once for directory mode, to compare against a whole list.

    Build it with :func:`typed_name` and pass it to ``same_name(typed, listed,
    partial=True)`` for every listed name. It lives as long as the caller keeps
    it; nothing is kept in the process.
    """

    text: str
    options: tuple | None  # each typed word's forms; None when a word is not Russian


def typed_name(text: str) -> TypedName:
    """Parse a typed name once for :func:`same_name` in directory mode."""
    if not isinstance(text, str):
        raise TypeError("typed_name takes a name given as text")
    words = " ".join(text.casefold().split()).replace(",", " ").split()
    words = [_strip_stress(word) for word in words]
    if not words or not all(_RUSSIAN_WORD_RE.fullmatch(word) for word in words):
        return TypedName(text, None)
    return TypedName(text, tuple(_name_word(word).forms for word in words))


def _same_in_directory(typed: TypedName, listed: str) -> bool:
    """The board's directory rule: each typed word's forms hold a distinct word of the listed name."""
    options = typed.options
    if not options:
        return False
    shown = _RUSSIAN_WORD_RE.findall(_strip_stress(" ".join(listed.casefold().split())).replace("ё", "е"))
    if len(shown) < len(options):
        return False
    return _pair_all(options, shown, lambda forms, word: word in forms)


def same_name(a, b, *, partial: bool = False) -> bool:
    """Whether two written names stand for the same person.

    Default, the vault's rule: a patronymic present on one side only is set
    aside; then every word of one name pairs with a distinct word of the other
    whose forms intersect, in any order. A name that reads as a plain
    nominative stands only for itself and is compared by its own folded words,
    so «Александра Иванова» never takes «Александром Ивановым», two different
    nominatives are two people, and a lone word never joins a full name.

    ``partial=True`` is the directory mode, for a caller that holds the whole
    staff or customer list and sees whether one person fits or several: *a* is
    what was typed and may have fewer words than *b*, the listed name; each
    typed word's forms must contain a distinct listed word, and the nominative
    rule is not applied. It answers False when *a* has a word that is not
    Russian, so the caller keeps its own exact or containment match, as the
    product's board does. Without pymorphy3 both modes compare letter case, ё
    and word order only.

    Both names are text; in the default mode a tuple from :func:`name_forms`
    is accepted too, and in directory mode a :func:`typed_name` for the typed
    name, so a caller going over a whole list parses it once. Anything else
    raises ``TypeError``.
    """
    if partial:
        if isinstance(a, str):
            a = typed_name(a)
        if not isinstance(a, TypedName) or not isinstance(b, str):
            raise TypeError("same_name(partial=True) compares a typed name (text or typed_name()) "
                            "with a listed name given as text")
        return _same_in_directory(a, b)
    words_a = _words_of(a)
    words_b = _words_of(b)
    if not words_a or not words_b:
        return False
    return _same_full(words_a, words_b)


# ======================================================================
# Prefilter — cheap pre-LM gate
# ======================================================================

# Tokens that look like person names but never are. Lowercased for matching.
_BRAND_DENYLIST_EN = frozenset({
    "apple", "tesla", "google", "microsoft", "amazon", "meta", "facebook",
    "twitter", "openai", "anthropic", "cloudflare", "aws", "azure", "github",
    "linux", "windows", "intel", "nvidia", "ibm", "oracle", "salesforce",
    "stripe", "shopify", "slack", "zoom", "netflix", "spotify", "uber", "lyft",
    "phoenix", "madison", "park", "plaza", "main", "broadway", "central",
})
_BRAND_DENYLIST_RU = frozenset({
    "яндекс", "газпром", "роскомнадзор", "сбер", "сбербанк", "тинькофф",
    "вконтакте", "одноклассники", "мегафон", "билайн", "мтс", "ростелеком",
    "лукойл", "роснефть", "новатэк",
})

# Address keywords. Presence of any one of these is enough to flip the
# prefilter to True regardless of capitalized-token analysis.
_ADDRESS_KEYWORDS_EN = (
    r"\b(?:street|st\.?|avenue|ave\.?|road|rd\.?|lane|ln\.?|drive|dr\.?|"
    r"boulevard|blvd\.?|court|ct\.?|place|pl\.?|square|sq\.?|"
    r"highway|hwy\.?|parkway|pkwy\.?|suite|ste\.?|apt\.?|apartment|"
    r"floor|building|bldg\.?|unit|po\s*box)\b"
)
_ADDRESS_KEYWORDS_RU = (
    r"(?:\bул\.?|улица|улицу|улице|проспект|пр-?т|пр\.|"
    r"переулок|пер\.|шоссе|бульвар|площадь|пл\.|"
    r"\bдом\b|\bд\.|\bкв\.|квартира|корпус|корп\.|строение|стр\.|"
    r"\bг\.|город)"
)

_ADDRESS_RE_EN = re.compile(_ADDRESS_KEYWORDS_EN, re.IGNORECASE)
_ADDRESS_RE_RU = re.compile(_ADDRESS_KEYWORDS_RU, re.IGNORECASE)

# Capitalized token finder. We check non-sentence-initial position by
# requiring at least one preceding non-space character on the same line.
_CAPITAL_EN = re.compile(r"(?<=\S\s)([A-Z][a-z]{2,})")
_CAPITAL_RU = re.compile(r"(?<=\S\s)([А-ЯЁ][а-яё]{2,})")

# Reference-token shape, so the prefilter does not count them as capitalized words.
_REF_TOKEN_RE = re.compile(r"\b[a-z_]+_ref:[a-z]{2}_[a-f0-9]{8}\b")


def _prefilter(text: str) -> bool:
    """Return True iff the text plausibly contains a name or address.

    Cheap regex check intended to skip the LM call entirely on obviously-
    negative inputs (version numbers, ticket IDs, technical noise).
    Returns True on the slightest doubt — false positives cost an LM
    call, false negatives cost a missed name. Tunable.
    """
    if not text or len(text.strip()) < 3:
        return False

    # Strip ref tokens before any analysis so they cannot trigger the
    # capitalized-token branch.
    stripped = _REF_TOKEN_RE.sub(" ", text)

    # Address keyword present anywhere -> definite pass.
    if _ADDRESS_RE_EN.search(stripped) or _ADDRESS_RE_RU.search(stripped):
        return True

    # Capitalized non-sentence-initial token outside the brand denylist
    # -> probable name. Sentence-initial tokens are excluded by the
    # lookbehind requiring a preceding non-space character.
    for match in _CAPITAL_EN.finditer(stripped):
        if match.group(1).lower() not in _BRAND_DENYLIST_EN:
            return True
    for match in _CAPITAL_RU.finditer(stripped):
        if match.group(1).lower() not in _BRAND_DENYLIST_RU:
            return True

    return False


# ======================================================================
# Public aliases — shared with sibling detectors (e.g. OPFPIIDetector)
# ======================================================================

# The canonical pymorphy3-based Russian lemma normalizer and the regex
# prefilter are both detector-agnostic: any second-pass PII detector that
# populates the vault needs the same normalization (deterministic vault keys) and
# benefits from the same cheap-negative gate. Re-exported without the
# underscore so other detectors import from a stable surface.
normalize_person_lemma = _normalize_person_lemma
prefilter = _prefilter
TYPE_TO_PLACEHOLDER = _TYPE_TO_PLACEHOLDER


