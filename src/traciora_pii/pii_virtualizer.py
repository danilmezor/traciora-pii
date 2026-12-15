"""PII virtualization layer: anonymize text with reversible ref tokens
and rehydrate them back to real values.
"""
from __future__ import annotations

import bisect
from contextlib import ExitStack
import logging
import re
import secrets
import unicodedata
import weakref
from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from ._detector_common import (
    NameWord,
    _fold,
    name_forms,
    name_key,
    name_reads_nominative,
    same_by_forms,
    same_name,
)
from ._latency import time_detector
from .pii import _uuid_spans, _without_refs, PIIFinding, detect_pii
from .pii_leak_guard import extract_strings
from .pii_vault import (
    _SEPARATORS_RE,
    BARE_ID_PATTERN,
    FRESH_NAME_SOURCE,
    ID_LETTERS,
    NORMALIZE_SEPARATORS,
    PARTIAL_REF_TOKEN_PATTERN,
    REF_HEADS,
    REF_TOKEN_PATTERN,
    KnownValue,
    KnownValues,
    PIIVaultStore,
    _normalize_value,
    _phone_digits_key,
)

if TYPE_CHECKING:
    from .config import PIIConfig

logger = logging.getLogger(__name__)


# Zero-width and invisible-formatting characters that attackers use to split
# PII across digit boundaries (e.g. `+49 30 1<U+200B>23 4567`) so the regex
# layer fails to match. Stripped before any other processing.
_ZERO_WIDTH_RE = re.compile("[\u200b‌‍⁠﻿]")


# The model sometimes copies just the ID. Outbound masking treats a bare
# match as a reference only if the current vault session holds that ID.
_RESTORABLE = re.compile(
    rf"{REF_TOKEN_PATTERN.pattern}|(?<!\w)(?<!_ref:){BARE_ID_PATTERN.pattern}(?!\w)"
)


# The other forms a model retypes a token in. The restore scans the text between
# whole tokens for them; each is restored only when this session issued its id.
_ID_DIGITS = r"[a-f0-9]{8}"
# A category's spelling before ``ref:``, in any letter case, at most 30 letters: the
# longest category and some to spare.
_HEAD_LETTERS = 30
_HEAD = rf"[A-Za-z_]{{0,{_HEAD_LETTERS}}}(?:ref|Ref|REF):"
_LOOSE_FORM = re.compile(
    # A category of any spelling, a wrong or an invented one, or a cut token's tail
    # (``ress_ref:``, ``ref:``, or ``:`` glued to the token before), before the id or
    # before its digits alone.
    # The head starts a word, or right after an id's eight digits (a tail glued to the
    # token before it), never inside a word: letters before it stay as written. It is
    # at most a category's length, so a long run of letters costs no rescanning.
    rf"(?P<head>(?:(?<![A-Za-z0-9_])|(?<=[a-f0-9]{{8}})){_HEAD}|(?<=[a-f0-9]{{8}}):(?=[a-z]{{2}}_))"
    rf"(?:(?P<letters>[a-z]{{2}})_)?(?P<digits>{_ID_DIGITS})(?![a-f0-9])"
    # The id alone: pe_1a2b3c4d, also with a cut tail glued after it.
    rf"|(?<!\w)(?<!_ref:)(?P<bare_letters>[a-z]{{2}})_(?P<bare_digits>{_ID_DIGITS})(?:(?!\w)|(?=_?ref:))"
    # Its eight digits alone, never inside a longer identifier: a UUID, a version, a path.
    rf"|(?<![\w#@])(?<!\w[-./:])(?P<lone_digits>{_ID_DIGITS})(?![\w@])(?![-./:]\w)"
)
_HEX8_END = re.compile(r"[a-f0-9]{8}\Z")
# Between the forms the restore reads, a piece it cannot read: a ``_ref:`` piece with no
# id (its head in any letter case), a bare ``ref:`` before an id's start, or an id glued
# to other characters (``pe_1a2b3c4dph_…``). Which of these is a token's shape is
# settled by ``_ShapeRule``.
_GAP_SHAPE = re.compile(
    rf"(?P<head>(?i:[a-z_]{{0,{_HEAD_LETTERS}}}_ref:))(?i:[a-z0-9_]{{0,11}})"
    rf"|(?<![A-Za-z_])ref:(?P<ref_letters>[a-z]{{2}})_[a-f0-9]{{1,8}}"
    rf"|(?:(?<![A-Za-z])|(?<=[a-f0-9]{{8}}))(?P<letters>(?i:[a-z]{{2}}))_(?P<digits>(?i:{_ID_DIGITS}))"
)
# Text that is an address or a file name around an id: an email, a URL, a path.
_ADDRESS_RUN = re.compile(r"(?:://|@)")
# A token's id stands as a whole word. Glued to it on the left, only a token's own eight digits
# (``pe_1a2b3c4dph_…``); on the right, only the start of another token or of a cut head
# (``…ph_1a2b``, ``…ress_ref:``).
_TOKEN_BEFORE = re.compile(r"[A-Za-z]{2}_[A-Fa-f0-9]{8}\Z")
_TOKEN_AFTER = re.compile(r"[a-z]{2}_[a-f0-9]|(?i:[a-z_]{0,30}ref:)")


class _ShapeRule:
    """What tells a token's shape from an ordinary code that looks like one.

    A token's id is lowercase, its two letters are a category's (``ID_LETTERS``), and a
    ``…_ref:`` head is the end of a category's own head (``REF_HEADS``: ``ress_ref:`` is
    a cut ``street_address_ref:``). So ``po_12345678``, ``AB_12345678``, ``booking_ref:``
    and ``payment_ref:A12`` are text. An id inside an email, a URL or a file name
    (``pe_1a2b3c4d@example.com``, ``…/p/st_1a2b3c4d``, ``in_20261209.pdf``) is text too,
    and so is one that is not a whole word (``backup_st_1a2b3c4d``, ``st_1a2b3c4d_v2``,
    ``C:\\exports\\da_1a2b3c4d``). Eight decimal digits no session issued are a date or
    a counter (``st_20261209``), not an id: about 2.3% of ids are all decimal, and such a
    token of another session is left as written and not reported.
    Eight digits this session issued are a shape whatever is written around them.
    """

    def __init__(self, issued_digits: Callable[[str], bool]) -> None:
        self.issued = issued_digits

    @staticmethod
    def real_head(head: str) -> bool:
        head = head.lower()
        return any(known.endswith(head) for known in REF_HEADS)

    def an_id(self, text: str, left: int, right: int, letters: str, digits: str) -> bool:
        # An issued id in any letter case is this session's (a model capitalises at a sentence
        # start); an id no session issued is a shape only as the vault writes it, lowercase.
        if self.issued(digits.lower()):
            return True
        if digits.isdigit():
            return False
        return (letters in ID_LETTERS and digits == digits.lower() and _whole_word(text, left, right)
                and not _in_address(text, left, right))

    def a_ref(self, head: str, letters: str | None, digits: str, fits: int) -> bool:
        if fits > 0 or self.issued(digits) or (letters is not None and letters in ID_LETTERS):
            return True
        return head.lower().endswith("_ref:") and self.real_head(head)


def _whole_word(text: str, left: int, right: int) -> bool:
    """Whether the id ``text[left:right]`` stands as a word of its own (see ``_TOKEN_BEFORE``)."""
    before, after = text[left - 1:left], text[right:right + 1]
    if before and (before.isalnum() or before in "_\\/") and not _TOKEN_BEFORE.search(text, max(0, left - 11), left):
        return False
    return not (after and (after.isalnum() or after == "_") and not _TOKEN_AFTER.match(text, right))


def _in_address(text: str, left: int, right: int) -> bool:
    """Whether ``text[left:right]`` sits in an email, a URL, a path or a file name."""
    before, after = text[left - 1:left], text[right:right + 2]
    if before in ("/", "@", ".") or after[:1] == "@" or (after[:1] == "." and after[1:2].isalnum()):
        return True
    # The run of characters the id sits in, cut at spaces and at the punctuation that separates
    # values (a JSON field, a list, a quote), so an address earlier in a run hides nothing.
    run = re.search(r"[^\s\"'<>(){}\[\],;|]*\Z", text[max(0, left - 200):left]).group()
    return bool(_ADDRESS_RUN.search(run))


class TokenShape(NamedTuple):
    """A token shape the restore leaves in a text: where it is, as written, and its form.

    *form* is ``token`` (a whole token of no id this session holds), ``ref`` (any
    other ``…ref:`` form: a wrong or invented category, a cut tail), ``id`` (an id
    alone), ``digits`` (eight digits this session issued that the restore could not
    pick one id for) or ``remnant`` (a ``_ref:`` piece with no id).
    """

    start: int
    end: int
    text: str
    form: str


def _protected_refs(
    text: str, read_known: Callable[[], KnownValues],
) -> Iterator[tuple[re.Match[str], str | None]]:
    """Find existing refs, with the full spelling of a uniquely held shorthand."""
    shorthand: dict[str, str | None] | None = None
    for match in _RESTORABLE.finditer(text):
        token = match.group()
        if ":" in token:
            yield match, None
            continue
        if shorthand is None:
            shorthand = {}
            for value in read_known().values:
                short = value.ref_token.split(":", 1)[1]
                # One token can hold several forms of a value; only two tokens make it ambiguous.
                held = shorthand.get(short, value.ref_token)
                shorthand[short] = value.ref_token if held == value.ref_token else None
        if token in shorthand:
            yield match, shorthand[token]


def _loose_forms(text: str, start: int, end: int, by_id: Callable[..., tuple[str | None, int]],
                 rule: _ShapeRule) -> Iterator[tuple[int, int, str | None, str, bool]]:
    """The looser token forms in ``text[start:end]``, between whole tokens (see ``_token_forms``)."""
    for match in _LOOSE_FORM.finditer(text, start):
        if match.end() > end:
            break
        written = match.group()
        if match.group("head") is not None:
            head, letters = match.group("head"), match.group("letters")
            left = match.start()
            if "_" not in head and len(head) >= 12 and _HEX8_END.search(head, 0, len(head) - 4):
                # «deadbeefref:pe_…»: the eight letters are text, and a tail is glued to them.
                left, head = match.end("head") - 4, head[-4:]
                written = text[left:match.end()]
            category = head[:-len("_ref:")].lower() if head.lower().endswith("_ref:") else None
            raw, fits = by_id(written, letters, match.group("digits"), category)
            # ``client_ref:pe_…``, ``ress_ref:…`` or ``ref:st_…`` is a token's shape;
            # ``ref:`` or ``commit_ref:`` and eight digits no session issued is ordinary
            # text (a git ref).
            shape = rule.a_ref(head, letters, match.group("digits"), fits)
            if raw is None and shape:
                logger.warning("PII vault: unresolved ref token %s", written)
            yield left, match.end(), raw, "ref", shape
        elif match.group("bare_digits") is not None:
            raw, _ = by_id(written, match.group("bare_letters"), match.group("bare_digits"), None)
            yield match.start(), match.end(), raw, "id", rule.an_id(
                text, match.start(), match.end(), match.group("bare_letters"), match.group("bare_digits"))
        else:
            raw, fits = by_id(written, None, match.group("lone_digits"), None)
            yield match.start(), match.end(), raw, "digits", fits > 0


def _remnants(text: str, start: int, end: int, rule: _ShapeRule) -> Iterator[TokenShape]:
    """The pieces of a token in one gap between the forms the restore reads, the gap read on
    its own: a piece glued to the next token (``person_name_ref:pe_1a2b`` right before
    it) ends where that token starts. See ``_GAP_SHAPE`` and ``_ShapeRule``."""
    for match in _GAP_SHAPE.finditer(text, start, end):
        if match.group("head") is not None:
            if rule.real_head(match.group("head")):
                yield TokenShape(match.start(), match.end(), match.group(), "remnant")
        elif match.group("ref_letters") is not None:
            if match.group("ref_letters") in ID_LETTERS:
                yield TokenShape(match.start(), match.end(), match.group(), "remnant")
        elif rule.an_id(text, match.start(), match.end(), match.group("letters"), match.group("digits")):
            yield TokenShape(match.start(), match.end(), match.group(), "id")


def _normalize_input(text: str) -> str:
    """Strip zero-width evasion markers and NFKC-normalize."""
    if not text:
        return text
    return unicodedata.normalize("NFKC", _ZERO_WIDTH_RE.sub("", text))


class _SecondPassDetector(Protocol):
    """Duck-typed protocol for a second-pass PII detector.

    ``OPFPIIDetector`` and ``LLMPIIDetector`` both match this shape.
    """

    def detect(self, text: str) -> list:  # returns List[LLMFinding]
        ...


class PIIVirtualizer:
    """Anonymize PII in text/structured data with vault-backed ref tokens,
    and rehydrate refs back to raw values.

    Before any detector runs, every value the session already tokenized is
    replaced by its token wherever it appears in the text, so a value never
    goes back to the model because a detector missed it this time.

    The first detector pass is always the regex layer (``detect_pii``). An optional
    second pass runs a bidirectional token classifier (a fine-tuned OPF
    model) over the regex-tokenized output to catch names, addresses, and
    other entities regex structurally can't handle. The fine-tune training
    includes regex placeholder tokens as hard negatives, so the second
    pass does not re-tag content the regex already tokenized.
    """

    def __init__(
        self,
        vault: PIIVaultStore,
        *,
        second_pass_detector: _SecondPassDetector | None = None,
        excluded_categories: Iterable[str] | None = None,
        config: PIIConfig | None = None,
        map_text: Callable[[Any, Callable[[str], str]], Any] | None = None,
        exempt_values: Callable[[], Iterable[str]] | None = None,
    ):
        from ._masking_policy import resolve_exclusions
        self._config = config
        self._map_text = map_text
        self._exempt_values = exempt_values
        self._excluded_categories = resolve_exclusions(
            config.detector.excluded_categories
            if config is not None and excluded_categories is None else excluded_categories
        )
        self._vault = vault
        self._second_pass = second_pass_detector
        # Each version has its exact matcher. Append-only versions share a base
        # under the vault's weak session anchor, just like the name index.
        self._matcher_bases: weakref.WeakKeyDictionary[Any, tuple[int, _KnownValueMatcher]] = (
            weakref.WeakKeyDictionary()
        )
        self._known_matchers: weakref.WeakKeyDictionary[KnownValues, _KnownValueMatcher | None] = (
            weakref.WeakKeyDictionary()
        )
        # Name index per cached vault session, held as weakly: it grows with the
        # session's rows and dies when the vault drops or reloads the session.
        self._name_indexes: weakref.WeakKeyDictionary[Any, _NameIndex] = weakref.WeakKeyDictionary()

    # ------------------------------------------------------------------
    # Anonymize (raw PII → ref tokens)
    # ------------------------------------------------------------------

    def mask_known_text(self, session_scope_key: str, text: str) -> str:
        """Replace only complete literal values already held for this session.

        For editable instructions around product text. Do not detect new values,
        learn spellings or send the text through a model.
        """
        known = self._vault.known_values(session_scope_key)
        values = _exact_values(known, self._excluded_categories)
        if not values:
            return text
        allowed = _exempt_spans(text, _exempt_pattern(self._exempt_values))
        tokens = [match.span() for match, _ in _protected_refs(text, lambda: known)]
        parts = []
        cursor = 0
        # Prefer the longest whole value at a given start, e.g. a full name.
        spans = _exact_spans(text, values)
        for start, end, value in sorted(spans, key=lambda span: (span[0], -span[1])):
            if start < cursor or _inside_exemption(start, end, allowed):
                continue
            if any(left < end and start < right for left, right in tokens):
                continue
            parts.extend((text[cursor:start], value.ref_token))
            cursor = end
        return "".join([*parts, text[cursor:]])

    def _matcher(self, known: KnownValues) -> _KnownValueMatcher | None:
        if known in self._known_matchers:
            return self._known_matchers[known]
        # The vault reuses an anchor only when the old rows are an unchanged prefix.
        # A rollback, eviction or reload gets another one. Keep at most two patterns
        # per version, rebuilding the base once the recent part has grown.
        base = self._matcher_bases.get(known.anchor) if known.anchor is not None else None
        size = len(known.values)
        if base and 0 < size - base[0] < 32:
            recent = _KnownValueMatcher.build(known.values[base[0]:], self._excluded_categories)
            matcher = base[1].with_recent(recent) if recent else base[1]
        else:
            matcher = _KnownValueMatcher.build(known.values, self._excluded_categories)
            if known.anchor is not None and matcher is not None and size >= 16:
                self._matcher_bases[known.anchor] = size, matcher
        self._known_matchers[known] = matcher
        return matcher

    def _replace_known_values(self, session_scope_key: str, text: str, exempt: re.Pattern | None,
                              *, learn: bool = True, deferred: list | None = None) -> str:
        known = self._vault.known_values(session_scope_key)
        if not known.values:
            return text
        matcher = self._matcher(known)
        if matcher is None:
            return text
        # Case-form windows first, longest first: a stored two-word form («полозову
        # ивану», a token of its own) must not take the front of a longer known
        # name («полозову ивану ренатовичу») and leave the rest as text.
        text = self._replace_known_name_forms(session_scope_key, text, exempt, learn=learn)
        token_spans = [match.span() for match, _ in _protected_refs(text, lambda: known)]
        fresh = self._name_index(session_scope_key).fresh_nominatives if deferred is not None else frozenset()
        return matcher.replace(text, _exempt_spans(text, exempt), token_spans, deferred, fresh)

    def _replace_known_name_forms(self, scope: str, text: str, exempt: re.Pattern | None,
                                  *, learn: bool = True) -> str:
        """A known person's full name in another case form, in text the detector misses.

        A window is exactly as many adjacent Cyrillic words as a known record has
        (one fewer when the record has a patronymic), separated by plain spaces
        only, not glued to an address (``. - + @ /`` and a word character), not
        crossing a token, a site name or a regex finding, and not written with
        every word capitalised (that is the detector's). At least one of its words
        must have no ordinary, non-name reading. Then:

        - it fits exactly one record under the vault's rule: that person's token;
        - it fits several records, or its words fit a record the plain-nominative
          rule refuses: a token of its own (it is a person either way);
        - it fits no record: it stays text.

        The matched text is kept as a form. With *learn* False (a speculative
        pass) nothing is written: only windows of a known person are replaced.
        """
        index = self._name_index(scope)
        if not index.window_lengths:
            return text
        from ._detector_common import _get_morph, _warn_no_morph

        morph = _get_morph()
        if morph is None:
            _warn_no_morph()
            return text
        read_known = partial(self._vault.known_values, scope)
        blocked = _merged_spans([match.span() for match, _ in _protected_refs(text, read_known)]
                                + _exempt_spans(text, exempt))
        runs: list[list[re.Match]] = []
        previous = None
        j = 0
        for word in _NAME_WORD_RE.finditer(text):
            # Both lists are sorted: one pointer, no rescan.
            while j < len(blocked) and blocked[j][1] <= word.start():
                j += 1
            if j < len(blocked) and blocked[j][0] < word.end():
                previous = None
                continue
            if previous is not None and _SPACES_RE.fullmatch(text, previous.end(), word.start()):
                runs[-1].append(word)
            else:
                runs.append([word])
            previous = word
        lengths = sorted(index.window_lengths, reverse=True)
        found: list[tuple[int, int, str | None, tuple]] = []
        for run in runs:
            i = 0
            while i < len(run):
                for n in lengths:
                    if i + n > len(run):
                        continue
                    left, right = run[i].start(), run[i + n - 1].end()
                    if _glued(text, left, right):
                        continue
                    match = index.window_match(text, run[i:i + n], morph)
                    if match is not None:
                        found.append((left, right, *match))
                        i += n
                        break
                else:
                    i += 1
        if not found:
            return text
        findings = [(f.start, f.end) for f in detect_pii(text, excluded_categories=self._excluded_categories,
                                                         config=self._config)]
        found = [f for f in found if not any(f[0] < end and start < f[1] for start, end in findings)]
        if not learn:
            found = [f for f in found if f[2] is not None]
        if not found:
            return text
        parts, pos = [], 0
        with ExitStack() as stack:
            if learn:
                stack.enter_context(self._vault.batch())
            for start, end, token, refused in found:
                raw = text[start:end]
                if learn and token is not None:
                    self._vault.add_form(scope, token, raw, source="anonymize-known")
                elif token is None:
                    token = self._fresh_name_token(scope, raw, refused)
                parts += [text[pos:start], token]
                pos = end
        parts.append(text[pos:])
        return "".join(parts)

    def anonymize_text(self, session_scope_key: str, text: str) -> str:
        """Replace raw PII spans in *text* with deterministic ref tokens.

        Three passes compose. Every value the session's vault already holds
        is replaced by its token wherever it appears; then the regex layer;
        then the optional second pass over the tokenized output. The
        detector passes write through the same vault, so downstream
        rehydration is identical.
        """
        return self._anonymize_text(session_scope_key, text, _exempt_pattern(self._exempt_values))

    def _anonymize_text(self, session_scope_key: str, text: str, exempt: re.Pattern | None,
                        predicted: dict[str, list] | None = None) -> str:
        return self._anonymize_many(session_scope_key, [text], exempt, predicted)[0]

    def _anonymize_many(self, scope: str, texts: list[str], exempt: re.Pattern | None,
                        predicted: dict[str, list] | None = None,
                        keys: list[str | None] | None = None) -> list[str]:
        """Anonymize the texts of one message or tool result together.

        Each text goes through the known-value pass, the regex layer and the
        second pass on its own; the names all the texts hold are then decided
        together, so a token two people in the result both fit is contested
        across the whole result, whatever its shape or order. A last known-value
        pass catches, in every text, a name decided in another one.
        """
        deferred: list = []
        # A name found in an earlier text reaches a later text's detector as a
        # token, as it did when each text was decided before the next: a
        # provisional one, swapped for the decided token at the end. A detector
        # that joins adjacent names then still sees him apart from her.
        provisional: dict[str, str] = {}
        staged = []
        for text, key in zip(texts, keys or [None] * len(texts), strict=True):
            result, spans = self._stage_text(scope, text, exempt, predicted, deferred, provisional, key)
            staged.append((result, spans))
            for start, end, placeholder, *_ in spans:
                if placeholder == "[PERSON_NAME]" and result[start:end] not in provisional:
                    provisional[result[start:end]] = self._provisional_token(scope, texts, provisional)
        # A full name one text holds whole is whole wherever the pass found only part of it.
        full = {text[start:end] for text, spans in staged for start, end, placeholder, *_ in spans
                if placeholder == "[PERSON_NAME]" and len(_NAME_WORD_RE.findall(text[start:end])) > 1}
        if full:
            staged = [(text, _whole_names(text, spans, full)) for text, spans in staged]
        # A name merged into a longer span still gets its own token (see _merge_overlaps).
        raws = [text[start:end] for text, spans in staged
                for span in spans for start, end, placeholder, *_ in (span, *span[4])
                if placeholder == "[PERSON_NAME]"]
        if not any(spans for _, spans in staged):
            out = [text for text, _ in staged]
            return [self._replace_known_values(scope, t, exempt) if t else t for t in out] if deferred else out
        # Inference above runs outside the vault lock; the token writes share
        # one transaction of their own.
        with self._vault.batch():
            names = self._name_tokens(scope, raws)
            out = [self._substitute(scope, text, spans, names) for text, spans in staged]
        for raw, stand_in in provisional.items():
            out = [text.replace(stand_in, names[raw]) for text in out]
        # A span decided in one text (a name, an address the detector marked only
        # there) is replaced in every other text that holds it.
        return [self._replace_known_values(scope, text, exempt) if text else text for text in out]

    def _provisional_token(self, scope: str, texts: list[str], taken: dict[str, str]) -> str:
        """A name token that names nothing yet: in no text, the vault and no other stand-in."""
        while True:
            token = f"person_name_ref:pe_{secrets.token_hex(4)}"
            if (token not in taken.values() and not any(token in text for text in texts)
                    and self._vault.resolve_token(scope, token) is None):
                return token

    def _stage_text(self, session_scope_key: str, text: str, exempt: re.Pattern | None,
                    predicted: dict[str, list] | None, deferred: list | None = None,
                    provisional: dict[str, str] | None = None, key: str | None = None) -> tuple[str, list]:
        """One text through every pass but the name decisions: the text, and the
        second pass's spans in it (names undecided)."""
        if not text:
            return text, []

        text = _normalize_input(text)
        # Values this session already holds become their tokens first, so a
        # value the detectors would miss in this text (a plate without its
        # keyword, a name the model does not catch twice) never goes back
        # out as text.
        text = self._replace_known_values(session_scope_key, text, exempt,
                                          deferred=deferred if self._second_pass is not None else None)
        # If clipping puts another ref beside a shorthand, its original word
        # boundary disappears. Give it its full spelling while it still has one.
        text = self._expand_known_shorthand(session_scope_key, text)
        merged = self._regex_findings(session_scope_key, text, exempt, key)

        # Build result from right to left to preserve offsets. One vault
        # transaction for the whole loop: one commit, nothing left on failure.
        result = text
        with self._vault.batch():
            for finding in reversed(merged):
                raw = text[finding.start:finding.end]
                ref_token = self._vault.get_or_create_token(
                    session_scope_key,
                    finding.placeholder,
                    raw,
                    source="anonymize",
                )
                result = result[:finding.start] + ref_token + result[finding.end:]

        # Second pass on the regex-tokenized text. A failure propagates: a
        # turn the configured detector did not cover is never returned.
        if self._second_pass is None:
            return result, []
        kept: list[tuple[int, int]] = []
        if provisional:
            result, kept = _put_provisional(result, provisional)
        if predicted is not None and result in predicted:
            opf_findings = predicted[result]
        else:
            with time_detector(f"second_pass_{type(self._second_pass).__name__}"):
                opf_findings = self._second_pass.detect(result) or []
            if predicted is not None:
                predicted[result] = opf_findings
        spans = self._second_pass_spans(session_scope_key, result, exempt, opf_findings, kept)
        return result, self._read_name_field(result, exempt, spans)

    def _read_name_field(self, text: str, exempt: re.Pattern | None, spans: list) -> list:
        """*spans*, or one name over the whole of *text* when it is a field that holds only a short
        name the pass found single words of and the pass reads it whole in a carrier sentence.

        The encoder reads «Ida Voss accepted …» whole and finds only «Voss» in «Ida Voss» alone; it
        reads a name more surely in a sentence than as a field of two short words. Only a field the
        pass already found a name in is read again, so a field of capitalised words in which it
        finds no name («Main Office») is never put to it as a name.
        """
        if (not spans or not _NAME_FIELD.fullmatch(text) or _exempt_spans(text, exempt)
                or any(span[2] != "[PERSON_NAME]" or " " in text[span[0]:span[1]] for span in spans)):
            return spans
        before, after = _NAME_CARRIER["ru" if _CYRILLIC_RE.search(text) else "en"]
        with time_detector(f"second_pass_{type(self._second_pass).__name__}"):
            found = self._second_pass.detect(f"{before}{text}{after}") or []
        start, end = len(before), len(before) + len(text)
        if not any(f.placeholder == "[PERSON_NAME]" and f.start <= start and end <= f.end for f in found):
            return spans
        return [(0, len(text), "[PERSON_NAME]", None, tuple(part for span in spans for part in (span[:4], *span[4])))]

    def _expand_known_shorthand(self, scope: str, text: str) -> str:
        read_known = partial(self._vault.known_values, scope)
        for match, full in reversed(list(_protected_refs(text, read_known))):
            if full is not None:
                text = text[:match.start()] + full + text[match.end():]
        return text

    def _regex_findings(self, scope: str, text: str, exempt: re.Pattern | None,
                        key: str | None = None) -> list[PIIFinding]:
        # A structured leaf's field name is its context: "phone", "oldPrice", "birth_date".
        findings = detect_pii(text, excluded_categories=self._excluded_categories, config=self._config,
                              context=key)
        if not findings:
            return []
        read_known = partial(self._vault.known_values, scope)
        ref_spans = [match.span() for match, _ in _protected_refs(text, read_known)]
        exempt_spans = _exempt_spans(text, exempt)
        # An email or URL can cross an existing token. Keep its maskable
        # pieces separate so restoration reads them in order.
        pieces = (PIIFinding(finding.detector, start, end, finding.placeholder)
                  for finding in findings
                  if not _inside_exemption(finding.start, finding.end, exempt_spans)
                  for start, end in _outside_tokens(finding.start, finding.end, ref_spans))
        return _merge_findings(sorted(pieces, key=lambda finding: (finding.start, finding.end)))

    def _second_pass_spans(self, session_scope_key: str, text: str, exempt: re.Pattern | None,
                           opf_findings: list, kept: list[tuple[int, int]] = ()) -> list:
        """The second pass's findings as (start, end, placeholder, lemma) spans of *text*, and
        each name *kept* for the detector (see ``_put_provisional``) that no name found holds."""
        if not opf_findings and not kept:
            return []

        # Pre-compute the set of existing ref-token spans in the text.
        # The second-pass detector's training includes these as hard
        # negatives, but empirically the model can still emit spans that
        # overlap a ref token (e.g. tagging the hex suffix of
        # ``phone_ref:ph_ad3a2c1a`` as a different class). Any such
        # overlap would corrupt the vault — skip defensively.
        read_known = partial(self._vault.known_values, session_scope_key)
        ref_spans = [match.span() for match, _ in _protected_refs(text, read_known)]
        exempt_spans = _exempt_spans(text, exempt)

        identifiers = _uuid_spans(_without_refs(text))
        from ._masking_policy import category_is_excluded
        spans = []
        for finding in opf_findings:
            if category_is_excluded(finding.placeholder, self._excluded_categories):
                continue
            if any(finding.start < end and start < finding.end for start, end in ref_spans):
                continue
            if _inside_exemption(finding.start, finding.end, exempt_spans):
                continue
            start, end = finding.start, finding.end
            if finding.placeholder == "[PERSON_NAME]":
                # One finding, one person: a name never spans a cell or a list.
                spans.extend((left, right, finding.placeholder, None)
                             for left, right in _cut_name(text, start, end)
                             if not _inside_exemption(left, right, exempt_spans))
                continue
            if finding.placeholder == "[PHONE]":
                for left, right in identifiers:
                    if right <= start:
                        continue
                    if left >= end:
                        break
                    if start < left:
                        spans.append((start, left, finding.placeholder, None))
                    start = right
            if start < end:
                # The detector's lemma describes its original span, never a clipped phone.
                spans.append((start, end, finding.placeholder, finding.lemma if start == finding.start else None))
        # A kept name the detector did not take into a longer one is a name of its own, as its
        # stand-in token would have been.
        names = [(start, end) for start, end, placeholder, _ in spans if placeholder == "[PERSON_NAME]"]
        spans.extend((start, end, "[PERSON_NAME]", None) for start, end in kept
                     if not any(left <= start and end <= right for left, right in names))
        return _merge_overlaps(spans)

    def _substitute(self, scope: str, text: str, spans: list, names: dict[str, str]) -> str:
        """Put the tokens in: names as decided, every other span through the vault."""
        result = text
        for start, end, placeholder, lemma, parts in sorted(spans, key=lambda s: (s[0], s[1]), reverse=True):
            # Each finding merged into this span keeps its own value in the vault, so the
            # known-value pass still finds it written alone in a later text.
            for left, right, kind, own_lemma in parts:
                if kind != "[PERSON_NAME]":
                    self._vault.get_or_create_token(scope, kind, text[left:right], source="anonymize-opf",
                                                    normalization_key=own_lemma)
            raw = text[start:end]
            if placeholder == "[PERSON_NAME]":
                ref_token = names[raw]
            else:
                ref_token = self._vault.get_or_create_token(
                    scope, placeholder, raw, source="anonymize-opf", normalization_key=lemma)
            result = result[:start] + ref_token + result[end:]
        return result

    def _name_index(self, scope: str) -> _NameIndex:
        known = self._vault.known_values(scope)
        if known.anchor is None:
            return _NameIndex()
        index = self._name_indexes.get(known.anchor)
        if index is None:
            index = self._name_indexes[known.anchor] = _NameIndex()
        index.extend(known, partial(self._vault.token_source, scope))
        return index

    def _name_tokens(self, scope: str, raws: list[str]) -> dict[str, str]:
        """The token of each name found in one text or tool result, decided the same in any order.

        A known token that two different people in this text both fit is
        contested: neither joins it, so a typed «Ивану Сидорову» is never handed
        to one of two namesakes listed after it. Names that read as a plain
        nominative (records) are decided first, then the rest, each group in
        the order of its keys, so the list's order changes nothing.
        """
        if not raws:
            return {}
        index = self._name_index(scope)
        parsed = {raw: name_forms(raw, _cache=index.words) for raw in dict.fromkeys(raws)}
        fitting: dict[str, list[str]] = {}
        for raw, words in parsed.items():
            if words:
                for token in index.candidates(words):
                    fitting.setdefault(token, []).append(raw)
        contested = {
            token for token, fit in fitting.items()
            if any(not same_name(parsed[x], parsed[y]) for i, x in enumerate(fit) for y in fit[i + 1:])
        }
        order = sorted(parsed, key=lambda raw: (not name_reads_nominative(parsed[raw]),
                                                name_key(parsed[raw]), raw))
        return {raw: self._name_token(scope, raw, contested) for raw in order}

    def _name_token(self, scope: str, raw: str, contested: frozenset | set = frozenset()) -> str:
        """The token of a person's name, whatever form it is written in.

        The exact key (folded words, any order) first; then the session's known
        names through the matcher (see ``_NameIndex.candidates``), leaving out
        *contested* tokens. One candidate: its token, and this form is recorded
        under it. None or several: a new token. The token shows the record's
        form once a plain nominative form has been seen.
        """
        index = self._name_index(scope)
        words = name_forms(raw, _cache=index.words)
        if not words:
            return self._vault.get_or_create_token(scope, "[PERSON_NAME]", raw, source="anonymize-opf")
        # The prefix keeps the key from ever equalling a lemma stored before it:
        # a woman's old lemma can read as a man's sorted words.
        key = "name:" + name_key(words)
        token = self._vault.find_token(scope, "[PERSON_NAME]", key)
        if token is not None and index.fresh.get(token) and name_reads_nominative(words):
            token = None  # see candidates(): a record never joins such a token
            key = f"name:{name_key(words)}#record"
            token = self._vault.find_token(scope, "[PERSON_NAME]", key)
        if token is None:
            candidates = [t for t in index.candidates(words) if t not in contested]
            if len(candidates) == 1:
                token = candidates[0]
        if token is None:
            return self._vault.get_or_create_token(scope, "[PERSON_NAME]", raw, source="anonymize-opf",
                                                   normalization_key=key)
        show = False
        if name_reads_nominative(words):
            shown = self._vault.resolve_token(scope, token)
            show = shown is not None and not name_reads_nominative(name_forms(shown, _cache=index.words))
        self._vault.add_form(scope, token, raw, show=show, source="anonymize-opf")
        return token

    def _fresh_name_token(self, scope: str, raw: str, refused: tuple) -> str:
        """A person's token of its own for a window the known records *refused* contest.

        Every form the same set of records contests shares one token («ивану
        сидорову», «ивана сидорова» with two namesakes known). It is marked so it
        never counts as a record: its text may read as a nominative («роман
        волкова»), and as a record it would split the real person's later forms.
        """
        key = "fresh:" + "|".join(sorted(refused))
        token = self._vault.find_token(scope, "[PERSON_NAME]", key)
        if token is None:
            return self._vault.get_or_create_token(scope, "[PERSON_NAME]", raw, source=FRESH_NAME_SOURCE,
                                                   normalization_key=key)
        self._vault.add_form(scope, token, raw, source=FRESH_NAME_SOURCE)
        return token

    def anonymize_structured(self, session_scope_key: str, payload: Any) -> Any:
        """Recursively anonymize PII in dicts, lists, and strings."""
        exempt = _exempt_pattern(self._exempt_values)
        predicted = None
        detect_many = getattr(self._second_pass, "detect_many", None)
        if detect_many is not None:
            # Predict byte-identical second-pass inputs without learning new
            # values. The ordinary in-order walk can learn a token in one leaf
            # and change a later leaf. A changed detector input is read afresh.
            candidates = dict.fromkeys(
                self._expand_known_shorthand(
                    session_scope_key,
                    self._replace_known_values(session_scope_key, _normalize_input(text), exempt, learn=False, deferred=[]),
                )
                for text in extract_strings(payload) if text)
            # The second pass only sees input the regex pass has covered.
            # A candidate needing new vault tokens waits for the ordered walk.
            texts = [text for text in candidates if not self._regex_findings(session_scope_key, text, exempt)]
            if texts:
                try:
                    with time_detector(f"second_pass_{type(self._second_pass).__name__}"):
                        findings = detect_many(texts)
                    predicted = dict(zip(texts, findings, strict=True))
                except Exception as exc:
                    # A speculative input can differ from what the ordered
                    # pass will see. Retry actual inputs without logging text.
                    logger.warning("PII detector batch failed (%s); retrying actual inputs", type(exc).__name__)
        # Each leaf is read with its field's name (see _walk_keyed); only the value changes.
        texts: list[str] = []
        keys: list[str | None] = []
        self._walk_keyed(payload, lambda text, key: (texts.append(text), keys.append(key)) and text)
        results = iter(self._anonymize_many(session_scope_key, texts, exempt, predicted, keys))
        return self._walk_keyed(payload, lambda _text, _key: next(results))

    def _map_together(self, mapper, payload: Any, scope: str, exempt: re.Pattern | None,
                      predicted: dict[str, list] | None = None) -> Any:
        """Every text of *payload*, decided together (see ``_anonymize_many``).

        The mapper runs twice in the same order: once to collect the texts, once
        to put the results back.
        """
        texts: list[str] = []
        mapper(payload, lambda text: texts.append(text) or text)
        results = iter(self._anonymize_many(scope, texts, exempt, predicted))
        return mapper(payload, lambda _text: next(results))

    # ------------------------------------------------------------------
    # Rehydrate (ref tokens → raw PII)
    # ------------------------------------------------------------------

    def rehydrate_text(self, session_scope_key: str, text: str) -> str:
        """Replace ref tokens in *text* with their raw PII values."""
        if not text:
            return text

        return self._rehydrate_range(session_scope_key, text, 0, len(text))

    def _rehydrate_range(self, scope: str, text: str, start: int, end: int) -> str:
        # A streaming slice retains context on both sides for word boundaries.
        parts = []
        pos = start
        for left, right, raw, form, _ in self._token_forms(scope, text, start, end):
            if raw is None:
                continue
            # A cut token's tail glued to the token before it reads as two values.
            glued = form == "ref" and left > 0 and text[left - 1].isalnum()
            parts.extend((text[pos:left], " " + raw if glued else raw))
            pos = right
        parts.append(text[pos:end])
        return "".join(parts)

    def token_shapes(self, session_scope_key: str, text: str) -> list[TokenShape]:
        """The token shapes ``rehydrate_text`` leaves in *text*, and where, in order.

        Pass the model's words as written, before the restore: a form the restore turns
        back into a real value is not a shape, and a real value the restore puts in is
        never read, so an email that looks like an id is never reported. Text already
        restored is read the same way, with nothing to tell a real value from a token; an
        id inside an email, a URL or a file name is never reported, so a restored email
        ``pe_1a2b3c4d@example.com`` is not either.
        Nothing is decrypted and the session's last use is not moved.

        A shape is a whole token of no id this session holds (another session's token,
        an invented id), any other ``…_ref:`` form the restore cannot resolve, an id
        alone (``pe_1a2b3c4d``) and a ``_ref:`` piece with no id, also when it is glued
        to a token (``person_name_ref:pe_1a2b`` right before one, ``address_ref:`` right
        after one). Only what the vault writes is a shape (``_ShapeRule``): an id is
        lowercase with a category's two letters, and a ``_ref:`` head (in any letter case)
        is the end of a category's own; ``po_12345678``, ``SKU AB_12345678`` and
        ``booking_ref: 4512`` are text. Eight digits this session issued are a shape in
        any of these forms. Eight characters alone,
        or after a bare ``ref:``, are a shape only when this session issued them and the
        restore could not pick one id: a commit hash, a UUID's part or a word is text.
        """
        if not text:
            return []
        issued: set[str] | None = None

        def issued_digits(digits: str) -> bool:
            nonlocal issued
            if issued is None:
                issued = {token[-8:] for token in self._vault.session_tokens(session_scope_key)}
            return digits in issued

        rule = _ShapeRule(issued_digits)
        shapes = []
        pos = 0
        for left, right, raw, form, shape in self._token_forms(session_scope_key, text, 0, len(text),
                                                               resolve=False, rule=rule):
            shapes.extend(_remnants(text, pos, left, rule))
            if raw is None and shape:
                shapes.append(TokenShape(left, right, text[left:right], form))
            pos = right
        shapes.extend(_remnants(text, pos, len(text), rule))
        return shapes

    def _token_forms(self, scope: str, text: str, start: int, end: int, *, resolve: bool = True,
                     rule: _ShapeRule | None = None) -> Iterator[tuple[int, int, str | None, str, bool]]:
        """Every token form in ``text[start:end]``: its span, its value (None when left as
        written), its form (see :class:`TokenShape`) and whether, left, it is a shape.

        Whole tokens first; between them, the looser forms of ``_LOOSE_FORM``. A form is
        restored only from an id this session issued. When several issued ids fit it, it
        is left and logged, never guessed. With *resolve* False nothing is decrypted and
        the session is not touched: a form that would restore gets ``""`` for its value.
        """
        issued: dict[str, list[str]] | None = None

        def issued_ids() -> dict[str, list[str]]:
            nonlocal issued
            if issued is None:
                issued = {}
                for token in self._vault.session_tokens(scope):
                    issued.setdefault(token[-8:], []).append(token)
            return issued

        def value(token: str) -> str | None:
            return self._vault.resolve_token(scope, token) if resolve else ""

        def by_id(written: str, letters: str | None, digits: str, category: str | None
                  ) -> tuple[str | None, int]:
            """The value of the one issued id that fits, and how many fit."""
            fits = [t for t in issued_ids().get(digits, ()) if letters is None or t.split(":", 1)[1][:2] == letters]
            if len(fits) > 1 and category:
                # The category written settles it when it names exactly one of them.
                fits = [t for t in fits if t.split("_ref:", 1)[0] == category] or fits
            if len(fits) > 1:
                logger.warning("PII vault: %d issued ids fit %s; left as written", len(fits), written)
                return None, len(fits)
            return (value(fits[0]) if fits else None), len(fits)

        rule = rule or _ShapeRule(lambda digits: digits in issued_ids())
        pos = start
        for match in REF_TOKEN_PATTERN.finditer(text, start):
            if match.end() > end:
                break
            yield from _loose_forms(text, pos, match.start(), by_id, rule)
            ref = match.group()
            if resolve:
                raw = self._vault.resolve_token(scope, ref)
            else:
                raw = "" if ref in issued_ids().get(ref[-8:], ()) else None
            if raw is None:
                # A right id under a wrong category: phone_ref:pe_1a2b3c4d.
                category, ident = ref.split("_ref:", 1)
                raw, _ = by_id(ref, ident[:2], ident[3:], category)
            if raw is None:
                logger.warning("PII vault: unresolved ref token %s", ref)
            yield match.start(), match.end(), raw, "token", True
            pos = match.end()
        yield from _loose_forms(text, pos, end, by_id, rule)

    def rehydrate_structured(self, session_scope_key: str, payload: Any) -> Any:
        """Recursively rehydrate ref tokens in dicts, lists, and strings."""
        return self._walk(payload, lambda s: self.rehydrate_text(session_scope_key, s))

    def anonymize_content(self, session_scope_key: str, content: Any) -> Any:
        mapper = self._map_text or self._walk
        exempt = _exempt_pattern(self._exempt_values)
        return self._map_together(mapper, content, session_scope_key, exempt)

    def rehydrate_content(self, session_scope_key: str, content: Any) -> Any:
        mapper = self._map_text or self._walk
        return mapper(content, lambda text: self.rehydrate_text(session_scope_key, text))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _walk_keyed(obj: Any, transform: callable, key: str | None = None) -> Any:
        """``_walk`` that hands each string the name of the field it sits under:
        a dict's key, or the nearest one above a list (``{"phones": ["…"]}``)."""
        if isinstance(obj, str):
            return transform(obj, key)
        if isinstance(obj, dict):
            return {k: PIIVirtualizer._walk_keyed(v, transform, k if isinstance(k, str) else key)
                    for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            result = [PIIVirtualizer._walk_keyed(item, transform, key) for item in obj]
            return type(obj)(result) if isinstance(obj, tuple) else result
        return obj

    @staticmethod
    def _walk(obj: Any, transform: callable) -> Any:
        if isinstance(obj, str):
            return transform(obj)
        if isinstance(obj, dict):
            return {k: PIIVirtualizer._walk(v, transform) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            result = [PIIVirtualizer._walk(item, transform) for item in obj]
            return type(obj)(result) if isinstance(obj, tuple) else result
        return obj


def build_second_pass_detector(
    config: PIIConfig,
    *,
    opf_model_name: str | None = None,
    encoder_model_name: str | None = None,
) -> _SecondPassDetector | None:
    """Build the second-pass detector configured under ``detector.second_pass``.

    Supported modes: ``"none"`` (returns None), ``"opf"`` (OPFPIIDetector;
    ``opf_model_name`` or ``detector.opf.default_model`` picks the entry
    from ``detector.opf.models``), ``"encoder"`` (EncoderPIIDetector;
    ``encoder_model_name`` or ``detector.encoder.default_model`` picks the
    entry from ``detector.encoder.models``), ``"llm"`` (LLMPIIDetector), and
    ``"presidio"`` (PresidioPIIDetector). The detector is a compliance
    control: a missing extra or a construction failure raises, never
    degrades to regex-only.
    """
    mode = config.detector.second_pass.strip().lower()
    if mode == "none":
        return None
    if mode == "opf":
        from .opf_pii_detector import OPFPIIDetector

        detector = OPFPIIDetector.from_config(config.detector.opf, model_name=opf_model_name)
        logger.info(
            "PIIVirtualizer second-pass: opf model=%s device=%s",
            opf_model_name or config.detector.opf.default_model,
            config.detector.opf.device,
        )
        return detector
    if mode == "encoder":
        from .encoder_pii_detector import EncoderPIIDetector

        detector = EncoderPIIDetector.from_config(config.detector.encoder,
                                                  model_name=encoder_model_name)
        logger.info(
            "PIIVirtualizer second-pass: encoder model=%s device=%s",
            encoder_model_name or config.detector.encoder.default_model,
            config.detector.encoder.device,
        )
        return detector
    if mode == "llm":
        from .llm_pii_detector import LLMPIIDetector

        detector = LLMPIIDetector.from_config(config.detector.llm)
        logger.info(
            "PIIVirtualizer second-pass: llm base_url=%s model=%s",
            config.detector.llm.base_url,
            config.detector.llm.model,
        )
        return detector
    if mode == "presidio":
        from .presidio_pii_detector import PresidioPIIDetector

        detector = PresidioPIIDetector.from_config(config.detector.presidio)
        logger.info(
            "PIIVirtualizer second-pass: presidio language=%s score_threshold=%s",
            config.detector.presidio.language,
            config.detector.presidio.score_threshold,
        )
        return detector
    raise ValueError(
        f"detector.second_pass={mode!r} is not a valid mode. "
        "Expected one of: none, opf, encoder, llm, presidio.",
    )


class _NameIndex:
    """A session's known person names, by every nominative form of their words.

    Grows with the vault's rows: each call reads only the values added since.
    """

    def __init__(self):
        self.consumed = 0
        self.words: dict = {}                                  # parsed words, this session only
        self.by_form: dict[str, set[str]] = {}
        self.names: dict[str, list[tuple[NameWord, ...]]] = {}    # token -> parsed forms
        self.records: dict[str, list[tuple[NameWord, ...]]] = {}  # token -> its plain-nominative forms
        self._seen: set[tuple[str, str]] = set()
        # Known-value pass, rule 2: records of two or more words, what a window may be.
        self.window_tokens: set[str] = set()
        self.window_lengths: set[int] = set()
        self.prefixes: set[str] = set()       # first three folded letters of a record word's forms
        self.stored: dict[str, str] = {}      # a stored form of two or more words, lowercase -> its token
        self.fresh: dict[str, bool] = {}      # token -> made by rule 2 as a person of its own (never a record)
        self.fresh_nominatives: set[str] = set()  # such a token's forms that read as a nominative, lowercase
        self._ordinary: dict[str, bool] = {}  # word -> it has an ordinary, non-name reading

    def extend(self, known: KnownValues, source_of: Callable[[str], str | None] | None = None) -> None:
        for value in known.values[self.consumed:]:
            if value.pii_type != "[PERSON_NAME]" or (value.ref_token, value.raw_value) in self._seen:
                continue
            self._seen.add((value.ref_token, value.raw_value))
            self._is_fresh(value.ref_token, source_of)
            words = name_forms(value.raw_value, _cache=self.words)
            if not words:
                continue
            self.names.setdefault(value.ref_token, []).append(words)
            if len(words) >= 2:
                self.stored.setdefault(_name_text_key(value.raw_value), value.ref_token)
            if name_reads_nominative(words) and self.fresh[value.ref_token]:
                self.fresh_nominatives.add(_name_text_key(value.raw_value))
            elif name_reads_nominative(words):
                self.records.setdefault(value.ref_token, []).append(words)
                if len(words) >= 2 and all(len(word.folded) > 1 for word in words):
                    self.window_tokens.add(value.ref_token)
                    self.window_lengths.add(len(words))
                    if any(word.patronymic for word in words) and len(words) >= 3:
                        self.window_lengths.add(len(words) - 1)
                    self.prefixes.update(form[:3] for word in words for form in word.forms)
                    self.prefixes.update(_case_form_prefixes(words))
            for word in words:
                for form in word.forms:
                    self.by_form.setdefault(form, set()).add(value.ref_token)
        self.consumed = len(known.values)

    def _is_fresh(self, token: str, source_of: Callable[[str], str | None] | None) -> bool:
        fresh = self.fresh.get(token)
        if fresh is None:
            fresh = self.fresh[token] = source_of is not None and source_of(token) == FRESH_NAME_SOURCE
        return fresh

    def _near(self, words: tuple[NameWord, ...]) -> set[str]:
        tokens: set[str] = set()
        for word in words:
            for form in word.forms:
                tokens |= self.by_form.get(form, set())
        return tokens

    def fits(self, words: tuple[NameWord, ...], token: str) -> bool:
        """*words* name the person of *token*: they match every plain-nominative form it
        holds (the record defines the person), or every form when it holds none.

        Every form, not any: forms only grow, and one shared form must never chain
        two people («Иван Сидоров» then two namesakes with patronymics; a man's
        dative, then a woman's and a man's instrumental).
        """
        forms = self.records.get(token) or self.names.get(token)
        return bool(forms) and all(same_name(words, form) for form in forms)

    def _claimed(self, token: str) -> bool:
        """A token holding no record, which a known record of another token also fits."""
        forms = self.names.get(token, [])
        near: set[str] = set()
        for form in forms:
            near |= self._near(form)
        near.discard(token)
        return any(all(self.fits(record, token) for record in self.records[other])
                   for other in near if other in self.records)

    def window_match(self, text: str, window: list[re.Match], morph) -> tuple[str | None, tuple] | None:
        """What a window of words names: ``(token, ())`` for the one known record it
        fits; ``(None, records)`` for a person of its own, when it fits several
        records or its words fit records the plain-nominative rule refuses; None
        when it is not a known person's name."""
        written = [word.group() for word in window]
        if all(w.istitle() for w in written):
            return None  # every word capitalised: the detector's text
        if not all(_CYRILLIC_RE.search(w) and not _LATIN_LETTER_RE.search(w) for w in written):
            return None  # an ordinary-reading test means nothing outside Russian
        stored = self.stored.get(_name_text_key(text[window[0].start():window[-1].end()]))
        if stored is not None:
            return stored, ()  # a form already decided stays decided (rule 1, in any letter case)
        if not all(_fold(w)[:3] in self.prefixes for w in written):
            return None
        words = name_forms(text[window[0].start():window[-1].end()], _cache=self.words)
        if len(words) != len(window) or all(self._has_ordinary_reading(w, morph) for w in written):
            return None
        near = [token for token in self._near(words) if token in self.window_tokens]
        loose = [token for token in near if all(same_by_forms(words, record) for record in self.records[token])]
        if not loose:
            return None
        strict = [token for token in loose if self.fits(words, token)]
        if len(strict) == 1:
            return strict[0], ()
        return None, tuple(loose)

    def _has_ordinary_reading(self, word: str, morph) -> bool:
        folded = _fold(word)
        known = self._ordinary.get(folded)
        if known is None:
            parses = morph.parse(folded)
            # Most -ов/-ин surnames also read as possessive adjectives («ильину») or
            # as a town («иванову», «михайлова»): beside a surname reading, neither
            # is an ordinary word.
            surname = any("Surn" in parsed.tag.grammemes for parsed in parses)
            known = self._ordinary[folded] = any(
                parsed.is_known and parsed.tag.POS is not None
                and not parsed.tag.grammemes & {"Name", "Surn", "Patr"}
                and not (surname and parsed.tag.grammemes & {"Poss", "Geox"})
                for parsed in parses)
        return known

    def candidates(self, words: tuple[NameWord, ...]) -> list[str]:
        """Tokens whose person *words* name (see :meth:`fits`).

        A token holding no record is left out when another token's record also
        fits it: that typed mention could be either person. Of several
        candidates, the only one that holds a record is taken; a person split
        into two tokens before this rule then gains no third token.
        """
        found = [token for token in sorted(self._near(words)) if self.fits(words, token)]
        found = [token for token in found if token in self.records or not self._claimed(token)]
        if name_reads_nominative(words):
            # A record never joins a person of its own made for an ambiguous
            # mention: that mention may have meant someone else.
            found = [token for token in found if not self.fresh.get(token)]
        if len(found) > 1:
            with_record = [token for token in found if token in self.records]
            if len(with_record) == 1:
                return with_record
        return found


# A letter may carry combining marks (a stress mark: «Ива́нов» is one word).
_NAME_WORD_RE = re.compile(r"(?:[^\W_][\u0300-\u036f]*)+(?:[-'\u2019](?:[^\W_][\u0300-\u036f]*)+)*")
_SPACES_RE = re.compile(r"[ \u00a0]+")
_INITIAL_DOT_RE = re.compile(r"\.[ \u00a0]*")
_COMMA_RE = re.compile(r"[ \u00a0]*,[ \u00a0]*")
_LATIN_CELL_RE = re.compile(r"[|;\t\r\n]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")
# A capitalised word right after or right before a span, joined by plain spaces.
_TITLE_WORD_AFTER = re.compile(r"[ \u00a0]+[A-ZА-ЯЁ][a-zа-яё]")
_TITLE_WORD_BEFORE = re.compile(r"(?<![\w-])[A-ZА-ЯЁ][a-zа-яё]+[ \u00a0]+$")
_GLUE = ".-+@/"


def _glued(text: str, start: int, end: int) -> bool:
    """A window glued to an address or a longer token by ``. - + @ /`` and a word character,
    as the known-value matcher's own boundaries refuse."""
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    return bool((before and before in _GLUE and start > 1 and (text[start - 2].isalnum() or text[start - 2] == "_"))
                or (after and after in _GLUE and end + 1 < len(text)
                    and (text[end + 1].isalnum() or text[end + 1] == "_")))


# A field that holds only a short name: two to four capitalised words, plain spaces between.
_NAME_FIELD_WORD = r"[A-ZА-ЯЁ][a-zа-яё]+(?:-[A-ZА-ЯЁ][a-zа-яё]+)?"
_NAME_FIELD = re.compile(rf"{_NAME_FIELD_WORD}(?: {_NAME_FIELD_WORD}){{1,3}}")
# The sentence such a field is read in again (see PIIVirtualizer._read_name_field): what it says
# is that a name follows, in the field's script.
_NAME_CARRIER = {"en": ("Name: ", "."), "ru": ("Имя: ", ".")}


def _put_provisional(text: str, provisional: dict[str, str]) -> tuple[str, list[tuple[int, int]]]:
    """Each name an earlier text held becomes its stand-in token, as a known value would; and
    where in the returned text each name left for the detector stands.

    As in :meth:`_KnownValueMatcher.replace`, a one-word name next to a capitalised word stays
    for the detector: it may begin a full name («Martin» in «Martin Calder»). Put in, the
    stand-in's random id is what the detector reads beside the surname, and whether it finds
    the surname then changes from one session to the next.
    """
    pattern = "|".join(re.escape(raw) for raw in sorted(provisional, key=len, reverse=True))
    parts: list[str] = []
    kept: list[tuple[int, int]] = []
    pos = size = 0
    # Uncached: re's module cache would keep the names after the session.
    for match in _compile_uncached(f"{_KNOWN_LEFT}(?:{pattern}){_KNOWN_RIGHT}", 0).finditer(text):
        raw = match.group()
        before = text[pos:match.start()]
        parts.append(before)
        size += len(before)
        if len(_NAME_WORD_RE.findall(raw)) < 2 and (
                _TITLE_WORD_AFTER.match(text, match.end()) or _TITLE_WORD_BEFORE.search(text, 0, match.start())):
            kept.append((size, size + len(raw)))
        else:
            raw = provisional[raw]
        parts.append(raw)
        size += len(raw)
        pos = match.end()
    parts.append(text[pos:])
    return "".join(parts), kept


def _whole_names(text: str, spans: list[tuple], full: set[str]) -> list[tuple]:
    """*spans* with each written-out *full* name that holds only parts of names found one span.

    The pass can read a short name whole in a sentence and find one word of it, or none, where
    the name stands alone («Ida Voss» as a field of its own). Where *text* holds a name another
    text of the same result was found to hold whole, and the spans over it are names inside it,
    they become one span of the full name, each kept as a part. A name the pass found nowhere in
    *text* is left to the last known-value pass, which replaces it whole.
    """
    for name in sorted(full, key=len, reverse=True):
        # Uncached: re's module cache would keep the names after the session.
        for match in _compile_uncached(f"{_KNOWN_LEFT}{re.escape(name)}{_KNOWN_RIGHT}", 0).finditer(text):
            start, end = match.span()
            inside = [span for span in spans if span[0] < end and start < span[1]]
            if (not inside or any(span[2] != "[PERSON_NAME]" or span[0] < start or end < span[1] for span in inside)
                    or (len(inside) == 1 and inside[0][:2] == (start, end))):
                continue
            parts = tuple(part for span in inside for part in (span[:4], *span[4]))
            spans = sorted([span for span in spans if span not in inside]
                           + [(start, end, "[PERSON_NAME]", None, parts)], key=lambda span: (span[0], span[1]))
    return spans


def _merge_overlaps(spans: list[tuple]) -> list[tuple]:
    """Second-pass spans that overlap become one span: their union, under the longest one's type.

    Each span is returned as ``(start, end, placeholder, lemma, parts)`` (see ``_union``).

    Written one over the other, two overlapping spans cut a token: the second is put
    at offsets the first has already moved, and a piece such as ``ress_ref:st_…`` is
    left in the text. The union rather than the longer span alone, so every character
    a finding marked stays masked, as the regex layer's ``_merge_findings`` does.
    Spans that only touch stay apart.
    """
    out: list[tuple] = []
    group: list[tuple] = []
    for span in sorted(spans, key=lambda s: (s[0], s[1])):
        if group and span[0] < max(s[1] for s in group):
            group.append(span)
            continue
        if group:
            out.append(_union(group))
        group = [span]
    if group:
        out.append(_union(group))
    return out


def _union(group: list[tuple]) -> tuple:
    """One span for *group*: ``(start, end, placeholder, lemma, parts)``, where *parts* are
    the findings it holds that are not itself, each kept in the vault on its own."""
    if len(group) == 1:
        return (*group[0], ())
    start, end = min(s[0] for s in group), max(s[1] for s in group)
    longest = max(group, key=lambda s: s[1] - s[0])  # of equal lengths, the first
    whole = (longest[0], longest[1]) == (start, end)
    parts = tuple(s for s in group if not (s is longest and whole))
    # A detector's lemma describes its own span only.
    return start, end, longest[2], longest[3] if whole else None, parts


def _merged_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _case_form_prefixes(words: tuple[NameWord, ...]) -> set[str]:
    """First three letters of every case form of a record's name words: «Лев» gives «льв»
    too, so «льву» passes the known-value pass's cheap gate."""
    from ._detector_common import _get_morph

    morph = _get_morph()
    if morph is None:
        return set()
    out: set[str] = set()
    for word in words:
        for parsed in morph.parse(word.folded):
            if parsed.tag.grammemes & {"Name", "Surn", "Patr"}:
                out.update(_fold(form.word)[:3] for form in parsed.lexeme)
    return out


def _first_name_reading(word: str) -> bool:
    from ._detector_common import _get_morph

    morph = _get_morph()
    return morph is not None and any(
        "Name" in p.tag.grammemes and "sing" in p.tag.grammemes for p in morph.parse(word))


def _patronymic(word: str) -> bool:
    return name_forms(word)[0].patronymic if name_forms(word) else False


def _cut_name(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Cut a name finding where it cannot be one name: one span per person.

    Words stay together across plain spaces, a hyphen inside a word and the dot
    after a one-letter initial. A comma stays in one shape only, surname then
    given names: one word with no first-name reading before it, a first name
    after it, a patronymic or nothing after that. A name in Latin script is cut
    at cell boundaries only and keeps its comma («Smith, John»).
    """
    span = text[start:end]
    words = list(_NAME_WORD_RE.finditer(span))
    if not words:
        return []
    latin = not _CYRILLIC_RE.search(span)

    def gap(i: int) -> str:
        return span[words[i].end():words[i + 1].start()]

    def joins(i: int, piece_start: int) -> bool:
        between = gap(i)
        if latin:
            return not _LATIN_CELL_RE.search(between)
        if _SPACES_RE.fullmatch(between):
            return True
        if _INITIAL_DOT_RE.fullmatch(between) and len(words[i].group()) == 1:
            return True
        if not _COMMA_RE.fullmatch(between) or piece_start != i:
            return False
        if _first_name_reading(words[i].group()) or not _first_name_reading(words[i + 1].group()):
            return False
        rest = i + 2
        if rest < len(words) and _SPACES_RE.fullmatch(gap(i + 1)):
            if not _patronymic(words[rest].group()):
                return False
            if rest + 1 < len(words) and _SPACES_RE.fullmatch(gap(rest)):
                return False
        return True

    pieces = []
    piece_start = 0
    for i in range(len(words) - 1):
        if not joins(i, piece_start):
            pieces.append((piece_start, i))
            piece_start = i + 1
    pieces.append((piece_start, len(words) - 1))
    out = []
    for first, last in pieces:
        left, right = words[first].start(), words[last].end()
        if len(words[last].group()) == 1 and span[right:right + 1] == ".":
            right += 1  # the dot of a closing initial
        out.append((start + left, start + right))
    return out


def _exempt_pattern(values: Callable[[], Iterable[str]] | None) -> re.Pattern | None:
    """Each exempt value as a whole word in any letter case: people type a place's name in
    whatever case comes to hand. An inflected or longer word is not the name and stays masked.

    A Russian phone is exempt by its digits, in any format they are written in: «8 (912)
    345-67-89», «+7 912 345 67 89» and «89123456789» are one number. A number that differs
    in any digit, or runs on into more digits, is another number and stays masked.

    The values are read on every call, so a change to them takes effect on the next one.
    The pattern is built once per exact set of values: several hundred of them cost tens
    of milliseconds to compile, and every anonymize call needs it."""
    if values is None:
        return None
    return _exempt_pattern_for(frozenset(values()))


# Patterns for the last few exempt sets, shared by every virtualizer in the process:
# sessions of one business share one set, and a set that changes leaves a stale entry
# that ages out. lru_cache keeps itself consistent across threads; two threads that miss
# at once may both compile, and either result is the same pattern. The values are the
# business's own, not personal data, so holding them here keeps nothing of a session.
_EXEMPT_CACHE_SIZE = 32


@lru_cache(maxsize=_EXEMPT_CACHE_SIZE)
def _exempt_pattern_for(values: frozenset[str]) -> re.Pattern | None:
    names = sorted(filter(None, {_normalize_input(value) for value in values}), key=len, reverse=True)
    if not names:
        return None
    phones = sorted({_exempt_phone(key) for key in map(_phone_digits_key, names) if key is not None})
    union = "|".join(phones + list(map(re.escape, names)))
    return _compile_uncached(rf"(?<!\w)(?=({union})(?!\w))", re.IGNORECASE)


_PHONE_SEPARATORS = r"[\s\-().]*"


def _exempt_phone(key: str) -> str:
    """A phone's ten national digits in any of the formats ``_phone_digits_key`` reads as one
    number: with +7, 7 or 8 before them or nothing, and spaces, dashes, dots or brackets
    between any two digits."""
    digits = _PHONE_SEPARATORS.join(key[1:])
    return rf"(?:(?:\+\s*7|[78]){_PHONE_SEPARATORS}|\(\s*)?{digits}(?!\d)"


def _exempt_spans(text: str, exempt: re.Pattern | None) -> list[tuple[int, int]]:
    return [match.span(1) for match in exempt.finditer(text)] if exempt else []


def _inside_exemption(start: int, end: int, exempt: list[tuple[int, int]]) -> bool:
    return any(left <= start and end <= right for left, right in exempt)


def _outside_tokens(start: int, end: int, tokens: list[tuple[int, int]]) -> Iterable[tuple[int, int]]:
    for left, right in tokens:
        if left >= end:
            break
        if right <= start:
            continue
        if start < left:
            yield start, left
        start = right
    if start < end:
        yield start, end


def _merge_findings(findings):
    """Merge overlapping PII findings, keeping the first detector's placeholder."""
    if not findings:
        return findings
    merged = []
    for f in findings:
        if not merged:
            merged.append(f)
            continue
        last = merged[-1]
        if f.start <= last.end:
            merged[-1] = PIIFinding(
                detector=last.detector,
                start=last.start,
                end=max(last.end, f.end),
                placeholder=last.placeholder,
            )
        else:
            merged.append(f)
    return merged


# Known-value pass. A value matches where its significant characters (the
# value without the separators the vault's normaliser drops) appear in order,
# with any run of those separators between them: the same rule that gives two
# spellings one token. Matching is case-insensitive for values with a digit or
# an "@" (phones, emails, plates, IDs), where case means nothing, and exact for
# letter-only values (names), where "Mark" and "mark" differ.
_KNOWN_SEPARATOR = NORMALIZE_SEPARATORS + "*"
# A value glued to a word character by one of these is part of a longer token
# ("anna.lee@…", "+1-555-…", "12.03.2026", "Anna-Maria"), not the value.
_KNOWN_JOINER = r"[.\-+@/]"
_KNOWN_LEFT = rf"(?<!\w)(?<!\w{_KNOWN_JOINER})"
_KNOWN_RIGHT = rf"(?!\w)(?!{_KNOWN_JOINER}\w)"
# Shorter values are too likely to be a different thing that looks the same:
# a count, a year, an amount, a common word.
_KNOWN_MIN_CHARS = 4
_KNOWN_MIN_DIGITS = 6

try:  # Python 3.11+: the compiler behind re.compile, without its cache.
    from re._compiler import compile as _compile_uncached
except ImportError:  # pragma: no cover
    _compile_uncached = re.compile


def _significant(value: str) -> str:
    return _SEPARATORS_RE.sub("", value.strip())


def _long_enough(significant: str) -> bool:
    if significant.lstrip("+").isdigit():
        return len(significant.lstrip("+")) >= _KNOWN_MIN_DIGITS
    return len(significant) >= _KNOWN_MIN_CHARS


def _exact_values(known: KnownValues, excluded_categories) -> dict[str, KnownValue]:
    """Oldest token wins, matching the ordinary known-value pass."""
    from ._masking_policy import category_is_excluded

    values = {}
    for value in known.values:
        if category_is_excluded(value.pii_type, excluded_categories):
            continue
        if _long_enough(_significant(value.raw_value)):
            values.setdefault(value.raw_value, value)
    return values


def _exact_spans(text: str, values: dict[str, KnownValue]) -> Iterator[tuple[int, int, KnownValue]]:
    """Literal search only. Never cache raw session values in compiled patterns."""
    left, right = re.compile(_KNOWN_LEFT), re.compile(_KNOWN_RIGHT)
    for raw, value in values.items():
        start = text.find(raw)
        while start >= 0:
            end = start + len(raw)
            if left.match(text, start) and right.match(text, end):
                yield start, end, value
            start = text.find(raw, start + 1)


def _name_text_key(value: str) -> str:
    """A full name's key in the known-value pass: lowercase, each run of plain spaces one space."""
    return _SPACES_RE.sub(" ", value.strip().lower())


def _name_char(char: str) -> str:
    return "[ \u00a0]+" if char == " " else re.escape(char)


def _trie_pattern(values: Iterable[str], separator: str = _KNOWN_SEPARATOR, char=re.escape) -> str:
    """A regex matching any of *values*, separators allowed between characters.

    Built as a trie so a position fails after one character test instead of
    one per value; a value that continues into a longer one is tried longest
    first and falls back to the shorter one.
    """
    root: dict = {}
    for value in values:
        node = root
        for letter in value:
            node = node.setdefault(letter, {})
        node[""] = {}

    def emit(node: dict) -> str:
        branches = []
        for key in sorted(k for k in node if k):
            child = node[key]
            branch = char(key)
            # A run of single-child nodes is one flat sequence, so nesting
            # grows only where values diverge.
            while len(child) == 1 and "" not in child:
                (key,) = child
                branch += separator + char(key)
                child = child[key]
            if len(child) > ("" in child):
                rest = f"{separator}(?:{emit(child)})"
                branch += f"(?:{rest})?" if "" in child else rest
            branches.append(branch)
        return "|".join(branches)

    return emit(root)


class _KnownValueMatcher:
    """A session's known values, with a small optional tail for recent additions."""

    def __init__(self, pattern: re.Pattern, folded: dict[str, str], exact: dict[str, str],
                 names: dict[str, str], lone: frozenset[str] = frozenset()):
        self._pattern = pattern
        self._recent: re.Pattern | None = None
        self._folded = folded  # vault-normalized value -> token
        self._exact = exact    # significant characters -> token
        self._names = names    # a full name of two or more words, vault-normalized -> token
        self._lone = lone      # the exact keys that are a one-word name

    @classmethod
    def build(cls, values: Iterable[KnownValue], excluded_categories) -> _KnownValueMatcher | None:
        from ._masking_policy import category_is_excluded

        folded: dict[str, str] = {}
        exact: dict[str, str] = {}
        names: dict[str, str] = {}
        lone: set[str] = set()
        # Oldest first: when two tokens share a value, the first one wins.
        for value in values:
            if category_is_excluded(value.pii_type, excluded_categories):
                continue
            raw = _normalize_input(value.raw_value)
            significant = _significant(raw)
            if not _long_enough(significant):
                continue
            if "@" in significant or any(c.isdigit() for c in significant):
                folded.setdefault(_normalize_value(raw), value.ref_token)
            elif value.pii_type == "[PERSON_NAME]" and len(_NAME_WORD_RE.findall(raw)) >= 2:
                # A full name in any letter case: «ИВАНОВ ИВАН», «иванов иван». Its words
                # stay joined by plain spaces only: a name never spans a cell or a line.
                names.setdefault(_name_text_key(raw), value.ref_token)
            else:
                # One word keeps its case: a lowercase common word that is also a
                # first name never becomes a person.
                exact.setdefault(significant, value.ref_token)
                if value.pii_type == "[PERSON_NAME]":
                    lone.add(significant)
        if not folded and not exact and not names:
            return None
        union = "|".join(
            ([f"(?P<folded>(?i:{_trie_pattern(folded)}))"] if folded else [])
            + ([f"(?P<exact>{_trie_pattern(exact)})"] if exact else [])
            + ([f"(?P<name>(?i:{_trie_pattern(names, separator='', char=_name_char)}))"] if names else [])
        )
        # Compiled outside re's module cache: that cache is process-wide, would
        # keep up to 512 of these large patterns, and with them the session's
        # raw values after the session is closed.
        pattern = _compile_uncached(f"{_KNOWN_LEFT}(?:{union}){_KNOWN_RIGHT}", 0)
        return cls(pattern, folded, exact, names, frozenset(lone))

    def with_recent(self, recent: _KnownValueMatcher) -> _KnownValueMatcher:
        # Oldest wins ties within a category, just as when building a single pattern.
        joined = _KnownValueMatcher(self._pattern, recent._folded | self._folded, recent._exact | self._exact,
                                    recent._names | self._names, self._lone | recent._lone)
        joined._recent = recent._pattern
        return joined

    def _matches(self, text: str):
        if self._recent is None:
            yield from self._pattern.finditer(text)
            return
        # Match the same leftmost span as the full trie. At one position its folded,
        # exact and name branches run in that order, longest first within each.
        order = {"folded": 0, "exact": 1, "name": 2}
        left, right = self._pattern.search(text), self._recent.search(text)
        while left and right:
            if left.start() == right.start():
                match = min((left, right), key=lambda m: (order[m.lastgroup], -m.end()))
            else:
                match = left if left.start() < right.start() else right
            yield match
            # A match starting inside the winner may extend past it. Search again
            # from the winner's end, so no following value is skipped in the overlap.
            if left.start() < match.end():
                left = self._pattern.search(text, match.end())
            if right.start() < match.end():
                right = self._recent.search(text, match.end())
        remaining = left or right
        if remaining:
            yield remaining
            yield from remaining.re.finditer(text, remaining.end())

    def replace(self, text: str, exempt: list[tuple[int, int]], token_spans: list[tuple[int, int]],
                deferred: list | None = None, fresh: set[str] | frozenset[str] = frozenset()) -> str:
        """Each known value in *text* becomes its token.

        With *deferred* given, a one-word name standing next to a capitalised word
        is left alone and noted there: it may be part of a full name the detector
        is about to find («Кондратьев» in «Кондратьев Елисей Фомич»), which must
        get its own token rather than be cut. The caller runs the pass again
        after the detector, without *deferred*. So is a fully capitalised full
        name that reads as a nominative and is a form of a person of its own the
        known-value pass made for an ambiguous mention (*fresh*): written so, it
        is a record the detector must decide («Александра Иванова» after «найди
        александра иванова»).
        """
        token_starts = [start for start, _ in token_spans]
        parts: list[str] = []
        pos = 0
        for match in self._matches(text):
            start, end = match.span()
            i = bisect.bisect_right(token_starts, start) - 1
            if (i >= 0 and start < token_spans[i][1]) or (
                i + 1 < len(token_spans) and token_spans[i + 1][0] < end
            ):
                continue  # never inside an existing token
            if _inside_exemption(start, end, exempt):
                continue
            span = match.group()
            token = (self._names.get(_name_text_key(span)) or self._folded.get(_normalize_value(span))
                     or self._exact.get(_significant(span)))
            if token is None:
                continue
            if (deferred is not None and _significant(span) in self._lone
                    and (_TITLE_WORD_AFTER.match(text, end) or _TITLE_WORD_BEFORE.search(text, 0, start))):
                deferred.append((start, end))
                continue
            if deferred is not None and _name_text_key(span) in fresh and all(
                    word.istitle() for word in _NAME_WORD_RE.findall(span)):
                deferred.append((start, end))
                continue
            parts.append(text[pos:start])
            parts.append(token)
            pos = end
        if not parts:
            return text
        parts.append(text[pos:])
        return "".join(parts)


class StreamingRefRehydrator:
    """Buffered streaming rehydrator for SSE/WebSocket token streams.

    Buffers chunks to handle ref tokens that arrive split across chunks.
    """

    def __init__(self, virtualizer: PIIVirtualizer, session_scope_key: str):
        self._virtualizer = virtualizer
        self._session_scope_key = session_scope_key
        self._buffer = ""
        self._left = ""  # original characters before the buffer, for the look-behinds

    # Partial ref detection: matches incomplete ref token at end of buffer.
    # Derived from the same policy that builds REF_TOKEN_PATTERN so the two
    # matchers can't drift as the taxonomy evolves (see
    # policies.loader.build_partial_ref_token_pattern).
    _PARTIAL_RE = PARTIAL_REF_TOKEN_PATTERN
    # The start of the other forms the restore reads (see ``_LOOSE_FORM``), each held
    # for the next chunk or the end: a word of Latin letters that may become a category
    # (any spelling: ``client_ref:``), at most a category's length so a long run is
    # emitted and never rescanned; a cut tail glued to an id; anything after a ``ref:``;
    # digits that may become an id's eight; and those eight with the one character after
    # them that does not yet say whether a longer identifier goes on. A head starts where
    # ``_LOOSE_FORM``'s does, so the stream and the whole text restore alike.
    _PARTIAL_LOOSE_RE = re.compile(
        rf"(?:(?:(?<![A-Za-z0-9_])|(?<=[a-f0-9]{{8}}))[A-Za-z_]{{1,{_HEAD_LETTERS + 3}}}"
        rf"|(?<=[a-f0-9]{{8}}):(?:[a-z]{{1,2}}(?:_[a-f0-9]{{0,8}})?)?"
        rf"|(?:(?<![A-Za-z0-9_])|(?<=[a-f0-9]{{8}})){_HEAD}(?:[a-z]{{1,2}}(?:_[a-f0-9]{{0,8}})?|[a-f0-9]{{1,8}})?"
        r"|(?<![\w#@])(?<!\w[-./:])[a-f0-9]{1,8}"
        r"|(?<![\w#@])(?<!\w[-./:])[a-f0-9]{8}[-./:]"
        r"|(?<!\w)[a-z]{2}_[a-f0-9]{8}_?(?:r(?:ef?)?)?)\Z"
    )
    # Characters of emitted text kept for the patterns' look-behinds (eight id digits).
    _LEFT_CONTEXT = 8

    def feed(self, chunk: str) -> str:
        """Feed a chunk from the stream. Returns safe-to-emit rehydrated text."""
        if not chunk:
            return ""
        self._buffer += chunk

        text = self._left + self._buffer
        start = len(self._left)
        end = len(text)
        partial = self._PARTIAL_RE.search(text, start)
        if partial and not REF_TOKEN_PATTERN.fullmatch(partial.group()):
            # A complete bare ID also waits for its right boundary or EOF.
            end = partial.start()
        loose = self._PARTIAL_LOOSE_RE.search(text, start)
        if loose and loose.start() < end and not REF_TOKEN_PATTERN.fullmatch(loose.group()):
            end = loose.start()
        # Never cut a whole token or another form: what waits starts at its start.
        for pattern in (REF_TOKEN_PATTERN, _LOOSE_FORM):
            for token in pattern.finditer(text, start):
                if token.start() >= end:
                    break
                if end < token.end():
                    end = token.start()
                    break
        self._buffer = text[end:]
        self._left = text[max(0, end - self._LEFT_CONTEXT):end]
        return self._virtualizer._rehydrate_range(self._session_scope_key, text, start, end)

    def flush(self) -> str:
        """Flush remaining buffer at stream end."""
        text = self._left + self._buffer
        start = len(self._left)
        self._left = self._buffer = ""
        return self._virtualizer._rehydrate_range(self._session_scope_key, text, start, len(text))
