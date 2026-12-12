"""
First-pass regex PII detection.

The default policy is loaded lazily on first use and cached for the process.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import PIIConfig
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ._latency import time_detector


@dataclass(frozen=True)
class PIIDetector:
    name: str
    pattern: re.Pattern
    placeholder: str
    keywords: tuple[str, ...] = ()
    lookaround_chars: int = 40
    # Optional post-match validator. When set, a regex hit is only kept
    # if `validator(matched_text)` returns True. Used to apply structural
    # checks (e.g. Luhn for credit cards) that cannot be expressed in regex.
    validator: Callable[[str], bool] | None = None
    # Context (policy keys ``keyword_required``, ``keyword_match: word`` and
    # ``negative_anchors``; see ``docs/detectors.md``). ``keyword_re`` is set
    # when the keywords match only where a word starts.
    keyword_required: bool = True
    keyword_re: re.Pattern | None = None
    negative_re: re.Pattern | None = None
    negative_chars: int = 32

    def is_keyword_anchored(self) -> bool:
        return bool(self.keywords) and self.keyword_required


@dataclass(frozen=True)
class PIIFinding:
    detector: str
    start: int
    end: int
    placeholder: str


# The fixed groups identify the UUID even when a neighboring phone starts or ends in a digit.
_UUID_BODY = r"(?<![a-f])[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_UUID = re.compile(rf"{_UUID_BODY}(?![a-f])", re.IGNORECASE | re.ASCII)
_UUID_BEFORE_IBAN = re.compile(
    rf"(?P<uuid>{_UUID_BODY})(?P<iban>[a-f][a-z]\d{{2}}[a-z0-9]{{10,30}})(?!\w)",
    re.IGNORECASE | re.ASCII,
)
_GROUPED_CARD_START = re.compile(r"[^\W\d]\d{4}[ -]")
_GROUPED_CARD_END = re.compile(r"\d{4}[ -]\d{4}[^\W\d]")


def _blank_spans(text: str, spans: Iterable[tuple[int, int]]) -> str:
    for start, end in reversed(list(spans)):
        text = text[:start] + "#" * (end - start) + text[end:]
    return text


def _uuid_spans(text: str) -> list[tuple[int, int]]:
    if "-" not in text:
        return []
    spans = [match.span() for match in _UUID.finditer(text)]
    # A neighboring valid IBAN can start with a hex letter. Keep that boundary
    # without treating a longer hex identifier as a UUID.
    for match in _UUID_BEFORE_IBAN.finditer(_blank_spans(text, spans)):
        iban = match["iban"].upper()
        digits = "".join(ch if ch.isdigit() else str(ord(ch) - ord("A") + 10) for ch in iban[4:] + iban[:4])
        if int(digits) % 97 == 1:
            spans.append(match.span("uuid"))
    return sorted(spans)

def _without_refs(text: str) -> str:
    """Keep offsets and boundaries when a neighboring value has already become a vault token."""
    if "_ref:" not in text:
        return text
    from .pii_vault import REF_TOKEN_PATTERN
    return REF_TOKEN_PATTERN.sub(lambda match: "x" * len(match.group()), text)


_DEFAULT_DETECTORS_CACHE: list[PIIDetector] | None = None

# Zero-width characters split an identifier for the patterns
# (`+7 495 0<U+200B>14 2233`) without changing what a reader sees.
_ZERO_WIDTH = frozenset("\u200b\u200c\u200d\ufeff")


def _get_default_detectors() -> list[PIIDetector]:
    """Lazy-load and cache the default regex policy's compiled detectors.

    Reads ``detector.regex_policies`` (list, preferred for multi-locale
    coverage) or ``detector.regex_policy`` (single-policy form) from the
    runtime config. Cached for the process; call
    :func:`reset_default_detectors_cache` after a config switch in tests.
    """
    global _DEFAULT_DETECTORS_CACHE
    if _DEFAULT_DETECTORS_CACHE is None:
        from .policies.loader import (
            compile_multi_regex_policy,
            compile_regex_policy,
            load_regex_policy,
        )
        try:
            from .config import load_config
            cfg = load_config()
            policies = cfg.detector.regex_policies
            policy = cfg.detector.regex_policy
        except Exception:  # noqa: BLE001 — config layer may not be importable
            policies = None
            policy = "ru"
        if policies:
            _DEFAULT_DETECTORS_CACHE = compile_multi_regex_policy(policies)
        else:
            _DEFAULT_DETECTORS_CACHE = compile_regex_policy(
                load_regex_policy(policy or "ru")
            )
    return _DEFAULT_DETECTORS_CACHE


def reset_default_detectors_cache() -> None:
    """Drop the cached default detectors. Next call reloads from policy.

    Useful in tests that mutate ``PII_REGEX_POLICY*`` env vars between
    cases. Not part of the runtime hot path.
    """
    global _DEFAULT_DETECTORS_CACHE
    _DEFAULT_DETECTORS_CACHE = None


_LETTER = r"[^\W\d_]"


def word_anchor_pattern(words: Iterable[str]) -> re.Pattern | None:
    """One pattern finding any of *words* where a word starts, in any letter case.

    A word starts after anything but a letter, or at a camel-case step
    (``price`` in ``oldPrice``). So ``тел`` is found in «тел.» and
    «телефон», never inside «производитель». A word ending in ``$`` must
    also end there: ``заказ$`` is «заказ», never «заказчик».
    """
    words = sorted({w.lower() for w in words if w}, key=len, reverse=True)
    if not words:
        return None
    alternation = "|".join(re.escape(w[:-1]) + rf"(?!{_LETTER})" if w.endswith("$") else re.escape(w)
                           for w in words)
    return re.compile(rf"(?:(?<!{_LETTER})|(?<=[a-zа-яё])(?=[A-ZА-ЯЁ]))(?i:{alternation})")


# What may stand between a negative word and its value: the rest of the word
# (order_id), punctuation, and a label word.
_LABEL_WORDS = r"(?i:\b(?:номер|nummer|number|nr|no|id|ид)\b)"
_LABEL_GAP = re.compile(r"^\w*|" + _LABEL_WORDS)
_LABEL_WORD = re.compile(_LABEL_WORDS)


def _anchor_between(detector: PIIDetector, text: str, start: int, end: int) -> bool:
    if detector.keyword_re is not None:
        return detector.keyword_re.search(text, start, end) is not None
    snippet = text[start:end].lower()
    return any(keyword in snippet for keyword in detector.keywords)


# An uppercase word alone could be somebody's surname. Require two matching
# offers on one line, the first with a leading zero (already an item shape).
# Keep lookbehind bounded, even on a large table of numbers.
_ITEM_LABEL = r"[A-Z]{3,24} "
_ITEM_PRICE = r" [—–-] \d{1,7}(?:[ \u00a0]\d{3}){0,2}(?:[.,]\d{2})? ?[₽€$£]"
_PREVIOUS_OFFER = re.compile(rf"\b{_ITEM_LABEL}0\d{{2}} \d{{3}} \d{{4}}{_ITEM_PRICE}; {_ITEM_LABEL}$")
_PRICED_NUMBER = re.compile(rf"\d{{3}} \d{{3}} \d{{4}}{_ITEM_PRICE}")


def _priced_item(text: str, start: int, end: int, detector: PIIDetector, key_end: int) -> bool:
    if end - start != 12 or not _PRICED_NUMBER.match(text, start):
        return False
    offer = _PREVIOUS_OFFER.search(text, max(key_end, start - 110), start)
    return (offer is not None and not _anchor_between(detector, text, 0, key_end)
            and not _anchor_between(detector, text, max(0, offer.start() - detector.lookaround_chars), start))


def _keyword_ok(text: str, finding_start: int, finding_end: int, detector: PIIDetector,
                key_end: int = 0) -> bool:
    """The context a pattern declares: a keyword it requires, a word that rules it out.

    ``text[:key_end]`` is a field name read as a label (``oem code: ``)."""
    if detector.keywords and detector.keyword_required:
        start = max(0, finding_start - detector.lookaround_chars)
        end = min(len(text), finding_end + detector.lookaround_chars)
        if not _anchor_between(detector, text, start, end):
            return False
    if detector.negative_re is not None:
        if detector.placeholder == "[PHONE]" and _priced_item(text, finding_start, finding_end, detector, key_end):
            return False
        last = None
        for last in detector.negative_re.finditer(text, max(0, finding_start - detector.negative_chars),
                                                  finding_start):
            pass
        # The word names the value only when nothing but punctuation or a label word
        # stands between them: «артикул 9123405678», {"order_id": "9123405678"},
        # «кат.номер: 9134500012». A name or another number in between ends its reach:
        # «Заказ 12, Петров 912-345-6789» is a phone.
        if last is not None and last.end() <= key_end:
            # A word for another kind of number inside a field name names the whole
            # field: the name's other words (oem_code, sku_value) do not end its
            # reach, only words in the value do. A phone word anywhere in the name
            # wins (order_phone, phone_order): a leaked phone is the worse failure.
            if (_anchor_between(detector, text, 0, key_end)
                    or any(c.isalnum() for c in _LABEL_WORD.sub("", text[key_end:finding_start]))):
                last = None
        elif last is not None and any(c.isalnum() for c in _LABEL_GAP.sub("", text[last.end():finding_start])):
            last = None
        # A label that names a phone first and then says what it is for, with no
        # other number in it, is a phone's label: "Phone Number for Order: …".
        if last is not None and detector.keywords:
            label = max(0, finding_start - detector.lookaround_chars)
            first = (detector.keyword_re.search(text, label, last.start()) if detector.keyword_re is not None
                     else None)
            if (_anchor_between(detector, text, last.end(), finding_start)
                    or (first is not None and not any(c.isdigit() for c in text[first.end():finding_start]))):
                last = None
        if last is not None:
            return False
    return True


@lru_cache(maxsize=16)
def _compile_policies(specs: tuple[str, ...]) -> tuple[PIIDetector, ...]:
    from .policies.loader import compile_multi_regex_policy
    return tuple(compile_multi_regex_policy(specs))


def configured_detectors(config: PIIConfig) -> tuple[PIIDetector, ...]:
    return _compile_policies(tuple(config.detector.regex_policies or
                                   [config.detector.regex_policy or "ru"]))


_KEY_SEPARATORS = re.compile(r"[\W_]+")
_KEY_CAMEL_STEP = re.compile(r"(?<=[a-zа-яё\d])(?=[A-ZА-ЯЁ])")


def key_words(key: str) -> str:
    """A field name as the words a pattern's context reads: snake_case, camelCase,
    kebab-case and spaced names alike (``oldPrice`` -> ``old Price``,
    ``birth_date`` -> ``birth date``, ``Дата рождения`` stays)."""
    return " ".join(_KEY_SEPARATORS.sub(" ", _KEY_CAMEL_STEP.sub(" ", key)).split())


_PIPE = re.compile(r"(?<!\\)\|")
_NO_FINDING_POSSIBLE = re.compile(r"(?![^@]*@)(?![^:]*://)\D*")
_SEPARATOR_CELL = re.compile(r"\s*:?-+:?\s*")


def _row_cells(line: str, offset: int) -> list[tuple[int, int]] | None:
    """The cells of a markdown table row as (start, end) spans of the text, padding
    trimmed; None when the line has no unescaped pipe."""
    pipes = [m.start() for m in _PIPE.finditer(line)]
    if not pipes:
        return None
    bounds = [-1, *pipes, len(line)]
    segments = [(bounds[i] + 1, bounds[i + 1]) for i in range(len(bounds) - 1)]
    if not line[:pipes[0]].strip():
        segments = segments[1:]
    if segments and not line[pipes[-1] + 1:].strip():
        segments = segments[:-1]
    cells = []
    for left, right in segments:
        cell = line[left:right]
        lead = len(cell) - len(cell.lstrip())
        cells.append((offset + left + lead, offset + left + len(cell.rstrip())))
    return cells


def _table_cells(text: str):
    """Each body cell of every markdown pipe table in *text*, with its header cell:
    (cell start, cell end, header). A table is a row of cells, a separator row
    (|---|:--:|) of as many, and the rows below it up to a line with no pipe. A
    row with more or fewer cells than the header gives none."""
    if "|" not in text:
        return
    lines, pos = [], 0
    for line in text.splitlines(keepends=True):
        lines.append((pos, line.rstrip("\r\n")))
        pos += len(line)
    i = 0
    while i < len(lines) - 1:
        header = _row_cells(lines[i][1], lines[i][0])
        separator = _row_cells(lines[i + 1][1], lines[i + 1][0]) if header else None
        if (not header or not separator or len(separator) != len(header)
                or not all(_SEPARATOR_CELL.fullmatch(text[s:e] or "-") for s, e in separator)):
            i += 1
            continue
        names = [text[s:e] for s, e in header]
        j = i + 2
        while j < len(lines) and lines[j][1].strip():
            row = _row_cells(lines[j][1], lines[j][0])
            if row is None:
                break
            if len(row) == len(names):
                for (start, end), name in zip(row, names):
                    if start < end:
                        yield start, end, name
            j += 1
        i = j


def detect_pii(
    text: str, detectors: Iterable[PIIDetector] | None = None, *,
    excluded_categories: Iterable[str] | None = None,
    config: PIIConfig | None = None,
    context: str | None = None,
) -> list[PIIFinding]:
    """Regex findings in *text*.

    *context* is a structured value's field name. The patterns read it as if the
    text were written ``<key>: <value>``: its words count as keywords and negative
    words, but nothing in it is ever a finding, and spans stay *text*'s own.

    A markdown table in *text* (a query result) is read the same way: each body
    cell alone, with its header cell as the key. Findings of the whole text that
    touch a cell give way to the cell's own, so words outside a cell (another
    column, prose above the table) do not decide it. One exception: a pattern that
    needs a word (a passport, a birth date, a plate) still finds it in another
    cell of the value's own row, a table that lists fields one per row.
    """
    if not text:
        return []

    from ._masking_policy import category_is_excluded, resolve_exclusions
    excluded = resolve_exclusions(
        config.detector.excluded_categories
        if config is not None and excluded_categories is None else excluded_categories
    )
    active = [detector for detector in
              (list(detectors) if detectors is not None else
               configured_detectors(config) if config is not None else _get_default_detectors())
              if not category_is_excluded(detector.placeholder, excluded)]

    with time_detector("regex"):
        if context:
            return _detect_keyed(text, key_words(context), active)
        findings = _detect_flat(text, active)
        cells = list(_table_cells(text))
        if not cells:
            return findings
        starts = [start for start, _, _ in cells]
        needs_word = {d.name: d for d in active if d.keywords and d.keyword_required}
        kept = []
        for finding in findings:
            i = bisect_right(starts, finding.end - 1) - 1
            if i < 0 or cells[i][1] <= finding.start:
                kept.append(finding)
            elif (finding.detector in needs_word and cells[i][0] <= finding.start
                  and finding.end <= cells[i][1]
                  and _row_word(text, finding, needs_word[finding.detector], cells[i][2])):
                kept.append(finding)
        by_name = {d.name: d for d in active}
        for n, (start, end, name) in enumerate(cells):
            # Every pattern but an email's and a URL's needs a digit.
            if _NO_FINDING_POSSIBLE.fullmatch(text, start, end):
                continue
            before = cells[n - 1] if n else None
            if before is not None and ("\n" in text[before[1]:start]
                                       or len(_PIPE.findall(text, before[1], start)) != 1):
                before = None
            kept.extend(PIIFinding(f.detector, start + f.start, start + f.end, f.placeholder)
                        for f in _detect_keyed(text[start:end], key_words(name), active)
                        if before is None or not _named_by_cell_before(
                            text, before, (start, end), start + f.start, name, by_name[f.detector]))
        # Two patterns can find one span (vin, vin_checked): keep one finding.
        kept = list({(f.start, f.end, f.placeholder): f for f in reversed(kept)}.values())
        kept.sort(key=lambda item: (item.start, item.end))
        return kept


def _named_by_cell_before(text: str, before: tuple, cell: tuple[int, int], value_start: int,
                          header: str, detector: PIIDetector) -> bool:
    """A negative word ending the cell straight before the value's, with nothing but
    punctuation or a label word after it («| артикул | 9123405678 |»), names the
    value as it would in prose, unless the value's cell or header holds a keyword
    or another word stands before the value in its cell."""
    if detector.negative_re is None:
        return False
    last = None
    for last in detector.negative_re.finditer(text, before[0], before[1]):
        pass
    if (last is None or any(c.isalnum() for c in _LABEL_GAP.sub("", text[last.end():before[1]]))
            or any(c.isalnum() for c in _LABEL_WORD.sub("", text[cell[0]:value_start]))):
        return False
    words = key_words(header)
    return not (_anchor_between(detector, text, cell[0], cell[1])
                or _anchor_between(detector, words, 0, len(words)))


def _row_word(text: str, finding: PIIFinding, detector: PIIDetector, header: str) -> bool:
    """A word the value's pattern needs, standing in another cell of the value's own
    row and within the pattern's reach («| паспорт | 4508 123456 |»), counts as the
    cell's context; a negative word in the cell's header still rules it out."""
    row_start = text.rfind("\n", 0, finding.start) + 1
    row_end = text.find("\n", finding.end)
    row_end = len(text) if row_end < 0 else row_end
    return (_anchor_between(detector, text, max(row_start, finding.start - detector.lookaround_chars),
                            min(row_end, finding.end + detector.lookaround_chars))
            and (detector.negative_re is None or not detector.negative_re.search(key_words(header))))


def _detect_keyed(text: str, words: str, active: list[PIIDetector]) -> list[PIIFinding]:
    """*text* read as ``<words>: <text>``; spans are *text*'s own."""
    if not words:
        return _detect_flat(text, active)
    prefix = words + ": "
    return [PIIFinding(f.detector, f.start - len(prefix), f.end - len(prefix), f.placeholder)
            for f in _detect_flat(prefix + text, active, len(prefix)) if f.start >= len(prefix)]


def _detect_flat(text: str, active: list[PIIDetector], key_end: int = 0) -> list[PIIFinding]:
    """Regex findings in *text* as one piece of prose."""
    # Match on a copy without zero-width characters; `kept[i]` is the
    # original index of the copy's i-th character, so spans point into
    # *text* and cover any zero-width characters inside the value.
    if _ZERO_WIDTH.isdisjoint(text):
        scan, kept = text, None
    else:
        kept = [i for i, ch in enumerate(text) if ch not in _ZERO_WIDTH]
        scan = "".join(text[i] for i in kept)
    # A numeric matcher can consume the end of an ID and a real neighboring
    # value in one match. Whole emails and URLs may legitimately contain IDs.
    refs_blanked = _without_refs(scan)
    identifiers = _uuid_spans(refs_blanked)
    # Keep word boundaries on both sides without supplying a phone or card separator.
    uuid_scan = _blank_spans(scan, identifiers)
    phone_scan = _blank_spans(refs_blanked, identifiers)
    # A grouped card can start after a one-character join between it and
    # a UUID. Keep that character literal and validate the card as usual.
    card_joins = [(end, end + 1) for _, end in identifiers if _GROUPED_CARD_START.match(scan, end)]
    card_joins.extend((start - 1, start) for start, _ in identifiers
                      if _GROUPED_CARD_END.fullmatch(scan, max(0, start - 10), start))
    card_scan = _blank_spans(uuid_scan, card_joins)
    findings: list[PIIFinding] = []
    for detector in active:
        embeds_ids = detector.placeholder in ("[EMAIL]", "[URL]")
        if embeds_ids:
            source = scan
        elif detector.placeholder == "[PHONE]":
            source = phone_scan
        elif detector.placeholder == "[CARD]":
            source = card_scan
        else:
            source = uuid_scan
        valued = "value" in detector.pattern.groupindex
        for match in detector.pattern.finditer(source):
            # A group named ``value`` is what is masked; the rest is its context.
            start, end = match.span("value") if valued else match.span()
            if not embeds_ids and any(start < right and left < end for left, right in identifiers):
                continue
            if not _keyword_ok(scan, *match.span(), detector, key_end):
                continue
            if detector.validator is not None and not detector.validator(scan[start:end]):
                continue
            if kept is not None:
                start, end = kept[start], kept[end - 1] + 1
            findings.append(
                PIIFinding(
                    detector=detector.name,
                    start=start,
                    end=end,
                    placeholder=detector.placeholder,
                )
            )

    # Two patterns of one type on one span (a grouped card that is also beside
    # «карта») are one finding: the first-listed pattern's.
    seen: set[tuple[int, int, str]] = set()
    findings = [f for f in findings
                if (f.start, f.end, f.placeholder) not in seen and not seen.add((f.start, f.end, f.placeholder))]
    findings.sort(key=lambda item: (item.start, item.end))
    return findings


def redact_pii_text(
    text: str, detectors: Iterable[PIIDetector] | None = None, *,
    excluded_categories: Iterable[str] | None = None,
    config: PIIConfig | None = None,
) -> tuple[str, list[PIIFinding]]:
    if not text:
        return text, []

    findings = detect_pii(text, detectors=detectors, excluded_categories=excluded_categories, config=config)
    if not findings:
        return text, []

    # Merge overlaps and keep placeholder from the first detector in the merged span.
    merged: list[PIIFinding] = []
    for finding in findings:
        if not merged:
            merged.append(finding)
            continue
        last = merged[-1]
        if finding.start <= last.end:
            merged[-1] = PIIFinding(
                detector=last.detector,
                start=last.start,
                end=max(last.end, finding.end),
                placeholder=last.placeholder,
            )
        else:
            merged.append(finding)

    chunks: list[str] = []
    cursor = 0
    for finding in merged:
        chunks.append(text[cursor:finding.start])
        chunks.append(finding.placeholder)
        cursor = finding.end
    chunks.append(text[cursor:])
    return "".join(chunks), merged


_LONG_NUMBER = PIIDetector("long_number", re.compile(r"(?<![\w-])\d{10,}(?!\w)"), "[NUMBER]")


def scrub(text: str, *, config: PIIConfig | None = None) -> str:
    """Regex-only logging policy, independent of conversational exclusions."""
    if not text:
        return text
    detectors = configured_detectors(config) if config is not None else _get_default_detectors()
    return redact_pii_text(text, detectors=(*detectors, _LONG_NUMBER), excluded_categories=[])[0]
