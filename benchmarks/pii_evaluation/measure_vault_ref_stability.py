"""One-off measurement: vault ref-token stability across multi-turn pairs.

The paper's §4.3 claim — that the *vault* collapses referring expressions
to one token per entity across turns — is measured here end-to-end by
running the full ``PIIVirtualizer`` anonymization path on the trilingual
``multi_turn`` bucket and checking whether a person-name ref token from
turn 0 appears in later turns of the same session.

Usage:

  python -m benchmarks.pii_evaluation.measure_vault_ref_stability              # base OPF
  python -m benchmarks.pii_evaluation.measure_vault_ref_stability --routed ... # fine-tuned routed
  python -m benchmarks.pii_evaluation.measure_vault_ref_stability --identity scripted  # identity bucket, free
  python -m benchmarks.pii_evaluation.measure_vault_ref_stability --identity encoder   # identity bucket, ruBERT
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cryptography.fernet import Fernet

from traciora_pii.config import OPFConfig, OPFModelEntry, load_config
from traciora_pii.opf_pii_detector import OPFPIIDetector
from traciora_pii.pii_vault import PIIVaultStore
from traciora_pii.pii_virtualizer import PIIVirtualizer
from benchmarks.pii_evaluation.dataset import EvalQuery, load_dataset


_REF_RE = re.compile(r"person_name_ref:pe_[0-9a-f]+")


def vault_ref_stability(
    virtualizer: PIIVirtualizer,
    dataset: Sequence[EvalQuery],
    *,
    bucket: str = "multi_turn",
) -> Dict[str, float]:
    """Ref-token cross-turn stability on the multi-turn bucket.

    For each query we open a fresh session and anonymize every turn in
    order within that session. Cross-turn is measured as: for each turn-0
    person-name ref, does it appear in the set of person-name refs in
    each later turn of the same session? If lemma-based vault keying is
    working, inflected referring expressions across turns collapse to a
    single ref token and every cross-turn pair counts as a match.
    """
    target = [q for q in dataset if q.bucket == bucket]
    if not target:
        return {"cross_turn": 1.0, "queries": 0, "cross_total": 0, "cross_match": 0}

    cross_total = cross_match = 0

    for query in target:
        session_key = f"ref-stability-{query.id}"
        virtualizer._vault.open_session(session_key)
        per_turn: List[set] = []
        for turn in query.turns:
            anon = virtualizer.anonymize_text(session_key, turn)
            per_turn.append(set(_REF_RE.findall(anon)))

        if len(query.turns) >= 2:
            turn0_refs = per_turn[0]
            for later_idx in range(1, len(query.turns)):
                later_refs = per_turn[later_idx]
                for ref in turn0_refs:
                    cross_total += 1
                    if ref in later_refs:
                        cross_match += 1

    return {
        "cross_turn": cross_match / cross_total if cross_total else 1.0,
        "queries": len(target),
        "cross_total": cross_total,
        "cross_match": cross_match,
    }


# ----------------------------------------------------------------------
# The identity bucket: every mention of every person, in turns and tool results
# ----------------------------------------------------------------------

@dataclass
class MentionSeen:
    """One mention after anonymization: the token that covers it, or None."""
    step: int
    person: str
    text: str
    flag: str
    record: bool
    placeholder: str
    token: Optional[str]


@dataclass
class StepSeen:
    step: int
    kind: str                 # "user" | "tool"
    original: str
    anonymized: str
    restored: str
    allowed: str              # the restore with each merged mention shown in its record's form


@dataclass
class CallSeen:
    step: int
    tool: str
    passed: str               # what the tool received: the mention's token, restored
    expect: Optional[str]
    got: Optional[str]


@dataclass
class CaseRun:
    case: Any
    mentions: List[MentionSeen] = field(default_factory=list)
    steps: List[StepSeen] = field(default_factory=list)
    calls: List[CallSeen] = field(default_factory=list)
    shown: Dict[str, Optional[str]] = field(default_factory=dict)   # token -> resolved at the end
    name_values: List[str] = field(default_factory=list)            # every stored person-name value


class ScriptedNameDetector:
    """A second pass that returns, for the step being replayed, the spans the case declares.

    It stands in for a detector that finds every name, so the free run measures
    identity alone. A declared span the earlier passes already replaced is not
    in the text any more and is not returned, as with a real detector.
    """

    def __init__(self):
        self.names: Sequence[str] = ()
        self.phones: Sequence[str] = ()

    def detect(self, text: str) -> list:
        from traciora_pii._detector_common import LLMFinding, normalize_person_lemma

        taken: List[Tuple[int, int]] = []
        findings = []
        wanted = [(span, "[PERSON_NAME]") for span in self.names] + [(span, "[PHONE]") for span in self.phones]
        for span, placeholder in sorted(wanted, key=lambda item: -len(item[0])):
            start = text.find(span)
            while start >= 0:
                end = start + len(span)
                if not any(start < right and left < end for left, right in taken):
                    taken.append((start, end))
                    lemma = (normalize_person_lemma(span, span.lower()) if placeholder == "[PERSON_NAME]"
                             else " ".join(span.split()).lower())
                    findings.append(LLMFinding("scripted", start, end, placeholder, lemma))
                start = text.find(span, end)
        return sorted(findings, key=lambda f: f.start)


def _covering_tokens(original: str, anonymized: str, hints: Sequence[str] = ()) -> List[Tuple[int, int, str]]:
    """Where each token of *anonymized* stands in *original*: (start, end, token).

    Anonymization only replaces spans by tokens, so the literal text between
    tokens appears in the original in order. A pattern of those literals with a
    group per token recovers the spans. Each group tries the declared mention
    texts (*hints*) first, so two tokens side by side split where the mentions
    do; a token covering more than one mention falls back to the shortest span.
    """
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN

    tokens = list(REF_TOKEN_PATTERN.finditer(anonymized))
    if not tokens:
        return []
    pieces, pos = [], 0
    for match in tokens:
        pieces.append(re.escape(anonymized[pos:match.start()]))
        pos = match.end()
    pieces.append(re.escape(anonymized[pos:]))
    options = "|".join(re.escape(h) for h in sorted(set(hints), key=len, reverse=True) if h)
    group = f"((?:{options})|.+?)" if options else "(.+?)"
    aligned = re.fullmatch(group.join(pieces), original, re.DOTALL)
    if aligned is None:
        raise ValueError("anonymized text does not align with its original")
    return [(aligned.start(i + 1), aligned.end(i + 1), match.group()) for i, match in enumerate(tokens)]


def _place(text: str, mentions: Sequence[Any]) -> List[Tuple[int, int, Any]]:
    """Each mention's span in *text*, searched in order."""
    placed, cursor = [], 0
    for mention in mentions:
        start = text.find(mention.text, cursor)
        if start < 0:
            start = text.find(mention.text)
        placed.append((start, start + len(mention.text), mention))
        cursor = start + len(mention.text)
    return placed


def replay_identity_case(virtualizer: PIIVirtualizer, case: Any, *, scripted: Optional[ScriptedNameDetector] = None,
                         scope: Optional[str] = None) -> CaseRun:
    """Replay one identity case in one vault session, as a host agent would.

    User turns go through ``anonymize_text``; tool results through
    ``anonymize_structured``, as the tool broker sends them. A call passes the
    token a user mention got, restored, to the bucket's tool; its answer is a
    tool result like any other.
    """
    from benchmarks.pii_evaluation import tools as eval_tools
    from benchmarks.pii_evaluation.dataset.identity import Mention

    vault = virtualizer._vault
    scope = scope or f"identity:{case.id}"
    vault.open_session(scope)
    run = CaseRun(case)
    last_user: Dict[str, Optional[str]] = {}
    # Every form a person is declared in: before the record is seen, a merged
    # mention restores in the form its token was first given.
    # A lone word is never a form of a full name: it is not declared as one.
    declared: Dict[str, set] = {person: {name} for person, name in case.people.items()}
    for step in case.steps:
        for mention in step.mentions:
            if mention.flag != "lone":
                declared.setdefault(mention.person, set()).add(mention.text)

    def through(index: int, kind: str, text: str, mentions: Sequence[Any], names, phones,
                payload: Any = None) -> Dict[str, Optional[str]]:
        if scripted is not None:
            scripted.names = tuple(names) if names is not None else tuple(
                m.text for m in mentions if m.placeholder == "[PERSON_NAME]")
            scripted.phones = tuple(phones)
        if payload is not None:
            # A structured tool result: anonymized as one, read back leaf by leaf.
            from traciora_pii.pii_virtualizer import extract_strings

            anonymized = "\n".join(extract_strings(virtualizer.anonymize_structured(scope, payload)))
            text = "\n".join(extract_strings(payload))
        else:
            anonymized = (virtualizer.anonymize_text(scope, text) if kind == "user"
                          else virtualizer.anonymize_structured(scope, text))
        covered = _covering_tokens(text, anonymized, [m.text for m in mentions])
        by_text: Dict[str, Optional[str]] = {}
        placed = _place(text, mentions)
        for start, end, mention in placed:
            token = next((tok for left, right, tok in covered if left <= start and end <= right), None)
            run.mentions.append(MentionSeen(index, mention.person, mention.text, mention.flag, mention.record,
                                            mention.placeholder, token))
            by_text[mention.text] = token
        restored = virtualizer.rehydrate_text(scope, anonymized)
        # A merged name may restore in its record's form (decision 2), or before
        # the record is seen in another declared form of the same person, and a
        # phone in the first format its token was given (one number, one token).
        allowed = text
        for start, end, mention in reversed(placed):
            token = by_text.get(mention.text)
            shown = vault.resolve_token(scope, token) if token else None
            if shown is None or mention.flag == "lone":
                continue  # a lone word restores as itself
            same = (shown in declared.get(mention.person, ()) if mention.placeholder == "[PERSON_NAME]"
                    else re.sub(r"\D", "", shown)[-10:] == re.sub(r"\D", "", mention.text)[-10:])
            if same:
                allowed = allowed[:start] + shown + allowed[end:]
        run.steps.append(StepSeen(index, kind, text, anonymized, restored, allowed))
        return by_text

    for index, step in enumerate(case.steps):
        if step.kind == "user":
            last_user = through(index, "user", step.text, step.mentions, step.detect, step.detect_phone)
        elif step.kind == "tool":
            body = case.lists[step.list_id]
            through(index, "tool", body.text, body.mentions, body.detect, (), body.payload)
        else:
            token = last_user.get(step.of)
            passed = (vault.resolve_token(scope, token) if token else None) or step.of
            if step.tool == "directory_find":
                result = eval_tools.find_in_directory(step.list_id, passed)
            else:
                result = eval_tools._lookup_or_not_found(eval_tools._PHONE_INDEX, eval_tools._normalize_phone(passed))
            try:
                got = json.loads(result).get("record_id")
            except (ValueError, AttributeError):
                got = None
            run.calls.append(CallSeen(index, step.tool, passed,
                                      case.record_id(step.expect) if step.expect else None, got))
            mentions = [Mention(person, name, record=True) for person, name in case.people.items() if name in result]
            mentions += [Mention(person, value, "phone", record=True)
                         for person, fields in case.customers.items() for value in fields.values() if value in result]
            mentions.sort(key=lambda m: result.index(m.text))
            through(index, "tool", result, mentions, None, ())

    for seen in run.mentions:
        if seen.token and seen.token not in run.shown:
            run.shown[seen.token] = vault.resolve_token(scope, seen.token)
    run.name_values = [v.raw_value for v in vault.known_values(scope).values if v.pii_type == "[PERSON_NAME]"]
    vault.close_session(scope)
    return run


def identity_runs(virtualizer: PIIVirtualizer, cases: Sequence[Any], *,
                  scripted: Optional[ScriptedNameDetector] = None) -> List[CaseRun]:
    from benchmarks.pii_evaluation.dataset import load_identity_bucket

    load_identity_bucket()  # registers the bucket's lists and customers with the tools
    return [replay_identity_case(virtualizer, case, scripted=scripted) for case in cases]


# ----------------------------------------------------------------------
# The known-value pass alone: a record seen once, then the person typed with
# no detector at all
# ----------------------------------------------------------------------

DETECTOR_OFF_KINDS = (
    ("record's words, lowercase", "record", str.lower),
    ("record's words, capitals", "record", str.upper),
    ("another case form, lowercase", "form", str.lower),
    ("another case form, capitals", "form", str.upper),
    ("another case form, title case (detector's job)", "form", lambda text: " ".join(
        word[:1].upper() + word[1:] for word in text.split())),
)


def _case_forms(record: str) -> List[str]:
    """The record in the dative and the instrumental, each word inflected keeping the gender."""
    import pymorphy3

    morph = pymorphy3.MorphAnalyzer()
    names = {"Name", "Surn", "Patr"}
    gender = next((g for w in record.split() for p in morph.parse(w)
                   if "Name" in p.tag.grammemes and "nomn" in p.tag.grammemes
                   for g in ("masc", "femn") if g in p.tag.grammemes), None)
    forms = []
    for case in ("datv", "ablt"):
        words = []
        for word in record.replace(",", " ").split():
            parsed = next((p for p in morph.parse(word)
                           if p.tag.POS == "NOUN" and p.tag.grammemes & names
                           and {"sing", "nomn"} <= p.tag.grammemes
                           and (gender is None or gender in p.tag.grammemes or "Fixd" in p.tag.grammemes)), None)
            inflected = parsed.inflect({case}) if parsed is not None else None
            words.append(inflected.word if inflected is not None else word.lower())
        form = " ".join(words)
        if form != " ".join(record.replace(",", " ").lower().split()):
            forms.append(form)
    return forms


def detector_off_runs(cases: Sequence[Any]) -> Dict[str, Tuple[int, int]]:
    """Per kind of writing: (mentions that went out as plain text, mentions).

    Each record of a Russian case is seen once in a tool result through the
    scripted detector; then the person is typed in a user turn with no
    detector, as the encoder misses lowercase and capital names.
    """
    vault = PIIVaultStore(db_path=":memory:", encryption_key=Fernet.generate_key())
    scripted = ScriptedNameDetector()
    seen = PIIVirtualizer(vault, second_pass_detector=scripted, excluded_categories=[])
    plain = PIIVirtualizer(vault, excluded_categories=[])
    counts = {label: [0, 0] for label, _, _ in DETECTOR_OFF_KINDS}
    for case in cases:
        if case.language != "ru":
            continue
        listed = {person for list_id in case.lists for person in case.list_people(list_id)}
        for person in sorted(listed):
            record = case.people[person]
            if len(record.split()) < 2:
                continue
            forms = _case_forms(record)
            for label, source, write in DETECTOR_OFF_KINDS:
                for text in ([record] if source == "record" else forms):
                    written = write(text)
                    if written == text and source == "record":
                        continue
                    scope = f"off:{case.id}:{person}:{label}:{written}"
                    vault.open_session(scope)
                    scripted.names, scripted.phones = (record,), ()
                    seen.anonymize_structured(scope, f"Сотрудник: {record}, смена")
                    out = plain.anonymize_text(scope, f"напиши {written} сегодня")
                    counts[label][0] += written in out
                    counts[label][1] += 1
                    vault.close_session(scope)
    return {label: (plain_count, total) for label, (plain_count, total) in counts.items()}


def detector_off_markdown(counts: Dict[str, Tuple[int, int]], title: str) -> str:
    lines = [f"## {title}", "", "| Written as | Went out as plain text |", "|---|---:|"]
    for label, (plain_count, total) in counts.items():
        share = f"{plain_count / total:.2f}" if total else "n/a"
        lines.append(f"| {label} | {share} ({plain_count}/{total}) |")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# A full staff list in one session, the detector off: every person typed in
# lowercase, capitals and other case forms; then ordinary prose that names
# nobody on the list
# ----------------------------------------------------------------------

STAFF_KINDS = (
    ("record's words, lowercase", "record", str.lower),
    ("record's words, capitals", "record", str.upper),
    ("other case forms, lowercase", "forms", str.lower),
    ("other case forms, capitals", "forms", str.upper),
    ("other case forms, sentence-initial capital", "forms", lambda text: text[:1].upper() + text[1:]),
)


CASES = ("datv", "ablt", "gent")
_MASC_ENDINGS = {"datv": "у", "ablt": "ым", "gent": "а", "accs": "а"}
_FEMN_ENDINGS = {"datv": "ой", "ablt": "ой", "gent": "ой", "accs": "у"}


def _suffix_case(word: str, gender: Optional[str], case: str) -> str:
    """An -ов/-ин surname pymorphy3 does not know, inflected by its ending; anything else as is."""
    if gender == "masc" and re.search(r"(ов|ев|ёв|ин|ын)$", word):
        return word + _MASC_ENDINGS[case]
    if gender == "femn" and re.search(r"(ова|ева|ёва|ина|ына)$", word):
        return word[:-1] + _FEMN_ENDINGS[case]
    return word


def _staff_forms(record: str) -> List[Tuple[str, str]]:
    """The record in the dative, instrumental and genitive, with and without a patronymic."""
    import pymorphy3

    morph = pymorphy3.MorphAnalyzer()
    names = {"Name", "Surn", "Patr"}
    words = record.split()
    # Records are «Surname Given [Patronymic]»: the given name says the gender.
    gender = next((g for p in morph.parse(words[1]) if {"Name", "nomn"} <= p.tag.grammemes
                   for g in ("masc", "femn") if g in p.tag.grammemes), None)
    variants = [words] + ([words[:2]] if len(words) == 3 else [])
    forms = []
    for variant in variants:
        for case in CASES:
            out = []
            for word in variant:
                parsed = next((p for p in morph.parse(word)
                               if p.tag.POS == "NOUN" and p.tag.grammemes & names
                               and {"sing", "nomn"} <= p.tag.grammemes
                               and (gender is None or gender in p.tag.grammemes)), None)
                inflected = parsed.inflect({case}) if parsed is not None else None
                if inflected is not None:
                    out.append(inflected.word)
                else:
                    out.append(_suffix_case(word.lower(), gender, case))
            form = " ".join(out)
            if form != " ".join(variant).lower() and form not in [f for f, _ in forms]:
                forms.append((form, case))
    return forms


def _staff_session(staff: Sequence[str]):
    """A vault session that has seen *staff* once, as rows of a structured tool result."""
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN

    vault = PIIVaultStore(db_path=":memory:", encryption_key=Fernet.generate_key())
    scripted = ScriptedNameDetector()
    seen = PIIVirtualizer(vault, second_pass_detector=scripted, excluded_categories=[])
    plain = PIIVirtualizer(vault, excluded_categories=[])
    scope = "staff"
    vault.open_session(scope)
    scripted.names, scripted.phones = tuple(staff), ()
    rows = seen.anonymize_structured(scope, [{"name": name, "role": "сотрудник"} for name in staff])
    tokens = {}
    for name, row in zip(staff, rows):
        assert REF_TOKEN_PATTERN.fullmatch(row["name"]), (name, row)
        tokens[name] = row["name"]
    return vault, plain, scope, tokens


def staff_runs(staff: Sequence[str]) -> Dict[str, Any]:
    """Each person typed after the list, every kind, one session, no detector.

    A mention is one of: plain text (whole or partly), the right person's token,
    a fresh token, or another person's token (wrong). Expected outcomes: a form
    that fits two people (two namesakes without the patronymic) wants a fresh
    token; a man's genitive that reads as a woman's nominative, when she is on
    the list, is the plan's known limit and carries her token.
    """
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN

    import pymorphy3

    morph = pymorphy3.MorphAnalyzer()
    # Every form each record takes, the accusative and the nominative included:
    # a form two records share fits both people, and wants a token of its own.
    global CASES
    saved, CASES = CASES, ("datv", "ablt", "gent", "accs")
    owners: Dict[str, set] = defaultdict(set)
    nominative: Dict[str, str] = {}
    for name in staff:
        for variant in [name.split()] + ([name.split()[:2]] if len(name.split()) == 3 else []):
            owners[" ".join(variant).lower()].add(name)
            nominative.setdefault(" ".join(variant).lower(), name)
        for form, _ in _staff_forms(name):
            owners[form].add(name)
    CASES = saved
    women = {" ".join(name.split()[:2]).lower() for name in staff}

    def reads_as_womans_name(form: str) -> bool:
        given = form.split()[1]
        return any({"Name", "femn", "sing", "nomn"} <= p.tag.grammemes for p in morph.parse(given))

    def is_man(name: str) -> bool:
        return any({"Name", "masc", "nomn"} <= p.tag.grammemes for p in morph.parse(name.split()[1]))
    rows = {label: Counter() for label, _, _ in STAFF_KINDS}
    listed: List[Tuple[str, str, str, str]] = []
    # One session per kind of writing, so a form typed in lowercase does not
    # catch the same form in capitals for it.
    for label, source, write in STAFF_KINDS:
        vault, plain, scope, tokens = _staff_session(staff)
        for name in staff:
            items = [(name, "nomn")] if source == "record" else _staff_forms(name)
            for text, case in items:
                written = write(text)
                prefix, suffix = (("", " пришёл сегодня") if label.endswith("capital") else ("напиши ", " сегодня"))
                out = plain.anonymize_text(scope, prefix + written + suffix)
                middle = out[len(prefix):len(out) - len(suffix)] if (
                    out.startswith(prefix) and out.endswith(suffix)) else None
                two = " ".join(text.split()[:2]).lower()
                # A record's own nominative is that person (the plain-nominative rule).
                ambiguous = len(owners.get(text.lower(), ())) > 1 and text.lower() not in nominative
                genitive_limit = case == "gent" and two in women and two != " ".join(name.split()[:2]).lower()
                # A man's genitive that reads as a woman's name: refused by the
                # plain-nominative rule, a token of its own (rule 6b).
                refused = (case == "gent" and not genitive_limit and is_man(name)
                           and reads_as_womans_name(text.lower()))
                if middle == written:
                    outcome = "plain"
                elif middle is None or not REF_TOKEN_PATTERN.fullmatch(middle):
                    outcome = "partly plain"
                elif middle == tokens[name]:
                    outcome = "right"
                elif middle in tokens.values():
                    outcome = "limit" if genitive_limit else "wrong"
                else:
                    outcome = "fresh"
                expected = ("limit" if genitive_limit else "fresh" if ambiguous or refused else "right")
                rows[label][outcome] += 1
                rows[label]["total"] += 1
                fine = outcome == expected or (expected == "limit" and outcome == "fresh")
                rows[label]["as expected"] += fine
                if not fine:
                    listed.append((label, written, outcome, expected))
        vault.close_session(scope)
    return {"rows": rows, "listed": listed, "people": len(staff)}


def false_alarm_runs(staff: Sequence[str], prose: str) -> Dict[str, Any]:
    """Every prose line, as written, in lowercase and in capitals, after the list; no detector."""
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN

    vault, plain, scope, _ = _staff_session(staff)
    masked: List[Tuple[str, str, str]] = []
    words = 0
    for line in prose.splitlines():
        if not line.strip():
            continue
        for label, write in (("as written", str), ("lowercase", str.lower), ("capitals", str.upper)):
            text = write(line)
            words += len(text.split())
            out = plain.anonymize_text(scope, text)
            for token in REF_TOKEN_PATTERN.findall(out):
                masked.append((label, text, vault.resolve_token(scope, token) or token))
    vault.close_session(scope)
    return {"words": words, "masked": masked}


def adjacent_runs(staff: Sequence[str], lines: Sequence[str]) -> Dict[str, Any]:
    """Each line once, after the list, no detector: which lines had a window masked, and as whom."""
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN

    vault, plain, scope, tokens = _staff_session(staff)
    records = set(tokens.values())
    masked = []
    for line in lines:
        out = plain.anonymize_text(scope, line)
        found = REF_TOKEN_PATTERN.findall(out)
        if found:
            masked.append((line, [("as " + vault.resolve_token(scope, t)) if t in records else "a token of its own"
                                  for t in found], plain.rehydrate_text(scope, out)))
    vault.close_session(scope)
    return {"lines": len(lines), "masked": masked}


def adjacent_markdown(result: Dict[str, Any], title: str) -> str:
    lines = [f"## {title}", "", f"{result['lines']} lines; lines with a window masked: {len(result['masked'])}"]
    lines += [f"- «{line}» → {', '.join(what)}; restores as «{restored}»" for line, what, restored in result["masked"]]
    return "\n".join(lines)


def staff_markdown(result: Dict[str, Any], title: str) -> str:
    lines = [f"## {title}", "",
             f"{result['people']} people seen once in one tool result; each then typed with no detector. "
             "One session per row: the whole list, then every person in that writing.", "",
             "| Written as | Mentions | Plain text | Partly plain | Right person's token | Fresh token | "
             "Wrong person | Known limit (her token) | As expected |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    total = Counter()
    for label, row in result["rows"].items():
        total.update(row)
        n = row["total"]
        cells = [f"{row[k] / n:.2f} ({row[k]})" for k in ("plain", "partly plain", "right", "fresh")]
        lines.append(f"| {label} | {n} | " + " | ".join(cells) + f" | {row['wrong']} | {row['limit']} | "
                     f"{row['as expected']}/{n} |")
    n = total["total"]
    cells = [f"{total[k] / n:.2f} ({total[k]})" for k in ("plain", "partly plain", "right", "fresh")]
    lines.append(f"| **all** | {n} | " + " | ".join(cells) + f" | {total['wrong']} | {total['limit']} | "
                 f"{total['as expected']}/{n} |")
    if result["listed"]:
        lines += ["", "Not as expected:", ""]
        lines += [f"- {label}: «{written}» → {outcome} (expected {expected})"
                  for label, written, outcome, expected in result["listed"]]
    return "\n".join(lines)


def false_alarm_markdown(result: Dict[str, Any], title: str) -> str:
    lines = [f"## {title}", "", f"{result['words']} words; windows masked: {len(result['masked'])}"]
    lines += [f"- {label}: «{text}» → masked as «{shown}»" for label, text, shown in result["masked"]]
    return "\n".join(lines)


def _staff_main(args) -> int:
    from benchmarks.pii_evaluation.dataset.identity_staff import (
        ADJACENT_LINES,
        APART_LINES,
        LATIN_PROSE,
        LATIN_STAFF,
        PROSE,
        STAFF,
    )

    label = args.label or "this library"
    text = "\n\n".join([
        staff_markdown(staff_runs(STAFF), f"Full staff list, detector off ({label})"),
        false_alarm_markdown(false_alarm_runs(STAFF, PROSE), f"False alarms, Russian prose ({label})"),
        false_alarm_markdown(false_alarm_runs(LATIN_STAFF, LATIN_PROSE), f"False alarms, Latin prose ({label})"),
        adjacent_markdown(adjacent_runs(STAFF, ADJACENT_LINES),
                          f"False alarms, a first-name form beside a surname form of one staff member ({label})"),
        adjacent_markdown(adjacent_runs(STAFF, APART_LINES), f"False alarms, the same words apart ({label})"),
    ])
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


def _identity_main(args) -> int:
    from benchmarks.pii_evaluation.dataset.identity import load_identity_cases
    from benchmarks.pii_evaluation.metrics_argfidelity import identity_report, identity_markdown

    cases = load_identity_cases()
    if args.identity == "staff":
        return _staff_main(args)
    if args.identity == "detector-off":
        text = detector_off_markdown(detector_off_runs(cases), title=args.label or "known-value pass, detector off")
        print(text)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        return 0
    vault = PIIVaultStore(db_path=":memory:", encryption_key=Fernet.generate_key())
    if args.identity == "scripted":
        scripted = ScriptedNameDetector()
        virt = PIIVirtualizer(vault, second_pass_detector=scripted, excluded_categories=[])
    else:
        from traciora_pii.pii_virtualizer import build_second_pass_detector

        cfg = load_config().with_overrides({"detector": {"second_pass": "encoder"}})
        scripted = None
        virt = PIIVirtualizer(vault, second_pass_detector=build_second_pass_detector(cfg), config=cfg)
    runs = identity_runs(virt, cases, scripted=scripted)
    report = identity_report(runs)
    title = args.label or f"identity bucket, {args.identity} detector"
    text = identity_markdown(report, title=title)
    print(text)
    if args.details:
        for run in runs:
            print(f"\n### {run.case.id}")
            for step in run.steps:
                print(f"- [{step.kind}] {step.anonymized!r}")
                if step.restored != step.original:
                    print(f"  restored: {step.restored!r}")
            for call in run.calls:
                print(f"- call {call.tool}({call.passed!r}) -> {call.got} (expected {call.expect})")
            print(f"- stored names: {run.name_values!r}")
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opf-model",
        default=None,
        help=(
            "OPF registry key (e.g. base | en | de | ru). Defaults to "
            "detector.opf.default_model."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Override the registry entry's checkpoint with an explicit "
            "path or HF repo id (useful for ad-hoc experiments)."
        ),
    )
    parser.add_argument(
        "--policy",
        default=None,
        help="Override the entry's OPF policy (e.g. ru_names_addresses).",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--label", default=None,
                        help="Free-text label printed alongside the numbers "
                             "so multiple invocations can be tagged in a log.")
    parser.add_argument("--identity", choices=["scripted", "encoder", "detector-off", "staff"], default=None,
                        help="Measure the identity bucket instead: 'scripted' returns each case's "
                             "declared name spans (free, no model); 'encoder' runs the configured "
                             "encoder (ruBERT for ru); 'detector-off' types each listed person "
                             "with no detector after their record was seen once; 'staff' does the "
                             "same over a full staff list in one session, then runs ordinary prose "
                             "against it for false alarms.")
    parser.add_argument("--details", action="store_true",
                        help="With --identity, print every anonymized step and call.")
    parser.add_argument("--output", default=None, help="With --identity, also write the table here.")
    args = parser.parse_args(argv)
    if args.identity:
        return _identity_main(args)

    cfg = load_config()
    opf_cfg = cfg.detector.opf
    if args.device:
        opf_cfg = opf_cfg.model_copy(update={"device": args.device})
    chosen = args.opf_model or opf_cfg.default_model
    if args.checkpoint or args.policy:
        # Synthesize a one-entry registry overlay for the run.
        original = opf_cfg.models.get(chosen)
        new_entry = OPFModelEntry(
            checkpoint=args.checkpoint or (original.checkpoint if original else "openai/privacy-filter"),
            policy=args.policy or (original.policy if original else "ru_names_addresses"),
            description=(original.description if original else ""),
        )
        new_models = dict(opf_cfg.models)
        new_models[chosen] = new_entry
        opf_cfg = opf_cfg.model_copy(update={"models": new_models, "default_model": chosen})
    detector = OPFPIIDetector.from_config(opf_cfg, model_name=chosen)

    vault = PIIVaultStore(db_path=":memory:", encryption_key=Fernet.generate_key())
    virt = PIIVirtualizer(vault, second_pass_detector=detector)

    dataset = load_dataset()
    result = vault_ref_stability(virt, dataset)

    label = args.label or chosen
    print(f"[{label}] vault ref-token cross-turn stability on multi-turn bucket "
          f"(queries={result['queries']}):")
    print(f"  cross-turn : {result['cross_turn']:.3f} "
          f"({result['cross_match']}/{result['cross_total']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
