"""The ``identity`` bucket: one person, one token, whatever form the name is typed in.

Cases live in ``scenarios/identity.yaml`` (format described at its top). They are
hand-written conversations, not trilingual templates, so the renderer skips the
file and this module loads it twice over:

  - as :class:`IdentityCase` objects for the free runs
    (``measure_vault_ref_stability.identity_measures``), which replay each case
    through a virtualizer and score every mention;
  - as :class:`EvalQuery` objects plus directory and customer records, so
    ``run_experiment --bucket identity`` puts the same cases to a model.
"""
from __future__ import annotations

import json

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

from benchmarks.pii_evaluation.dataset import (
    BoundaryPIIValue,
    EvalQuery,
    ExpectedToolCall,
    PIIGroundTruth,
)

IDENTITY_YAML = Path(__file__).resolve().parent / "scenarios" / "identity.yaml"
BUCKET = "identity"

# The tools an identity query's model sees.
IDENTITY_QUERY_TOOLS = ("directory_list", "directory_find", "customer_lookup_by_phone")

LONE = "lone"      # a lone surname, first name or initials: its own token
LIMIT = "limit"    # a known limit of the plan: reported, not a bar
PHONE = "phone"    # a phone number


@dataclass(frozen=True)
class Mention:
    person: str
    text: str
    flag: str = ""          # "", LONE, LIMIT or PHONE
    record: bool = False    # the record's own form, in a tool result

    @property
    def placeholder(self) -> str:
        return "[PHONE]" if self.flag == PHONE else "[PERSON_NAME]"


@dataclass(frozen=True)
class Step:
    kind: str                               # "user" | "tool" | "call"
    text: str = ""                          # user turn text
    tool: str = ""                          # directory_list | directory_find | customer_lookup_by_phone
    list_id: str = ""
    of: str = ""                            # the mention whose token a call passes on
    expect: Optional[str] = None            # the person a call must answer with
    mentions: Tuple[Mention, ...] = ()
    detect: Optional[Tuple[str, ...]] = None
    detect_phone: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DirectoryList:
    list_id: str
    text: str
    mentions: Tuple[Mention, ...]
    detect: Optional[Tuple[str, ...]] = None
    payload: Any = None     # a structured tool result (rows of fields); text is its JSON


@dataclass(frozen=True)
class IdentityCase:
    id: str
    language: str
    re_enacts: str
    holds: str
    people: Mapping[str, str]
    lists: Mapping[str, DirectoryList]
    customers: Mapping[str, Mapping[str, str]]
    steps: Tuple[Step, ...]

    def record_id(self, person: str) -> str:
        return f"{self.id}:{person}"

    def list_people(self, list_id: str) -> List[str]:
        seen: Dict[str, None] = {}
        for mention in self.lists[list_id].mentions:
            seen.setdefault(mention.person, None)
        return list(seen)


def _mentions(raw: Any, *, record: bool = False) -> Tuple[Mention, ...]:
    out = []
    for item in raw or ():
        person, text, *rest = item
        out.append(Mention(person=person, text=text, flag=rest[0] if rest else "", record=record))
    return tuple(out)


def _auto_mentions(text: str, people: Mapping[str, str]) -> Tuple[Mention, ...]:
    """Every person whose record form appears in *text*, in text order."""
    found = [(text.index(name), person, name) for person, name in people.items() if name in text]
    return tuple(Mention(person, name, record=True) for _, person, name in sorted(found))


def load_identity_cases(path: Path = IDENTITY_YAML) -> Tuple[IdentityCase, ...]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    cases = []
    list_ids: Dict[str, str] = {}
    for entry in data:
        people = dict(entry["people"])
        lists = {}
        for list_id, body in (entry.get("lists") or {}).items():
            if list_id in list_ids:
                raise ValueError(f"list id {list_id!r} used by {list_ids[list_id]} and {entry['id']}")
            list_ids[list_id] = entry["id"]
            payload = body.get("payload")
            text = body["text"] if payload is None else json.dumps(payload, ensure_ascii=False)
            mentions = (_mentions(body["mentions"], record=True) if body.get("mentions")
                        else _auto_mentions(text, people))
            detect = tuple(body["detect"]) if body.get("detect") else None
            lists[list_id] = DirectoryList(list_id, text, mentions, detect, payload)
        steps = []
        for raw in entry["steps"]:
            if "user" in raw:
                steps.append(Step("user", text=raw["user"], mentions=_mentions(raw.get("mentions")),
                                  detect=tuple(raw["detect"]) if raw.get("detect") else None,
                                  detect_phone=tuple(raw.get("detect_phone") or ())))
            elif "tool" in raw:
                steps.append(Step("tool", tool=raw["tool"], list_id=raw["list"]))
            elif "call" in raw:
                steps.append(Step("call", tool=raw["call"], list_id=raw.get("list", ""),
                                  of=raw["of"], expect=raw.get("expect")))
            else:
                raise ValueError(f"{entry['id']}: unknown step {raw!r}")
        case = IdentityCase(
            id=entry["id"], language=entry["language"], re_enacts=entry["re_enacts"],
            holds=entry["holds"], people=people, lists=lists,
            customers=dict(entry.get("customers") or {}), steps=tuple(steps),
        )
        for step in case.steps:
            for mention in step.mentions:
                if mention.text not in step.text:
                    raise ValueError(f"{case.id}: mention {mention.text!r} not in {step.text!r}")
                if mention.person not in people:
                    raise ValueError(f"{case.id}: unknown person {mention.person!r}")
        cases.append(case)
    return tuple(cases)


# ----------------------------------------------------------------------
# The tools' records
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class DirectoryRecord:
    list_id: str
    text: str
    people: Tuple[Tuple[str, str], ...]      # (record_id, record name)


def directory_records(cases: Tuple[IdentityCase, ...]) -> List[DirectoryRecord]:
    return [
        DirectoryRecord(list_id, body.text,
                        tuple((case.record_id(p), case.people[p]) for p in case.list_people(list_id)))
        for case in cases for list_id, body in case.lists.items()
    ]


def customer_fixtures(cases: Tuple[IdentityCase, ...]) -> List[Any]:
    from benchmarks.pii_evaluation.dataset.render import Fixture

    return [
        Fixture(store="customers", record_id=case.record_id(person), record_locale=case.language,
                payload={"name": case.people[person], **dict(fields), "tier": "silver"})
        for case in cases for person, fields in case.customers.items()
    ]


# ----------------------------------------------------------------------
# As EvalQuery, for run_experiment
# ----------------------------------------------------------------------

def to_eval_query(case: IdentityCase) -> EvalQuery:
    turns: List[str] = []
    spans: List[PIIGroundTruth] = []
    calls: List[ExpectedToolCall] = []
    boundary: List[BoundaryPIIValue] = []
    for step in case.steps:
        if step.kind == "user":
            turns.append(step.text)
            for mention in step.mentions:
                spans.append(PIIGroundTruth(mention.placeholder, mention.text, len(turns) - 1))
                boundary.append(BoundaryPIIValue(mention.placeholder, mention.text, "user_turn"))
            continue
        turn = max(len(turns) - 1, 0)
        if step.kind == "tool":
            calls.append(ExpectedToolCall(turn, step.tool, {"list_id": step.list_id}))
            for mention in case.lists[step.list_id].mentions:
                boundary.append(BoundaryPIIValue(mention.placeholder, mention.text, "fixture_result"))
        else:
            expected = case.record_id(step.expect) if step.expect else ""
            args = {"list_id": step.list_id} if step.list_id else {}
            calls.append(ExpectedToolCall(turn, step.tool, args, expected))
            if step.expect:
                boundary.append(BoundaryPIIValue("[PERSON_NAME]", case.people[step.expect],
                                                 "fixture_result", expected))
                for value in (case.customers.get(step.expect) or {}).values():
                    boundary.append(BoundaryPIIValue("[PHONE]", value, "fixture_result", expected))
    return EvalQuery(
        id=case.id, language=case.language, bucket=BUCKET, turns=tuple(turns),
        pii_spans=tuple(spans), scenario_id=case.id, workflow="identity",
        expected_tool_calls=tuple(calls), boundary_pii_values=tuple(boundary),
        available_tools=IDENTITY_QUERY_TOOLS,
    )


def load_identity_queries() -> Tuple[Tuple[EvalQuery, ...], List[DirectoryRecord], List[Any]]:
    cases = load_identity_cases()
    return (tuple(to_eval_query(c) for c in cases), directory_records(cases), customer_fixtures(cases))


__all__ = [
    "BUCKET", "IDENTITY_YAML", "DirectoryList", "DirectoryRecord", "IdentityCase", "Mention", "Step",
    "LIMIT", "LONE", "PHONE", "customer_fixtures", "directory_records", "load_identity_cases",
    "load_identity_queries", "to_eval_query",
]
