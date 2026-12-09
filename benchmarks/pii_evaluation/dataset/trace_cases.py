"""The ``trace`` cases: each masking failure shape read in a tenant's production traces.

Cases live in ``scenarios/trace_cases.yaml`` (format at its top). Each case id carries the
letter and number of the coordinator's list (``eval-cases.md``: A personal data that reached
the provider, B text that is not personal data, C tokens after they were made), so a
before and an after table read against that list.

Like the identity bucket, the file is hand-written, the renderer skips it, and it is kept
out of :func:`load_dataset`, so the trilingual suite's numbers do not move. Each case names
the existing bucket it belongs to (``recall``, ``hard_negative``, ``no_pii_control``,
``identity``, ``tool_fidelity``); ``run_trace_cases`` replays it, free, with no model.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import yaml

TRACE_YAML = Path(__file__).resolve().parent / "scenarios" / "trace_cases.yaml"

SECTIONS = ("A", "B", "C")
BUCKETS = ("recall", "hard_negative", "no_pii_control", "identity", "tool_fidelity")
PASSES = ("regex", "name")
FORMS = ("sql", "json", "transcript", "web", "chat", "title", "list", "answer", "tool_arg", "frame")
WHERES = ("answer", "tool_arg")

# A token minted before the input is read, put into its text:
#   {{tok:VALUE}}       this session's full token for VALUE
#   {{bare:VALUE}}      its id without the category (pe_1a2b3c4d)
#   {{hex:VALUE}}       its eight hex digits alone
#   {{as:PREFIX:VALUE}} PREFIX glued to its id: a wrong category (pl_ref:pl_1a2b3c4d) or
#                       a cut token's tail (ress_ref:st_1a2b3c4d, :pe_1a2b3c4d)
#   {{ashex:PREFIX:VALUE}} PREFIX glued to its eight hex digits: the id without its two
#                       letters (person_name_ref:1a2b3c4d) or under letters not its own
#                       (person_name_ref:pe_ before a plate's digits)
#   {{foreign:VALUE}}   a full token for VALUE minted in another session
#   {{foreignbare:VALUE}} that token's id without the category
TEMPLATE = re.compile(
    r"\{\{(?P<kind>tok|bare|hex|ashex|as|foreign|foreignbare):(?:(?P<prefix>:|(?:[A-Za-z_]*(?:ref|Ref|REF):)?(?:[a-z]{2}_)?))?(?P<value>[^}]+)\}\}")

_CASE_ID = re.compile(r"^trace-[ABC]\d+[a-z]?-[a-z0-9-]+$")


@dataclass(frozen=True)
class Write:
    """A model-written form of a minted token, sent where it would be restored."""
    id: str
    where: str                              # "answer" (rehydrate_text) | "tool_arg" (the tool broker)
    text: str                               # with templates
    restores: Tuple[str, ...]               # values the restored text must hold
    unchanged: bool = False                 # the restore must leave the text exactly as written
    shapes: Optional[Tuple[str, ...]] = None  # what token_shapes must report in the written text, in order
    restored_as: Optional[str] = None       # the exact restored text (a limit pins what is left)


@dataclass(frozen=True)
class TraceInput:
    id: str
    form: str
    text: str = ""                          # the input, with templates
    payload: Any = None                     # a structured tool result instead of text
    mask: Tuple[Tuple[str, str], ...] = ()  # (value, token category) each must be masked as
    keep: Tuple[str, ...] = ()              # each must stay readable, as written
    not_as: Tuple[Tuple[str, str], ...] = ()  # (value, category) it must never be masked as
    detect: Optional[Tuple[str, ...]] = None  # the scripted stand-in's name spans (default none)
    spans: Tuple[Tuple[str, Any, Any], ...] = ()  # stand-in spans of any type: (placeholder, text)
                                            # or (placeholder, start, end) into the detector's text
    exempt: Tuple[str, ...] = ()            # site names the host exempts for this input
    only: Tuple[str, ...] = ()              # the runs this input is replayed in (default: all)
    decision_open: bool = False             # pinned behaviour: recorded, not counted
    no_cross: Tuple[str, ...] = ()          # cell separators no masked span may contain
    same: Tuple[Tuple[str, str], ...] = ()  # two values that must carry one token
    different: Tuple[Tuple[str, str], ...] = ()  # two values that must carry two tokens
    limit: bool = False                     # a known limit: reported, not counted
    writes: Tuple[Write, ...] = ()          # tool_fidelity: model-written forms to restore

    @property
    def source_text(self) -> str:
        return self.text if self.payload is None else json.dumps(self.payload, ensure_ascii=False)


@dataclass(frozen=True)
class TraceCase:
    id: str
    section: str
    bucket: str
    passes: str                             # "regex": no second pass | "name": scripted and encoder
    re_enacts: str
    holds: str
    inputs: Tuple[TraceInput, ...]
    exempt: Tuple[str, ...] = ()            # site names the host exempts
    seed: Tuple[Tuple[str, str], ...] = ()  # (placeholder, value) tokens the session holds first
    seed_foreign: Tuple[Tuple[str, str], ...] = ()  # (placeholder, value) minted in another session
    shared_session: bool = False            # inputs run in order in one session
    decision_open: bool = False             # pinned behaviour: recorded, not pass or fail

    @property
    def number(self) -> str:
        return self.id.split("-")[1]


def _pairs(raw: Any) -> Tuple[Tuple[str, str], ...]:
    return tuple((str(a), str(b)) for a, b in (raw or ()))


def load_trace_cases(path: Path = TRACE_YAML) -> Tuple[TraceCase, ...]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    cases, seen = [], set()
    for entry in data:
        case_id = entry["id"]
        if not _CASE_ID.match(case_id):
            raise ValueError(f"{case_id}: an id is trace-<letter><number>-<slug>")
        if case_id in seen:
            raise ValueError(f"{case_id}: used twice")
        seen.add(case_id)
        inputs = []
        for raw in entry["inputs"]:
            writes = tuple(Write(str(w["id"]), w["where"], w["text"], tuple(w.get("restores") or ()),
                                 bool(w.get("unchanged")),
                                 tuple(w["shapes"]) if w.get("shapes") is not None else None,
                                 w.get("restored_as"))
                           for w in raw.get("writes") or ())
            item = TraceInput(
                id=str(raw["id"]), form=raw["form"], text=raw.get("text", ""), payload=raw.get("payload"),
                mask=_pairs(raw.get("mask")), keep=tuple(raw.get("keep") or ()),
                not_as=_pairs(raw.get("not_as")),
                detect=tuple(raw["detect"]) if raw.get("detect") is not None else None,
                no_cross=tuple(raw.get("no_cross") or ()), same=_pairs(raw.get("same")),
                different=_pairs(raw.get("different")),
                limit=bool(raw.get("limit")), writes=writes,
                spans=tuple(tuple(x) for x in raw.get("spans") or ()),
                exempt=tuple(raw.get("exempt") or ()),
                only=tuple(raw.get("only") or ()),
                decision_open=bool(raw.get("decision_open")),
            )
            _check_input(case_id, item)
            inputs.append(item)
        ids = [i.id for i in inputs]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{case_id}: input ids repeat")
        case = TraceCase(
            id=case_id, section=entry["section"], bucket=entry["bucket"], passes=entry["pass"],
            re_enacts=entry["re_enacts"], holds=entry["holds"], inputs=tuple(inputs),
            exempt=tuple(entry.get("exempt") or ()), seed=_pairs(entry.get("seed")),
            seed_foreign=_pairs(entry.get("seed_foreign")),
            shared_session=bool(entry.get("shared_session")),
            decision_open=bool(entry.get("decision_open")),
        )
        if case.section not in SECTIONS or case.id[6] != case.section:
            raise ValueError(f"{case_id}: section {case.section!r} does not match the id")
        if case.bucket not in BUCKETS or case.passes not in PASSES:
            raise ValueError(f"{case_id}: unknown bucket or pass")
        cases.append(case)
    return tuple(cases)


def _check_input(case_id: str, item: TraceInput) -> None:
    where = f"{case_id}#{item.id}"
    if item.form not in FORMS:
        raise ValueError(f"{where}: unknown form {item.form!r}")
    text = item.source_text
    if not text and not item.writes:
        raise ValueError(f"{where}: an input has a text, a payload or writes")
    for value in [v for v, _ in item.mask] + list(item.keep) + [v for v, _ in item.not_as] + list(item.detect or ()) + [
            s[1] for s in item.spans if len(s) == 2]:
        # A text with a template is checked after expansion, by the run.
        if TEMPLATE.search(value) is None and TEMPLATE.search(text) is None and value not in text:
            raise ValueError(f"{where}: {value!r} is not in the input")
    for write in item.writes:
        if write.where not in WHERES:
            raise ValueError(f"{where}: unknown write target {write.where!r}")
        if write.unchanged and write.restores:
            raise ValueError(f"{where}: a write left unchanged restores nothing")


def placeholder_category(placeholder: str) -> str:
    """``[PERSON_NAME]`` -> ``person_name``, the category a token of that type carries."""
    from traciora_pii.pii_vault import _DEFAULT_REGEX_POLICY

    for spec in _DEFAULT_REGEX_POLICY.placeholders:
        if spec.placeholder == placeholder:
            return spec.vault_category.value
    raise KeyError(placeholder)


__all__ = [
    "BUCKETS", "FORMS", "PASSES", "SECTIONS", "TEMPLATE", "TRACE_YAML", "TraceCase", "TraceInput",
    "Write", "load_trace_cases", "placeholder_category",
]
