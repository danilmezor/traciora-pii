"""Replay the ``trace`` cases (``dataset/scenarios/trace_cases.yaml``) and table what the library did.

Free: no provider, no model call. Each input goes through a virtualizer built as the product
builds it (``traciora_config("ru")`` with the ru, en and de regex policies together), in a vault
session of its own (or one per case with ``shared_session``):

  - a text through ``anonymize_text``, a structured tool result through ``anonymize_structured``;
  - every value the input must mask is classed ``masked``, ``left``, ``wrong type``, ``split``
    (two tokens) or ``partly``; every value it must keep, ``kept`` or ``masked``;
  - every input is also checked for a broken token (a ``_ref:`` left outside a whole token, or a
    token this session never minted) and for its restore (the output restores to what the input
    restores to, byte for byte);
  - a ``tool_fidelity`` input mints tokens, then sends model-written forms of them (full, bare,
    wrong category, hex alone) to an answer's restore and to the tool broker's argument restore.

Runs: ``regex`` replays the regex cases with no second pass; ``scripted`` replays the name-pass
cases with the stand-in that returns each input's declared spans (``detect``: what the trace's
encoder returned); ``encoder`` replays them with the real local encoder (ruBERT for ru), from
``PII_ENCODER_CACHE_DIR`` (default ``~/.cache/traciora-pii/encoder``).

    PYTHONPATH=src python -m benchmarks.pii_evaluation.run_trace_cases \\
        --runs regex,scripted,encoder --output before.md --json before.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cryptography.fernet import Fernet

from benchmarks.pii_evaluation.dataset.trace_cases import (
    BUCKETS,
    SECTIONS,
    TEMPLATE,
    TraceCase,
    TraceInput,
    load_trace_cases,
)
from benchmarks.pii_evaluation.measure_vault_ref_stability import ScriptedNameDetector, _covering_tokens

RUNS = ("regex", "scripted", "encoder")
DEFAULT_ENCODER_CACHE = "~/.cache/traciora-pii/encoder"


def profile(second_pass: str = "none"):
    """The product's library profile: ru first, then the en and de regex policies."""
    from traciora_pii.runtime import traciora_config

    cache = os.environ.get("PII_ENCODER_CACHE_DIR") or os.path.expanduser(DEFAULT_ENCODER_CACHE)
    return traciora_config("ru").with_overrides({"detector": {
        "regex_policy": None,
        "regex_policies": ["ru", "en", "de"],
        "second_pass": second_pass,
        "encoder": {"cache_dir": cache, "device": os.environ.get("PII_ENCODER_DEVICE", "cpu")},
    }})


@dataclass
class ValueSeen:
    value: str
    want: str                 # a category to mask as, "keep", or "not:<category>"
    status: str               # masked | left | wrong type: x | split | partly | kept | masked: x
    ok: bool


@dataclass
class WriteSeen:
    id: str
    where: str
    written: str
    restored: str
    status: str               # restored | left as token | refused: <error>
    ok: bool


@dataclass
class InputSeen:
    id: str
    form: str
    limit: bool
    anonymized: str
    values: List[ValueSeen] = field(default_factory=list)
    writes: List[WriteSeen] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)   # token broken, foreign token, restore, crossing, same
    open: bool = False                                  # a pinned input: recorded, not counted

    @property
    def ok(self) -> bool:
        return not self.problems and all(v.ok for v in self.values) and all(w.ok for w in self.writes)


@dataclass
class CaseSeen:
    case: str
    section: str
    bucket: str
    run: str
    holds_text: str
    decision_open: bool = False
    inputs: List[InputSeen] = field(default_factory=list)

    @property
    def counted(self) -> List[InputSeen]:
        return [i for i in self.inputs if not i.limit]

    @property
    def ok(self) -> bool:
        return all(i.ok for i in self.counted)

    @property
    def all_limit(self) -> bool:
        """Every input that must mask something is a known limit: the case shows no verdict."""
        maskers = [i for i in self.inputs if not i.open
                   and any(v.want != "keep" and not v.want.startswith("not:") for v in i.values)]
        return bool(maskers) and all(i.limit for i in maskers)


# ----------------------------------------------------------------------
# Tokens minted before the input
# ----------------------------------------------------------------------

def _expand(text: str, own: Dict[str, str], foreign: Dict[str, str]) -> str:
    def put(match: re.Match) -> str:
        kind, prefix, value = match.group("kind"), match.group("prefix"), match.group("value")
        table = foreign if kind.startswith("foreign") else own
        if value not in table:
            raise KeyError(f"no token minted for {value!r}")
        token = table[value]
        ident = token.split(":", 1)[1]
        return {"tok": token, "foreign": token, "bare": ident, "foreignbare": ident, "hex": ident.split("_", 1)[1],
                "as": f"{prefix}{ident}", "ashex": f"{prefix}{ident.split('_', 1)[1]}"}[kind]
    return TEMPLATE.sub(put, text)


def _expand_payload(payload: Any, own: Dict[str, str], foreign: Dict[str, str]) -> Any:
    if isinstance(payload, str):
        return _expand(payload, own, foreign)
    if isinstance(payload, list):
        return [_expand_payload(item, own, foreign) for item in payload]
    if isinstance(payload, dict):
        return {key: _expand_payload(item, own, foreign) for key, item in payload.items()}
    return payload


def _seed(vault, scope: str, pairs: Sequence[Tuple[str, str]]) -> Dict[str, str]:
    return {value: vault.get_or_create_token(scope, placeholder, value, source="seed")
            for placeholder, value in pairs}


class StandIn(ScriptedNameDetector):
    """The scripted stand-in, plus spans of any type an input declares (``spans``).

    A span is found by its text, or given as offsets into the text the second pass reads.
    Typed spans are returned as declared, overlaps included: two findings of one pass that
    overlap (C1b) are what a real encoder can return.
    """

    def __init__(self):
        super().__init__()
        self.typed: Sequence[Tuple[Any, ...]] = ()

    def detect(self, text: str) -> list:
        from traciora_pii._detector_common import LLMFinding

        findings = super().detect(text)
        for span in self.typed:
            if len(span) == 3:
                placeholder, start, end = span[0], int(span[1]), int(span[2])
            else:
                placeholder, start = span[0], text.find(span[1])
                if start < 0:
                    continue
                end = start + len(span[1])
            findings.append(LLMFinding("scripted", start, end, placeholder, text[start:end].lower()))
        return sorted(findings, key=lambda f: (f.start, f.end))


# ----------------------------------------------------------------------
# Classing one input
# ----------------------------------------------------------------------

def _category(token: str) -> str:
    return token.split("_ref:", 1)[0]


def _spans(text: str, value: str) -> List[Tuple[int, int]]:
    out, start = [], text.find(value)
    while start >= 0:
        out.append((start, start + len(value)))
        start = text.find(value, start + len(value))
    return out


def class_value(covered: Sequence[Tuple[int, int, str]], span: Tuple[int, int], want: str) -> Tuple[str, bool]:
    """What the anonymized text did to one value at *span* of the original."""
    start, end = span
    over = [(left, right, tok) for left, right, tok in covered if left < end and start < right]
    if want == "keep":
        return ("kept", True) if not over else (f"masked: {_category(over[0][2])}", False)
    if want.startswith("not:"):
        bad = [tok for _, _, tok in over if _category(tok) == want[4:]]
        if bad:
            return f"masked: {want[4:]}", False
        return ("kept", True) if not over else (f"masked: {_category(over[0][2])}", True)
    if not over:
        return "left", False
    if len(over) > 1:
        return "split", False
    left, right, tok = over[0]
    if not (left <= start and end <= right):
        return "partly", False
    if _category(tok) != want:
        return f"wrong type: {_category(tok)}", False
    return "masked", True


def _broken(anonymized: str) -> List[str]:
    """A token's piece left outside whole tokens: ``ress_ref:st_…``, ``ref:st_…``, ``:pe_…``."""
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN

    rest = REF_TOKEN_PATTERN.sub(" ", anonymized)
    return re.findall(r"[A-Za-z_]*ref:[a-z0-9_]*|:[a-z]{2}_[0-9a-f]+", rest)


_BARE_ID = re.compile(r"(?<!\w)(?<!_ref:)[a-z]{2}_[a-f0-9]{8}(?!\w)")


def _replay_input(virt, vault, scope: str, item: TraceInput, scripted: Optional[StandIn],
                  own: Dict[str, str], foreign: Dict[str, str]) -> InputSeen:
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN

    if scripted is not None:
        scripted.names = tuple(_expand(s, own, foreign) for s in (item.detect or ()))
        scripted.phones = ()
        scripted.typed = tuple((s[0], _expand(s[1], own, foreign)) if len(s) == 2 else s for s in item.spans)
    if item.payload is None and not item.text:
        original = anonymized = restored_out = restored_in = ""
    elif item.payload is not None:
        payload = _expand_payload(item.payload, own, foreign)
        original = json.dumps(payload, ensure_ascii=False)
        masked_payload = virt.anonymize_structured(scope, payload)
        anonymized = json.dumps(masked_payload, ensure_ascii=False)
        restored_out = json.dumps(virt.rehydrate_structured(scope, masked_payload), ensure_ascii=False)
        restored_in = json.dumps(virt.rehydrate_structured(scope, payload), ensure_ascii=False)
    else:
        original = _expand(item.text, own, foreign)
        anonymized = virt.anonymize_text(scope, original)
        restored_out = virt.rehydrate_text(scope, anonymized)
        restored_in = virt.rehydrate_text(scope, original)
    seen = InputSeen(item.id, item.form, item.limit or item.decision_open, anonymized, open=item.decision_open)

    wanted = ([(_expand(v, own, foreign), cat) for v, cat in item.mask]
              + [(_expand(v, own, foreign), "keep") for v in item.keep]
              + [(_expand(v, own, foreign), f"not:{cat}") for v, cat in item.not_as])
    try:
        covered = _covering_tokens(original, anonymized, [v for v, _ in wanted])
        # A token already in the input and passed through unchanged masked nothing.
        covered = [(left, right, tok) for left, right, tok in covered if original[left:right] != tok]
    except ValueError:
        covered = None
        seen.problems.append("output does not align with the input")
    if covered is not None:
        for value, want in wanted:
            spans = _spans(original, value)
            results = [class_value(covered, span, want) for span in spans] or [("not in input", False)]
            bad = next((r for r in results if not r[1]), results[0])
            seen.values.append(ValueSeen(value, want, bad[0], bad[1]))
            if want not in ("keep",) and not want.startswith("not:"):
                tok = next((t for left, right, t in covered if left <= spans[0][0] and spans[0][1] <= right), None)
                if tok and bad[1]:
                    own.setdefault(value, tok)
        for sep in item.no_cross:
            crossing = [original[left:right] for left, right, _ in covered if sep in original[left:right]]
            if crossing:
                seen.problems.append(f"a masked span crosses {sep!r}: {crossing}")
        def token_of(value: str) -> Optional[str]:
            at = original.find(value)
            return next((t for left, right, t in covered if at >= 0 and at >= left
                         and at + len(value) <= right), None) or own.get(value)

        for a, b in item.same:
            ta, tb = token_of(a), token_of(b)
            if ta is None or ta != tb:
                seen.problems.append(f"{a!r} and {b!r} are not one token")
        for a, b in item.different:
            ta, tb = token_of(a), token_of(b)
            if ta is None or tb is None or ta == tb:
                seen.problems.append(f"{a!r} and {b!r} are not two tokens")

    remnants = _broken(anonymized)
    if remnants:
        seen.problems.append(f"token broken: {remnants}")
    strangers = sorted({m.group() for m in REF_TOKEN_PATTERN.finditer(anonymized)
                        if vault.resolve_token(scope, m.group()) is None})
    strangers += sorted({m.group() for m in _BARE_ID.finditer(anonymized)
                         if vault.resolve_token(scope, m.group()) is None})
    if strangers:
        seen.problems.append(f"token this session never minted, passed through: {strangers}")
    # A foreign token resolved to its raw value and not masked again sends that value as text.
    leaked = [value for value in foreign if value in anonymized]
    if leaked:
        seen.problems.append(f"a foreign token's value is in the output: {leaked}")
    # A foreign token cannot restore in this session: replacing or re-minting it is the fix, so the
    # byte-for-byte comparison is skipped for an input that carries one.
    foreign_input = "{{foreign" in json.dumps(item.payload, ensure_ascii=False) + item.text
    if (not foreign_input and restored_out != restored_in
            and restored_out != _allowed_restore(virt, vault, scope, item, original, covered or [], own, foreign)):
        seen.problems.append("restore differs from the input")

    for write in item.writes:
        written = _expand(write.text, own, foreign)
        if write.where == "answer":
            restored = virt.rehydrate_text(scope, written)   # an answer cannot be refused: any error raises
        else:
            try:
                restored = _through_broker(virt, scope, written)
            except _CRASHES:
                raise
            except Exception as exc:  # noqa: BLE001 - only a refusal naming the token is an outcome
                # The library has no refusal type yet: a tool argument's refusal counts only when
                # its message names the token as written. Anything else is a crash and is raised,
                # except a broker's returned answer, which is scored and never raised.
                # A real refusal names the token, not the whole argument: a message that repeats the
                # argument (``done: <argument>``, ``failed on <args>``) is not a refusal.
                message = str(exc)
                named = (written not in message
                         and any(form in message for form in _written_forms(write.text, written, own, foreign)))
                if not named and not isinstance(exc, _NotDelivered):
                    raise
                status = f"refused: {exc}" if named else f"not delivered: {exc}"
                seen.writes.append(WriteSeen(write.id, write.where, written, "", status, named))
                continue
        if write.restored_as is not None:
            # A limit: the restore's exact output is recorded, whatever it leaves.
            ok = restored == _expand(write.restored_as, own, foreign)
            seen.writes.append(WriteSeen(write.id, write.where, written, restored,
                                         "restored as recorded" if ok else "restored otherwise", ok))
            continue
        if write.shapes is not None:
            # What the restore cannot resolve is left, and the shape check must name each piece,
            # in order, and nothing else: a store's write gate refuses on it.
            reported = [shape.text for shape in virt.token_shapes(scope, written)]
            expected = [_expand(text, own, foreign) for text in write.shapes]
            missing = [v for v in write.restores if v not in restored]
            ok = reported == expected and not missing
            status = "shapes reported" if ok else (f"shapes differ: {reported}" if reported != expected
                                                   else "wrong value")
            seen.writes.append(WriteSeen(write.id, write.where, written, restored, status, ok))
            continue
        if write.unchanged:
            # An id no session issued, or one written where it cannot be a token: never touched.
            ok = restored == written
            seen.writes.append(WriteSeen(write.id, write.where, written, restored,
                                         "kept as written" if ok else "changed", ok))
            continue
        idents = {tok.rsplit("_", 1)[1] for tok in own.values()}
        left = [h for h in idents if h in restored]
        missing = [v for v in write.restores if v not in restored]
        # Any ``ref:`` left over is a token or its fragment (C10: ``…dref:st_…`` restores the
        # street id and leaves ``ref:`` glued in the text).
        ok = not left and not missing and "ref:" not in restored
        status = "restored" if ok else ("left as token" if left or "ref:" in restored else "wrong value")
        seen.writes.append(WriteSeen(write.id, write.where, written, restored, status, ok))
    return seen


def _through_broker(virt, scope: str, written: str) -> str:
    """What a tool receives when the model passes *written*: a tool wrapped by the library's broker."""
    from langchain_core.tools import tool
    from traciora_pii.pii_tool_broker import make_pii_brokered_tool

    received: List[str] = []

    @tool
    def record(argument: str) -> str:
        """Store the argument."""
        received.append(argument)
        return "ok"

    result = make_pii_brokered_tool(record, scope, virt).invoke({"argument": written})
    if not received:
        # The broker answered without calling the tool: a refusal returned as a string.
        raise _NotDelivered(str(result))
    return received[0]


class _NotDelivered(Exception):
    """The brokered tool was never called; the broker's answer is the message."""


# A lookup or type error that happens to carry the token is a crash, never a refusal.
_CRASHES = (LookupError, TypeError, AttributeError)


def _written_forms(template: str, written: str, own: Dict[str, str], foreign: Dict[str, str]) -> List[str]:
    """Each token form the write put in, as written."""
    return [_expand(m.group(), own, foreign) for m in TEMPLATE.finditer(template)] or [written]


def _allowed_restore(virt, vault, scope: str, item: TraceInput, original: str,
                     covered: Sequence[Tuple[int, int, str]], own: Dict[str, str],
                     foreign: Dict[str, str]) -> str:
    """The input's restore with the forms the identity bucket allows: a mention declared one person
    with another (``same``) shown in that person's form, and a phone token shown in its first format
    when its covered span holds the same number (compared digit for digit over the span)."""
    text = original
    for left, right, tok in sorted(covered, reverse=True):
        shown = vault.resolve_token(scope, tok) if _category(tok) == "phone" else None
        if shown and re.sub(r"\D", "", shown)[-10:] == re.sub(r"\D", "", original[left:right])[-10:]:
            text = text[:left] + shown + text[right:]
    allowed = virt.rehydrate_text(scope, text)
    for a, b in item.same:
        token = own.get(_expand(b, own, foreign))
        shown = vault.resolve_token(scope, token) if token else None
        if shown:
            allowed = allowed.replace(_expand(a, own, foreign), shown)
    return allowed


def replay_case(case: TraceCase, run: str, detector: Any = None) -> CaseSeen:
    from traciora_pii.pii_vault import PIIVaultStore
    from traciora_pii.pii_virtualizer import PIIVirtualizer

    scripted = StandIn() if run == "scripted" else None
    second = scripted if run == "scripted" else (detector if run == "encoder" else None)
    config = profile("encoder" if run == "encoder" else "none")
    vault = PIIVaultStore(db_path=":memory:", encryption_key=Fernet.generate_key())
    exempt: List[str] = list(case.exempt)
    virt = PIIVirtualizer(vault, config=config, second_pass_detector=second, exempt_values=lambda: tuple(exempt))
    seen = CaseSeen(case.id, case.section, case.bucket, run, case.holds, case.decision_open)
    try:
        foreign: Dict[str, str] = {}
        if case.seed_foreign:
            other = f"trace-other:{case.id}"
            vault.open_session(other)
            foreign = _seed(vault, other, case.seed_foreign)
        own: Dict[str, str] = {}
        scope = None
        for item in case.inputs:
            if scope is None or not case.shared_session:
                scope = f"trace:{case.id}:{item.id}" if not case.shared_session else f"trace:{case.id}"
                vault.open_session(scope)
                own = _seed(vault, scope, case.seed)
            if item.only and run not in item.only:
                continue
            exempt[:] = list(case.exempt) + list(item.exempt)
            seen.inputs.append(_replay_input(virt, vault, scope, item, scripted, own, foreign))
    finally:
        vault.close()
    return seen


def build_encoder():
    from traciora_pii.pii_virtualizer import build_second_pass_detector

    return build_second_pass_detector(profile("encoder"))


def replay_all(cases: Sequence[TraceCase], runs: Sequence[str]) -> List[CaseSeen]:
    detector = build_encoder() if "encoder" in runs else None
    out = []
    for run in runs:
        for case in cases:
            if (case.passes == "regex") == (run == "regex"):
                out.append(replay_case(case, run, detector))
    return out


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------

def _value_summary(inputs: Sequence[InputSeen]) -> str:
    groups: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for item in inputs:
        for v in item.values:
            group = "keep" if v.want == "keep" else ("not as " + v.want[4:] if v.want.startswith("not:")
                                                    else f"mask as {v.want}")
            groups[group][v.status] += 1
        for w in item.writes:
            groups[f"{w.where} write"][w.status.split(":")[0]] += 1
        for p in item.problems:
            groups["checks"][p.split(":")[0]] += 1
    return "; ".join(f"{g}: " + ", ".join(f"{n} {s}" for s, n in sorted(c.items())) for g, c in groups.items())


def report(seen: Sequence[CaseSeen]) -> Dict[str, Any]:
    totals: Dict[str, Dict[str, List[int]]] = {"section": {}, "bucket": {}, "run": {}}
    for case in seen:
        if case.decision_open:
            row = totals["run"].setdefault(f"{case.run}, decision open (not counted)", [0, 0, 0, 0])
            row[1] += 1
            row[3] += len(case.counted)
            continue
        if case.all_limit:
            row = totals["run"].setdefault(f"{case.run}, limit cases (not counted)", [0, 0, 0, 0])
            row[1] += 1
            row[2] += sum(i.ok for i in case.counted)
            row[3] += len(case.counted)
            continue
        for kind, key in (("section", f"{case.section} ({case.run})"), ("bucket", f"{case.bucket} ({case.run})"),
                          ("run", case.run)):
            row = totals[kind].setdefault(key, [0, 0, 0, 0])
            row[0] += case.ok
            row[1] += 1
            row[2] += sum(i.ok for i in case.counted)
            row[3] += len(case.counted)
    return {"cases": [asdict(c) | {"ok": c.ok} for c in seen], "totals": totals}


def verdict(case: CaseSeen) -> str:
    if case.decision_open:
        return "decision open"
    return "limit" if case.all_limit else ("pass" if case.ok else "FAIL")


def markdown(seen: Sequence[CaseSeen], *, title: str, command: str = "") -> str:
    lines = [f"# {title}", ""]
    if command:
        lines += ["Re-run with one command, from the worktree root:", "", "```", command, "```", ""]
    rep = report(seen)
    lines += ["## Totals", "",
              "A case passes when every counted input passes. "
              "Limit and decision-open inputs are shown, not counted. A case whose every masking input "
              "is a limit reads \"limit\" and is left out of the case totals.", "",
              "| By | Cases pass / all | Inputs pass / all |", "|---|---:|---:|"]
    order = {s: i for i, s in enumerate(SECTIONS + BUCKETS + RUNS)}
    for kind in ("section", "bucket", "run"):
        for key, (cp, ct, ip, it) in sorted(rep["totals"][kind].items(),
                                             key=lambda kv: (order.get(kv[0].split(" ")[0], 99), kv[0])):
            lines.append(f"| {kind} {key} | {cp} / {ct} | {ip} / {it} |")
    lines += ["", "## Cases", "",
              "| Case | Bucket | Run | Inputs pass | What the library did | Case |", "|---|---|---|---:|---|:---:|"]
    for case in seen:
        lines.append(f"| `{case.case}` | {case.bucket} | {case.run} | {sum(i.ok for i in case.counted)}/"
                     f"{len(case.counted)} | {_value_summary(case.counted)} | {verdict(case)} |")
    lines += ["", "## Inputs", ""]
    for case in seen:
        lines += [f"### `{case.case}` ({case.run})", "", f"Must hold: {case.holds_text}", "",
                  "| Input | Form | Result | Output |", "|---|---|---|---|"]
        for item in case.inputs:
            what = [f"{v.value!r} {v.status}" for v in item.values] + [
                f"{w.where} `{w.written}` {w.status}" for w in item.writes] + item.problems
            mark = ("decision open, " if item.open else "limit, " if item.limit else "") + (
                "recorded" if case.decision_open else ("pass" if item.ok else "FAIL"))
            out = item.anonymized.replace("|", "\\|").replace("\n", " ⏎ ")
            lines.append(f"| {item.id} | {item.form} | {mark}: " + "; ".join(what).replace("|", "\\|")
                         + f" | `{out[:220]}` |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="regex,scripted,encoder",
                        help="Comma-separated: regex (regex cases, no second pass), scripted (name-pass "
                             "cases, the stand-in), encoder (name-pass cases, the local encoder).")
    parser.add_argument("--case", action="append", default=[], help="Only these case ids (repeatable).")
    parser.add_argument("--title", default="Trace cases")
    parser.add_argument("--output", default=None, help="Write the markdown table here.")
    parser.add_argument("--json", default=None, help="Write every input's outcome here.")
    args = parser.parse_args(argv)
    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    unknown = set(runs) - set(RUNS)
    if unknown:
        parser.error(f"unknown runs {sorted(unknown)}")
    known = {c.id for c in load_trace_cases()}
    missing = sorted(set(args.case) - known)
    if missing:
        parser.error(f"unknown case ids {missing}")
    cases = [c for c in load_trace_cases() if not args.case or c.id in args.case]
    seen = replay_all(cases, runs)
    env = "PII_ENCODER_CACHE_DIR=$HOME/.cache/traciora-pii/encoder " if "encoder" in runs else ""
    command = env + "PYTHONPATH=src .venv/bin/python -m benchmarks.pii_evaluation.run_trace_cases " + " ".join(
        a if " " not in a else repr(a) for a in (argv if argv is not None else sys.argv[1:]))
    text = markdown(seen, title=args.title, command=command)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(report(seen), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
