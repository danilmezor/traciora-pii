"""The trace cases: the file loads, every case runs free, and the harness's own checks work.

The cases record what the library does today; most fail on purpose (they were written before
the personal-data day's fixes). These tests hold the harness, not the library's results.
"""
from __future__ import annotations

import re

import pytest

from benchmarks.pii_evaluation.dataset import load_dataset
from benchmarks.pii_evaluation.dataset.trace_cases import TraceCase, TraceInput, Write, load_trace_cases
from benchmarks.pii_evaluation.run_trace_cases import (
    _broken,
    _expand,
    class_value,
    markdown,
    replay_all,
    replay_case,
)


def _case(*inputs, **kw) -> TraceCase:
    base = dict(id="trace-C99-test", section="C", bucket="hard_negative", passes="name",
                re_enacts="test", holds="test", inputs=tuple(inputs))
    base.update(kw)
    return TraceCase(**base)


def test_every_case_id_carries_its_list_letter_and_number():
    cases = load_trace_cases()
    assert all(re.match(r"^trace-[ABC]\d+[a-z]?-", c.id) for c in cases)
    numbers = {c.number for c in cases}
    # A18 to A28 and B23 to B25: the review of the look-alike fix. A29, B19, B19b and C2b to C2i: the
    # learned-word fix and its review.
    assert {"A1", "A2", "A3", "A4", "A5", "A6", "A7", "A14", "A15", "A16", "A17",
            "A18", "A19", "A20", "A21", "A22", "A23", "A24", "A25", "A26", "A27", "A28", "A29",
            "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B16", "B17", "B21", "B22", "B23", "B24", "B25",
            "B13", "B15", "B19", "B19b", "C1", "C1b", "C2", "C2b", "C2c", "C2d", "C2e", "C2f", "C2g",
            "C2h", "C2i", "C3", "C4", "C4b", "C4c", "C5", "C6", "C6b", "C6c", "C10", "C10b", "C10c"} == numbers


def test_the_trace_cases_stay_out_of_the_trilingual_suite():
    assert not [q for q in load_dataset(regenerate=True) if q.id.startswith("trace-")]


def test_class_value_names_each_outcome():
    tok_p, tok_n = "phone_ref:ph_00000001", "person_name_ref:pe_00000002"
    assert class_value([(0, 5, tok_p)], (0, 5), "phone") == ("masked", True)
    assert class_value([], (0, 5), "phone") == ("left", False)
    assert class_value([(0, 5, tok_n)], (0, 5), "phone") == ("wrong type: person_name", False)
    assert class_value([(0, 2, tok_n), (3, 5, tok_n)], (0, 5), "person_name") == ("split", False)
    assert class_value([(0, 3, tok_n)], (0, 5), "person_name") == ("partly", False)
    assert class_value([], (0, 5), "keep") == ("kept", True)
    assert class_value([(1, 2, tok_p)], (0, 5), "keep") == ("masked: phone", False)
    assert class_value([(0, 5, tok_n)], (0, 5), "not:phone")[1] is True


def test_a_cut_or_glued_token_is_seen():
    whole = "на street_address_ref:st_1a2b3c4d начата"
    assert _broken(whole) == []
    assert _broken("на person_name_ref:pe_1a2b3c4dress_ref:st_5e6f7a8b") == ["ress_ref:st_5e6f7a8b"]
    assert _broken("на person_name_ref:pe_1a2b3c4dref:st_5e6f7a8b") == ["ref:st_5e6f7a8b"]
    assert _broken("street_address_ref:st_1a2b3c4d:pe_5e6f7a8b, 7") == [":pe_5e6f7a8b"]


def test_a_token_already_in_the_input_is_kept_whole_and_not_counted_as_masking():
    # C1 extension: {{tok:…}} puts a token the session holds into the input.
    case = _case(TraceInput("01", "frame", text="смена на {{tok:улица Лесная, 5}} начата",
                            keep=("{{tok:улица Лесная, 5}}",)),
                 seed=(("[STREET_ADDRESS]", "улица Лесная, 5"),), passes="regex")
    seen = replay_case(case, "regex")
    assert seen.ok, seen.inputs[0]


def test_a_foreign_token_is_flagged_and_an_own_one_is_not():
    # C5 extension: {{foreign:…}} is minted in another session of the same vault.
    case = _case(TraceInput("01", "frame", text="{{foreign:Пётр Сидоров}} ждёт", keep=("ждёт",)),
                 TraceInput("02", "frame", text="{{tok:Анна Котова}} ждёт", keep=("ждёт",)),
                 seed=(("[PERSON_NAME]", "Анна Котова"),),
                 seed_foreign=(("[PERSON_NAME]", "Пётр Сидоров"),), passes="regex")
    foreign, own = replay_case(case, "regex").inputs
    assert any("never minted" in p for p in foreign.problems)
    assert own.ok


def test_overlapping_stand_in_spans_reach_the_library_as_declared():
    # C1b extension: typed spans at offsets, overlaps kept. Whatever the library does with
    # them, the harness must report a cut token or a broken restore, never pass it silently.
    case = _case(TraceInput("01", "transcript", text="Анны Сергеевой 27, бокс 2", keep=("бокс 2",),
                            spans=(("[PERSON_NAME]", 0, 19), ("[STREET_ADDRESS]", 4, 17))))
    item = replay_case(case, "scripted").inputs[0]
    whole = not _broken(item.anonymized)
    assert item.ok == (whole and not item.problems)
    # The library merges overlapping findings: the token stays whole.
    assert whole and not any("broken" in p for p in item.problems)


def test_a_span_crossing_a_cell_is_reported():
    # C3 extension: no_cross. The library cuts a stand-in name at a cell today; a separator
    # that is not a cell boundary to it (here « и ») shows the check firing.
    case = _case(TraceInput("01", "sql", text="| Артур | Назаров | 12 |", detect=("Артур | Назаров",),
                            no_cross=("|",)),
                 TraceInput("02", "sql", text="Артур и Назаров", detect=("Артур и Назаров",),
                            no_cross=(" и ",)))
    cut, crossed = replay_case(case, "scripted").inputs
    assert not any("crosses" in p for p in cut.problems)
    assert any("crosses" in p for p in crossed.problems)


def test_model_written_forms_are_scored_per_form():
    # C4 extension: writes. A full token restores in an answer and a tool argument today.
    case = _case(TraceInput("01", "answer", writes=(
        Write("a", "answer", "Ответьте {{tok:Пётр Сидоров}}", ("Пётр Сидоров",)),
        Write("t", "tool_arg", "найти {{tok:Пётр Сидоров}}", ("Пётр Сидоров",)),
        Write("w", "answer", "клиент ress_ref:st_5e1f0a93", ()))),
        seed=(("[PERSON_NAME]", "Пётр Сидоров"),), passes="regex", bucket="tool_fidelity")
    writes = replay_case(case, "regex").inputs[0].writes
    assert [w.ok for w in writes[:2]] == [True, True]
    assert writes[2].status == "left as token"


def test_a_write_left_unchanged_passes_only_byte_for_byte(monkeypatch):
    case = _case(TraceInput("01", "answer", writes=(
        Write("a", "answer", "коммит 3f9c2a1b", (), unchanged=True),
        Write("b", "answer", "клиент {{ashex:person_name_ref:Пётр Сидоров}}", (), unchanged=True))),
        seed=(("[PERSON_NAME]", "Пётр Сидоров"),), passes="regex", bucket="tool_fidelity")
    from traciora_pii.pii_virtualizer import PIIVirtualizer

    real = PIIVirtualizer.rehydrate_text
    monkeypatch.setattr(PIIVirtualizer, "rehydrate_text",
                        lambda self, scope, text: real(self, scope, text).replace("person_name_ref:", "x"))
    first, second = replay_case(case, "regex").inputs[0].writes
    assert (first.ok, first.status) == (True, "kept as written")
    assert (second.ok, second.status) == (False, "changed")


def test_the_templates_put_each_form_of_an_id():
    own = {"V": "person_name_ref:pe_1a2b3c4d"}
    assert _expand("{{ashex:person_name_ref:V}} {{ashex:person_name_ref:pl_V}} {{ashex:pl_V}}", own, {}) == (
        "person_name_ref:1a2b3c4d person_name_ref:pl_1a2b3c4d pl_1a2b3c4d")
    assert _expand("{{as::V}} {{as:ress_ref:V}} {{hex:V}}", own, {}) == (
        ":pe_1a2b3c4d ress_ref:pe_1a2b3c4d 1a2b3c4d")


def test_the_regex_cases_run_with_no_encoder_and_every_case_reports():
    cases = [c for c in load_trace_cases() if c.passes == "regex"]
    seen = replay_all(cases, ["regex"])
    assert [s.case for s in seen] == [c.id for c in cases]
    assert all(len(s.inputs) == len(c.inputs) for s, c in zip(seen, cases))
    assert "## Totals" in markdown(seen, title="t")


@pytest.mark.parametrize("run", ["scripted"])
def test_the_name_pass_cases_run_with_the_stand_in(run):
    cases = [c for c in load_trace_cases() if c.passes == "name"]
    seen = replay_all(cases, [run])
    assert len(seen) == len(cases)


def test_a_fix_that_re_mints_a_foreign_token_passes(monkeypatch):
    # Item: a foreign token cannot restore here, so the restore comparison is skipped for it.
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN
    from traciora_pii.pii_virtualizer import PIIVirtualizer

    real = PIIVirtualizer.anonymize_text

    def re_mint(self, scope, text):
        out = real(self, scope, text)
        for token in set(REF_TOKEN_PATTERN.findall(out)):
            if self._vault.resolve_token(scope, token) is None:
                out = out.replace(token, self._vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров"))
        return out

    case = _case(TraceInput("01", "frame", text="{{foreign:Пётр Сидоров}} ждёт", keep=("ждёт",)),
                 seed_foreign=(("[PERSON_NAME]", "Пётр Сидоров"),), passes="regex")
    assert not replay_case(case, "regex").ok
    monkeypatch.setattr(PIIVirtualizer, "anonymize_text", re_mint)
    item = replay_case(case, "regex").inputs[0]
    assert item.ok, item.problems


def _write_case(text):
    return _case(TraceInput("01", "tool_arg", writes=(Write("t", "tool_arg", text, ("Пётр Сидоров",)),)),
                 seed=(("[PERSON_NAME]", "Пётр Сидоров"),), passes="regex", bucket="tool_fidelity")


def test_a_refusal_counts_only_when_it_names_the_token_and_a_crash_is_raised(monkeypatch):
    from traciora_pii.pii_virtualizer import PIIVirtualizer

    def refuse(self, scope, text):
        raise ValueError(f"cannot resolve {text.split()[-1]}")

    monkeypatch.setattr(PIIVirtualizer, "rehydrate_text", refuse)
    writes = replay_case(_write_case("найти {{hex:Пётр Сидоров}}"), "regex").inputs[0].writes
    assert writes[0].status.startswith("refused") and writes[0].ok

    def crash(self, scope, text):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(PIIVirtualizer, "rehydrate_text", crash)
    with pytest.raises(RuntimeError):
        replay_case(_write_case("найти {{hex:Пётр Сидоров}}"), "regex")


def test_a_tool_argument_goes_through_the_brokered_tool(monkeypatch):
    from traciora_pii import pii_tool_broker

    calls = []
    real = pii_tool_broker.make_pii_brokered_tool
    monkeypatch.setattr(pii_tool_broker, "make_pii_brokered_tool",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    writes = replay_case(_write_case("найти {{tok:Пётр Сидоров}}"), "regex").inputs[0].writes
    assert calls and writes[0].ok


def test_only_and_decision_open_inputs():
    case = _case(TraceInput("01", "chat", text="звоните 123-456-7890", mask=(("123-456-7890", "phone"),),
                            only=("encoder",)),
                 TraceInput("02", "chat", text="a 345 67 89", mask=(("345 67 89", "phone"),), decision_open=True),
                 passes="regex")
    seen = replay_case(case, "regex")
    assert [i.id for i in seen.inputs] == ["02"]
    assert seen.inputs[0].open and seen.counted == [] and seen.ok


def test_an_unknown_case_id_is_an_error():
    from benchmarks.pii_evaluation.run_trace_cases import main

    with pytest.raises(SystemExit) as exit_info:
        main(["--runs", "regex", "--case", "trace-A1-no-such-case"])
    assert exit_info.value.code == 2


def test_different_requires_two_tokens():
    case = _case(TraceInput("01", "chat", text="Иван Петров и Анна Котова", detect=("Иван Петров", "Анна Котова"),
                            different=(("Иван Петров", "Анна Котова"),)),
                 TraceInput("02", "chat", text="Иван Петров, Иван Петров", detect=("Иван Петров",),
                            different=(("Иван Петров", "Иван Петров"),)))
    two, one = replay_case(case, "scripted").inputs
    assert two.ok, two.problems
    assert any("not two tokens" in p for p in one.problems)


def _foreign_case():
    return _case(TraceInput("01", "frame", text="{{foreign:Пётр Сидоров}} ждёт", keep=("ждёт",)),
                 seed_foreign=(("[PERSON_NAME]", "Пётр Сидоров"),), passes="regex")


@pytest.mark.parametrize("stand_in, passes", [("Пётр Сидоров", False), ("[PERSON_NAME]", True)])
def test_a_foreign_token_resolved_to_its_raw_value_fails(monkeypatch, stand_in, passes):
    from traciora_pii.pii_vault import REF_TOKEN_PATTERN
    from traciora_pii.pii_virtualizer import PIIVirtualizer

    real = PIIVirtualizer.anonymize_text

    def replace(self, scope, text):
        out = real(self, scope, text)
        for token in set(REF_TOKEN_PATTERN.findall(out)):
            if self._vault.resolve_token(scope, token) is None:
                out = out.replace(token, stand_in)
        return out

    monkeypatch.setattr(PIIVirtualizer, "anonymize_text", replace)
    item = replay_case(_foreign_case(), "regex").inputs[0]
    assert item.ok is passes, item.problems
    if not passes:
        assert any("foreign token's value" in p for p in item.problems)


@pytest.mark.parametrize("error", [KeyError, LookupError, TypeError, AttributeError])
def test_a_lookup_or_type_error_naming_the_token_is_a_crash(monkeypatch, error):
    from traciora_pii.pii_virtualizer import PIIVirtualizer

    def crash(self, scope, text):
        raise error(text.split()[-1])

    monkeypatch.setattr(PIIVirtualizer, "rehydrate_text", crash)
    with pytest.raises(error):
        replay_case(_write_case("найти {{hex:Пётр Сидоров}}"), "regex")


def test_an_answer_write_cannot_be_refused(monkeypatch):
    from traciora_pii.pii_virtualizer import PIIVirtualizer

    def refuse(self, scope, text):
        raise ValueError(f"cannot resolve {text.split()[-1]}")

    monkeypatch.setattr(PIIVirtualizer, "rehydrate_text", refuse)
    case = _case(TraceInput("01", "answer", writes=(Write("a", "answer", "клиент {{hex:Пётр Сидоров}}", ()),)),
                 seed=(("[PERSON_NAME]", "Пётр Сидоров"),), passes="regex", bucket="tool_fidelity")
    with pytest.raises(ValueError):
        replay_case(case, "regex")


@pytest.mark.parametrize("names_token, ok", [(True, True), (False, False)])
def test_a_broker_that_returns_a_refusal_string_is_scored_never_crashes(monkeypatch, names_token, ok):
    from traciora_pii import pii_tool_broker

    def refusing_broker(tool_obj, scope, virt, status_callback=None):
        tool_obj._run = lambda *a, **k: ("cannot resolve " + k.get("argument", "").split()[-1]
                                         if names_token else "cannot resolve the argument")
        return tool_obj

    monkeypatch.setattr(pii_tool_broker, "make_pii_brokered_tool", refusing_broker)
    write = replay_case(_write_case("найти {{hex:Пётр Сидоров}}"), "regex").inputs[0].writes[0]
    assert write.ok is ok
    assert write.status.startswith("refused" if ok else "not delivered")


def test_a_case_whose_masking_inputs_are_all_limits_reads_limit():
    from benchmarks.pii_evaluation.run_trace_cases import report, verdict

    case = _case(TraceInput("01", "sql", text="| Ñìèðíîâ Îëåã |", mask=(("Ñìèðíîâ Îëåã", "person_name"),), limit=True),
                 TraceInput("02", "sql", text="| Ìèðíûé |", keep=("Ìèðíûé",)), passes="regex", bucket="recall")
    seen = replay_case(case, "regex")
    assert seen.all_limit and verdict(seen) == "limit"
    assert "regex" not in report([seen])["totals"]["run"]


def _broker_answering(monkeypatch, run):
    from traciora_pii import pii_tool_broker

    def broker(tool_obj, scope, virt, status_callback=None):
        tool_obj._run = run
        return tool_obj

    monkeypatch.setattr(pii_tool_broker, "make_pii_brokered_tool", broker)


def test_a_returned_string_that_repeats_the_whole_argument_is_not_delivered(monkeypatch):
    _broker_answering(monkeypatch, lambda *a, **k: f"done: {k.get('argument', '')}")
    write = replay_case(_write_case("найти {{hex:Пётр Сидоров}}"), "regex").inputs[0].writes[0]
    assert not write.ok and write.status.startswith("not delivered")


def test_a_crash_that_repeats_the_whole_argument_is_raised(monkeypatch):
    def fail(*a, **k):
        raise RuntimeError(f"broker failed on {k}")

    _broker_answering(monkeypatch, fail)
    with pytest.raises(RuntimeError):
        replay_case(_write_case("найти {{hex:Пётр Сидоров}}"), "regex")


def test_a_raised_refusal_naming_only_the_token_counts(monkeypatch):
    def refuse(*a, **k):
        raise ValueError(f"cannot resolve {k.get('argument', '').split()[-1]}")

    _broker_answering(monkeypatch, refuse)
    write = replay_case(_write_case("найти {{hex:Пётр Сидоров}}"), "regex").inputs[0].writes[0]
    assert write.ok and write.status.startswith("refused")
