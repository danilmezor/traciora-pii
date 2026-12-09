"""The identity bucket, run 1: every case through a scripted detector, no model.

The scripted detector returns each case's declared name spans, so this measures
identity alone. It is the free proof that a tenant's complaints stay fixed.
"""
from __future__ import annotations

import pytest
from cryptography.fernet import Fernet

from benchmarks.pii_evaluation.dataset import load_dataset, load_identity_bucket
from benchmarks.pii_evaluation.dataset.identity import IDENTITY_QUERY_TOOLS, load_identity_cases
from benchmarks.pii_evaluation.measure_vault_ref_stability import ScriptedNameDetector, identity_runs
from benchmarks.pii_evaluation.metrics_argfidelity import identity_report
from traciora_pii.pii_vault import PIIVaultStore
from traciora_pii.pii_virtualizer import PIIVirtualizer


@pytest.fixture(scope="module")
def report():
    vault = PIIVaultStore(db_path=":memory:", encryption_key=Fernet.generate_key())
    scripted = ScriptedNameDetector()
    virtualizer = PIIVirtualizer(vault, second_pass_detector=scripted, excluded_categories=[])
    try:
        yield identity_report(identity_runs(virtualizer, load_identity_cases(), scripted=scripted))
    finally:
        vault.close()


def test_every_case_holds(report):
    failing = {c["case"]: c for c in report["cases"] if not c["holds"]}
    assert not failing, failing


def test_the_four_measures_meet_their_bars(report):
    totals = report["totals"]
    assert totals["wrong_merges"] == 0
    assert totals["one_token"] == 1.0
    assert totals["round_trip"] == 1.0
    assert totals["shown_form"] == 1.0


def test_known_limits_are_reported_not_hidden(report):
    limits = {c["case"]: c["limits"] for c in report["cases"] if c["limits"]}
    assert limits == {
        "idn-man-woman-pairs": ["Ярославу Шевченко (yaroslav)"],
        "idn-dative-chain": ["Ветлугину Александру (woman)"],
        "idn-rare-surname-genitive": ["колокольцева валентина (kolokoltsev)"],
    }


def test_the_bucket_runs_through_the_paid_driver_and_leaves_the_others_alone():
    queries = load_identity_bucket()
    assert len(queries) == len(load_identity_cases()) == 20
    assert all(q.bucket == "identity" and q.available_tools == IDENTITY_QUERY_TOOLS for q in queries)
    assert all(q.expected_tool_calls for q in queries)
    assert not [q for q in load_dataset() if q.bucket == "identity"]


def test_the_directory_tools_are_only_in_identity_queries():
    from benchmarks.pii_evaluation.pipelines import _filter_tools_for_query
    from benchmarks.pii_evaluation.tools import InvocationLog, make_tools

    tools = make_tools(InvocationLog())
    other = next(q for q in load_dataset() if not q.available_tools)
    assert {"directory_list", "directory_find"}.isdisjoint(t.name for t in _filter_tools_for_query(tools, other))
    identity = load_identity_bucket()[0]
    assert {t.name for t in _filter_tools_for_query(tools, identity)} == set(IDENTITY_QUERY_TOOLS)


def test_a_full_staff_list_with_the_detector_off_names_no_wrong_person_and_masks_no_prose():
    from benchmarks.pii_evaluation.dataset.identity_staff import LATIN_PROSE, LATIN_STAFF, PROSE, STAFF
    from benchmarks.pii_evaluation.measure_vault_ref_stability import false_alarm_runs, staff_runs

    result = staff_runs(STAFF)
    assert sum(row["wrong"] for row in result["rows"].values()) == 0
    assert sum(row["partly plain"] for row in result["rows"].values()) == 0
    assert false_alarm_runs(STAFF, PROSE)["masked"] == []
    assert false_alarm_runs(LATIN_STAFF, LATIN_PROSE)["masked"] == []


def test_a_staff_members_name_words_apart_in_prose_are_never_masked():
    # The same words side by side are measured and reported, not held at zero.
    from benchmarks.pii_evaluation.dataset.identity_staff import APART_LINES, STAFF
    from benchmarks.pii_evaluation.measure_vault_ref_stability import adjacent_runs

    assert adjacent_runs(STAFF, APART_LINES)["masked"] == []
