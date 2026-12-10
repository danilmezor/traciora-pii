"""The forms a model retypes a token in, the token-shape check, overlapping findings and
an exempt phone in any format.

Every value is made up. The trace-case eval (``benchmarks/pii_evaluation``, cases C4,
C4b, C4c, C6, C6b, C10, C10b, C1b, B13) proves the same rules on the trace shapes; these
tests pin the edges: every chunk split, two issued ids that fit one form, and the shapes
the check reports.
"""
from __future__ import annotations

import logging

import pytest
from cryptography.fernet import Fernet

from traciora_pii import TokenShape
from traciora_pii._detector_common import LLMFinding
from traciora_pii.pii_vault import PIIVaultStore
from traciora_pii.pii_virtualizer import PIIVirtualizer, StreamingRefRehydrator


@pytest.fixture()
def vault():
    v = PIIVaultStore(":memory:", Fernet.generate_key())
    yield v
    v.close()


@pytest.fixture()
def scope(vault):
    vault.open_session("chat-1")
    return "chat-1"


@pytest.fixture()
def pii(vault):
    return PIIVirtualizer(vault)


def _every_split(pii, scope, text):
    outs = {pii.rehydrate_text(scope, text)}
    for split in range(len(text) + 1):
        stream = StreamingRefRehydrator(pii, scope)
        outs.add(stream.feed(text[:split]) + stream.feed(text[split:]) + stream.flush())
    stream = StreamingRefRehydrator(pii, scope)
    outs.add("".join(stream.feed(ch) for ch in text) + stream.flush())
    return outs


def _parts(token):
    category, ident = token.split("_ref:")
    return category, ident[:2], ident[3:]


def test_each_form_of_an_issued_id_restores_whole_and_streamed(vault, scope, pii):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров")
    plate = vault.get_or_create_token(scope, "[LICENSE_PLATE]", "А123ВС18")
    _, n_letters, n_digits = _parts(name)
    _, p_letters, p_digits = _parts(plate)
    forms = {
        f"person_name_ref:{n_digits}": "Пётр Сидоров",                   # the id without its letters
        f"phone_ref:{n_letters}_{n_digits}": "Пётр Сидоров",             # a real category, the wrong one
        f"pl_ref:{p_letters}_{p_digits}": "А123ВС18",                    # an invented category
        f"client_ref:{n_letters}_{n_digits}": "Пётр Сидоров",
        f"{n_digits}": "Пётр Сидоров",                                   # the digits alone
        f"ress_ref:{p_letters}_{p_digits}": "А123ВС18",                  # a cut token's tail
    }
    for written, value in forms.items():
        assert _every_split(pii, scope, f"клиент {written}, готово") == {f"клиент {value}, готово"}, written


def test_a_cut_tail_glued_to_a_token_reads_as_two_values(vault, scope, pii):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "улица Лесная, 5")
    ident = street.split(":")[1]
    for tail in (f"ress_ref:{ident}", f"ref:{ident}", f"_ref:{ident}", f"eet_address_ref:{ident}"):
        assert _every_split(pii, scope, f"на {name}{tail} записались") == {
            "на Анна Котова улица Лесная, 5 записались"}, tail
    assert _every_split(pii, scope, f"на {street}:{name.split(':')[1]}, бокс 1") == {
        "на улица Лесная, 5 Анна Котова, бокс 1"}


@pytest.mark.parametrize("text", [
    "commit 3f9c2a1b, see 3f9c2a1b7d",
    "id 550e8400-e29b-41d4-a716-446655440000",
    "colour #a1b2c3d4, word deadbeef, date 20261209",
    "person_name_ref:5e1f0a93 and client_ref:pe_5e1f0a93 and ress_ref:st_5e1f0a93",
    "git ref:5e1f0a93",
])
def test_eight_characters_no_session_issued_are_never_touched(vault, scope, pii, text):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров")
    assert _every_split(pii, scope, text) == {text}


def test_an_issued_id_inside_a_longer_identifier_is_never_touched(vault, scope, pii):
    digits = _parts(vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров"))[2]
    for text in (f"id {digits}-e29b-41d4-a716-446655440000", f"x{digits}", f"{digits}9",
                 f"v1.{digits}", f"{digits}.example", f"a@{digits}", f"#{digits}"):
        assert _every_split(pii, scope, text) == {text}, text


def test_a_token_of_another_session_is_left_as_written_and_reported(vault, scope, pii):
    vault.open_session("chat-2")
    other = vault.get_or_create_token("chat-2", "[PERSON_NAME]", "Анна Котова")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров")
    bare = other.split(":")[1]
    text = f"{other}, {bare}, {bare[3:]}, pl_ref:{bare}"
    assert _every_split(pii, scope, text) == {text}
    assert [(s.text, s.form) for s in pii.token_shapes(scope, text)] == [
        (other, "token"), (bare, "id"), (f"pl_ref:{bare}", "ref")]


@pytest.fixture()
def collide(monkeypatch):
    """Every id this vault issues gets the same eight digits."""
    import traciora_pii.pii_vault as vault_module

    monkeypatch.setattr(vault_module.secrets, "token_hex", lambda n: "1a2b3c4d")


def test_two_issued_ids_that_fit_one_form_are_never_guessed(vault, scope, pii, collide, caplog):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров")      # person_name_ref:pe_1a2b3c4d
    vault.get_or_create_token(scope, "[PERSONAL_ID]", "4508 123456")       # personal_id_ref:pe_1a2b3c4d
    vault.get_or_create_token(scope, "[LICENSE_PLATE]", "А123ВС18")        # plate_ref:pl_1a2b3c4d
    left = "pe_1a2b3c4d, 1a2b3c4d, client_ref:pe_1a2b3c4d, ref:1a2b3c4d"
    with caplog.at_level(logging.WARNING, logger="traciora_pii.pii_virtualizer"):
        assert _every_split(pii, scope, left) == {left}
    assert "issued ids fit" in caplog.text
    assert [(s.text, s.form) for s in pii.token_shapes(scope, left)] == [
        ("pe_1a2b3c4d", "id"), ("1a2b3c4d", "digits"), ("client_ref:pe_1a2b3c4d", "ref"),
        ("ref:1a2b3c4d", "ref")]
    # The category or the letters written settle it when they name exactly one.
    settled = "person_name_ref:1a2b3c4d, personal_id_ref:1a2b3c4d, pl_ref:pl_1a2b3c4d, phone_ref:pl_1a2b3c4d"
    assert pii.rehydrate_text(scope, settled) == "Пётр Сидоров, 4508 123456, А123ВС18, А123ВС18"
    assert pii.token_shapes(scope, settled) == []


def test_token_shapes_reports_what_the_restore_leaves_and_where(vault, scope, pii):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров")
    digits = name[-8:]
    text = (f"{name} {digits} person_name_ref:{digits} pe_5e1f0a93 person_name_ref:pe_5e1f0a93 "
            f"address_ref: commit 3f9c2a1b ref:5e1f0a93 email_ref:em_5e1f0a93")
    shapes = pii.token_shapes(scope, text)
    assert all(text[s.start:s.end] == s.text for s in shapes)
    assert [(s.text, s.form) for s in shapes] == [
        ("pe_5e1f0a93", "id"), ("person_name_ref:pe_5e1f0a93", "token"), ("address_ref:", "remnant"),
        ("email_ref:em_5e1f0a93", "token")]
    assert pii.token_shapes(scope, pii.rehydrate_text(scope, f"{name} {digits}")) == []
    assert pii.token_shapes(scope, "") == []
    assert isinstance(shapes[0], TokenShape)


def test_a_restored_value_that_looks_like_an_id_is_never_a_shape_before_the_restore(vault, scope, pii):
    email = vault.get_or_create_token(scope, "[EMAIL]", "pe_5e1f0a93@example.com")
    assert pii.token_shapes(scope, f"write to {email}") == []
    # After the restore the same characters sit in an email, which no token does: still not a shape.
    # A restored value that looks like an id outside an address is (pass the model's text as written).
    assert pii.token_shapes(scope, pii.rehydrate_text(scope, f"write to {email}")) == []
    code = vault.get_or_create_token(scope, "[PERSONAL_ID]", "pe_5e1f0a93")
    assert [s.form for s in pii.token_shapes(scope, pii.rehydrate_text(scope, f"id {code}"))] == ["id"]


def test_a_closed_session_restores_no_loose_form(vault, scope, pii):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров")
    vault.close_session(scope)
    text = f"{name[-8:]} client_ref:{name.split(':')[1]}"
    assert pii.rehydrate_text(scope, text) == text


class _Overlapping:
    """A second pass that returns two findings of one pass over one stretch of text."""

    def __init__(self, *spans):
        self.spans = spans

    def detect(self, text):
        return [LLMFinding("scripted", start, end, placeholder, text[start:end].lower())
                for placeholder, start, end in self.spans]


@pytest.mark.parametrize("spans", [
    (("[PERSON_NAME]", 0, 19), ("[STREET_ADDRESS]", 5, 17)),
    (("[STREET_ADDRESS]", 5, 17), ("[PERSON_NAME]", 0, 19)),
    (("[PERSON_NAME]", 0, 14), ("[STREET_ADDRESS]", 0, 17)),
    (("[PERSON_NAME]", 0, 14), ("[STREET_ADDRESS]", 5, 22)),
])
def test_overlapping_findings_become_one_whole_token_that_restores(vault, scope, spans):
    text = "Анны Сергеевой 27, бокс 2"
    pii = PIIVirtualizer(vault, second_pass_detector=_Overlapping(*spans))
    masked = pii.anonymize_text(scope, text)
    start, end = min(s[1] for s in spans), max(s[2] for s in spans)
    longest = max(spans, key=lambda s: s[2] - s[1])
    token = vault.find_token(scope, longest[0], text[start:end].lower()) if longest[0] != "[PERSON_NAME]" else None
    assert masked.count("_ref:") == 1, masked
    assert masked.startswith(("person_name_ref:", "street_address_ref:"))
    assert masked.split("_ref:")[0] == {"[PERSON_NAME]": "person_name", "[STREET_ADDRESS]": "street_address"}[longest[0]]
    assert masked.endswith(text[end:])
    assert pii.rehydrate_text(scope, masked) == text
    assert token is None or token in masked


def test_findings_that_only_touch_stay_two_tokens(vault, scope):
    text = "Анна Сергеева Лесная 5"
    pii = PIIVirtualizer(vault, second_pass_detector=_Overlapping(("[PERSON_NAME]", 0, 13),
                                                                  ("[STREET_ADDRESS]", 13, 22)))
    masked = pii.anonymize_text(scope, text)
    assert masked.count("_ref:") == 2
    assert pii.rehydrate_text(scope, masked) == text


OWN = "+7 (912) 345-67-89"


@pytest.mark.parametrize("written", [
    "8 (912) 345-67-89", "+7 912 345 67 89", "89123456789", "79123456789", "9123456789",
    "+7 (912) 345-67-89", "8-912-345-67-89", "8 912 345.67.89", "+7(912)3456789",
])
def test_an_exempt_phone_stays_text_in_any_format(vault, scope, written):
    pii = PIIVirtualizer(vault, exempt_values=lambda: [OWN])
    text = f"Наш телефон {written}, звоните."
    assert pii.anonymize_text(scope, text) == text


@pytest.mark.parametrize("written", [
    "8 (912) 345-67-80", "+7 912 345 67 98", "89123456788", "+49 912 345 67 89",
])
def test_a_phone_one_digit_off_the_exempt_one_is_masked(vault, scope, written):
    pii = PIIVirtualizer(vault, exempt_values=lambda: [OWN])
    masked = pii.anonymize_text(scope, f"мой номер {written}")
    assert written not in masked and "phone_ref:" in masked


def test_an_exempt_phone_never_covers_a_number_that_runs_on():
    from traciora_pii.pii_virtualizer import _exempt_pattern, _exempt_spans

    exempt = _exempt_pattern(lambda: [OWN])
    for text in ("+7 912 345 67 891", "a89123456789", "8912345678", "89123456789012"):
        assert _exempt_spans(text, exempt) == [], text


def test_the_exempt_phone_beside_a_customer_phone(vault, scope):
    pii = PIIVirtualizer(vault, exempt_values=lambda: ["8 912 345-67-89"])
    masked = pii.anonymize_text(scope, "наш +7 912 345 67 89, клиента +7 912 345 67 88")
    assert masked.startswith("наш +7 912 345 67 89, клиента phone_ref:")


def test_a_known_phone_the_session_holds_stays_text_once_exempt(vault, scope):
    exempt: list[str] = []
    pii = PIIVirtualizer(vault, exempt_values=lambda: exempt)
    assert "phone_ref:" in pii.anonymize_text(scope, "звоните 8 912 345-67-89")
    exempt.append("+7 (912) 345-67-89")
    assert pii.anonymize_text(scope, "звоните 89123456789") == "звоните 89123456789"


def test_an_exempt_street_inside_a_longer_address_is_masked_with_it(vault, scope):
    # The finding holds the exempt street and more: it is the customer's address.
    text = "я живу на Лесной, 12, кв. 5"
    pii = PIIVirtualizer(vault, second_pass_detector=_Overlapping(("[STREET_ADDRESS]", 10, 27)),
                         exempt_values=lambda: ["Лесной, 12"])
    assert pii.anonymize_text(scope, text).startswith("я живу на street_address_ref:")


# ----------------------------------------------------------------------
# Review of pull request 9
# ----------------------------------------------------------------------

@pytest.mark.parametrize("text", ["a" * 8000, "x_" * 4000, "Ab" * 4000, "a" * 8000 + "_ref:"])
def test_a_long_run_of_latin_letters_streams_and_restores_in_linear_time(vault, scope, pii, text):
    import time

    for i in range(50):
        vault.get_or_create_token(scope, "[PERSON_NAME]", f"Имя{i} Фамилия{i}")
    began = time.perf_counter()
    stream = StreamingRefRehydrator(pii, scope)
    out = "".join(stream.feed(text[i:i + 4]) for i in range(0, len(text), 4)) + stream.flush()
    assert out == text
    assert pii.rehydrate_text(scope, text * 5) == text * 5
    pii.token_shapes(scope, text * 5)
    assert time.perf_counter() - began < 1.0


def test_a_stream_never_holds_more_than_a_category_of_latin_letters(vault, scope, pii):
    stream = StreamingRefRehydrator(pii, scope)
    assert len(stream.feed("a" * 500)) >= 500 - 40


@pytest.mark.parametrize("glued", [
    "pe_d1026fbe{ref}", "deadbeef{ref}", "the1500ress_{ref}", "x{ref}", "_{ref}", "Person_Name_{ref}",
    "client_{ref}", "{name}ress_{ref}", "{name}_{ref}", "{name}{ref}", "{street}:{nid}",
    "{nid}{ref}", "{nid}_{ref}", "deadbeef_{ref}", "{nid}x{ref}",
])
def test_the_stream_and_the_whole_text_agree_on_glued_forms(vault, scope, pii, glued):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Пётр Сидоров")
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "улица Лесная, 5")
    text = "клиент " + glued.format(ref=f"ref:{street.split(':')[1]}", name=name, street=street,
                                    nid=name.split(":")[1]) + " записан"
    assert len(_every_split(pii, scope, text)) == 1, text


def test_letters_glued_before_a_tail_are_kept(vault, scope, pii):
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "улица Лесная, 5")
    sid = street.split(":")[1]
    assert pii.rehydrate_text(scope, f"pe_d1026fberef:{sid}") == "pe_d1026fbe улица Лесная, 5"
    assert pii.rehydrate_text(scope, f"deadbeefref:{sid}") == "deadbeef улица Лесная, 5"
    assert [s.text for s in pii.token_shapes(scope, f"pe_d1026fberef:{sid}")] == ["pe_d1026fbe"]


@pytest.mark.parametrize("text, left", [
    ("клиент person_name_ref:pe_1a2b{street} записан", ["person_name_ref:pe_1a2b"]),
    ("клиент person_name_ref:{street}", ["person_name_ref:"]),
    ("клиент address_ref:{street}", ["address_ref:"]),
    ("клиент {name}address_ref: записан", ["address_ref:"]),
    ("звонок PHONE_REF: в девять", ["PHONE_REF:"]),
    ("клиент {street} записан", []),
    ("см. href: и ref: выше", []),
])
def test_a_remnant_beside_a_token_is_named(vault, scope, pii, text, left):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "улица Лесная, 5")
    text = text.format(name=name, street=street)
    assert [s.text for s in pii.token_shapes(scope, text)] == left


def test_a_category_in_capital_letters_restores_whole(vault, scope, pii):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")
    assert _every_split(pii, scope, f"клиент Person_Name_Ref:{name.split(':')[1]}") == {"клиент Анна Котова"}


def test_token_shapes_reads_the_vault_without_touching_the_session(vault, scope, pii):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")
    when = vault._conn.execute("SELECT last_accessed_at FROM session_context").fetchone()
    text = f"{name} {name[-8:]} pe_5e1f0a93"
    assert pii.token_shapes(scope, text) == [TokenShape(len(text) - 11, len(text), "pe_5e1f0a93", "id")]
    assert vault._conn.execute("SELECT last_accessed_at FROM session_context").fetchone() == when


@pytest.mark.parametrize("spans, value, category", [
    ((("[PERSON_NAME]", 0, 12), ("[STREET_ADDRESS]", 5, 27)), "Пётр Сидоров", "person_name"),
    ((("[PERSON_NAME]", 0, 19), ("[STREET_ADDRESS]", 13, 27)), "Лесная улица 5", "street_address"),
])
def test_each_merged_finding_keeps_its_own_value_for_later_turns(vault, scope, spans, value, category):
    pii = PIIVirtualizer(vault, second_pass_detector=_Overlapping(*spans))
    text = "Пётр Сидоров Лесная улица 5"
    masked = pii.anonymize_text(scope, text)
    assert masked.count("_ref:") == 1 and pii.rehydrate_text(scope, masked) == text
    later = PIIVirtualizer(vault).anonymize_text(scope, f"звонил {value} вчера")
    assert later.startswith(f"звонил {category}_ref:") and value not in later


def test_a_name_overlapping_an_exempt_phone_keeps_its_own_token(vault, scope):
    pii = PIIVirtualizer(vault, exempt_values=lambda: ["+7 912 345 67 89"],
                         second_pass_detector=_Overlapping(("[PERSON_NAME]", 0, 11), ("[PHONE]", 5, 28)))
    text = "Анна Котова +7 912 345 67 89"
    assert pii.rehydrate_text(scope, pii.anonymize_text(scope, text)) == text
    assert PIIVirtualizer(vault).anonymize_text(scope, "это Анна Котова").startswith("это person_name_ref:")


def test_an_id_glued_to_other_characters_is_named(vault, scope, pii):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")
    nid = name.split(":")[1]
    assert [s.text for s in pii.token_shapes(scope, f"{nid}ph_1a2b3c4d и ref:pe_1a2b")] == [
        nid, "ph_1a2b3c4d", "ref:pe_1a2b"]
    # Digits glued after an id no session issued make a longer identifier, as in in_202612091234.
    assert [s.text for s in pii.token_shapes(scope, f"{nid}ph_1a2b3c4d1500")] == [nid]
    assert pii.token_shapes(scope, "версия v2_1a2b3c4d, ветка feature/ab-12345678") == []


# What a store's write check refuses (``token_shapes``) must be a token's shape, never an ordinary
# code that looks like one: a refused real value cannot be written again any other way.
ORDINARY = [
    "order po_12345678 shipped", "SKU AB_12345678", "part PN_00012345-X", "ID: OD_20261209_1",
    "SKU: ru_00000001", "dump db_20261209.sql", "report_ab_20261209.pdf", "https://shop.example/p/ab_1a2b3c4d",
    "id_123456789", "user_id_deadbeef", "booking_ref: 4512", "payment_ref:A12", "VAT_REF:",
    "cross_ref: see page 2", "write to pe_1a2b3c4d@example.com", "commit_ref:deadbeef", "git ref:1a2b3c4d",
    "order ORDER_REF: 12345", "set external_ref:abc", "№ ab_12345678", "x_12345678", "ab_cdef0123",
    "https://shop.example/p/st_1a2b3c4d", "scan in_20261209.pdf", "mailto:pe_1a2b3c4d@example.com",
    "PE_0E0E0E0E", "pe_0E0E0E0E", '{"site":"https://a.example/p/pe_0e0e0e0e"}',
    # Not a whole word: a longer identifier, a file name's part, a Windows path.
    "in_202612091234", "st_20261209_v2", "backup_st_20261209", "in_1a2b3c4d99", "st_1a2b3c4d_v2",
    "backup_st_1a2b3c4d", r"C:\exports\da_20261209\report.csv", r"C:\exports\da_1a2b3c4d\report.csv",
    r"C:\My Files\ba_20261209",
    # Eight decimal digits no session issued: a date, a counter, a code.
    "cp a.csv st_20261209", "INSERT INTO t VALUES ('in_20261209', 'st_00012345');", "| code | st_00012345 |",
    'cat <<EOF > /data/out/a.json {"id": "se_00000001", "u": "ca_12345678"} EOF', "x=st_20261209",
    "#st_20261209", "@st_20261209 hi", "order-st_20261209", "'st_20261209'", "st_20261209:00",
]


@pytest.mark.parametrize("text", ORDINARY)
def test_an_ordinary_code_that_looks_like_a_token_is_not_a_shape(vault, scope, pii, text):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")
    assert pii.token_shapes(scope, text) == []
    assert pii.rehydrate_text(scope, text) == text


@pytest.mark.parametrize("text, left", [
    ("клиент pe_0e0e0e0e записан", ["pe_0e0e0e0e"]),
    ("клиент person_name_ref:pe_0e0e0e0e", ["person_name_ref:pe_0e0e0e0e"]),
    ("клиент pl_ref:pe_0e0e0e0e", ["pl_ref:pe_0e0e0e0e"]),
    ("клиент client_ref:st_0e0e0e0e", ["client_ref:st_0e0e0e0e"]),
    ("на ress_ref:st_0e0e0e0e записались", ["ress_ref:st_0e0e0e0e"]),
    ("на ress_ref: записались", ["ress_ref:"]),
    ("звонок PHONE_REF: в девять", ["PHONE_REF:"]),
    ("ключ ref:pe_0e0e", ["ref:pe_0e0e"]),
    ("номер pe_0e0e0e0e.", ["pe_0e0e0e0e"]),
    ("см. https://x.example/a person_name_ref:pe_0e0e0e0e", ["person_name_ref:pe_0e0e0e0e"]),
    ('{"email":"a@b.example","client":"pe_0e0e0e0e"}', ["pe_0e0e0e0e"]),
    ("https://a.example,pe_0e0e0e0e", ["pe_0e0e0e0e"]),
    ("a@b.example|pe_0e0e0e0e", ["pe_0e0e0e0e"]),
    ("клиенты pe_0e0e0e0eph_0e0e0e0e", ["pe_0e0e0e0e", "ph_0e0e0e0e"]),
    ("клиент pe_0e0e0e0eress_ref: записан", ["pe_0e0e0e0e", "ress_ref:"]),
    ("клиент (pe_0e0e0e0e) записан", ["pe_0e0e0e0e"]),
    ("клиент **pe_0e0e0e0e** записан", ["pe_0e0e0e0e"]),
    ("| клиент | pe_0e0e0e0e |", ["pe_0e0e0e0e"]),
    ("клиент: pe_0e0e0e0e, телефон: ph_0e0e0e0e!", ["pe_0e0e0e0e", "ph_0e0e0e0e"]),
])
def test_twin_a_tokens_broken_form_is_still_a_shape(vault, scope, pii, text, left):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")
    assert [s.text for s in pii.token_shapes(scope, text)] == left


@pytest.mark.parametrize("written", ["zz_{d}", "ZZ: zz_{d}@example.com", "https://x.example/p/ab_{d}",
                                     "commit_ref:{d}", "AB_{d}", "Pe_{d}", "pe_{D}", "PE_{D}",
                                     "Клиент Pe_{d} записан.", '{{"email":"a@b.example","client":"Pe_{d}"}}'])
def test_eight_digits_this_session_issued_are_a_shape_whatever_is_written_around_them(
        vault, scope, pii, written):
    """In any letter case too: a model capitalises an id at a sentence start. Restored or reported,
    never stored as written."""
    digits = vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")[-8:]
    text = written.format(d=digits, D=digits.upper())
    restored = pii.rehydrate_text(scope, text)
    assert pii.token_shapes(scope, text) or "Анна Котова" in restored, (text, restored)


@pytest.mark.parametrize("written", ["pe_{d}", "PE_{d}", "st_{d}", "| {d} |", "backup_pe_{d}", "pe_{d}_v2",
                                     "cp a.csv pe_{d}", "('pe_{d}')"])
def test_an_issued_id_of_decimal_digits_is_a_shape_in_any_form(vault, scope, pii, monkeypatch, written):
    """Eight decimal digits no session issued are text (a date); the same digits issued are a token's."""
    import traciora_pii.pii_vault as vault_module

    monkeypatch.setattr(vault_module.secrets, "token_hex", lambda n: "20261209")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Анна Котова")       # person_name_ref:pe_20261209
    text = written.format(d="20261209")
    restored = pii.rehydrate_text(scope, text)
    assert pii.token_shapes(scope, text) or "Анна Котова" in restored, (text, restored)


def test_the_id_letters_are_the_vaults_own(vault, scope):
    from traciora_pii.pii_vault import ID_LETTERS, REF_HEADS, id_letters
    from traciora_pii.policies.schemas import VaultCategory

    assert {f"{c.value}_ref:" for c in VaultCategory} == REF_HEADS
    assert {id_letters(c.value) for c in VaultCategory} == ID_LETTERS
    for placeholder in ("[PERSON_NAME]", "[STREET_ADDRESS]", "[PHONE]", "[EMAIL]", "[LICENSE_PLATE]"):
        token = vault.get_or_create_token(scope, placeholder, f"value {placeholder}")
        category, ident = token.split("_ref:")
        assert ident[:2] in ID_LETTERS and f"{category}_ref:" in REF_HEADS
