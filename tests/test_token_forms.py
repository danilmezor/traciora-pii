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
    # After the restore, the same characters are an id's shape: pass the model's text as written.
    assert [s.form for s in pii.token_shapes(scope, pii.rehydrate_text(scope, f"write to {email}"))] == ["id"]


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
