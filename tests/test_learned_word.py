"""A word the session learned as a one-word name, met again later.

A first name or a surname alone is not personal data on its own, and the same word is often
something else: a bouquet called «Роза», a car model the name pass once read as a person.
The known-value pass therefore never puts a learned one-word name over the same word
standing alone. The name pass still reads it, and gives it the token the session already
holds. A full name the session learned is replaced everywhere, as before, and two learned
parts of a name written together are a name, not two ordinary words.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet

from traciora_pii.pii_leak_guard import assert_model_safe
from traciora_pii.pii_vault import REF_TOKEN_PATTERN, PIIVaultStore
from traciora_pii.pii_virtualizer import PIIVirtualizer


@pytest.fixture()
def vault():
    v = PIIVaultStore(db_path=":memory:", encryption_key=Fernet.generate_key())
    yield v
    v.close()


@pytest.fixture()
def scope(vault):
    vault.open_session("chat:learned")
    return "chat:learned"


class Names:
    """A stand-in name pass: marks every listed word or phrase it finds as a person."""

    def __init__(self, *names):
        self.names = list(names)

    def detect(self, text):
        found = []
        for name in self.names:
            start = text.find(name)
            while start >= 0:
                found.append(SimpleNamespace(detector="fake", start=start, end=start + len(name),
                                             placeholder="[PERSON_NAME]", lemma=""))
                start = text.find(name, start + len(name))
        return found


def _off(vault):
    return PIIVirtualizer(vault, excluded_categories=[])


def _on(vault, *names):
    return PIIVirtualizer(vault, second_pass_detector=Names(*names), excluded_categories=[])


def _tokens(text):
    return REF_TOKEN_PATTERN.findall(text)


ALONE = [
    "Другой вопрос: в наличии букеты «Роза» — 1 500 ₽ и «Лилия» — 1 200 ₽.",
    "# Роза\nБукет «Роза» из 15 стеблей, 1 500 ₽.",
    "| товар | цена |\n|---|---|\n| Роза | 1500 |",
    "Букет Роза из 15 стеблей.",
    "Роза придёт к пяти.",
]


@pytest.mark.parametrize("text", ALONE)
@pytest.mark.parametrize("names_on", [False, True], ids=["names-off", "names-on"])
def test_a_learned_one_word_name_standing_alone_is_left_as_written(vault, scope, text, names_on):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    virtualizer = _on(vault) if names_on else _off(vault)
    assert virtualizer.anonymize_text(scope, text) == text
    # The raw word is not a leak the boundary check refuses: the turn still goes out.
    assert_model_safe([text], scope, vault)


def test_a_car_model_the_name_pass_once_read_as_a_person_stays_a_car_model(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Solaris")
    text = "Kia Rio, Hyundai Solaris и Skoda Rapid — в наличии"
    assert _off(vault).anonymize_text(scope, text) == text


def test_a_structured_field_holding_the_learned_word_is_left_as_written(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    payload = {"name": "Роза", "price": 1500}
    assert _on(vault).anonymize_structured(scope, payload) == payload


def test_where_the_name_pass_reads_the_lone_name_it_is_the_same_token_and_restores(vault, scope):
    virtualizer = _on(vault, "Роза", "Розе")
    first = virtualizer.anonymize_text(scope, "Звонила Роза, просила обратный звонок.")
    (token,) = _tokens(first)
    later = virtualizer.anonymize_text(scope, "Роза придёт в пять.")
    assert later == f"{token} придёт в пять."
    dative = virtualizer.anonymize_text(scope, "Перезвоните Розе после обеда.")
    assert dative == f"Перезвоните {token} после обеда."
    assert virtualizer.rehydrate_text(scope, later) == "Роза придёт в пять."


@pytest.mark.parametrize("learned", [("Роза", "Роза Петрова"), ("Роза Петрова", "Роза")])
def test_a_full_name_learned_whole_is_one_token_beside_its_first_name_learned_alone(vault, scope, learned):
    tokens = {raw: vault.get_or_create_token(scope, "[PERSON_NAME]", raw) for raw in learned}
    full = tokens["Роза Петрова"]
    virtualizer = _off(vault)
    out = virtualizer.anonymize_text(scope, "Записана Роза Петрова, 12:00.")
    assert out == f"Записана {full}, 12:00."
    assert virtualizer.rehydrate_text(scope, out) == "Записана Роза Петрова, 12:00."


@pytest.mark.parametrize(("text", "parts"), [
    ("Петрова Роза придёт.", ["Петрова", "Роза"]),
    ("Петрова Р. придёт.", ["Петрова"]),
    ("Р. Петрова придёт.", ["Петрова"]),
    ("Роза Ивановна Петрова придёт.", ["Роза", "Петрова"]),
    ("Петрова Роза Ивановна придёт.", ["Петрова", "Роза"]),
])
def test_learned_parts_of_a_name_written_together_are_each_still_replaced(vault, scope, text, parts):
    tokens = {raw: vault.get_or_create_token(scope, "[PERSON_NAME]", raw) for raw in ("Роза", "Петрова")}
    virtualizer = _off(vault)
    out = virtualizer.anonymize_text(scope, text)
    expected = text
    for raw in parts:
        expected = expected.replace(raw, tokens[raw], 1)
    assert out == expected
    assert virtualizer.rehydrate_text(scope, out) == text


def test_a_learned_part_beside_a_person_token_is_still_replaced(vault, scope):
    # Never half a name: «Роза» left as text beside the token of the surname the pass read.
    rosa = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    other = vault.get_or_create_token(scope, "[PERSON_NAME]", "Петрова Анна")
    out = _off(vault).anonymize_text(scope, f"Роза {other} придёт.")
    assert out == f"{rosa} {other} придёт."


def test_two_learned_parts_apart_are_both_left_as_written(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Петрова")
    text = "Букет «Роза» и чай «Петрова»."
    assert _off(vault).anonymize_text(scope, text) == text


@pytest.mark.parametrize(("placeholder", "raw", "text"), [
    ("[PHONE]", "+7 912 345-67-89", "Клиент +7 912 345-67-89 ждёт."),
    ("[EMAIL]", "roza.petrova@example.com", "Почта roza.petrova@example.com."),
    ("[STREET_ADDRESS]", "Тверская", "Адрес: Тверская."),
    ("[LICENSE_PLATE]", "А123ВС77", "Машина А123ВС77."),
    ("[PERSONAL_ID]", "48213907", "Пропуск 48213907."),
    ("[PERSON_NAME]", "Роза Петрова", "Звонила Роза Петрова."),
])
def test_every_other_learned_value_is_still_replaced_alone(vault, scope, placeholder, raw, text):
    token = vault.get_or_create_token(scope, placeholder, raw)
    out = _off(vault).anonymize_text(scope, text)
    assert token in out and raw not in out


# ----------------------------------------------------------------------
# The review: forms lists and exports write
# ----------------------------------------------------------------------

@pytest.mark.parametrize(("text", "parts"), [
    ("Петрова Р.И.", ["Петрова"]),
    ("Р.И. Петрова", ["Петрова"]),
    ("Петрова Р. И.", ["Петрова"]),
    ("ФИО: Петрова Р.И., тел. 15:00", ["Петрова"]),
    ("Петрова, Роза — запись на 15:00", ["Петрова", "Роза"]),
    ("Петрова\tРоза\t15:00", ["Петрова", "Роза"]),
    ("Роза\nПетрова", ["Роза", "Петрова"]),
    ("| Петрова | Роза | 15:00 |", ["Петрова", "Роза"]),
    ("Петрова;Роза;15:00", ["Петрова", "Роза"]),
    ("Роза (Петрова)", ["Роза", "Петрова"]),
])
def test_learned_parts_in_name_rows_are_each_still_replaced(vault, scope, text, parts):
    tokens = {raw: vault.get_or_create_token(scope, "[PERSON_NAME]", raw) for raw in ("Роза", "Петрова")}
    virtualizer = _off(vault)
    out = virtualizer.anonymize_text(scope, text)
    for raw in parts:
        assert tokens[raw] in out and raw not in out
    assert virtualizer.rehydrate_text(scope, out) == text


@pytest.mark.parametrize("text", ["| Роза | 1500 |\n| Лилия | 1200 |", "В наличии: Роза, Лилия, Пион.",
                                  "Сорт — Роза; цена 1500.", "Роза\nЛилия"])
def test_a_learned_word_beside_an_unknown_word_across_a_separator_stays_text(vault, scope, text):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    assert _off(vault).anonymize_text(scope, text) == text


@pytest.mark.parametrize(("learned", "text", "replaced"), [
    (("Berg", "Anna"), "Berg, Anna - 3 pm", ["Berg", "Anna"]),
    (("Becker", "Jana"), "Becker, Jana - 15 Uhr", ["Becker", "Jana"]),
    (("Berg",), "Berg, A.", ["Berg"]),
    (("Berg", "Anna"), "Anna-Lena Berg", ["Berg"]),
])
def test_latin_names_after_a_comma_or_beside_initials(vault, scope, learned, text, replaced):
    tokens = {raw: vault.get_or_create_token(scope, "[PERSON_NAME]", raw) for raw in learned}
    for virtualizer in (_off(vault), _on(vault)):
        out = virtualizer.anonymize_text(scope, text)
        assert all(tokens[raw] in out for raw in replaced), out


def test_a_word_of_a_learned_full_name_beside_the_learned_first_name_counts(vault, scope):
    rosa = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза Петрова")
    out = _off(vault).anonymize_text(scope, "Петрова Роза придёт.")
    assert out == f"Петрова {rosa} придёт."


@pytest.mark.parametrize("text", ["Роза Петрова придёт.", "Клиент: Петрова Роза Ивановна", "«Роза Петрова»"])
def test_a_learned_surname_beside_a_russian_first_name_or_patronymic_is_still_replaced(vault, scope, text):
    surname = vault.get_or_create_token(scope, "[PERSON_NAME]", "Петрова")
    out = _off(vault).anonymize_text(scope, text)
    assert surname in out and "Петрова" not in out


@pytest.mark.parametrize("text", ["Тойота Камри 2020", "Букет Роза", "Звонила Роза."])
def test_an_unknown_neighbour_that_is_no_name_leaves_the_learned_word_as_text(vault, scope, text):
    for raw in ("Роза", "Камри"):
        vault.get_or_create_token(scope, "[PERSON_NAME]", raw)
    assert _off(vault).anonymize_text(scope, text) == text


@pytest.mark.parametrize(("learned", "payload", "replaced"), [
    (("Петрова", "Роза"), {"rows": [{"last_name": "Петрова", "first_name": "Роза", "time": "15:00"}]},
     ["Петрова", "Роза"]),
    (("Петрова",), {"rows": [{"last_name": "Петрова", "first_name": "Роза"}]}, ["Петрова"]),
    (("Петрова", "Роза"), {"a": "Петрова", "b": "Роза"}, ["Петрова", "Роза"]),
])
def test_learned_name_words_in_sibling_fields_are_a_name(vault, scope, learned, payload, replaced):
    tokens = {raw: vault.get_or_create_token(scope, "[PERSON_NAME]", raw) for raw in learned}
    for virtualizer in (_off(vault), _on(vault)):
        out = virtualizer.anonymize_structured(scope, payload)
        text = repr(out)
        assert all(tokens[raw] in text and f"'{raw}'" not in text for raw in replaced), out
        assert virtualizer.rehydrate_structured(scope, out) == payload


@pytest.mark.parametrize("payload", [{"name": "Роза", "price": 1500}, {"first_name": "Роза"},
                                     {"items": ["Роза", "Петрова"]}])
def test_a_lone_learned_word_in_a_field_or_a_list_stays_text(vault, scope, payload):
    for raw in ("Роза", "Петрова"):
        vault.get_or_create_token(scope, "[PERSON_NAME]", raw)
    assert _off(vault).anonymize_structured(scope, payload) == payload


def test_a_word_learned_as_a_street_first_keeps_its_street_token(vault, scope):
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    assert _off(vault).anonymize_text(scope, "Адрес: Роза.") == f"Адрес: {street}."


def test_a_one_word_value_that_is_no_person_is_replaced_with_punctuation_around_it(vault, scope):
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "Тверская")
    text = "Тверская's (Тверская) Тверская. Адрес:Тверская, «Тверская»!"
    expected = text.replace("Тверская", street)
    assert _off(vault).anonymize_text(scope, text) == expected
