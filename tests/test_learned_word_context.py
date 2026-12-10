"""A word the session learned as a one-word name, met again where it names a thing.

The known-value pass replaces a learned one-word name wherever it appears, so a person
named once is never sent out again by name. The one exception is a word whose own context
says it names a thing: under a field name or a table header that names a thing (product,
model, сорт, услуга…), or alone between quote marks («Роза»). A person word in the field
name or header keeps the mask, and two learned words side by side, or a full name learned
whole, are masked in any context.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet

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
    """A stand-in name pass: marks every listed word it finds as a person."""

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


@pytest.mark.parametrize("text", [
    "В наличии букеты «Роза» — 1 500 ₽.",
    'Сорт "Роза" снова в продаже.',
    "Сорт „Роза“ снова в продаже.",
    "Сорт “Роза” снова в продаже.",
    "| товар | цена |\n|---|---|\n| Роза | 1500 |",
    "| Наименование товара | Остаток |\n|---|---|\n| Роза | 12 |",
    "| Product | Price |\n|---|---|\n| Роза | 15 |",
])
@pytest.mark.parametrize("names_on", [False, True], ids=["names-off", "names-on"])
def test_a_learned_word_naming_a_thing_by_its_context_stays_text(vault, scope, text, names_on):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    virtualizer = _on(vault) if names_on else _off(vault)
    assert virtualizer.anonymize_text(scope, text) == text


@pytest.mark.parametrize("payload", [
    {"product": "Роза", "price": 1500},
    {"item": "Роза"},
    {"model": "Роза"},
    {"сорт": "Роза"},
    {"услуга": "Роза"},
    {"rows": [{"товар": "Роза", "цена": 1500}]},
    {"variety": "Роза"},
])
def test_a_learned_word_under_a_thing_field_stays_text(vault, scope, payload):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    for virtualizer in (_off(vault), _on(vault)):
        assert virtualizer.anonymize_structured(scope, payload) == payload


@pytest.mark.parametrize("text", [
    "Роза придёт к пяти.",
    "Букет Роза M — 2500 ₽",
    "Роза, Лилия, Пион",
    "Звонила «Роза Мини».",
    "Звонила «Роза», просила перезвонить",  # quoted alone: text (see the next test)
])
def test_anywhere_else_a_learned_word_is_masked_as_before(vault, scope, text):
    token = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    out = _off(vault).anonymize_text(scope, text)
    if "«Роза»" in text:
        assert out == text
    else:
        assert token in out and "Роза" not in out


@pytest.mark.parametrize("payload", [
    {"client": "Роза", "product": "Букет"},
    {"product_name": "Роза"},
    {"имя": "Роза"},
    {"фио клиента": "Роза"},
    {"contact": "Роза"},
    {"name": "Роза"},
])
def test_a_person_word_in_the_field_name_keeps_the_mask(vault, scope, payload):
    token = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    out = _off(vault).anonymize_structured(scope, payload)
    assert token in repr(out) and "'Роза'" not in repr(out)


def test_a_person_header_keeps_the_mask(vault, scope):
    token = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    text = "| клиент | товар |\n|---|---|\n| Роза | Букет |"
    assert token in _off(vault).anonymize_text(scope, text)


@pytest.mark.parametrize(("text", "payload"), [
    ("Заказ на имя «Петрова Роза».", None),
    ("| товар | цена |\n|---|---|\n| Петрова Роза | 1500 |", None),
    (None, {"product": "Петрова Роза"}),
])
def test_two_learned_words_side_by_side_are_masked_in_any_context(vault, scope, text, payload):
    tokens = [vault.get_or_create_token(scope, "[PERSON_NAME]", raw) for raw in ("Петрова", "Роза")]
    virtualizer = _off(vault)
    out = repr(virtualizer.anonymize_structured(scope, payload)) if payload else virtualizer.anonymize_text(scope, text)
    assert all(token in out for token in tokens) and "Роза" not in out and "Петрова" not in out


def test_a_full_name_learned_whole_is_one_token_beside_its_first_name_learned_alone(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    full = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза Петрова")
    virtualizer = _off(vault)
    out = virtualizer.anonymize_text(scope, "Записана Роза Петрова, 12:00.")
    assert out == f"Записана {full}, 12:00."
    assert virtualizer.rehydrate_text(scope, out) == "Записана Роза Петрова, 12:00."


def test_where_the_name_pass_reads_the_lone_name_it_is_the_same_token_and_restores(vault, scope):
    virtualizer = _on(vault, "Роза", "Розе")
    (token,) = _tokens(virtualizer.anonymize_text(scope, "Звонила Роза, просила обратный звонок."))
    later = virtualizer.anonymize_text(scope, "Роза придёт в пять.")
    assert later == f"{token} придёт в пять."
    assert virtualizer.anonymize_text(scope, "Перезвоните Розе.") == f"Перезвоните {token}."
    assert virtualizer.rehydrate_text(scope, later) == "Роза придёт в пять."


@pytest.mark.parametrize("text", [
    "Сорт Роза снова в продаже.",
    "Нет сорта Роза, есть Лилия.",
    "Запчасти для модели Роза.",
    "Услуги Роза нет в прайсе.",
    "Model Роза, 2019.",
])
def test_a_learned_word_right_after_a_word_that_names_a_thing_stays_text(vault, scope, text):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    assert _off(vault).anonymize_text(scope, text) == text


@pytest.mark.parametrize("text", [
    "Модель Роза Петрова снялась для каталога.",
    "Услуга Роза Р. — массаж.",
    "Сорт, Роза.",
    "Сорт\nРоза",
    "Модель клиента Роза.",
    "Please make Роза a coffee.",
])
def test_a_thing_word_with_a_name_beside_or_punctuation_between_keeps_the_mask(vault, scope, text):
    token = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Петрова")
    out = _off(vault).anonymize_text(scope, text)
    assert token in out and "Роза" not in out


@pytest.mark.parametrize("text", ["Петрова «Роза» придёт.", "| товар |\n|---|\n| Петрова Роза |"])
def test_a_word_beside_a_word_of_a_full_name_the_session_holds_keeps_the_mask(vault, scope, text):
    token = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза Петрова")
    out = _off(vault).anonymize_text(scope, text)
    assert token in out and "Роза" not in out


NEAR = [
    "Подтвердите: фамилия «Петрова», имя «Роза», запись на 15:00.",
    '"Петрова","Роза","+79161234567"',
    '["Петрова","Роза","15:00"]',
    "| Услуга | Мастер |\n|---|---|\n| Петрова, Роза | x |",
    "| Товар | |\n|---|---|\n| Роза | Петрова |",
    "| Модель | Марка |\n|---|---|\n| Роза | Петрова |",
    "Р. «Петрова»",
    "«Роза» Р.",
    "клиентка «Петрова» просила перезвонить",
    "Имя «Роза».",
]


@pytest.mark.parametrize("text", NEAR)
@pytest.mark.parametrize("whole", [False, True], ids=["words", "words-and-whole"])
def test_a_learned_word_with_another_name_near_it_keeps_the_mask(vault, scope, text, whole):
    tokens = [vault.get_or_create_token(scope, "[PERSON_NAME]", raw) for raw in ("Роза", "Петрова")]
    if whole:
        vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза Петрова")
    out = _off(vault).anonymize_text(scope, text)
    assert "Роза" not in out and "Петрова" not in out
    assert any(token in out for token in tokens)


@pytest.mark.parametrize("payload", [
    {"service_advisor": "Петрова, Роза"},
    {"title": "Петрова, Роза — маникюр"},
    {"service": "Фамилия: Петрова\nИмя: Роза"},
    {"product": ["Петрова", "Роза"]},
    {"services": ["Петрова", "Роза", "15:00"]},
    {"исполнитель услуги": "Роза"},
    {"service_assignee": "Роза"},
    {"service_note": "Роза"},
    {"make_appointment_for": "Роза"},
])
def test_a_learned_word_in_a_field_with_another_name_near_or_a_person_key_keeps_the_mask(vault, scope, payload):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Петрова")
    out = repr(_off(vault).anonymize_structured(scope, payload))
    assert "Роза" not in out and "Петрова" not in out


def test_a_product_list_of_one_learned_word_stays_text(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    payload = {"product": ["Роза", "Лилия", "Пион"]}
    assert _off(vault).anonymize_structured(scope, payload) == payload


@pytest.mark.parametrize("payload", [
    {"rows": [{"product": "Роза", "client": "Петрова"}]},
    {"items": [{"product": "Роза", "brand": "Петрова"}]},
    {"product": [["Петрова"], ["Роза"]]},
    {"last_name": "Петрова", "address": "ул. Лесная, д. 15, корп. 2, кв. 47, домофон 47К, этаж 5, подъезд 3",
     "first_name": "Роза", "product": "Роза"},
])
def test_two_learned_name_words_anywhere_in_one_structure_keep_every_mask(vault, scope, payload):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Петрова")
    out = repr(_off(vault).anonymize_structured(scope, payload))
    assert "Роза" not in out and "Петрова" not in out


@pytest.mark.parametrize("text", [
    '"Петрова","маникюр, покрытие гель-лак, дизайн на два ногтя, снятие старого покрытия, укрепление","Роза"',
    'Записала на пятницу: фамилия - "Петрова", процедура маникюр с покрытием, дизайн, снятие, '
    'укрепление и уход за кутикулой, контактное имя - "Роза".',
    "| Товар |\n|---|\n| Роза |\n" + "| Пион |\n" * 200 + "| Петрова |",
])
def test_two_learned_name_words_at_any_distance_in_one_text_keep_every_mask(vault, scope, text):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Петрова")
    out = _off(vault).anonymize_text(scope, text)
    assert "Роза" not in out and "Петрова" not in out


def test_a_word_of_a_held_full_name_anywhere_in_the_input_keeps_the_mask(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза Петрова")
    out = _off(vault).anonymize_structured(scope, {"product": "Роза", "note": "звонила петрова"})
    assert "'Роза'" not in repr(out)


def test_a_thing_mention_in_a_later_message_of_one_history_stays_text(vault, scope):
    """The name pass reads «Роза» as a person in the first message; the bouquet in the
    last one, the same single learned word, stays text."""
    token = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")

    class CallsOnly(Names):
        def detect(self, text):
            return super().detect(text) if "Звонила" in text else []

    virtualizer = PIIVirtualizer(vault, second_pass_detector=CallsOnly("Роза"), excluded_categories=[])
    history = {"messages": [{"content": "Звонила Роза, просила обратный звонок."},
                            {"content": "Звонила Роза — просила обратный звонок."},
                            {"content": "В наличии букеты «Роза» — 1 500 ₽."}]}
    out = virtualizer.anonymize_structured(scope, history)
    assert out["messages"][2]["content"] == "В наличии букеты «Роза» — 1 500 ₽."
    assert token in out["messages"][1]["content"]


def test_the_same_word_repeated_is_still_one_word(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    payload = {"product": "Роза", "items": [{"title": "Роза"}], "note": "букет «Роза»"}
    assert _off(vault).anonymize_structured(scope, payload) == payload


def test_a_comma_name_under_a_thing_key_restores_as_written_with_the_name_pass(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза Петрова")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Петрова")
    virtualizer = _on(vault, "Петрова, Роза")
    payload = {"service_advisor": "Петрова, Роза"}
    out = virtualizer.anonymize_structured(scope, payload)
    assert "Роза" not in repr(out) and virtualizer.rehydrate_structured(scope, out) == payload


def test_a_quoted_word_beside_a_name_the_name_pass_marks_keeps_the_mask(vault, scope):
    token = vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    out = _on(vault, "Петрова").anonymize_text(scope, "Петрова «Роза» придёт.")
    assert token in out and "Петрова" not in out and "Роза" not in out


def test_a_word_learned_as_a_street_first_still_waits_for_the_name_pass(vault, scope):
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    out = _on(vault, "Петрова Роза").anonymize_text(scope, "Петрова Роза, адрес: Роза, 12")
    (name,) = [t for t in _tokens(out) if t != street]
    assert out.startswith(f"{name}, адрес: {street}")


def test_a_word_learned_as_a_street_first_keeps_its_street_token_in_quotes(vault, scope):
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "Роза")
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Роза")
    assert _off(vault).anonymize_text(scope, "Адрес: «Роза».") == f"Адрес: «{street}»."


def test_a_one_word_value_that_is_no_person_is_replaced_with_punctuation_around_it(vault, scope):
    street = vault.get_or_create_token(scope, "[STREET_ADDRESS]", "Тверская")
    text = "Тверская's (Тверская) Тверская. Адрес:Тверская, «Тверская»!"
    assert _off(vault).anonymize_text(scope, text) == text.replace("Тверская", street)
