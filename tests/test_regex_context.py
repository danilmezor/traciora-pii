"""The context a regex pattern declares, and the validators behind the look-alike fixes.

Each split is a pair: the look-alike that stays text beside the real value that is masked.
Every value is made up.
"""
import pytest

from traciora_pii.pii import detect_pii, key_words, word_anchor_pattern
from traciora_pii.policies import validators
from traciora_pii.policies.loader import compile_multi_regex_policy, compile_regex_policy
from traciora_pii.policies.schemas import RegexPolicy


@pytest.fixture(scope="module")
def product():
    """The product's union: ru first, then en and de."""
    return compile_multi_regex_policy(["ru", "en", "de"])


def _found(text, detectors):
    return {(text[f.start:f.end], f.placeholder) for f in detect_pii(text, detectors=detectors)}


def _policy(**pattern):
    return compile_regex_policy(RegexPolicy.model_validate({
        "name": "t", "locale": "ru",
        "placeholders": [{"placeholder": "[PHONE]", "vault_category": "phone"},
                         {"placeholder": "[PERSONAL_ID]", "vault_category": "personal_id"}],
        "patterns": [{"name": "p", "placeholder": "[PHONE]", **pattern}],
    }))


# ---- the mechanism ----------------------------------------------------------

def test_a_word_anchor_starts_a_word_or_a_camel_case_step():
    anchors = word_anchor_pattern(["тел", "price", "заказ$"])
    assert anchors.search("тел. 812")
    assert anchors.search("Телефон")
    assert not anchors.search("производитель")          # «тел» inside a word
    assert anchors.search('"oldPrice":')                 # a camel-case step
    assert not anchors.search("sprice")
    assert anchors.search("номер заказ: 12")
    assert not anchors.search("заказчик")                # `$`: the word ends there


def test_substring_keywords_keep_their_old_reading():
    detectors = _policy(pattern=r"\b\d{6}\b", keyword_anchors=["тел"])
    assert _found("производитель 123456", detectors) == {("123456", "[PHONE]")}


def test_word_keywords_are_required_by_default():
    detectors = _policy(pattern=r"\b\d{6}\b", keyword_anchors=["тел"], keyword_match="word")
    assert _found("производитель 123456", detectors) == set()
    assert _found("тел. 123456", detectors) == {("123456", "[PHONE]")}


def test_a_negative_anchor_drops_the_match_unless_a_keyword_is_nearer():
    detectors = _policy(pattern=r"\b\d{6}\b", keyword_anchors=["тел"], keyword_required=False,
                        keyword_match="word", negative_anchors=["артикул"])
    assert _found("123456", detectors) == {("123456", "[PHONE]")}
    assert _found("артикул 123456", detectors) == set()
    assert _found("артикул 12, тел. 123456", detectors) == {("123456", "[PHONE]")}
    assert _found("тел. 1, артикул 123456", detectors) == set()


def test_a_negative_anchor_counts_only_just_before_the_match():
    detectors = _policy(pattern=r"\b\d{6}\b", negative_anchors=["артикул"], negative_chars=10)
    assert _found("артикул 1, " + "x" * 20 + " 123456", detectors) == {("123456", "[PHONE]")}
    assert _found("123456 артикул", detectors) == {("123456", "[PHONE]")}


def test_a_value_group_is_what_is_masked():
    detectors = _policy(pattern=r"серия\s+(?P<value>\d{4}\s+\d{6})")
    findings = detect_pii("серия 4508 123456", detectors=detectors)
    assert [("серия 4508 123456"[f.start:f.end]) for f in findings] == ["4508 123456"]


def test_two_patterns_on_one_span_are_one_finding(product):
    findings = [f for f in detect_pii("card 4111 1111 1111 1111", detectors=product) if f.placeholder == "[CARD]"]
    assert len(findings) == 1


# ---- validators ---------------------------------------------------------------

@pytest.mark.parametrize("value,ok", [
    ("8456.123456", False), ("84234,567891", False), ("8.912.345.67.89", True),
    ("8 912 345-67-89", True), ("01910.560270", True),
])
def test_phone_refuses_a_decimal(value, ok):
    assert validators.phone(value) is ok


@pytest.mark.parametrize("value,ok", [
    ("DE89370400440532013000", True), ("DE89 3704 0044 0532 0130 00", True),
    ("GB33BUKB20201555555555", True), ("DE12AB34CD56EF78AA", False), ("BO33971189790012", False),
])
def test_iban_checks_its_digits(value, ok):
    assert validators.iban(value) is ok


@pytest.mark.parametrize("value,ok", [("1M8GDM9AXKP042788", True), ("5D41402ABC4B2A76B", False)])
def test_vin_checks_its_ninth_character(value, ok):
    assert validators.vin(value) is ok


# ---- the splits, look-alike beside the real value ----------------------------

@pytest.mark.parametrize("text,value,placeholder", [
    ("Клиент: 912 345 67 89", "912 345 67 89", "[PHONE]"),
    ("мой номер (903) 517-24-68", "(903) 517-24-68", "[PHONE]"),
    ('{"caller": "9264405512"}', "9264405512", "[PHONE]"),
    ("тел. 4951234567", "4951234567", "[PHONE]"),
    ("тел. 812 345 6789", "812 345 6789", "[PHONE]"),
    ("Tel.: 0301 234 5678", "0301 234 5678", "[PHONE]"),
    ("Тел. (4012) 30-12-34", "(4012) 30-12-34", "[PHONE]"),
    ("госномер A123BC18RUS", "A123BC18RUS", "[LICENSE_PLATE]"),
    ("номер машины a123bc 18", "a123bc 18", "[LICENSE_PLATE]"),
    ("карта 4111 1111 1111 1111", "4111 1111 1111 1111", "[CARD]"),
    ("номер карты 4111111111111111", "4111111111111111", "[CARD]"),
    ("дата рождения 12.03.1985", "12.03.1985", "[DATE]"),
    ("IBAN DE89 3704 0044 0532 0130 00", "DE89 3704 0044 0532 0130 00", "[IBAN]"),
    ("серия 4508 номер 123456", "4508 номер 123456", "[PERSONAL_ID]"),
])
def test_the_real_value_is_found(product, text, value, placeholder):
    assert (value, placeholder) in _found(text, product)


@pytest.mark.parametrize("text", [
    "артикул 9123405678", '{"price":"4990","oldPrice":"812 345 6789"}', "| oem | 340 202 1180 |",
    "MEYLE 029 650 0026", "| avg_check | 8456.123456 |", "стекло 12345AB100 8450000₽",
    "| order_id | 4012345678 |", "Сумма: 345 руб. 67 коп.",
    "Мойка стоит от 500 рублей.", "момент в 155 Нм", '{"commit": "e123ab45"}',
    "example id: kiosk-3:4111111111111111", "The result is: 1.2345678901234560",
    "Дата вопроса: 12.03.11", "Цена действительна до 01.02.2010",
    '{"query_hash": "DE12AB34CD56EF78AA"}', '{"etag": "5D41402ABC4B2A76B"}',
    "Серия: AeroTwin / Кат.номер: 3397007123",
])
def test_the_look_alike_stays_text(product, text):
    assert _found(text, product) == set()


def test_a_label_naming_a_phone_first_keeps_the_phone(product):
    text = "Phone Number for Order Placement: 407-950-6495"
    assert ("407-950-6495", "[PHONE]") in _found(text, product)
    assert _found('{"caller": "9264405512", "order_id": "9123405678"}', product) == {("9264405512", "[PHONE]")}


# ---- the review of the look-alike fix --------------------------------------------

@pytest.mark.parametrize("text,value", [
    ("Заказ 12, Петров 912-345-6789", "912-345-6789"),
    ("Цена 4500, Петров 495-123-4567", "495-123-4567"),
    ("Order 4521 John Smith (212) 555-0199", "(212) 555-0199"),
    ("Bestellung 4521, Herr Müller 0171 1234567", "0171 1234567"),
    ("Сумма 5400, клиент Петров 9123456789", "9123456789"),
])
def test_a_negative_word_does_not_reach_past_a_name_or_a_number(product, text, value):
    assert (value, "[PHONE]") in _found(text, product)


@pytest.mark.parametrize("text", ["Заказ 12, артикул 9123405678", "кат.номер: 9134500012",
                                  '{"order_id": "9123405678"}', "OE nummer: 340-202-1180"])
def test_a_negative_word_reaches_past_punctuation_and_a_label(product, text):
    assert not {p for _, p in _found(text, product)} & {"[PHONE]"}


@pytest.mark.parametrize("text,value,placeholder", [
    ("Петров 495 123 4567", "495 123 4567", "[PHONE]"),
    ("495 123-4567", "495 123-4567", "[PHONE]"),
    ("495-1234567", "495-1234567", "[PHONE]"),
    ("+90 532 123 4567", "+90 532 123 4567", "[PHONE]"),
    ("Telefon 0045 790 247.2552", "0045 790 247.2552", "[PHONE]"),
    ('{"from": "79123456789"}', "79123456789", "[PHONE]"),
    ("030 1234 5678", "030 1234 5678", "[PHONE]"),
    ("А 123 ВС 77", "А 123 ВС 77", "[LICENSE_PLATE]"),
    ("машина а 123 вс 77", "а 123 вс 77", "[LICENSE_PLATE]"),
    ("XTA210990Y2765432", "XTA210990Y2765432", "[VIN]"),
    ("Вот данные: WVWZZZ1KZAW123456, 2019", "WVWZZZ1KZAW123456", "[VIN]"),
    ("др 12.03.1985", "12.03.1985", "[DATE]"),
    ("geb 12.03.1985", "12.03.1985", "[DATE]"),
    ("4276 380123456787", "4276 380123456787", "[CARD]"),
])
def test_the_review_values_are_found(product, text, value, placeholder):
    assert (value, placeholder) in _found(text, product)


@pytest.mark.parametrize("text", [
    '{"account_id": "71234567890"}', "customer id 9374285160", "BIO-5937246188", "Ширина с 100 на 200 мм", "в 155 Нм", "MEYLE 029 650 0026",
    '{"etag": "5d41402abc4b2a76b"}', "Подрядчик приедет 12.03.2014", "приеду 12.03.2014",
])
def test_the_review_look_alikes_stay_text(product, text):
    assert _found(text, product) == set()


@pytest.mark.parametrize("value,ok", [("WVWZZZ1KZAW123456", True), ("XTA210990Y2765432", True),
                                      ("5D41402ABC4B2A76B", False), ("ABCDEF0123456789A", False)])
def test_vin_reads_a_serial_or_a_check_digit(value, ok):
    assert validators.vin(value) is ok


# ---- a structured value read with its field's name ------------------------------

@pytest.mark.parametrize("key,words", [
    ("oldPrice", "old Price"), ("birth_date", "birth date"), ("callerId", "caller Id"),
    ("Дата рождения", "Дата рождения"), ("contact-phone", "contact phone"), ("phone2", "phone2"),
])
def test_a_field_name_reads_as_words(key, words):
    assert key_words(key) == words


@pytest.mark.parametrize("key,value,placeholder", [
    ("phone", "4951234567", "[PHONE]"), ("callerId", "8124567890", "[PHONE]"),
    ("client", "9123456789", "[PHONE]"), ("birthDate", "1985-03-12", "[DATE]"),
    ("Дата рождения", "12.03.85", "[DATE]"), ("car_number", "к 456 мо 77", "[LICENSE_PLATE]"),
])
def test_a_field_name_is_context(product, key, value, placeholder):
    findings = detect_pii(value, detectors=product, context=key)
    assert [(f.start, f.end, f.placeholder) for f in findings] == [(0, len(value), placeholder)]


@pytest.mark.parametrize("key,value", [
    ("article", "9123405678"), ("oldPrice", "812 345 6789"), ("order_id", "9123405678"),
    ("orderDate", "12.03.25"), ("width", "с 100 на 200"), ("sku", "9134500012"),
])
def test_a_field_name_keeps_a_look_alike_text(product, key, value):
    assert detect_pii(value, detectors=product, context=key) == []


@pytest.mark.parametrize("value", ["12.03.25", "с 100 на 200", "1985-03-12"])
def test_a_lone_value_without_a_field_name_is_text(product, value):
    assert detect_pii(value, detectors=product) == []


@pytest.mark.parametrize("key", ["article_code", "oem_code", "sku_value", "order_ref", "invoice_num",
                                 "price_rub", "articleCode", "ид"])
def test_a_negative_word_names_the_whole_field(product, key):
    assert detect_pii("9123405678", detectors=product, context=key) == []


@pytest.mark.parametrize("key,value", [
    ("oem_code", "Петров 9123405678"),       # a word in the value ends the field name's reach
    ("order_phone", "9123405678"), ("phone_order", "9123405678"),
    ("телефон для заказа", "9123405678"),     # a phone word in the name wins
])
def test_a_field_name_negative_word_gives_way(product, key, value):
    assert [f.placeholder for f in detect_pii(value, detectors=product, context=key)] == ["[PHONE]"]


def test_the_field_name_itself_is_never_a_finding(product):
    assert detect_pii("x", detectors=product, context="9123456789") == []


# ---- a markdown table: each cell read with its header ----------------------------

def _table(headers, *rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def _placeholders(text, product):
    return {text[f.start:f.end]: f.placeholder for f in detect_pii(text, detectors=product)}


def test_a_cell_is_read_with_its_header(product):
    text = _table(["order_id", "phone", "birth_date", "note"],
                  ["9123405678", "4951234567", "1985-03-12", "с 100 на 200"])
    assert _placeholders(text, product) == {"4951234567": "[PHONE]", "1985-03-12": "[DATE]"}


def test_a_cell_phone_word_wins_over_a_negative_header(product):
    text = _table(["article"], ["тел. 4951234567"], ["9123405678"])
    assert _placeholders(text, product) == {"4951234567": "[PHONE]"}


def test_a_word_in_another_cell_of_the_row_counts(product):
    text = _table(["поле", "значение"], ["паспорт", "4508 123456"], ["дата рождения", "01.02.1980"],
                  ["госномер", "а 123 вс"], ["note", "01.02.1980"])
    assert _placeholders(text, product) == {"4508 123456": "[PERSONAL_ID]", "01.02.1980": "[DATE]",
                                            "а 123 вс": "[LICENSE_PLATE]"}
    # The «note» row's date stays text: the birth word is on the row above.
    assert [f.start for f in detect_pii(text, detectors=product)
            if f.placeholder == "[DATE]"] == [text.index("01.02.1980")]


@pytest.mark.parametrize("word", ["артикул", "заказ", "цена", "сумма", "order", "price"])
def test_a_negative_word_in_the_cell_before_names_the_value(product, word):
    text = _table(["поле", "значение"], [word, "9123405678"])
    assert _placeholders(text, product) == {}


@pytest.mark.parametrize("headers,row", [
    (["поле", "значение"], ["артикул", "тел. 9123405678"]),   # a phone word in the value's cell
    (["поле", "phone"], ["артикул", "9123405678"]),          # a phone word in the value's header
    (["поле", "значение"], ["артикул", "Петров 9123405678"]),  # another word before the value
    (["note", "qty", "phone"], ["артикул", "5", "9123405678"]),  # not the cell straight before
])
def test_a_row_negative_word_gives_way(product, headers, row):
    assert _placeholders(_table(headers, row), product) == {"9123405678": "[PHONE]"}


def test_two_patterns_on_one_span_give_one_finding(product):
    text = _table(["поле", "значение"], ["VIN", "XTA210990Y2765432"])
    assert [(f.start, f.end) for f in detect_pii(text, detectors=product)] == [(38, 55)]


def test_a_negative_header_rules_over_a_row_word(product):
    phone = _table(["значение", "поле"], ["495 123-45-67", "тел."])
    assert _placeholders(phone, product) == {"495 123-45-67": "[PHONE]"}
    assert _placeholders(phone.replace("значение", "артикул"), product) == {}


@pytest.mark.parametrize("text", [
    "Итого | 4951234567 | шт",                               # pipes, no separator row
    "phone | note\nsee 4951234567 | here",                   # no separator row
    "Цена | 100 руб., а номер не скажу",                     # a pipe in prose
])
def test_text_that_only_looks_like_a_table_reads_as_prose(product, text):
    assert detect_pii(text, detectors=product) == detect_pii(text.replace("|", "/"), detectors=product)


@pytest.mark.parametrize("row", ["| 1 | 2 | 4951234567 |", "| 4951234567 |"])
def test_a_ragged_row_takes_no_column_and_reads_as_prose(product, row):
    text = "| order_id | note |\n|---|---|\n" + row
    prose = text.replace("|---|---|", "         ")
    assert detect_pii(text, detectors=product) == detect_pii(prose, detectors=product)


def test_an_escaped_pipe_stays_inside_its_cell(product):
    text = "| note | phone |\n|---|---|\n| a \\| b | 4951234567 |"
    assert _placeholders(text, product) == {"4951234567": "[PHONE]"}


def test_two_tables_keep_their_own_headers(product):
    text = _table(["phone"], ["4951234567"]) + "\n\n" + _table(["order_id"], ["9134500012"])
    assert _placeholders(text, product) == {"4951234567": "[PHONE]"}


def test_a_table_reads_in_linear_time(product):
    import time
    def timed(rows):
        text = _table(["id", "phone", "note"], *[[str(i), "4951234567", "x"] for i in range(rows)])
        start = time.perf_counter()
        detect_pii(text, detectors=product)
        return time.perf_counter() - start
    small, large = timed(500), timed(4000)
    assert large < small * 8 * 3


# The second offer has a phone's exact grouping. The parallel quote and prices
# distinguish it from a person's name followed by a phone.
_FIRST_OFFER = "LUMEO 029 650 0026 — 4 990 ₽; "


@pytest.mark.parametrize("locale,phone", [("ru", "495 123 4567"), ("en", "340 555 0126"), ("de", "0171 1234567")])
def test_grouped_numbers_in_a_pair_of_offers_stay_readable(locale, phone):
    text = _FIRST_OFFER + f"NOVEX 340 202 1180 — 5 490 ₽. Tel. {phone}."
    assert _found(text, compile_multi_regex_policy([locale])) == {(phone, "[PHONE]")}


@pytest.mark.parametrize("text,phone", [
    ("MORGAN 340 202 1180", "340 202 1180"),
    ("MORGAN 340 202 1180 — 5 490 ₽", "340 202 1180"),
    (_FIRST_OFFER + "MORGAN 340 202 1180", "340 202 1180"),
    (_FIRST_OFFER + "TEL 340 202 1180 — 5 490 ₽", "340 202 1180"),
    (_FIRST_OFFER + "CALL 340 202 1180 — 5 490 ₽", "340 202 1180"),
    (_FIRST_OFFER + "MORGAN 340-202-1180 — 5 490 ₽", "340-202-1180"),
    (_FIRST_OFFER + "MORGAN +1 340 202 1180 — 5 490 ₽", "+1 340 202 1180"),
    (_FIRST_OFFER + "MORGAN (340) 202 1180 — 5 490 ₽", "(340) 202 1180"),
    (_FIRST_OFFER + "MORGAN 340 202 1180 — 5 490 units", "340 202 1180"),
])
def test_a_name_or_price_is_not_enough_to_unmask_a_phone(product, text, phone):
    assert (phone, "[PHONE]") in _found(text, product)


def test_a_phone_label_overrides_even_an_offer_pair(product):
    text = _FIRST_OFFER + "NOVEX 340 202 1180 — 5 490 ₽."
    assert ("340 202 1180", "[PHONE]") in _found("Call: " + text, product)
    findings = detect_pii(text, detectors=product, context="phone")
    assert "340 202 1180" in {text[f.start:f.end] for f in findings}


def test_a_product_list_does_not_leave_two_grouped_phones_exposed(product):
    text = "JONES 312 555 0100 — 4 990 ₽; SMITH 340 555 0130 — 5 490 ₽."
    assert _found(text, product) == {("312 555 0100", "[PHONE]"), ("340 555 0130", "[PHONE]")}
