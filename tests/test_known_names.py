"""A known person's full name is caught by the known-value pass, with no detector.

Rule 1: a stored name of two or more words matches in any letter case.
Rule 2: another case form of a known record (a plain-nominative full name)
matches when it is written all in lowercase or all in capitals, fits exactly
one known person, and has at least one word with no ordinary reading.

Every name is made up.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pymorphy3  # noqa: F401  (rule 2 needs it; without it these tests must fail, not skip)
import pytest
from cryptography.fernet import Fernet

from traciora_pii.pii_vault import REF_TOKEN_PATTERN, PIIVaultStore
from traciora_pii.pii_virtualizer import PIIVirtualizer


@pytest.fixture()
def vault(tmp_path):
    v = PIIVaultStore(db_path=tmp_path / "vault.db", encryption_key=Fernet.generate_key())
    v.open_session("s")
    yield v
    v.close()


def _record(vault, name):
    return vault.get_or_create_token("s", "[PERSON_NAME]", name, normalization_key="name:" + name.lower())


def _plain(vault, **kwargs):
    return PIIVirtualizer(vault, excluded_categories=[], **kwargs)


def _tokens(text):
    return REF_TOKEN_PATTERN.findall(text)


# (record, another case form in its own letters) — six people of different shapes
PEOPLE = [
    ("Сухомлинов Александр", "сухомлиновым александром"),        # rare -ов surname pymorphy3 reads as a plural
    ("Шевченко Ярослав", "ярославу шевченко"),                   # undeclinable surname, a pure-name first name
    ("Мельник Остап", "остапу мельнику"),                        # ordinary-word surname, a pure-name first name
    ("Кондратьев Елисей Фомич", "кондратьеву елисею"),           # three words, met without the patronymic
    ("Дерюгина Ксения Павловна", "дерюгиной ксении павловне"),   # a woman, all three words
    ("Тюльпанов Глеб Аркадьевич", "тюльпанову глебу аркадьевичу"),
]


@pytest.mark.parametrize("record", [record for record, _ in PEOPLE])
@pytest.mark.parametrize("letter_case", [str.lower, str.upper])
def test_rule_1_the_records_own_words_in_another_letter_case_are_caught(vault, record, letter_case):
    token = _record(vault, record)
    assert _plain(vault).anonymize_text("s", f"где {letter_case(record)}?") == f"где {token}?"


@pytest.mark.parametrize(("record", "form"), PEOPLE)
@pytest.mark.parametrize("letter_case", [str.lower, str.upper])
def test_rule_2_another_case_form_in_lowercase_or_capitals_is_caught(vault, record, form, letter_case):
    token = _record(vault, record)
    written = letter_case(form)
    assert _plain(vault).anonymize_text("s", f"смены для {written} нет") == f"смены для {token} нет"
    # The form is kept: the token holds it from now on, and still shows the record.
    assert written in {v.raw_value for v in vault.known_values("s").values}
    assert vault.resolve_token("s", token) == record


def test_a_phrase_of_ordinary_words_in_the_form_of_a_known_person_is_left_alone(vault):
    _record(vault, "Белая Роза")  # both words are also ordinary words
    text = "купи белую розу и белой розы ещё"
    assert _plain(vault).anonymize_text("s", text) == text


def test_a_fully_title_cased_window_is_left_to_the_detector(vault):
    _record(vault, "Мельник Остап")
    text = "передай Остапу Мельнику"
    assert _plain(vault).anonymize_text("s", text) == text


@pytest.mark.parametrize("written", ["Остапу мельнику дай ключи", "ОСТАПУ мельнику дай ключи", "остапу Мельнику дай ключи"])
def test_a_window_that_is_not_fully_title_cased_is_caught(vault, written):
    token = _record(vault, "Мельник Остап")
    out = _plain(vault).anonymize_text("s", written)
    assert out == f"{token} дай ключи"


def test_a_window_that_fits_two_known_namesakes_gets_a_token_of_its_own(vault):
    one = _record(vault, "Полозов Иван Глебович")
    two = _record(vault, "Полозов Иван Ренатович")
    out = _plain(vault).anonymize_text("s", "передай ивану полозову ключи")
    (token,) = _tokens(out)
    assert out == f"передай {token} ключи" and token not in (one, two)


def test_an_ambiguous_dative_with_a_man_and_a_woman_known_gets_a_token_of_its_own(vault):
    man = _record(vault, "Александр Кожемякин")
    woman = _record(vault, "Александра Кожемякина")
    out = _plain(vault).anonymize_text("s", "передай кожемякину александру ключи")
    (token,) = _tokens(out)
    assert token not in (man, woman)


@pytest.mark.parametrize(("record", "written"), [
    ("Александр Иванов", "смены александра иванова"),   # reads as her name: not his
    ("Пётр Фёдоров", "смены петра фёдорова"),
    ("Анна Шевченко", "передай анне шевченко"),          # a dative first name that reads as a nominative
])
def test_a_window_the_nominative_rule_refuses_gets_a_token_of_its_own(vault, record, written):
    known = _record(vault, record)
    out = _plain(vault).anonymize_text("s", written)
    tokens = _tokens(out)
    assert len(tokens) == 1 and tokens[0] != known


def test_a_surname_with_a_possessive_adjective_reading_still_counts_as_a_name(vault):
    # «ильину» is a surname and a possessive adjective; «льву» is an ordinary word.
    token = _record(vault, "Лев Ильин")
    assert _plain(vault).anonymize_text("s", "передай льву ильину") == f"передай {token}"


def test_a_surname_that_is_also_a_town_still_counts_as_a_name(vault):
    # «иванову» is a surname and the town Иваново; «роману» is an ordinary word (a novel).
    token = _record(vault, "Роман Иванов")
    assert _plain(vault).anonymize_text("s", "передай роману иванову") == f"передай {token}"


@pytest.mark.parametrize(("record", "text"), [
    ("Толстой Лев", "лев толстой рычал"),
    ("Толстой Лев", "дай льву толстому мяса"),
    ("Роза Белая", "белая роза завяла"),
])
def test_phrases_of_ordinary_words_stay_text_after_the_possessive_rule(vault, record, text):
    _record(vault, record)
    assert _plain(vault).anonymize_text("s", text) == text


@pytest.mark.parametrize("text", ["пиши глебу тюльпанову@mail.ru", "ivan petrov@mail.ru",
                                  "https://сайт.рф/глебу тюльпанову", "почта: глебу.тюльпанову есть"])
def test_a_window_glued_to_an_address_is_left_alone_and_restores_exactly(vault, text):
    _record(vault, "Глеб Тюльпанов")
    _record(vault, "Ivan Petrov")
    plain = _plain(vault)
    out = plain.anonymize_text("s", text)
    assert plain.rehydrate_text("s", out) == text
    assert not [t for t in _tokens(out) if t.startswith("person_name")]


@pytest.mark.parametrize("text", ["the river hill rose", "smith will call", "wood mark here", "hill rose up"])
def test_rule_2_leaves_latin_words_alone(vault, text):
    for name in ("Rose Hill", "Will Smith", "Mark Wood"):
        _record(vault, name)
    assert _plain(vault).anonymize_text("s", text) == text


def test_rule_1_still_catches_a_latin_name_in_its_own_order(vault):
    token = _record(vault, "Rose Hill")
    assert _plain(vault).anonymize_text("s", "ask rose hill") == f"ask {token}"


@pytest.mark.parametrize("text", ["глеб\tтюльпанов", "глеб\nтюльпанов", "глеб\r\nтюльпанов", "глеб-тюльпанов",
                                  "Глеб\tТюльпанов", "ГЛЕБ | ТЮЛЬПАНОВ"])
def test_rule_1_does_not_join_a_name_across_a_cell_line_or_hyphen(vault, text):
    _record(vault, "Глеб Тюльпанов")
    assert _plain(vault).anonymize_text("s", text) == text


@pytest.mark.parametrize(("record", "text"), [("Глеб Тюльпанов", "Глеб  Тюльпанов"), ("Глеб Тюльпанов", "глеб\u00a0тюльпанов"),
                                              ("Анна-Мария Петрова", "анна-мария петрова")])
def test_rule_1_joins_plain_spaces_and_a_hyphen_the_record_has(vault, record, text):
    token = _record(vault, record)
    assert _plain(vault).anonymize_text("s", f"про {text}") == f"про {token}"


def test_a_long_result_full_of_tokens_stays_fast(vault):
    names = [f"{s} {f}" for s in ["Полозов", "Сазонов", "Тюлькин", "Бортников", "Лаптев", "Кожемякин", "Гусятников",
                                  "Соболев", "Пестряков", "Тюльпанов", "Колокольцев", "Дерюгин", "Лазарев",
                                  "Кондратьев", "Сыромятников", "Брыкалов", "Зюзюкин", "Самойлов", "Ветлугин",
                                  "Чаусов", "Ермолин", "Голубев", "Щеглов", "Дроздов", "Сорокин", "Грачёв",
                                  "Снегирёв", "Чижов", "Воронцов", "Филинов", "Кречетов", "Соколов", "Шелудяков",
                                  "Ширяев", "Мухаметзянов", "Карасёв", "Журавлёв", "Островский", "Рябинин", "Кукушкин"]
             for f in ["Глеб", "Остап", "Елисей", "Савелий", "Тимофей", "Ренат", "Игнат", "Марат", "Лев", "Зиновий",
                       "Артемий", "Пётр", "Фома", "Яков", "Демид", "Мирон", "Прохор", "Ефим", "Тарас", "Влас",
                       "Кузьма", "Ипполит", "Аким", "Герман", "Родион"]]
    for name in names:
        _record(vault, name)
    text = "\n".join(f"{name} — смена, кухня; передать ключи завтра утром" for name in names * 6)
    started = time.perf_counter()
    out = _plain(vault).anonymize_text("s", text)
    elapsed = time.perf_counter() - started
    assert len(_tokens(out)) == 6000
    assert elapsed < 4, elapsed



def test_a_window_touching_a_token_or_a_site_name_is_left_alone(vault):
    _record(vault, "Мельник Остап")
    other = vault.get_or_create_token("s", "[PHONE]", "+7 912 555 01 47")
    glued = f"{other}остапу мельнику"
    assert _plain(vault).anonymize_text("s", glued) == glued
    _record(vault, "Ромашкин Остап")
    text = "кафе остапу ромашкину"
    exempt = _plain(vault, exempt_values=lambda: ["остапу ромашкину"])
    assert exempt.anonymize_text("s", text) == text


def test_a_known_first_name_alone_in_lowercase_prose_is_left_alone(vault):
    _record(vault, "Мельник Остап")
    vault.get_or_create_token("s", "[PERSON_NAME]", "Роза")
    text = "остап придёт, роза завяла"
    assert _plain(vault).anonymize_text("s", text) == text


def test_a_genitive_that_reads_as_a_womans_nominative_is_not_the_man(vault):
    man = _record(vault, "Лаптев Евгений")
    out = _plain(vault).anonymize_text("s", "смены евгения лаптева нет")
    (token,) = _tokens(out)  # a person either way: a token of its own, never his
    assert token != man and out == f"смены {token} нет"


def test_known_false_alarm_a_street_named_after_someone_on_the_list(vault):
    # Documents a known false alarm: «Вера Лебедева» is staff, and a lowercase
    # street named after a namesake reads as her name in the genitive.
    token = _record(vault, "Лебедева Вера")
    assert _plain(vault).anonymize_text("s", "улица веры лебедевой, 5") == f"улица {token}, 5"


def test_known_false_alarm_an_ordinary_phrase_equal_to_a_record_in_lowercase(vault):
    # Documents a known false alarm of rule 1: the record's own words in another
    # letter case are caught even when both are ordinary words.
    token = _record(vault, "Белая Роза")
    assert _plain(vault).anonymize_text("s", "купи белая роза") == f"купи {token}"


class _Names:
    def __init__(self, *names):
        self.names = names

    def detect(self, text):
        return [SimpleNamespace(detector="fake", start=text.index(n), end=text.index(n) + len(n),
                                placeholder="[PERSON_NAME]", lemma=n.lower()) for n in self.names if n in text]


def test_with_the_detector_on_marked_text_gives_the_same_tokens(vault):
    record, typed, lowered = "Мельник Остап", "Остапу Мельнику", "остапу мельнику"
    virtualizer = PIIVirtualizer(vault, second_pass_detector=_Names(record, typed, lowered), excluded_categories=[])
    (token,) = _tokens(virtualizer.anonymize_structured("s", f"Сотрудник: {record}, склад"))
    out = virtualizer.anonymize_text("s", f"передай {typed} и {lowered} ключи")
    assert out == f"передай {token} и {token} ключи"
    original = f"Сотрудник: {record}, склад"
    assert virtualizer.rehydrate_text("s", virtualizer.anonymize_text("s", original)) == original


def test_twenty_thousand_characters_against_a_thousand_known_names_stay_fast(vault):
    surnames = ["Полозов", "Сазонов", "Тюлькин", "Бортников", "Лаптев", "Кожемякин", "Гусятников", "Соболев",
                "Пестряков", "Тюльпанов", "Колокольцев", "Дерюгин", "Лазарев", "Кондратьев", "Сыромятников",
                "Брыкалов", "Зюзюкин", "Самойлов", "Ветлугин", "Чаусов", "Ермолин", "Голубев", "Щеглов",
                "Дроздов", "Сорокин", "Грачёв", "Снегирёв", "Чижов", "Воронцов", "Филинов", "Кречетов",
                "Соколов", "Шелудяков", "Ширяев", "Мухаметзянов", "Карасёв", "Журавлёв", "Островский",
                "Рябинин", "Кукушкин"]
    firsts = ["Глеб", "Остап", "Елисей", "Савелий", "Тимофей", "Ренат", "Игнат", "Марат", "Лев", "Зиновий",
              "Артемий", "Пётр", "Фома", "Яков", "Демид", "Мирон", "Прохор", "Ефим", "Тарас", "Влас",
              "Кузьма", "Ипполит", "Аким", "Герман", "Родион"]
    for s in surnames:
        for f in firsts:
            _record(vault, f"{s} {f}")
    filler = "сегодня на складе приняли товар и проверили накладные по смене "
    text = (filler * 400)[:19_000] + " передай полозову глебу и ГУСЯТНИКОВУ ОСТАПУ ключи"
    virtualizer = _plain(vault)
    started = time.perf_counter()
    out = virtualizer.anonymize_text("s", text)
    elapsed = time.perf_counter() - started
    assert len(text) >= 19_000 and len(_tokens(out)) == 2
    assert elapsed < 20, elapsed


def test_without_pymorphy3_rule_1_still_works_and_rule_2_is_off(vault, monkeypatch, caplog):
    from traciora_pii import _detector_common

    monkeypatch.setattr(_detector_common, "_get_morph", lambda: None)
    monkeypatch.setattr(_detector_common, "_morph_warned", False)
    token = _record(vault, "Мельник Остап")
    plain = _plain(vault)
    assert plain.anonymize_text("s", "где мельник остап?") == f"где {token}?"
    with caplog.at_level("WARNING"):
        assert plain.anonymize_text("s", "передай остапу мельнику") == "передай остапу мельнику"
        plain.anonymize_text("s", "передай остапу мельнику")
    assert sum("pymorphy3 is not installed" in r.message for r in caplog.records) == 1


def test_a_first_name_with_a_fleeting_vowel_passes_the_cheap_gate(vault):
    # «Лев» declines as «Льва», «Льву»: their first letters are not the record's.
    token = _record(vault, "Бортников Лев")
    assert _plain(vault).anonymize_text("s", "передай бортникову льву") == f"передай {token}"


def test_a_stored_two_word_form_does_not_take_the_front_of_a_longer_known_name(vault):
    _record(vault, "Полозов Иван Глебович")
    renatovich = _record(vault, "Полозов Иван Ренатович")
    pii = _plain(vault)
    (both,) = _tokens(pii.anonymize_text("s", "напиши полозову ивану"))  # fits both namesakes
    assert both != renatovich
    assert pii.anonymize_text("s", "напиши полозову ивану ренатовичу") == f"напиши {renatovich}"


def test_a_form_once_decided_keeps_its_token_in_any_letter_case(vault):
    token = _record(vault, "Ильин Роман")
    pii = _plain(vault)
    assert pii.anonymize_text("s", "передай ильину роману") == f"передай {token}"
    pii.anonymize_text("s", "смены ильина романа нет")  # reads as a woman's name: a token of its own
    assert pii.anonymize_text("s", "передай ИЛЬИНУ РОМАНУ") == f"передай {token}"


# Third review: a token of its own made by rule 2 is never a record


def test_a_fresh_token_from_prose_does_not_split_the_real_persons_later_mentions(vault):
    roman = _record(vault, "Волков Роман")
    pii = _plain(vault)
    (fresh,) = _tokens(pii.anonymize_text("s", "роман волкова читал"))  # refused: reads as a woman's name
    assert fresh != roman
    assert pii.anonymize_text("s", "роман волкову понравился") == f"{roman} понравился"
    assert pii.anonymize_text("s", "передай роману волкову") == f"передай {roman}"


def test_every_case_form_two_namesakes_contest_shares_one_token_of_its_own(vault):
    petrovich = _record(vault, "Сидоров Иван Петрович")
    sergeevich = _record(vault, "Сидоров Иван Сергеевич")
    pii = _plain(vault)
    tokens = {tuple(_tokens(pii.anonymize_text("s", f"про {form} речь")))
              for form in ("ивану сидорову", "ивана сидорова", "иваном сидоровым", "иване сидорове")}
    assert len(tokens) == 1
    ((shared,),) = tokens
    assert shared not in (petrovich, sergeevich)


# Fourth review: a record never joins a token of its own made for an ambiguous mention


class _Records:
    def __init__(self, *names):
        self.names = names

    def detect(self, text):
        found = []
        for name in self.names:
            at = text.find(name)
            if at >= 0:
                found.append(SimpleNamespace(detector="fake", start=at, end=at + len(name),
                                             placeholder="[PERSON_NAME]", lemma=name.lower()))
        return found


def _two_people(vault, typed_first):
    pii = PIIVirtualizer(vault, second_pass_detector=_Records("Александр Иванов", "Александра Иванова"),
                         excluded_categories=[])
    plain = _plain(vault)
    (man,) = _tokens(pii.anonymize_structured("s", "Сотрудник: Александр Иванов"))
    typed = None
    if typed_first:
        out = plain.anonymize_text("s", "найди александра иванова")
        (typed,) = _tokens(out)
        assert plain.rehydrate_text("s", out) == "найди александра иванова"
    (woman,) = _tokens(pii.anonymize_structured("s", "Сотрудница: Александра Иванова"))
    return plain, man, typed, woman


@pytest.mark.parametrize("typed_first", [True, False], ids=["typed-first", "control"])
def test_a_record_never_joins_a_token_of_its_own_typed_before_it(vault, typed_first):
    plain, man, typed, woman = _two_people(vault, typed_first)
    assert woman not in (man, typed)
    for form in ("александре ивановой", "александрой ивановой", "александры ивановой"):
        assert plain.anonymize_text("s", f"про {form}") == f"про {woman}"
    (dative,) = _tokens(plain.anonymize_text("s", "про иванову александру"))
    assert dative not in (man, woman)
    if typed_first:
        assert vault.resolve_token("s", typed) == "найди александра иванова".split(" ", 1)[1]


def test_a_record_never_joins_a_token_two_namesakes_contest(vault):
    pii = PIIVirtualizer(vault, second_pass_detector=_Records("Сидоров Иван Петрович", "Сидоров Иван Сергеевич",
                                                              "Сидоров Иван Андреевич"),
                         excluded_categories=[])
    plain = _plain(vault)
    pii.anonymize_structured("s", ["Сидоров Иван Петрович", "Сидоров Иван Сергеевич"])
    out = plain.anonymize_text("s", "передай ивану сидорову")
    (contested,) = _tokens(out)
    (third,) = _tokens(pii.anonymize_structured("s", "Новый: Сидоров Иван Андреевич"))
    assert third != contested
    assert plain.rehydrate_text("s", out) == "передай ивану сидорову"
    assert plain.anonymize_text("s", "про иваном сидоровым андреевичем") == f"про {third}"
