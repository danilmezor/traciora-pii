"""One person, whatever form the name is written in; two people stay two.

``same_name`` decides identity for the vault: a name in another case, order,
letter case or with ё typed as е is the same person; a woman's form and a
man's form are never one person; a lone word never joins a full name.
``same_name(partial=True)`` is the directory mode a lookup over a whole list uses.

Every name here is made up. pymorphy3 is required: without it this file fails
rather than skips, because the rule it proves is the Russian one.
"""
from __future__ import annotations

import itertools
import logging

import pymorphy3  # noqa: F401  -- a missing pymorphy3 must fail this file, not skip it
import pytest

from traciora_pii import name_forms, same_name
from traciora_pii import _detector_common

_morph = pymorphy3.MorphAnalyzer()


# A record's form, then the same person as typed. Russian unless noted.
SAME = [
    ("Сухомлинов Александр", "Александром Сухомлиновым"),
    ("Сухомлинов Александр", "сухомлинову александру"),
    ("Иванов Александр", "Александром Ивановым"),
    ("Анна Иванова", "Анной Ивановой"),
    ("Тюльпанов Глеб Аркадьевич", "тюльпанову глебу"),
    ("Колокольцева Дарина Олеговна", "колокольцевой дарине"),
    ("Пестряков Савелий Ильич", "пестрякова савелия"),
    ("Мельник Ульяна Петровна", "мельник ульяны"),
    ("Черных Остап Юрьевич", "черных остапом"),
    ("Мухаметзянов Ренат Ильдарович", "Ренатом Мухаметзяновым"),
    ("Мухаметзянов Ренат Ильдарович", "МУХАМЕТЗЯНОВ РЕНАТ"),
    ("Мухаметзянов Ренат Ильдарович", "Ренат Мухаметзянов"),
    ("Кондратьев Елисей Фомич", "елисея фомича кондратьева"),
    ("Кондратьев Елисей Фомич", "КОНДРАТЬЕВЫМ ЕЛИСЕЕМ ФОМИЧОМ"),
    ("Кондратьев Елисей Фомич", "кондратьеве елисее"),
    ("Дерюгина Ксения Павловна", "дерюгиной ксенией"),
    ("Островский, Игнат Ефимович", "Островскому Игнату Ефимовичу"),
    ("Карасёва Нина", "Карасевой Ниной"),
    ("Журавлёв Пётр Семёнович", "журавлевым петром"),
    ("Лукин Игорь", "Лукину Игорю"),
    ("Иван Петрович Сидоров", "Иван Сидоров"),
    ("Harlow, Quentin", "Quentin Harlow"),
    ("Maeve Harlow", "MAEVE HARLOW"),
]

# Two different people.
APART = [
    ("Александра Иванова", "Александром Ивановым"),
    ("Александр Иванов", "Александра Иванова"),
    ("Лукин Игорь", "Лукиной Вере"),
    ("Лукина Вера", "Лукину Игорю"),
    ("Лукин Игорь", "Лукин Пётр"),
    ("Ярослава Шевченко", "Ярославом Шевченко"),
    ("Иван Петрович", "Иван"),
    ("Иванов", "Иванов Иван"),
    ("И. Петров", "Иван Петров"),
    ("Maeve Harlow", "Harlow, Quentin"),
]


@pytest.mark.parametrize(("record", "typed"), SAME)
def test_one_person_in_any_form(record, typed):
    assert same_name(record, typed)
    assert same_name(typed, record)


@pytest.mark.parametrize(("left", "right"), APART)
def test_two_people_stay_two(left, right):
    assert not same_name(left, right)
    assert not same_name(right, left)


# The reviewer's staff list: four men and four women who share a first name's stem and a surname.
PAIRS = [
    ("Александр Кожемякин", "Александра Кожемякина", "Александром Кожемякиным"),
    ("Евгений Лаптев", "Евгения Лаптева", "Евгением Лаптевым"),
    ("Валентин Сыромятников", "Валентина Сыромятникова", "Валентином Сыромятниковым"),
    ("Ярослав Шевченко", "Ярослава Шевченко", "Ярославом Шевченко"),
]


def test_a_staff_list_of_men_and_women_is_eight_people():
    people = [name for man, woman, _ in PAIRS for name in (man, woman)]
    for left, right in itertools.combinations(people, 2):
        assert not same_name(left, right), (left, right)


@pytest.mark.parametrize(("man", "woman", "instrumental"), PAIRS)
def test_a_man_named_in_the_instrumental_is_never_the_woman(man, woman, instrumental):
    assert same_name(man, instrumental)
    assert not same_name(woman, instrumental)


def test_a_woman_and_her_own_instrumental_join():
    assert same_name("Анна Иванова", "Анной Ивановой")
    assert same_name("Евгения Лаптева", "Евгенией Лаптевой")


# pymorphy3 reads these only as plurals (or not at all): no singular noun or adjective parse.
RARE = ["Сухомлинов", "Тюльпанов", "Колокольцев", "Пестряков", "Мухаметзянов", "Сыромятников", "Гусятников"]


@pytest.mark.parametrize("surname", RARE)
def test_a_rare_surname_read_only_as_a_plural_joins_its_own_cases(surname):
    assert not [p for p in _morph.parse(surname) if p.tag.POS in ("NOUN", "ADJF") and "sing" in p.tag.grammemes]
    assert name_forms(surname)[0].nominative
    record = f"{surname} Глеб"
    assert same_name(record, f"{surname}ым Глебом")
    assert same_name(record, f"{surname}у Глебу")
    assert same_name(record, f"{surname.lower()}ым {'глебом'}")
    assert not same_name(record, f"{surname}а Глеба Сергеевича Иванова")


def test_deribasov_has_a_singular_nominative_parse_in_this_pymorphy3():
    # The plan expected none; the installed dictionary knows it as a surname.
    assert any("Surn" in p.tag.grammemes and "nomn" in p.tag.grammemes for p in _morph.parse("Дерибасов"))
    assert same_name("Дерибасов Глеб", "Дерибасовым Глебом")


@pytest.mark.parametrize(("record", "typed"), [
    ("Мельник Иван", "Мельника Ивана"),
    ("Мельник Иван", "мельником иваном"),
    ("Волк Остап", "Волком Остапом"),
    ("Соловей Глеб", "Соловью Глебу"),
])
def test_an_ordinary_word_surname_joins_its_cases(record, typed):
    assert same_name(record, typed)


@pytest.mark.parametrize(("record", "typed"), [
    ("Дурново Ольга", "Дурново Ольгой"),
    ("Шевченко Тарас", "Шевченко Тарасу"),
    ("Черных Остап", "Черных Остапом"),
])
def test_an_undeclinable_surname_joins_its_cases(record, typed):
    assert same_name(record, typed)


@pytest.mark.parametrize("typed", [
    "КОЖЕМЯКИН АЛЕКСАНДР", "кожемякин александр", "Кожемякин  Александр", "Александр Кожемякин",
])
def test_letter_case_spacing_and_order_do_not_matter(typed):
    assert same_name("Кожемякин Александр", typed)


def test_yo_and_ye_are_one_letter():
    assert same_name("Журавлёв Пётр", "Журавлев Петр")
    assert same_name("Семёнова Алёна", "семеновой алене")


def test_a_hyphenated_name_is_one_word():
    assert same_name("Анна-Мария Соколова", "Анной-Марией Соколовой")
    assert not same_name("Анна-Мария Соколова", "Анна Соколова")


def test_a_patronymic_on_one_side_is_set_aside():
    assert same_name("Иван Петрович Сидоров", "Иван Сидоров")
    assert same_name("Сидорову Ивану", "Сидоров Иван Петрович")
    # Both sides carry one: they must agree.
    assert not same_name("Иван Петрович Сидоров", "Иван Кузьмич Сидоров")


def test_latin_names_fold_case_order_and_the_surname_comma():
    assert same_name("Smith, John", "John Smith")
    assert same_name("Dr. John Smith", "john smith")
    assert same_name("John Smith's", "John Smith")
    assert not same_name("John Smith", "Jane Smith")


def test_a_lone_word_matches_only_a_lone_word():
    assert same_name("Иванов", "Иванову")
    assert same_name("Мухаметзянов", "МУХАМЕТЗЯНОВЫМ")
    assert not same_name("Иванов", "Иванова")  # two nominatives: two people
    assert not same_name("Иванов", "Иванов Иван")
    assert not same_name("Иван", "Иван Петрович")


# One name in every word order, every case, three letter cases, with and without the patronymic.
def _inflect(word: str, case: str, gender: str) -> str:
    for parsed in _morph.parse(word):
        if parsed.tag.POS == "NOUN" and gender in parsed.tag.grammemes and "sing" in parsed.tag.grammemes \
                and parsed.tag.grammemes & {"Surn", "Name", "Patr"}:
            inflected = parsed.inflect({case})
            if inflected is not None:
                word_out = inflected.word
                return word_out[0].upper() + word_out[1:] if word[0].isupper() else word_out
    raise AssertionError(f"cannot inflect {word} to {case}")


def _all_forms(surname: str, first: str, patronymic: str, gender: str) -> list[str]:
    forms = []
    for case in ("nomn", "gent", "datv", "accs", "ablt", "loct"):
        parts = [_inflect(w, case, gender) for w in (surname, first, patronymic)]
        orders = list(itertools.permutations(parts)) + list(itertools.permutations(parts[:2]))
        for order in orders:
            text = " ".join(order)
            forms += [text, text.lower(), text.upper()]
    return forms


@pytest.mark.parametrize(("record", "gender"), [
    ("Кондратьев Елисей Фомич", "masc"),
    ("Дерюгина Ксения Павловна", "femn"),
])
def test_every_generated_form_of_one_name_is_one_person(record, gender):
    forms = _all_forms(*record.split(), gender)
    assert len(forms) == 144
    misses = [form for form in forms if not same_name(record, form)]
    assert misses == []


# Surnames made from first names: the same two stems, swapped. Each row: one
# person, the other, the other in the instrumental, the first in the dative.
SWAPPED = [
    ("Сергей Александров", "Александр Сергеев", "Александром Сергеевым", "Сергею Александрову"),
    ("Степан Андреев", "Андрей Степанов", "Андреем Степановым", "Степану Андрееву"),
    ("Иван Петров", "Пётр Иванов", "Петром Ивановым", "Ивану Петрову"),
    ("Николай Фёдоров", "Фёдор Николаев", "Фёдором Николаевым", "Николаю Фёдорову"),
    ("Михаил Борисов", "Борис Михайлов", "Борисом Михайловым", "Михаилу Борисову"),
    ("Павел Денисов", "Денис Павлов", "Денисом Павловым", "Павлу Денисову"),
    ("Роман Ильин", "Илья Романов", "Ильёй Романовым", "Роману Ильину"),
    ("Григорий Максимов", "Максим Григорьев", "Максимом Григорьевым", "Григорию Максимову"),
    ("Тимур Русланов", "Руслан Тимуров", "Русланом Тимуровым", "Тимуру Русланову"),
    ("Глеб Романов", "Роман Глебов", "Романом Глебовым", "Глебу Романову"),
]


@pytest.mark.parametrize(("one", "other", "other_instrumental", "one_dative"), SWAPPED)
def test_surnames_made_from_first_names_stay_apart(one, other, other_instrumental, one_dative):
    assert not same_name(one, other)
    assert not same_name(one, other_instrumental)
    assert same_name(other, other_instrumental)
    assert same_name(one, one_dative)
    assert not same_name(other, one_dative)


# ----------------------------------------------------------------------
# Directory mode: the board's rule
# ----------------------------------------------------------------------

def test_directory_mode_finds_a_listed_person_from_fewer_words():
    assert same_name("Мухаметзянову", "Мухаметзянов Ренат Ильдарович", partial=True)
    assert same_name("Галиеву Ринату", "Ринат Фаридович Галиев", partial=True)
    assert same_name("дерюгиной ксенией", "Дерюгина Ксения Павловна", partial=True)
    assert not same_name("Ринату Ринату", "Ринат Фаридович Галиев", partial=True)


def test_directory_mode_keeps_the_boards_answers():
    # The board's tests (test_board_assignment.py): a case form can name a man or a woman.
    listed = {"ola": "Соколова, Анна Павловна", "pia": "Кирилл Соколов", "mara": "Соколова Анна",
              "nils": "Анна Орлова"}

    def found(typed):
        return {person for person, name in listed.items() if same_name(typed, name, partial=True)}

    for typed in ("Анне", "Анны", "Анну", "Анной"):
        assert found(typed) == {"ola", "mara", "nils"}
    assert found("Соколову") == {"ola", "pia", "mara"}
    assert found("Орловой") == {"nils"}


def test_directory_mode_finds_an_ordinary_word_surname():
    assert same_name("Мельнику", "Мельник Иван", partial=True)


def test_directory_mode_leaves_latin_to_the_caller():
    assert not same_name("John Smith", "John Smith", partial=True)


# ----------------------------------------------------------------------
# Without pymorphy3
# ----------------------------------------------------------------------

def test_without_pymorphy3_case_yo_and_order_still_match_and_it_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(_detector_common, "_get_morph", lambda: None)
    monkeypatch.setattr(_detector_common, "_morph_warned", False)
    with caplog.at_level(logging.WARNING, logger="traciora_pii._detector_common"):
        assert same_name("Журавлёв Пётр", "ПЕТР ЖУРАВЛЕВ")
        assert not same_name("Журавлёв Пётр", "Журавлёвым Петром")
        assert same_name("Иван Петрович Сидоров", "Иван Сидоров")
    assert sum("pymorphy3 is not installed" in r.message for r in caplog.records) == 1
