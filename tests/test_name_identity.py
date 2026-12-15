"""Which token a name joins: the rules that keep two people apart.

Every name is made up. The fake detector finds the listed names wherever they
appear, as a second pass would.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pymorphy3  # noqa: F401  (the rules below need it; without it these tests must fail, not skip)
import pytest
from cryptography.fernet import Fernet

from traciora_pii import same_name
from traciora_pii.pii_vault import REF_TOKEN_PATTERN, PIIVaultStore
from traciora_pii.pii_virtualizer import PIIVirtualizer


class Names:
    def __init__(self, *names, placeholder="[PERSON_NAME]"):
        self.names = list(names)
        self.placeholder = placeholder

    def detect(self, text):
        found, taken = [], []
        for name in sorted(self.names, key=len, reverse=True):
            start = text.find(name)
            while start >= 0:
                end = start + len(name)
                if not any(start < right and left < end for left, right in taken):
                    taken.append((start, end))
                    found.append(SimpleNamespace(detector="fake", start=start, end=end,
                                                 placeholder=self.placeholder, lemma=name.lower()))
                start = text.find(name, end)
        return sorted(found, key=lambda f: f.start)


@pytest.fixture()
def vault(tmp_path):
    v = PIIVaultStore(db_path=tmp_path / "vault.db", encryption_key=Fernet.generate_key())
    v.open_session("s")
    yield v
    v.close()


def _virtualizer(vault, *names, **kwargs):
    return PIIVirtualizer(vault, second_pass_detector=Names(*names), excluded_categories=[], **kwargs)


def _tokens(text):
    return REF_TOKEN_PATTERN.findall(text)


# ----------------------------------------------------------------------
# B1: a token's forms never chain two people
# ----------------------------------------------------------------------

BARE, PETROVICH, SERGEEVICH = "Тимур Полозов", "Тимур Глебович Полозов", "Тимур Ренатович Полозов"


def test_a_bare_name_does_not_join_two_patronymic_namesakes_listed_in_one_turn(vault):
    virtualizer = _virtualizer(vault, BARE, PETROVICH, SERGEEVICH)
    virtualizer.anonymize_text("s", f"позвони {BARE}")
    one, two = _tokens(virtualizer.anonymize_structured("s", f"Сотрудники: {PETROVICH}; {SERGEEVICH}"))
    assert one != two


def test_a_bare_name_does_not_join_two_patronymic_namesakes_met_in_three_turns(vault):
    virtualizer = _virtualizer(vault, BARE, PETROVICH, SERGEEVICH)
    (bare,) = _tokens(virtualizer.anonymize_text("s", f"позвони {BARE}"))
    (first,) = _tokens(virtualizer.anonymize_text("s", PETROVICH))
    (second,) = _tokens(virtualizer.anonymize_text("s", SERGEEVICH))
    assert first == bare  # the only person who fits: one token, as before
    assert second != first


DATIVE, WOMAN, MAN = "Кожемякину Александру", "Александрой Кожемякиной", "Александром Кожемякиным"


def test_a_man_and_a_woman_do_not_chain_through_a_dative_over_three_turns(vault):
    virtualizer = _virtualizer(vault, DATIVE, WOMAN, MAN)
    (dative,) = _tokens(virtualizer.anonymize_text("s", f"позвони {DATIVE}"))
    (woman,) = _tokens(virtualizer.anonymize_text("s", f"встреча с {WOMAN}"))
    (man,) = _tokens(virtualizer.anonymize_text("s", f"встреча с {MAN}"))
    assert man != woman


def test_a_man_and_a_woman_do_not_chain_through_a_dative_in_one_turn(vault):
    virtualizer = _virtualizer(vault, DATIVE, WOMAN, MAN)
    out = virtualizer.anonymize_text("s", f"позвони {DATIVE}, потом встреча с {WOMAN} и с {MAN}")
    _, woman, man = _tokens(out)
    assert man != woman


# ----------------------------------------------------------------------
# B2: a typed mention is never handed to one of two namesakes
# ----------------------------------------------------------------------

TYPED, NAMESAKE_A, NAMESAKE_B = "Ивану Полозову", "Полозов Иван Глебович", "Полозов Иван Ренатович"


@pytest.mark.parametrize("listed", [(NAMESAKE_A, NAMESAKE_B), (NAMESAKE_B, NAMESAKE_A)])
def test_a_typed_mention_stays_apart_from_two_namesakes_listed_after_it(vault, listed):
    virtualizer = _virtualizer(vault, TYPED, NAMESAKE_A, NAMESAKE_B)
    (typed,) = _tokens(virtualizer.anonymize_text("s", f"передай {TYPED} ключи"))
    one, two = _tokens(virtualizer.anonymize_structured("s", "Сотрудники: " + "; ".join(listed)))
    assert len({typed, one, two}) == 3
    assert vault.resolve_token("s", typed) == TYPED


def test_a_typed_mention_after_two_namesakes_gets_its_own_token(vault):
    virtualizer = _virtualizer(vault, TYPED, NAMESAKE_A, NAMESAKE_B)
    one, two = _tokens(virtualizer.anonymize_structured("s", f"Сотрудники: {NAMESAKE_A}; {NAMESAKE_B}"))
    (typed,) = _tokens(virtualizer.anonymize_text("s", f"передай {TYPED} ключи"))
    assert len({typed, one, two}) == 3


def test_a_third_namesake_does_not_take_a_typed_token_two_known_namesakes_also_fit(vault):
    third = "Полозов Иван Ильич"
    virtualizer = _virtualizer(vault, TYPED, NAMESAKE_A, NAMESAKE_B, third)
    (typed,) = _tokens(virtualizer.anonymize_text("s", f"передай {TYPED} ключи"))
    virtualizer.anonymize_structured("s", f"Сотрудники: {NAMESAKE_A}; {NAMESAKE_B}")
    (later,) = _tokens(virtualizer.anonymize_structured("s", f"Новый: {third}"))
    assert later != typed
    assert vault.resolve_token("s", typed) == TYPED


# ----------------------------------------------------------------------
# Several candidates
# ----------------------------------------------------------------------

def test_of_two_candidates_the_one_holding_the_record_takes_a_new_form(vault):
    # Before this change one person could already hold two tokens: the typed form
    # under one lemma, the record under another. A new form joins the record.
    typed = vault.get_or_create_token("s", "[PERSON_NAME]", "Александром Сухомлиновым",
                                      normalization_key="сухомлиновым александр")
    record = vault.get_or_create_token("s", "[PERSON_NAME]", "Сухомлинов Александр",
                                       normalization_key="сухомлин александр")
    virtualizer = _virtualizer(vault, "Сухомлинову Александру")
    assert _tokens(virtualizer.anonymize_text("s", "передай Сухомлинову Александру")) == [record]
    assert record != typed


def test_two_candidates_holding_a_record_each_still_give_a_new_token(vault):
    virtualizer = _virtualizer(vault, NAMESAKE_A, NAMESAKE_B, "Иваном Полозовым")
    one, two = _tokens(virtualizer.anonymize_structured("s", f"{NAMESAKE_A}; {NAMESAKE_B}"))
    (typed,) = _tokens(virtualizer.anonymize_text("s", "с Иваном Полозовым"))
    assert len({one, two, typed}) == 3


# ----------------------------------------------------------------------
# Spelling: initials and stress marks
# ----------------------------------------------------------------------

def test_initials_with_and_without_a_space_are_one_token(vault):
    virtualizer = _virtualizer(vault, "Полозов И. Г.", "Полозов И.Г.")
    first = _tokens(virtualizer.anonymize_text("s", "Приказ: Полозов И. Г."))
    second = _tokens(virtualizer.anonymize_text("s", "Подпись: Полозов И.Г."))
    assert first == second and len(first) == 1
    assert same_name("Полозов И. Г.", "Полозов И.Г.")


def test_a_stress_mark_does_not_cut_a_name(vault):
    stressed = "Поло́зов Игнат"
    virtualizer = _virtualizer(vault, stressed, "Полозов Игнат")
    out = virtualizer.anonymize_text("s", f"{stressed} звонил")
    assert len(_tokens(out)) == 1 and out.endswith(" звонил")
    assert _tokens(virtualizer.anonymize_text("s", "Полозов Игнат звонил")) == _tokens(out)
    assert virtualizer.rehydrate_text("s", out) == f"{stressed} звонил"


# ----------------------------------------------------------------------
# Site names: each cut piece is checked
# ----------------------------------------------------------------------

def test_a_site_name_cut_from_a_finding_stays_text(vault):
    virtualizer = _virtualizer(vault, "Ромашка | Полозов Игнат", exempt_values=lambda: ["Ромашка"])
    out = virtualizer.anonymize_text("s", "Ромашка | Полозов Игнат | смена")
    assert out.startswith("Ромашка | ") and len(_tokens(out)) == 1


# ----------------------------------------------------------------------
# M1: every letter-case form is kept
# ----------------------------------------------------------------------

def test_every_letter_case_form_is_stored_and_caught_with_the_detector_off(vault):
    forms = ["Полозов Игнат", "ПОЛОЗОВ ИГНАТ", "полозов игнат"]
    virtualizer = _virtualizer(vault, *forms)
    # One text, so the detector, not the known-value pass, meets every form.
    (token,) = set(_tokens(virtualizer.anonymize_text("s", "про " + ", потом ".join(forms) + " тут")))
    assert {v.raw_value for v in vault.known_values("s").values} == set(forms)
    plain = PIIVirtualizer(vault, excluded_categories=[])
    for form in forms:
        assert plain.anonymize_text("s", f"ещё {form}") == f"ещё {token}"


# ----------------------------------------------------------------------
# Scale: the shown form changes without reading the session again
# ----------------------------------------------------------------------

_SURNAMES = ["Полозов", "Сазонов", "Тюлькин", "Бортников", "Лаптев", "Кожемякин", "Гусятников", "Соболев",
             "Пестряков", "Тюльпанов", "Колокольцев", "Дерюгин", "Лазарев", "Кондратьев", "Сыромятников",
             "Брыкалов", "Зюзюкин", "Самойлов", "Ветлугин", "Чаусов", "Ермолин", "Голубев"]
_FIRSTS = ["Глеб", "Остап", "Ренат", "Игнат", "Марат", "Демид", "Мирон", "Прохор", "Ефим", "Тарас", "Влас",
           "Аким", "Герман", "Родион"]


def test_three_hundred_records_after_their_typed_forms_stay_fast(vault, monkeypatch):
    pairs = [(f"{s} {f}", f"{s}ым {f}ом") for s in _SURNAMES for f in _FIRSTS][:300]
    virtualizer = PIIVirtualizer(vault, second_pass_detector=_Lines(), excluded_categories=[])
    virtualizer.anonymize_text("s", "\n".join(typed for _, typed in pairs))
    decrypts = []
    real = vault._fernet.decrypt
    monkeypatch.setattr(vault._fernet, "decrypt", lambda token: decrypts.append(1) or real(token))
    started = time.perf_counter()
    out = virtualizer.anonymize_text("s", "\n".join(record for record, _ in pairs))
    elapsed = time.perf_counter() - started
    assert len(set(_tokens(out))) == 300
    assert all(vault.resolve_token("s", t) == record for t, (record, _) in zip(_tokens(out), pairs))
    # Each swap reads its own row once: no reload of the whole session per swap.
    assert len(decrypts) < 5 * 300 + 300, len(decrypts)
    assert elapsed < 30, elapsed


class _Lines:
    def detect(self, text):
        out, pos = [], 0
        for line in text.split("\n"):
            out.append(SimpleNamespace(detector="fake", start=pos, end=pos + len(line),
                                       placeholder="[PERSON_NAME]", lemma=line.lower()))
            pos += len(line) + 1
        return out


# ----------------------------------------------------------------------
# Directory mode: arguments and cost
# ----------------------------------------------------------------------

def test_directory_mode_rejects_a_value_that_is_not_text():
    with pytest.raises(TypeError):
        same_name(("полозов",), "Полозов Игнат", partial=True)
    with pytest.raises(TypeError):
        same_name("полозов", 42, partial=True)
    with pytest.raises(TypeError):
        same_name(42, "Полозов Игнат")


def test_directory_mode_parses_the_typed_name_once_over_a_whole_list(monkeypatch):
    from traciora_pii import _detector_common, typed_name

    calls = []
    real = _detector_common._name_word
    monkeypatch.setattr(_detector_common, "_name_word", lambda word: calls.append(word) or real(word))
    listed = [f"{s} {f}" for s in _SURNAMES for f in _FIRSTS]
    typed = typed_name("полозову игнату")  # parsed once, here, by the caller
    found = [name for name in listed if same_name(typed, name, partial=True)]
    assert found == ["Полозов Игнат"]
    assert len(calls) <= 2, len(calls)


def test_directory_mode_keeps_no_typed_name_in_the_process():
    from traciora_pii import _detector_common

    same_name("полозову игнату", "Полозов Игнат", partial=True)
    held = [value for value in vars(_detector_common).values()
            if isinstance(value, tuple) and "полозову игнату" in value]
    assert not held


# ----------------------------------------------------------------------
# One tool result is decided together, whatever its shape
# ----------------------------------------------------------------------

def _rows(first, second):
    return [{"name": first, "role": "повар"}, {"name": second, "role": "бармен"}]


def _nested(first, second):
    return {"chief": {"name": first}, "staff": [{"person": {"full": second, "shift": "ночь"}}]}


def _nested_keys_swapped(first, second):
    return {"staff": [{"person": {"shift": "ночь", "full": second}}], "chief": {"name": first}}


def _mixed(first, second):
    return {"summary": f"Смена: {first}, кухня", "people": [{"name": second}]}


@pytest.mark.parametrize("shape", [_rows, _nested, _nested_keys_swapped, _mixed])
@pytest.mark.parametrize("order", [(NAMESAKE_A, NAMESAKE_B), (NAMESAKE_B, NAMESAKE_A)])
def test_a_typed_mention_stays_apart_from_namesakes_in_one_structured_tool_result(vault, shape, order):
    from traciora_pii.pii_leak_guard import extract_strings

    virtualizer = _virtualizer(vault, TYPED, NAMESAKE_A, NAMESAKE_B)
    (typed,) = _tokens(virtualizer.anonymize_text("s", f"передай {TYPED} ключи"))
    out = virtualizer.anonymize_structured("s", shape(*order))
    listed = [t for leaf in extract_strings(out) for t in _tokens(leaf)]
    assert len(listed) == 2 and len({typed, *listed}) == 3
    assert vault.resolve_token("s", typed) == TYPED
    assert virtualizer.rehydrate_structured("s", out) == shape(*order)


def test_the_speculative_batch_pass_writes_nothing(vault):
    record = vault.get_or_create_token("s", "[PERSON_NAME]", "Полозов Игнат", normalization_key="name:полозов|игнат")
    seen_by_batch = []

    class Batched(Names):
        def detect_many(self, texts):
            seen_by_batch.append({v.raw_value for v in vault.known_values("s").values})
            return [self.detect(text) for text in texts]

    virtualizer = PIIVirtualizer(vault, second_pass_detector=Batched(), excluded_categories=[])
    out = virtualizer.anonymize_structured("s", {"a": "передай полозову игнату", "b": "смена"})
    assert seen_by_batch and seen_by_batch[0] == {"Полозов Игнат"}
    assert out["a"] == f"передай {record}"


# ----------------------------------------------------------------------
# The genitive that reads as a woman's name (decision 1), said as it is
# ----------------------------------------------------------------------

def test_the_genitive_carries_the_womans_token_when_she_is_known(vault):
    virtualizer = _virtualizer(vault, "Александра Иванова", "Александр Иванов")
    woman, man = _tokens(virtualizer.anonymize_structured("s", "Сотрудники: Александра Иванова; Александр Иванов"))
    assert _tokens(virtualizer.anonymize_text("s", "смены Александра Иванова")) == [woman]


def test_the_genitive_gets_its_own_token_when_only_the_man_is_known_and_the_detector_marks_it(vault):
    virtualizer = _virtualizer(vault, "Александр Иванов", "Александра Иванова")
    (man,) = _tokens(virtualizer.anonymize_structured("s", "Сотрудник: Александр Иванов"))
    (genitive,) = _tokens(virtualizer.anonymize_text("s", "смены Александра Иванова"))
    assert genitive != man


def test_the_genitive_in_lowercase_gets_its_own_token_with_the_detector_off(vault):
    man = vault.get_or_create_token("s", "[PERSON_NAME]", "Александр Иванов", normalization_key="name:x")
    out = PIIVirtualizer(vault, excluded_categories=[]).anonymize_text("s", "смены александра иванова нет")
    (genitive,) = _tokens(out)
    assert genitive != man and out == f"смены {genitive} нет"


# ----------------------------------------------------------------------
# Decision 4: a lone word typed first never cuts a full name seen later
# ----------------------------------------------------------------------

def test_a_lone_surname_typed_first_does_not_cut_the_full_name_seen_later(vault):
    pii = _virtualizer(vault, "Кондратьев", "Кондратьев Елисей Фомич")
    (lone,) = _tokens(pii.anonymize_text("s", "Кондратьев сегодня на смене?"))
    source = {"crew": "Смена: Кондратьев Елисей Фомич (повар)."}
    out = pii.anonymize_structured("s", source)
    (full,) = _tokens(out["crew"])
    assert out["crew"] == f"Смена: {full} (повар)."  # nothing of the name left as text
    assert full != lone
    assert pii.rehydrate_structured("s", out) == source
    assert pii.anonymize_text("s", "Кондратьев опоздал") == f"{lone} опоздал"


def test_a_lone_surname_beside_a_name_the_detector_misses_still_never_leaves_as_text(vault):
    pii = _virtualizer(vault, "Кондратьев")
    (lone,) = _tokens(pii.anonymize_text("s", "Кондратьев сегодня на смене?"))
    out = pii.anonymize_text("s", "Смена: Кондратьев Елисей")
    assert out == f"Смена: {lone} Елисей"


# ----------------------------------------------------------------------
# Third review: the structured path against the old ordered walk
# ----------------------------------------------------------------------

_ADDRESS = "ул. Ленина, д. 5"


class _AddressAfterLabel:
    """Marks the address only where «Адрес:» stands before it."""

    def detect(self, text):
        at = text.find("Адрес: " + _ADDRESS)
        if at < 0:
            return []
        start = at + len("Адрес: ")
        return [SimpleNamespace(detector="fake", start=start, end=start + len(_ADDRESS),
                                placeholder="[STREET_ADDRESS]", lemma=_ADDRESS.lower())]


@pytest.mark.parametrize("extra", [{}, {"c": "почта ivan@mail.ru"}], ids=["address-only", "mixed"])
def test_a_span_found_in_one_field_is_replaced_in_every_field_without_a_name(vault, extra):
    pii = PIIVirtualizer(vault, second_pass_detector=_AddressAfterLabel(), excluded_categories=[])
    source = {"a": "Адрес: " + _ADDRESS, "b": _ADDRESS, **extra}
    out = pii.anonymize_structured("s", source)
    (token,) = _tokens(out["a"])
    assert out["b"] == token
    assert all(_ADDRESS not in text for text in out.values())
    assert pii.rehydrate_structured("s", out) == source


class _Fusing:
    """Like ruBERT on adjacent names: capitalised words joined by single spaces are one span."""

    def detect(self, text):
        import re

        return [SimpleNamespace(detector="fake", start=m.start(), end=m.end(), placeholder="[PERSON_NAME]",
                                lemma=m.group().lower())
                for m in re.finditer(r"[А-ЯЁ][а-яё]+(?: [А-ЯЁ][а-яё]+)+", text)]


def _shape(values):
    labels = {}
    return [REF_TOKEN_PATTERN.sub(lambda m: labels.setdefault(m.group(), f"<T{len(labels)}>"), v) for v in values]


@pytest.mark.parametrize("order", [("staff", "note"), ("note", "staff")])
def test_a_fusing_detector_reads_each_field_as_the_ordered_walk_gave_it(tmp_path, order):
    texts = {"staff": "Глеб Тюльпанов", "note": "на смене: Глеб Тюльпанов Дарина Колокольцева"}
    source = {key: texts[key] for key in order}
    walked = PIIVaultStore(db_path=tmp_path / "walk.db", encryption_key=Fernet.generate_key())
    walked.open_session("s")
    walk = PIIVirtualizer(walked, second_pass_detector=_Fusing(), excluded_categories=[])
    expected = [walk.anonymize_text("s", text) for text in source.values()]

    together = PIIVaultStore(db_path=tmp_path / "together.db", encryption_key=Fernet.generate_key())
    together.open_session("s")
    pii = PIIVirtualizer(together, second_pass_detector=_Fusing(), excluded_categories=[])
    out = pii.anonymize_structured("s", source)
    assert _shape(list(out.values())) == _shape(expected)
    assert pii.rehydrate_structured("s", out) == source
    if order[0] == "staff":
        (gleb,) = _tokens(out["staff"])
        (same, darina) = _tokens(out["note"])
        assert same == gleb != darina


class _Reading(Names):
    """Names, recording every text the pass reads."""

    def __init__(self, *names, per_text=None):
        super().__init__(*names)
        self.per_text = per_text
        self.read = []

    def detect(self, text):
        self.read.append(text)
        if self.per_text is not None:
            self.names = self.per_text.get(text, [])
        return super().detect(text)


@pytest.mark.parametrize("first, full", [("Tobin", "Tobin Askew"), ("Ольга", "Ольга Ветрова"),
                                         ("Олег", "Сомов Олег Игоревич")])
def test_a_first_name_found_in_an_earlier_field_is_read_with_its_surname(vault, first, full):
    # A stand-in token in place of the first name put a random id beside the surname, and
    # the encoder found the surname in some sessions only.
    detector = _Reading(first, full)
    pii = PIIVirtualizer(vault, second_pass_detector=detector, excluded_categories=[])
    source = [{"sentence": f"{first} called about the invoice"}, {"actor": full, "sentence": f"{full} accepted"}]
    out = pii.anonymize_structured("s", source)
    rest = [word for word in full.split() if word != first]
    assert not any("_ref:" in text and any(word in text for word in rest) for text in detector.read)
    (whole,) = _tokens(out[1]["actor"])
    assert out[1]["actor"] == whole and out[1]["sentence"] == f"{whole} accepted"
    assert pii.rehydrate_structured("s", out) == source


def test_a_first_name_left_for_the_pass_and_not_taken_keeps_its_token(vault):
    # Three letters: the known-value pass never matches it, so the kept word gets its token here.
    detector = _Reading(per_text={"Ivo called": ["Ivo"]})
    pii = PIIVirtualizer(vault, second_pass_detector=detector, excluded_categories=[])
    source = {"a": "Ivo called", "b": "Ivo Lund accepted"}
    out = pii.anonymize_structured("s", source)
    assert "Ivo Lund accepted" in detector.read
    (ivo,) = _tokens(out["a"])
    assert out["b"] == f"{ivo} Lund accepted"
    assert pii.rehydrate_structured("s", out) == source


@pytest.mark.parametrize("bare", [["Hale"], ["Zoe"], ["Zoe", "Hale"]])
def test_a_name_found_in_part_where_it_stands_alone_is_whole_when_another_field_holds_it(vault, bare):
    # The encoder reads «Zoe Hale accepted» whole and finds one word, or each word apart, in «Zoe Hale».
    detector = _Reading(per_text={"Zoe Hale": bare, "Zoe Hale accepted": ["Zoe Hale"]})
    pii = PIIVirtualizer(vault, second_pass_detector=detector, excluded_categories=[])
    source = {"actor": "Zoe Hale", "sentence": "Zoe Hale accepted"}
    out = pii.anonymize_structured("s", source)
    (whole,) = _tokens(out["actor"])
    assert out == {"actor": whole, "sentence": f"{whole} accepted"}
    assert pii.rehydrate_structured("s", out) == source


@pytest.mark.parametrize("field, part, carrier, whole", [
    ("Zoe Hale", ["Hale"], "Name: Zoe Hale.", True),
    ("Ия Ро", ["Ия"], "Имя: Ия Ро.", True),
    ("Zoe Hale", ["Hale"], "Name: Zoe Hale.", False),   # the carrier finds no more: as found
])
def test_a_field_of_a_short_name_found_in_part_is_read_again_in_a_sentence(vault, field, part, carrier, whole):
    found = {field: part, carrier: [field] if whole else part}
    detector = _Reading(per_text=found)
    pii = PIIVirtualizer(vault, second_pass_detector=detector, excluded_categories=[])
    out = pii.anonymize_structured("s", {"actor": field})
    assert carrier in detector.read
    if whole:
        (token,) = _tokens(out["actor"])
        assert out["actor"] == token
    else:
        assert out["actor"].count("_ref:") == 1 and field.split()[0] in out["actor"]
    assert pii.rehydrate_structured("s", out) == {"actor": field}


def test_a_field_of_capitalised_words_with_no_name_found_is_not_read_again(vault):
    detector = _Reading(per_text={"Name: Main Office.": ["Main Office"]})
    pii = PIIVirtualizer(vault, second_pass_detector=detector, excluded_categories=[])
    assert pii.anonymize_structured("s", {"site": "Main Office"}) == {"site": "Main Office"}
    assert detector.read == ["Main Office"]


def test_limit_a_detected_genitive_that_reads_as_a_woman_splits_the_mans_dative_only(vault):
    # «Романа Волкова» marked by the detector cannot be told from a woman of that name,
    # so it is kept as one; his dative is also her accusative and gets a token of its own.
    roman = vault.get_or_create_token("s", "[PERSON_NAME]", "Волков Роман", normalization_key="name:волков роман")
    pii = _virtualizer(vault, "Романа Волкова", "Роману Волкову")
    plain = PIIVirtualizer(vault, excluded_categories=[])
    (genitive,) = _tokens(pii.anonymize_text("s", "смены Романа Волкова нет"))
    assert genitive != roman
    datives = {tuple(_tokens(plain.anonymize_text("s", "передай роману волкову"))),
               tuple(_tokens(plain.anonymize_text("s", "передай РОМАНУ ВОЛКОВУ"))),
               tuple(_tokens(pii.anonymize_text("s", "передай Роману Волкову")))}
    assert len(datives) == 1 and roman not in next(iter(datives)) and genitive not in next(iter(datives))
    assert _tokens(plain.anonymize_text("s", "с романом волковым")) == [roman]


def test_limit_a_form_stored_before_a_second_fitting_person_stays_with_the_first(vault):
    man = vault.get_or_create_token("s", "[PERSON_NAME]", "Александр Иванов",
                                    normalization_key="name:александр иванов")
    plain = PIIVirtualizer(vault, excluded_categories=[])
    assert _tokens(plain.anonymize_text("s", "передай иванову александру")) == [man]
    pii = _virtualizer(vault, "Александра Иванова")
    (woman,) = _tokens(pii.anonymize_structured("s", "Сотрудник: Александра Иванова"))
    assert woman != man
    assert _tokens(plain.anonymize_text("s", "найди иванову александру")) == [man]
