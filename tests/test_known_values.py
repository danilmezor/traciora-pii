"""A value the session's vault already holds never reaches the model as text.

The detectors run on each text alone: a plate found because the user wrote
"plate" is missed in a tool result that does not say "plate", and a name the
second pass caught once can be missed the next time. ``anonymize_text``
therefore replaces every known value by its existing token first.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet

from traciora_pii.pii_leak_guard import assert_model_safe
from traciora_pii.pii_tool_broker import make_pii_brokered_tool
from traciora_pii.pii_vault import REF_TOKEN_PATTERN, PIIVaultStore
from traciora_pii.pii_virtualizer import PIIVirtualizer

PHONE = "+1 555 014 7392"
PLATE = "QZX-7315"


class FakeTool:
    def __init__(self, answer):
        self._answer = answer
        self.last_input = None

    def invoke(self, input_data, config=None, **kwargs):
        self.last_input = input_data
        return self._answer(input_data)


@pytest.fixture()
def key():
    return Fernet.generate_key().decode()


@pytest.fixture()
def vault(tmp_path, key):
    v = PIIVaultStore(db_path=tmp_path / "vault.db", encryption_key=key)
    yield v
    v.close()


@pytest.fixture()
def virtualizer(vault):
    return PIIVirtualizer(vault, excluded_categories=[])


@pytest.fixture()
def scope(vault):
    vault.open_session("chat:known")
    return "chat:known"


def _tokens(text):
    return REF_TOKEN_PATTERN.findall(text)


def test_tool_result_keeps_the_tokens_the_user_message_got(vault, virtualizer, scope):
    user = virtualizer.anonymize_text(scope, f"Remind me to call {PHONE} about the plate {PLATE}")
    phone_token, plate_token = _tokens(user)
    assert phone_token.startswith("phone_ref:") and plate_token.startswith("plate_ref:")

    tool = FakeTool(lambda args: f"Created “{args['title']}”")
    make_pii_brokered_tool(tool, scope, virtualizer)
    result = tool.invoke({"title": f"Call {phone_token} about {plate_token}"})

    assert tool.last_input["title"] == f"Call {PHONE} about {PLATE}"
    assert result == f"Created “Call {phone_token} about {plate_token}”"
    assert_model_safe([user, result], scope, vault)
    assert virtualizer.rehydrate_text(scope, result) == f"Created “Call {PHONE} about {PLATE}”"


def test_the_same_value_in_another_format_gets_the_same_token(virtualizer, scope):
    plate_token = _tokens(virtualizer.anonymize_text(scope, f"the plate {PLATE}"))[0]
    phone_token = _tokens(virtualizer.anonymize_text(scope, f"call {PHONE}"))[0]
    text = "Seen QZX 7315, qzx7315 and QZX - 7315; dial +15550147392 or +1-555-014-7392."
    assert virtualizer.anonymize_text(scope, text) == (
        f"Seen {plate_token}, {plate_token} and {plate_token}; "
        f"dial {phone_token} or {phone_token}."
    )


def test_a_value_inside_a_longer_number_or_word_is_left_alone(vault, virtualizer, scope):
    vault.get_or_create_token(scope, "[LICENSE_PLATE]", PLATE)
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Marta")
    vault.get_or_create_token(scope, "[PERSONAL_ID]", "48213907")
    text = ("QZX-73150 1QZX-7315 QZX-7315.4 a.QZX-7315 Martas Martapol marta Anna-Marta "
            "248213907 48213907.5 48213907-2")
    assert virtualizer.anonymize_text(scope, text) == text


def test_values_with_their_own_punctuation_around_them_are_replaced(vault, virtualizer, scope):
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Marta")
    plate = vault.get_or_create_token(scope, "[LICENSE_PLATE]", PLATE)
    text = f"Marta's car ({PLATE}) belongs to Marta. Name:Marta, plate:{PLATE}!"
    assert virtualizer.anonymize_text(scope, text) == (
        f"{name}'s car ({plate}) belongs to {name}. Name:{name}, plate:{plate}!"
    )


def test_short_values_are_never_replaced_from_the_vault(vault, virtualizer, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Bob")
    vault.get_or_create_token(scope, "[PERSONAL_ID]", "42")
    vault.get_or_create_token(scope, "[PERSONAL_ID]", "48213")
    text = "Bob paid 42 for order 48213"
    assert virtualizer.anonymize_text(scope, text) == text


def test_the_longest_known_value_wins(vault, virtualizer, scope):
    short = vault.get_or_create_token(scope, "[PERSON_NAME]", "Marta Lind")
    full = vault.get_or_create_token(scope, "[PERSON_NAME]", "Marta Lindqvist")
    assert virtualizer.anonymize_text(scope, "Marta Lindqvist and Marta Lind") == (
        f"{full} and {short}"
    )


def test_an_existing_token_is_not_tokenized_again(vault, virtualizer, scope):
    email = virtualizer.anonymize_text(scope, "anna@example.com")
    # A vault value that equals the inside of a token must not cut it.
    vault.get_or_create_token(scope, "[SECRET]", email.split(":", 1)[1])
    text = f"Write to {email} today"
    assert virtualizer.anonymize_text(scope, text) == text
    assert virtualizer.anonymize_text(scope, virtualizer.anonymize_text(scope, text)) == text


def test_a_value_added_mid_session_is_known_on_the_next_call(tmp_path, key, vault, virtualizer, scope):
    text = f"Ticket for {PLATE} closed"
    assert virtualizer.anonymize_text(scope, text) == text  # no keyword, not known yet
    plate = _tokens(virtualizer.anonymize_text(scope, f"the plate {PLATE}"))[0]
    assert virtualizer.anonymize_text(scope, text) == f"Ticket for {plate} closed"

    # A token written by another process on the same vault file is seen too.
    other = PIIVaultStore(db_path=tmp_path / "vault.db", encryption_key=key)
    try:
        name = other.get_or_create_token(scope, "[PERSON_NAME]", "Marta")
    finally:
        other.close()
    assert virtualizer.anonymize_text(scope, f"{text} by Marta") == (
        f"Ticket for {plate} closed by {name}"
    )


def test_a_rolled_back_token_is_not_kept_as_known(vault, virtualizer, scope):
    with pytest.raises(RuntimeError):
        with vault.batch():
            vault.get_or_create_token(scope, "[PERSON_NAME]", "Marta")
            assert virtualizer.anonymize_text(scope, "Marta").startswith("person_name_ref:")
            raise RuntimeError("roll back")
    lena = vault.get_or_create_token(scope, "[PERSON_NAME]", "Lena")
    assert virtualizer.anonymize_text(scope, "Marta and Lena") == f"Marta and {lena}"


def test_two_sessions_do_not_share_values(vault, virtualizer, scope):
    vault.open_session("chat:other")
    virtualizer.anonymize_text(scope, f"the plate {PLATE}")
    text = f"Ticket for {PLATE} closed"
    assert virtualizer.anonymize_text("chat:other", text) == text


def test_a_closed_session_has_no_known_values(vault, virtualizer, scope):
    vault.get_or_create_token(scope, "[LICENSE_PLATE]", PLATE)
    vault.close_session(scope)
    assert virtualizer.anonymize_text(scope, f"Ticket for {PLATE}") == f"Ticket for {PLATE}"


def test_an_excluded_category_stays_visible(vault, scope):
    vault.get_or_create_token(scope, "[LICENSE_PLATE]", PLATE)
    name = vault.get_or_create_token(scope, "[PERSON_NAME]", "Marta")
    virtualizer = PIIVirtualizer(vault, excluded_categories=["plate"])
    assert virtualizer.anonymize_text(scope, f"Marta drives {PLATE}") == f"{name} drives {PLATE}"


def test_a_name_the_second_pass_caught_once_is_replaced_after(vault, scope):
    seen = []

    class SecondPass:
        def __init__(self):
            self.catch = True

        def detect(self, text):
            seen.append(text)
            if not self.catch or "Marta Lind" not in text:
                return []
            start = text.index("Marta Lind")
            return [SimpleNamespace(detector="fake", start=start, end=start + 10,
                                    placeholder="[PERSON_NAME]", lemma="Marta Lind")]

    second_pass = SecondPass()
    virtualizer = PIIVirtualizer(vault, second_pass_detector=second_pass, excluded_categories=[])
    first = virtualizer.anonymize_text(scope, f"Marta Lind called from {PHONE}")
    name, phone = _tokens(first)
    assert name.startswith("person_name_ref:")

    second_pass.catch = False
    later = virtualizer.anonymize_text(scope, f"Order for Marta Lind, phone {PHONE}")
    assert later == f"Order for {name}, phone {phone}"
    # The second pass still runs after the regex pass, on tokenized text.
    assert seen[-1] == later


def test_known_values_decrypt_only_what_is_new(vault, scope, monkeypatch):
    for i in range(5):
        vault.get_or_create_token(scope, "[EMAIL]", f"user{i}@example.com")
    decrypted = []
    real = vault._fernet.decrypt
    monkeypatch.setattr(vault._fernet, "decrypt", lambda c: decrypted.append(c) or real(c))

    first = vault.known_values(scope)
    assert len(first.values) == 5 and len(decrypted) == 5
    assert vault.known_values(scope) is first and len(decrypted) == 5

    vault.get_or_create_token(scope, "[EMAIL]", "user5@example.com")
    grown = vault.known_values(scope)
    assert grown is not first and len(grown.values) == 6 and len(decrypted) == 6
    assert grown.values[-1].raw_value == "user5@example.com"


# ----------------------------------------------------------------------
# One person, one token: a name in another form joins its token
# ----------------------------------------------------------------------

class Names:
    """A second pass that finds the listed names wherever they appear, as a detector would.

    The lemma is the one the encoder gives, so a test also shows the lemma no
    longer decides identity.
    """

    def __init__(self, *names):
        self.names = list(names)

    def detect(self, text):
        from traciora_pii._detector_common import normalize_person_lemma

        found, taken = [], []
        for name in sorted(self.names, key=len, reverse=True):
            start = text.find(name)
            while start >= 0:
                end = start + len(name)
                if not any(start < right and left < end for left, right in taken):
                    taken.append((start, end))
                    found.append(SimpleNamespace(detector="fake", start=start, end=end, placeholder="[PERSON_NAME]",
                                                 lemma=normalize_person_lemma(name, name.lower())))
                start = text.find(name, end)
        return sorted(found, key=lambda f: f.start)


def _names_virtualizer(vault, *names):
    return PIIVirtualizer(vault, second_pass_detector=Names(*names), excluded_categories=[])


RECORD = "Сухомлинов Александр"
TYPED = "Александром Сухомлиновым"


def test_typed_then_record_is_one_token_that_shows_the_record(vault, scope):
    virtualizer = _names_virtualizer(vault, RECORD, TYPED)
    (typed,) = _tokens(virtualizer.anonymize_text(scope, f"смены с {TYPED}"))
    (record,) = _tokens(virtualizer.anonymize_structured(scope, f"График: {RECORD}, кухня"))
    assert typed == record
    assert vault.resolve_token(scope, typed) == RECORD


def test_record_then_typed_is_one_token_that_shows_the_record(vault, scope):
    virtualizer = _names_virtualizer(vault, RECORD, TYPED)
    (record,) = _tokens(virtualizer.anonymize_structured(scope, f"График: {RECORD}, кухня"))
    (typed,) = _tokens(virtualizer.anonymize_text(scope, f"смены с {TYPED}"))
    assert typed == record
    assert vault.resolve_token(scope, record) == RECORD


def test_two_people_who_fit_give_a_new_token(vault, scope):
    first, second, typed = "Иванов Пётр Сергеевич", "Иванов Пётр Андреевич", "Иванову Петру"
    virtualizer = _names_virtualizer(vault, first, second, typed)
    one, two = _tokens(virtualizer.anonymize_structured(scope, f"{first}; {second}"))
    (asked,) = _tokens(virtualizer.anonymize_text(scope, f"Передай {typed}"))
    assert len({one, two, asked}) == 3
    assert vault.resolve_token(scope, asked) == typed


def test_a_token_stored_under_the_old_lemma_keeps_its_identity(vault, scope):
    # Before this change the second pass keyed a name on pymorphy3's first-parse lemma.
    old = vault.get_or_create_token(scope, "[PERSON_NAME]", RECORD, normalization_key="сухомлин александр")
    virtualizer = _names_virtualizer(vault, TYPED)
    assert _tokens(virtualizer.anonymize_text(scope, f"с {TYPED}")) == [old]


def test_a_woman_under_the_old_lemma_does_not_take_a_man_whose_sorted_words_equal_it(vault, scope):
    # The old lemma of «Александра Кожемякина» is «кожемякин александр»: the man's sorted words,
    # and the man's own old lemma too, so before this change the two were one token.
    from traciora_pii._detector_common import normalize_person_lemma

    woman_name, man_name = "Александра Кожемякина", "Кожемякин Александр"
    old_key = normalize_person_lemma(woman_name, woman_name.lower())
    assert old_key == "кожемякин александр" == normalize_person_lemma(man_name, man_name.lower())
    woman = vault.get_or_create_token(scope, "[PERSON_NAME]", woman_name, normalization_key=old_key)
    virtualizer = _names_virtualizer(vault, man_name)
    (man,) = _tokens(virtualizer.anonymize_text(scope, f"{man_name} на смене"))
    assert man != woman


def test_two_forms_of_one_new_name_in_one_text_are_one_token(vault, scope):
    virtualizer = _names_virtualizer(vault, RECORD, TYPED)
    tokens = _tokens(virtualizer.anonymize_text(scope, f"Поговори с {TYPED}: {RECORD} сегодня дежурит"))
    assert len(tokens) == 2 and len(set(tokens)) == 1
    assert vault.resolve_token(scope, tokens[0]) == RECORD


def test_the_record_stays_the_shown_form_after_a_genitive_that_reads_as_a_womans_name(vault, scope):
    virtualizer = _names_virtualizer(vault, RECORD, "сухомлинова александра")
    (record,) = _tokens(virtualizer.anonymize_structured(scope, f"График: {RECORD}"))
    virtualizer.anonymize_text(scope, "найди сухомлинова александра")
    assert vault.resolve_token(scope, record) == RECORD


def test_the_known_value_pass_catches_each_form_with_the_detector_off(vault, scope):
    forms = [TYPED, "сухомлинову александру", RECORD]
    virtualizer = _names_virtualizer(vault, *forms)
    (token,) = {tok for form in forms for tok in _tokens(virtualizer.anonymize_text(scope, f"про {form}"))}
    plain = PIIVirtualizer(vault, excluded_categories=[])
    for form in forms:
        assert plain.anonymize_text(scope, f"ещё раз {form}") == f"ещё раз {token}"
    assert {v.raw_value for v in vault.known_values(scope).values} == set(forms)


def test_another_vault_on_the_same_session_sees_a_form_the_first_added(tmp_path, key):
    first = PIIVaultStore(db_path=tmp_path / "shared.db", encryption_key=key)
    second = PIIVaultStore(db_path=tmp_path / "shared.db", encryption_key=key)
    try:
        first.open_session("chat:shared")
        virtualizer = _names_virtualizer(first, RECORD, TYPED)
        virtualizer.anonymize_text("chat:shared", f"с {TYPED}")
        assert {v.raw_value for v in second.known_values("chat:shared").values} == {TYPED}
        virtualizer.anonymize_structured("chat:shared", f"График: {RECORD}")
        assert {v.raw_value for v in second.known_values("chat:shared").values} == {TYPED, RECORD}
        (token,) = _tokens(PIIVirtualizer(second, excluded_categories=[]).anonymize_text("chat:shared", f"ещё {TYPED}"))
        assert second.resolve_token("chat:shared", token) == RECORD
    finally:
        first.close()
        second.close()


def test_two_forms_of_one_person_do_not_make_a_shorthand_ambiguous(vault, scope):
    virtualizer = _names_virtualizer(vault, RECORD, TYPED)
    (token,) = set(_tokens(virtualizer.anonymize_text(scope, f"{TYPED} и {RECORD}")))
    short = token.split(":", 1)[1]
    assert virtualizer.rehydrate_text(scope, f"Кто: {short}") == f"Кто: {RECORD}"


# ----------------------------------------------------------------------
# One finding, one person: a name never spans a cell or a list
# ----------------------------------------------------------------------

def _names_in(vault, scope):
    return [v.raw_value for v in vault.known_values(scope).values if v.pii_type == "[PERSON_NAME]"]


def test_first_name_and_surname_in_separate_cells_are_two_tokens(vault, scope):
    row = "| Зиновий | Кукушкин | 4 |"
    virtualizer = _names_virtualizer(vault, "Зиновий | Кукушкин")
    out = virtualizer.anonymize_structured(scope, row)
    assert len(set(_tokens(out))) == 2
    assert sorted(_names_in(vault, scope)) == ["Зиновий", "Кукушкин"]
    assert virtualizer.rehydrate_text(scope, out) == row


@pytest.mark.parametrize("separator", ["; ", " / ", " — ", ". ", "\n"])
def test_two_names_joined_by_a_separator_are_two_tokens(vault, scope, separator):
    text = f"Тюлькин Марат{separator}Ширяева Агата"
    virtualizer = _names_virtualizer(vault, text)
    out = virtualizer.anonymize_text(scope, f"Дежурят: {text}")
    assert len(set(_tokens(out))) == 2
    assert sorted(_names_in(vault, scope)) == ["Тюлькин Марат", "Ширяева Агата"]
    assert virtualizer.rehydrate_text(scope, out) == f"Дежурят: {text}"


@pytest.mark.parametrize(("listed", "expected"), [
    ("Полозов, Рябинин, Сазонов", ["Полозов", "Рябинин", "Сазонов"]),
    ("Агния, Милана", ["Агния", "Милана"]),
    ("Полозов Игнат, Рябинин Савва", ["Полозов Игнат", "Рябинин Савва"]),
    ("Островский, Игнат Ефимович", ["Островский, Игнат Ефимович"]),
    ("Островский, Игнат", ["Островский, Игнат"]),
    ("Островский  Игнат", ["Островский  Игнат"]),
    ("И. Е. Островский", ["И. Е. Островский"]),
    ("Островский И.Е.", ["Островский И.Е."]),
    ("Smith, John | Mary Jones", ["Smith, John", "Mary Jones"]),
])
def test_a_finding_is_cut_where_it_cannot_be_one_name(vault, scope, listed, expected):
    virtualizer = _names_virtualizer(vault, listed)
    out = virtualizer.anonymize_text(scope, f"Список: {listed}.")
    assert sorted(_names_in(vault, scope)) == sorted(expected)
    assert virtualizer.rehydrate_text(scope, out) == f"Список: {listed}."


# ----------------------------------------------------------------------
# Known limits, written as tests so a later change shows up
# ----------------------------------------------------------------------

def test_a_known_first_name_followed_by_the_full_name_is_not_cut(vault, scope):
    # Was a known limit: the one-word value cut the full name before the detector saw it.
    virtualizer = _names_virtualizer(vault, "Зиновий", "Кукушкин", "Зиновий Кукушкин")
    virtualizer.anonymize_text(scope, "Зиновий придёт?")
    out = virtualizer.anonymize_text(scope, "Да, Зиновий Кукушкин придёт")
    assert len(_tokens(out)) == 1 and "Кукушкин" not in out


@pytest.mark.xfail(strict=True, reason="Known limit: a detector span that overlaps an existing token is "
                                       "dropped whole, so the rest of that span is not masked by it.")
def test_limit_a_finding_next_to_an_existing_token(vault, scope):
    first = vault.get_or_create_token(scope, "[PERSON_NAME]", "Зиновий")

    class Overlapping:
        def detect(self, text):
            start = text.index(first)
            return [SimpleNamespace(detector="fake", start=start, end=text.index("Кукушкин") + 8,
                                    placeholder="[PERSON_NAME]", lemma="")]

    virtualizer = PIIVirtualizer(vault, second_pass_detector=Overlapping(), excluded_categories=[])
    assert "Кукушкин" not in virtualizer.anonymize_text(scope, "Зиновий Кукушкин придёт")


@pytest.mark.xfail(strict=True, reason="Known limit (decision 1): a genitive that reads as a woman's "
                                       "nominative gets its own token; a lookup in directory mode still finds him.")
def test_limit_a_genitive_that_reads_as_a_womans_nominative():
    from traciora_pii import same_name

    assert same_name("Александр Иванов", "Александра Иванова")


@pytest.mark.xfail(strict=True, reason="Known limit: a woman whose surname is a masculine ordinary noun can "
                                       "merge with a man of that surname named in the genitive.")
def test_limit_an_ordinary_noun_surname_woman_and_a_mans_genitive():
    from traciora_pii import same_name

    assert not same_name("Мельник Александра", "Мельника Александра")


# ----------------------------------------------------------------------
# Scale
# ----------------------------------------------------------------------

def test_a_thousand_new_names_in_one_tool_result_stay_fast(vault, scope):
    import time

    surnames = ["Полозов", "Рябинин", "Сазонов", "Кукушкин", "Тюлькин", "Бортников", "Журавлёв", "Лаптев",
                "Кожемякин", "Карасёв", "Гусятников", "Островский", "Соболев", "Пестряков", "Тюльпанов",
                "Колокольцев", "Дерюгин", "Лазарев", "Кондратьев", "Мухаметзянов", "Сыромятников", "Ширяев",
                "Шелудяков", "Брыкалов", "Зюзюкин", "Самойлов", "Ветлугин", "Чаусов", "Ермолин", "Голубев",
                "Щеглов", "Дроздов", "Сорокин", "Грачёв", "Снегирёв", "Чижов", "Воронцов", "Филинов",
                "Кречетов", "Соколов"]
    firsts = ["Глеб", "Остап", "Елисей", "Савелий", "Тимофей", "Ренат", "Игнат", "Марат", "Лев", "Зиновий",
              "Артемий", "Пётр", "Фома", "Яков", "Демид", "Мирон", "Прохор", "Ефим", "Тарас", "Влас",
              "Кузьма", "Ипполит", "Аким", "Герман", "Родион"]
    names = [f"{s} {f}" for s in surnames for f in firsts]
    assert len(names) == 1000
    text = "\n".join(f"{i}. {name}" for i, name in enumerate(names))
    virtualizer = _names_virtualizer(vault, *names)
    started = time.perf_counter()
    out = virtualizer.anonymize_structured(scope, text)
    elapsed = time.perf_counter() - started
    assert len(set(_tokens(out))) == 1000
    assert elapsed < 60, elapsed


# ----------------------------------------------------------------------
# One phone, one token: each format is kept as a form
# ----------------------------------------------------------------------

class _Phones:
    def __init__(self, *numbers):
        self.numbers = numbers

    def detect(self, text):
        return [SimpleNamespace(detector="fake", start=text.index(n), end=text.index(n) + len(n),
                                placeholder="[PHONE]", lemma=n) for n in self.numbers if n in text]


def test_a_phone_format_the_regex_misses_is_caught_with_the_detector_off_once_seen(vault, scope):
    record, bare = "+7 (912) 555-01-47", "9125550147"
    (token,) = _tokens(PIIVirtualizer(vault, excluded_categories=[]).anonymize_text(scope, f"Тел.: {record}"))
    seen = PIIVirtualizer(vault, second_pass_detector=_Phones(bare), excluded_categories=[])
    assert _tokens(seen.anonymize_text(scope, f"звонил с {bare}")) == [token]
    plain = PIIVirtualizer(vault, excluded_categories=[])
    assert plain.anonymize_text(scope, f"ещё раз {bare}") == f"ещё раз {token}"
    assert vault.resolve_token(scope, token) == record


def test_the_leak_guard_knows_every_format_of_a_phone(vault, scope):
    from traciora_pii import PIILeakError
    from traciora_pii.config import load_config

    record, other = "+7 (912) 555-01-47", "8 912 555-01-47"
    virtualizer = PIIVirtualizer(vault, excluded_categories=[])
    assert len(set(_tokens(virtualizer.anonymize_text(scope, f"{record}; потом {other}")))) == 1
    config = load_config()
    config = config.model_copy(update={"detector": config.detector.model_copy(update={"leak_guard_enabled": True})})
    for number in (record, other):  # one of the two is the token's shown form, the other a kept form
        with pytest.raises(PIILeakError):
            assert_model_safe(f"перезвони на {number}", scope, vault, config=config)


def test_adding_one_value_does_not_recompile_a_large_session(vault, virtualizer, scope, monkeypatch):
    from traciora_pii import pii_virtualizer as module

    sizes = []
    compile_pattern = module._compile_uncached

    def measured(pattern, flags):
        sizes.append(len(pattern))
        return compile_pattern(pattern, flags)

    monkeypatch.setattr(module, "_compile_uncached", measured)
    with vault.batch():
        for index in range(120):
            vault.get_or_create_token(scope, "[EMAIL]", f"user{index}@example.test")
    base = virtualizer.anonymize_text(scope, "user27@example.test")
    assert base.startswith("email_ref:")
    large = max(sizes)
    sizes.clear()
    new = vault.get_or_create_token(scope, "[EMAIL]", "next@example.test")
    assert virtualizer.anonymize_text(scope, "user27@example.test next@example.test") == f"{base} {new}"
    assert max(sizes, default=0) < large // 10


def test_recent_and_cached_matches_preserve_the_full_matchers_priorities(vault, virtualizer, scope):
    from traciora_pii.pii_virtualizer import _KnownValueMatcher

    with vault.batch():
        for index in range(53):
            vault.get_or_create_token(scope, "[EMAIL]", f"user{index}@example.test")
        vault.get_or_create_token(scope, "[SECRET]", "Marta")
        vault.get_or_create_token(scope, "[PERSON_NAME]", "Chris Long")
        vault.get_or_create_token(scope, "[SECRET]", "Aqua 9021")
        vault.get_or_create_token(scope, "[SECRET]", "Lens")
    virtualizer.anonymize_text(scope, "user20@example.test")
    for category, raw in [
        ("[PERSON_NAME]", "Marta Long"),
        ("[SECRET]", "Chris"),
        ("[SECRET]", "Aqua 9021 8888"),
        ("[SECRET]", "Lens 3377"),
        ("[PERSON_NAME]", "Lens"),
        ("[SECRET]", "9021 8888 Lens"),
    ]:
        vault.get_or_create_token(scope, category, raw)
    text = "Marta Long, Chris Long, Aqua 9021 8888 Lens 3377, user20@example.test, Lens"
    full = _KnownValueMatcher.build(vault.known_values(scope).values, [])
    assert virtualizer._replace_known_values(scope, text, None) == full.replace(text, [], [])
    # Cross both a batch rebuild and a second append. Values always keep their oldest token.
    for index in range(50):
        ref = vault.get_or_create_token(scope, "[EMAIL]", f"other{index}@example.test")
        assert virtualizer._replace_known_values(scope, f"other{index}@example.test", None) == ref
    assert virtualizer._replace_known_values(scope, text, None) == full.replace(text, [], [])


def test_growing_matcher_dies_with_the_sessions_vault_entry(vault, virtualizer, scope):
    import gc
    import weakref

    with vault.batch():
        for index in range(50):
            vault.get_or_create_token(scope, "[SECRET]", f"Scope{index}")
    virtualizer.anonymize_text(scope, "Scope31")
    anchor = weakref.ref(vault.known_values(scope).anchor)
    vault.get_or_create_token(scope, "[SECRET]", "Scope77")
    assert anchor() is vault.known_values(scope).anchor
    assert virtualizer.anonymize_text(scope, "Scope77") != "Scope77"
    vault.close_session(scope)
    assert not vault.known_values(scope).values
    gc.collect()
    assert anchor() is None and not virtualizer._matcher_bases and not virtualizer._known_matchers


def test_recent_pattern_does_not_mask_known_values_inside_exempt_text_or_tokens(vault, scope):
    with vault.batch():
        for index in range(30):
            vault.get_or_create_token(scope, "[SECRET]", f"Scope{index}")
    virtualizer = PIIVirtualizer(vault, excluded_categories=[], exempt_values=lambda: {"Moon Hill"})
    token = virtualizer.anonymize_text(scope, "Scope17")
    vault.get_or_create_token(scope, "[SECRET]", token.split(":", 1)[1])
    hill = vault.get_or_create_token(scope, "[SECRET]", "Hill")
    assert virtualizer.anonymize_text(scope, f"{token} Moon Hill, Hill") == f"{token} Moon Hill, {hill}"
