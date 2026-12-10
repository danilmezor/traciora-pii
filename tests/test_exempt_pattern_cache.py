"""The exempt values' pattern is built once per set of values, not on every call.

A business's own phone, email, site and brand names, with their grammatical forms, run
to several hundred strings or more. Their pattern cost tens of milliseconds to compile,
and every ``anonymize_text`` call compiled it again. It is now cached by the exact set
of values, in a small bounded cache shared by every virtualizer in the process.

The table pins what the pattern exempts; it passes the same before and after the cache.
Every value is made up.
"""
from __future__ import annotations

import re
import threading

import pytest
from cryptography.fernet import Fernet

from traciora_pii._detector_common import LLMFinding
from traciora_pii import pii_virtualizer as pv
from traciora_pii.pii_vault import PIIVaultStore
from traciora_pii.pii_virtualizer import PIIVirtualizer, _exempt_pattern, _exempt_spans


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
def exempt_compiles(monkeypatch):
    """The exempt patterns compiled while the test runs, counted at the compile function."""
    pv._exempt_pattern_for.cache_clear()
    compiled: list[str] = []
    real = pv._compile_uncached

    def counting(pattern, flags=0):
        if pattern.startswith(r"(?<!\w)(?=("):
            compiled.append(pattern)
        return real(pattern, flags)

    monkeypatch.setattr(pv, "_compile_uncached", counting)
    yield compiled


class _Finds:
    """A second pass that names each given stretch of text as a person."""

    def __init__(self, *names):
        self.names = names

    def detect(self, text):
        return [LLMFinding("scripted", text.index(name), text.index(name) + len(name),
                           "[PERSON_NAME]", name.lower())
                for name in self.names if name in text]


PHONES = "звоните +7 912 555 01 23, или 89125550123, или 8-912-555-01-23, но не 8 912 555 01 24"

TABLE = [
    pytest.param(["8 (912) 555-01-23"], PHONES,
                 ["+7 912 555 01 23", "7 912 555 01 23", "912 555 01 23", "89125550123",
                  "8-912-555-01-23", "912-555-01-23"], id="phone-in-three-formats"),
    pytest.param(["Солнечный берег"], "Солнечный берег, менеджер Тимофей Ласточкин",
                 ["Солнечный берег"], id="name-beside-a-customer"),
    pytest.param(["Вега", "Вега Плюс"], "магазин Вега Плюс и просто Вега, а не Вегас",
                 ["Вега Плюс", "Вега"], id="one-value-a-prefix-of-another"),
    pytest.param(["Вега Плюс", "Вега"], "магазин Вега Плюс и просто Вега, а не Вегас",
                 ["Вега Плюс", "Вега"], id="prefix-given-first"),
    pytest.param(["Ромашка", "Ромашки", "Ромашке"], "в РОМАШКЕ и ромашки, но не Ромашкой",
                 ["РОМАШКЕ", "ромашки"], id="cyrillic-case-forms"),
    pytest.param([], "магазин Вега Плюс", [], id="empty-list"),
    pytest.param(["", "   ", "Вега"], "a,   ,b Вега", ["   ", "Вега"], id="empty-and-blank-values"),
    pytest.param(["C++ (Lab)", "shop.example", "a+b@x.example", "[Бета]"],
                 "C++ (Lab) at shop.example, mail a+b@x.example, shopXexample, [Бета]",
                 ["C++ (Lab)", "shop.example", "a+b@x.example", "[Бета]"], id="special-characters"),
]


@pytest.mark.parametrize("values, text, exempt", TABLE)
def test_the_pattern_exempts_the_same_text(values, text, exempt):
    pattern = _exempt_pattern(lambda: values)
    assert [text[start:end] for start, end in _exempt_spans(text, pattern)] == exempt
    # A second call, served from the cache, exempts the same.
    assert [text[start:end] for start, end in _exempt_spans(text, _exempt_pattern(lambda: values))] == exempt


def test_no_exempt_values_means_no_pattern():
    assert _exempt_pattern(None) is None
    assert _exempt_pattern(lambda: []) is None
    assert _exempt_pattern(lambda: ["", ""]) is None


@pytest.mark.parametrize("values, text, exempt", TABLE)
def test_exempt_text_stays_and_the_rest_is_masked(vault, scope, values, text, exempt):
    pii = PIIVirtualizer(vault, exempt_values=lambda: values)
    masked = pii.anonymize_text(scope, text)
    for value in exempt:
        assert value in masked
    assert "8 912 555 01 24" not in masked


def test_the_exempt_name_stays_beside_a_customer_name_that_is_masked(vault, scope):
    text = "Солнечный берег, менеджер Тимофей Ласточкин"
    second = _Finds("Солнечный берег", "Тимофей Ласточкин")
    pii = PIIVirtualizer(vault, second_pass_detector=second, exempt_values=lambda: ["Солнечный берег"])
    masked = pii.anonymize_text(scope, text)
    assert masked.startswith("Солнечный берег, менеджер person_name_ref:")
    assert "Ласточкин" not in masked


def test_a_value_added_or_removed_takes_effect_on_the_next_call(vault, scope):
    own: list[str] = []
    pii = PIIVirtualizer(vault, exempt_values=lambda: own)
    text = "звоните 8 912 555 01 23"
    assert "phone_ref:" in pii.anonymize_text(scope, text)
    own.append("+7 (912) 555-01-23")
    assert pii.anonymize_text(scope, text) == text
    own.clear()
    assert "phone_ref:" in pii.anonymize_text(scope, text)


def test_a_callable_whose_result_changes_is_read_on_every_call():
    sets = iter([["Вега"], ["Вега Плюс"], ["Вега"]])
    current: list[str] = []

    def values():
        return current

    text = "Вега Плюс"
    for expected in (["Вега"], ["Вега Плюс"], ["Вега"]):
        current[:] = next(sets)
        assert [text[a:b] for a, b in _exempt_spans(text, _exempt_pattern(values))] == expected


def test_one_set_compiles_once_across_calls_and_virtualizers(vault, scope, exempt_compiles):
    values = [f"Магазин Опытный {n}" for n in range(300)] + ["8 (912) 555-01-23"]
    first = PIIVirtualizer(vault, exempt_values=lambda: values)
    second = PIIVirtualizer(vault, exempt_values=lambda: list(reversed(values)))
    for _ in range(5):
        first.anonymize_text(scope, "звоните 8 912 555 01 23")
        second.anonymize_text(scope, "Магазин Опытный 7 ждёт")
    assert len(exempt_compiles) == 1


def test_a_changed_set_compiles_anew(exempt_compiles):
    values = ["Магазин Пробный"]
    _exempt_pattern(lambda: values)
    _exempt_pattern(lambda: values)
    values.append("Пробный Плюс")
    _exempt_pattern(lambda: values)
    assert len(exempt_compiles) == 2


def test_the_cache_stays_within_its_bound():
    for n in range(1000):
        _exempt_pattern(lambda: [f"Лавка Номер {n}", "Лавка"])
    assert pv._exempt_pattern_for.cache_info().currsize == pv._EXEMPT_CACHE_SIZE <= 64


def test_threads_sharing_one_set_get_the_same_spans():
    values = [f"Салон Тестовый {n}" for n in range(200)]
    text = "Салон Тестовый 42 и Салон Тестовый 7"
    want = _exempt_spans(text, _exempt_pattern(lambda: values))
    results: list[list[tuple[int, int]]] = []
    lock = threading.Lock()

    def work():
        for _ in range(20):
            spans = _exempt_spans(text, _exempt_pattern(lambda: values))
            with lock:
                results.append(spans)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 160 and all(spans == want for spans in results)
    assert isinstance(_exempt_pattern(lambda: values), re.Pattern)
