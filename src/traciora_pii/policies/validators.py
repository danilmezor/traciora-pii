"""Named-validator registry for regex-policy patterns.

A validator is a post-match callable that decides whether a regex hit is
kept (returns ``True``) or discarded (``False``). Used to apply structural
checks regex cannot express — e.g. the Luhn checksum on credit-card spans.

Validators are referenced by name from policy YAML files (``validator: luhn``)
and resolved to callables here at policy-compile time. Keeping callables out
of YAML preserves the "config is data" property.

Adding a new validator: define the function and call :func:`register`.
"""
from __future__ import annotations

from collections.abc import Callable

_REGISTRY: dict[str, Callable[[str], bool]] = {}


def register(name: str, fn: Callable[[str], bool]) -> None:
    """Register a validator under ``name``. Raises if already registered."""
    if name in _REGISTRY:
        raise ValueError(f"validator {name!r} is already registered")
    _REGISTRY[name] = fn


def get(name: str) -> Callable[[str], bool]:
    """Resolve a registered name. Raises :class:`KeyError` if unknown."""
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown validator: {name!r}. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def is_registered(name: str) -> bool:
    return name in _REGISTRY


def registered_names() -> list[str]:
    return sorted(_REGISTRY)


# ---------------------------------------------------------------------------
# Built-in validators
# ---------------------------------------------------------------------------

def luhn(value: str) -> bool:
    """Return ``True`` iff ``value``'s digits satisfy the Luhn checksum.

    Used by the credit-card pattern: real cards are 13–19 digits and
    satisfy Luhn (defining property), while random sequences satisfy it
    only ~1 in 10 by chance. This filters the dominant source of card
    false positives — long internal IDs, OGRNs, other numeric runs.
    """
    digits = [int(c) for c in value if c.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


register("luhn", luhn)


def snils(value: str) -> bool:
    """Return ``True`` iff ``value``'s eleven digits carry a valid SNILS check number.

    The first nine digits, weighted 9 down to 1, sum to the check number
    (the last two digits) modulo 101, with 100 and 101 read as 00.
    """
    digits = [int(c) for c in value if c.isdigit()]
    if len(digits) != 11:
        return False
    total = sum(d * w for d, w in zip(digits[:9], range(9, 0, -1)))
    return total % 101 % 100 == digits[9] * 10 + digits[10]


register("snils", snils)


def phone(value: str) -> bool:
    """Return ``False`` for a decimal number: digits around one ``.`` or ``,`` and nothing else.

    ``8456.123456`` (an average check) and ``84234.567891`` (a deviation) fit
    the landline shape; a phone written with dots has more than one, or
    starts with a 0 that no decimal has (``01910.560270``).
    """
    separators = [c for c in value if not c.isdigit()]
    return separators not in (["."], [","]) or value.lstrip("+(").startswith("0")


register("phone", phone)


def phone_ten_digits(value: str) -> bool:
    """A Russian number without +7 or 8: exactly ten digits, and not a decimal."""
    return phone(value) and sum(c.isdigit() for c in value) == 10


register("phone_ten_digits", phone_ten_digits)


def iban(value: str) -> bool:
    """Return ``True`` iff ``value`` is an IBAN whose check digits are right (ISO 13616, mod 97).

    A hash or a URL id in the IBAN shape passes about 1 in 97.
    """
    compact = "".join(value.split()).upper()
    if not 15 <= len(compact) <= 34 or not compact[:2].isalpha() or not compact[2:4].isdigit():
        return False
    if not compact.isalnum() or not compact.isascii():
        return False
    digits = "".join(str(int(c, 36)) for c in compact[4:] + compact[:4])
    return int(digits) % 97 == 1


register("iban", iban)


_VIN_VALUES = {**{str(d): d for d in range(10)},
               **dict(zip("ABCDEFGH", range(1, 9))), **dict(zip("JKLMN", range(1, 6))),
               "P": 7, "R": 9, **dict(zip("STUVWXYZ", range(2, 10)))}
_VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)


_NOT_HEX = frozenset("GHJKLMNPRSTUVWXYZ")


def vin(value: str) -> bool:
    """Return ``True`` iff the 17-character ``value`` reads as a VIN rather than a hash.

    Either it carries a right check digit (position 9), which North America
    requires, or it has a letter no hex digit has and ends in four digits, the
    serial number every maker writes there (XTA210990Y2765432, WVWZZZ1KZAW123456).
    A hex hash (5D41402ABC4B2A76B) has neither.
    """
    value = value.upper()
    if len(value) != 17 or any(c not in _VIN_VALUES for c in value):
        return False
    if value[-4:].isdigit() and any(c in _NOT_HEX for c in value):
        return True
    total = sum(_VIN_VALUES[c] * w for c, w in zip(value, _VIN_WEIGHTS))
    check = total % 11
    return value[8] == ("X" if check == 10 else str(check))


register("vin", vin)
