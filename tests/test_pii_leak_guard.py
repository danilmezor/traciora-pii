"""Tests for PII leak guard: blocks raw PII, passes refs, exception type."""
from __future__ import annotations

import os

import pytest
from cryptography.fernet import Fernet

from traciora_pii.pii_leak_guard import PIILeakError, assert_model_safe
from traciora_pii.pii_vault import PIIVaultStore


@pytest.fixture()
def vault(tmp_path):
    key = Fernet.generate_key().decode()
    db = tmp_path / "vault.db"
    v = PIIVaultStore(db_path=db, encryption_key=key)
    yield v
    v.close()


@pytest.fixture()
def scope(vault):
    key = "customer:guard_test"
    vault.open_session(key)
    return key


class TestLeakGuard:
    def test_blocks_raw_pii_in_vault(self, vault, scope):
        vault.get_or_create_token(scope, "[PHONE]", "+79128565950")
        payload = [{"role": "user", "content": "Call +79128565950"}]
        with pytest.raises(PIILeakError) as exc_info:
            assert_model_safe(payload, scope, vault)
        assert exc_info.value.pii_type == "[PHONE]"

    def test_passes_ref_tokens(self, vault, scope):
        ref = vault.get_or_create_token(scope, "[PHONE]", "+79128565950")
        payload = [{"role": "user", "content": f"Call {ref}"}]
        # Should not raise
        assert_model_safe(payload, scope, vault)

    def test_passes_unknown_pii_not_in_vault(self, vault, scope):
        # PII that matches a pattern but is NOT in the vault should be OK
        payload = [{"role": "user", "content": "Call +79031234567"}]
        assert_model_safe(payload, scope, vault)

    def test_passes_empty_payload(self, vault, scope):
        assert_model_safe([], scope, vault)
        assert_model_safe(None, scope, vault)

    def test_passes_when_vault_empty(self, vault, scope):
        payload = [{"role": "user", "content": "Call +79128565950"}]
        assert_model_safe(payload, scope, vault)

    def test_disabled_by_env(self, vault, scope, monkeypatch):
        monkeypatch.setenv("PII_LEAK_GUARD_ENABLED", "false")
        vault.get_or_create_token(scope, "[PHONE]", "+79128565950")
        payload = [{"role": "user", "content": "Call +79128565950"}]
        # Should not raise when disabled
        assert_model_safe(payload, scope, vault)

    def test_nested_payload_detected(self, vault, scope):
        vault.get_or_create_token(scope, "[EMAIL]", "test@example.com")
        payload = {"messages": [{"content": "Email test@example.com"}]}
        with pytest.raises(PIILeakError):
            assert_model_safe(payload, scope, vault)

    def test_exception_has_preview(self, vault, scope):
        vault.get_or_create_token(scope, "[PHONE]", "+79128565950")
        payload = "Call +79128565950"
        with pytest.raises(PIILeakError) as exc_info:
            assert_model_safe(payload, scope, vault)
        assert "***" in exc_info.value.preview

    def test_catches_card_in_tool_exception(self, vault, scope):
        """Archetype 3: a stringified upstream exception with raw card must trigger the guard.

        Production threat model: a tool raises and the agent loop in
        `pipelines.py` stringifies the exception verbatim into the next
        ToolMessage. The leak guard must inspect that content and raise.
        """
        card = "4111 1111 1111 1111"
        vault.get_or_create_token(scope, "[CARD]", card)
        payload = [
            {"role": "human", "content": "Run failing payment lookup."},
            {"role": "tool", "content": f"error: upstream rejected card={card}"},
        ]
        with pytest.raises(PIILeakError) as exc_info:
            assert_model_safe(payload, scope, vault)
        assert exc_info.value.pii_type == "[CARD]"


def test_an_exact_known_value_is_checked_even_without_a_detector_hit(vault, scope):
    ref = vault.get_or_create_token(scope, "[PERSON_NAME]", "Rowan Fair")
    vault.add_form(scope, ref, "R. Fair")
    before = vault.known_values(scope)
    for spelling in ("Rowan Fair", "R. Fair"):
        with pytest.raises(PIILeakError) as found:
            assert_model_safe([{"content": [{"text": f"Ask {spelling} today."}]}], scope, vault)
        assert found.value.pii_type == "[PERSON_NAME]" and spelling not in str(found.value)
    assert vault.known_values(scope) is before


def test_other_sessions_short_words_tokens_and_partial_matches_are_safe(vault, scope):
    vault.open_session("other")
    vault.get_or_create_token("other", "[PERSON_NAME]", "Rowan Fair")
    ref = vault.get_or_create_token(scope, "[PERSON_NAME]", "Robin")
    short = ref.split(":")[1]
    for value in (short, "Sam", "1245", "person_name_ref"):
        vault.get_or_create_token(scope, "[SECRET]", value)
    assert_model_safe(f"{ref} {short} Sam 1245 Robinette XRobin Robin-Fair Rowan Fair", scope, vault)
    vault.close_session(scope)
    assert_model_safe("Robin", scope, vault)


def test_existing_exemptions_cover_the_pattern_and_known_value_checks(vault, scope):
    vault.get_or_create_token(scope, "[PERSON_NAME]", "Rowan")
    vault.get_or_create_token(scope, "[PHONE]", "+79128565950")
    allowed = {"Rowan Hill", "89128565950"}
    assert_model_safe("Rowan Hill +79128565950", scope, vault, exempt_values=lambda: allowed)
    with pytest.raises(PIILeakError):
        assert_model_safe("Rowan Hill and Rowan", scope, vault, exempt_values=lambda: allowed)
    allowed.clear()
    with pytest.raises(PIILeakError):
        assert_model_safe("Rowan Hill", scope, vault, exempt_values=lambda: allowed)


def test_known_values_respect_category_exclusions_disabled_guard_and_skipped_blocks(vault, scope):
    from traciora_pii.config import PIIConfig

    vault.get_or_create_token(scope, "[PERSON_NAME]", "Rowan Fair")
    payload = [{"type": "trusted", "text": "Rowan Fair"}]
    assert_model_safe(payload, scope, vault, skip_block=lambda obj: isinstance(obj, dict) and obj["type"] == "trusted")
    for policy in ({"excluded_categories": ["person_name"]}, {"leak_guard_enabled": False}):
        assert_model_safe(payload, scope, vault, config=PIIConfig.model_validate({"detector": policy}))
    with pytest.raises(PIILeakError):
        assert_model_safe(payload, scope, vault)


def test_known_only_masking_respects_exact_forms_exemptions_and_scope(vault, scope):
    from traciora_pii import PIIVirtualizer

    exemptions = {"Rowan Hill"}
    masker = PIIVirtualizer(vault, excluded_categories=[], exempt_values=lambda: exemptions)
    short = vault.get_or_create_token(scope, "[PERSON_NAME]", "Rowan")
    long = vault.get_or_create_token(scope, "[PERSON_NAME]", "Rowan Fair")
    vault.add_form(scope, long, "R. Fair")
    vault.get_or_create_token(scope, "[SECRET]", short.split(":")[1])
    vault.get_or_create_token(scope, "[SECRET]", "Sam")
    before = vault.known_values(scope)
    raw = f"Rowan, Rowan Fair, Rowan Hill, Rowanette, R. Fair, rowan, Sam, {short}, new@example.test"
    masked = masker.mask_known_text(scope, raw)
    assert masked == f"{short}, {long}, Rowan Hill, Rowanette, {long}, rowan, Sam, {short}, new@example.test"
    assert masker.mask_known_text(scope, masked) == masked
    vault.open_session("other")
    assert masker.mask_known_text("other", raw) == raw
    assert vault.known_values(scope) is before
    exemptions.clear()
    assert masker.mask_known_text(scope, "Rowan Hill") == f"{short} Hill"
