"""Opt-in number labels belong to a single configured policy."""
from contextlib import closing

import pytest
from cryptography.fernet import Fernet
from pydantic import ValidationError

from traciora_pii import PIIVaultStore, PIIVirtualizer, detect_pii
from traciora_pii.config import PIIConfig, reset_config
from traciora_pii.pii import reset_default_detectors_cache


def policy(*words):
    config = PIIConfig.model_validate({"detector": {"regex_policies": ["ru", "en", "de"]}})
    return config.with_overrides({"detector": {"number_context_words": words}}) if words else config


@pytest.mark.parametrize("value,kind", [("9123405678", "[PHONE]"), ("4111111111111111", "[CARD]")])
def test_custom_number_words_are_limited_to_one_configuration(value, kind):
    base, extra = policy(), policy("Docket", "docket", "лот")
    assert extra.detector.number_context_words == ["docket", "лот"]
    for text in [f"DOCKET: {value}", f"лот {value}"]:
        assert [f.placeholder for f in detect_pii(text, config=base)] == [kind]
        assert detect_pii(text, config=extra) == []
        assert [f.placeholder for f in detect_pii(text, config=base)] == [kind]
    assert detect_pii(f"Order {value}", config=extra) == []


def test_context_does_not_override_real_phone_or_card_labels():
    cfg = policy("docket", "phone", "card", "call")
    for label in ("phone", "call", "docket phone", "docket 19, Morgan", "docketing", "mydocket"):
        assert any(f.placeholder == "[PHONE]" for f in detect_pii(f"{label} 9123405678", config=cfg))
    assert any(f.placeholder == "[CARD]" for f in detect_pii("card 4111111111111111", config=cfg))
    assert any(f.placeholder == "[PHONE]" for f in detect_pii("9123405678", context="docket_phone", config=cfg))
    assert detect_pii("9123405678", context="docket_code", config=cfg) == []


@pytest.mark.parametrize("word", ["", "   ", "123", ".*", "phone$", "two words"])
def test_invalid_words_cannot_change_the_regular_expression(word):
    with pytest.raises(ValidationError, match="number_context_words"):
        policy(word)


def test_one_config_protects_a_real_phone_and_keeps_a_labeled_number_in_a_tool_result():
    with closing(PIIVaultStore(":memory:", Fernet.generate_key())) as vault:
        vault.open_session("chat")
        pii = PIIVirtualizer(vault, config=policy("docket"))
        safe = pii.anonymize_text("chat", "Docket 9123405678. Phone 9123456789.")
        assert "9123405678" in safe and "9123456789" not in safe and "phone_ref:" in safe


def test_yaml_words_apply_to_the_default_detector_only_until_the_config_changes(tmp_path, monkeypatch):
    path = tmp_path / "traciora.yaml"
    monkeypatch.setenv("TRACIORA_PII_CONFIG", str(path))
    try:
        for words, masked in [("[docket]", False), ("[]", True)]:
            path.write_text(f"detector:\n  regex_policy: ru\n  number_context_words: {words}\n")
            reset_config()
            reset_default_detectors_cache()
            assert bool(detect_pii("docket 9123405678")) is masked
    finally:
        reset_config()
        reset_default_detectors_cache()


def test_table_headers_and_distinct_tenant_policies():
    table = "| docket | batchref |\n|---|---|\n| 9123405678 | 9123456789 |"
    for word, visible in [("docket", "9123405678"), ("batchref", "9123456789")]:
        matches = detect_pii(table, config=policy(word))
        assert {table[f.start:f.end] for f in matches} == {"9123405678", "9123456789"} - {visible}
