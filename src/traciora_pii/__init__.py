"""Public API for traciora_pii."""

from ._detector_common import NameWord, TypedName, name_forms, same_name, typed_name
from .pii import PIIDetector, PIIFinding, detect_pii, redact_pii_text, scrub
from .pii_leak_guard import PIILeakError, assert_model_safe
from .pii_tool_broker import make_pii_brokered_tool
from .pii_vault import PIIVaultStore, REF_TOKEN_PATTERN
from .vault_rotation import reencrypt_vault
from .pii_virtualizer import PIIVirtualizer, StreamingRefRehydrator, TokenShape

__all__ = [
    "traciora_config",
    "get_shared_second_pass",
    "prepare_second_pass",
    "scrub",
    "PIIDetector",
    "PIIFinding",
    "detect_pii",
    "redact_pii_text",
    "PIILeakError",
    "assert_model_safe",
    "make_pii_brokered_tool",
    "PIIVaultStore",
    "reencrypt_vault",
    "REF_TOKEN_PATTERN",
    "PIIVirtualizer",
    "StreamingRefRehydrator",
    "TokenShape",
    "NameWord",
    "name_forms",
    "same_name",
    "TypedName",
    "typed_name",
]

from .runtime import traciora_config, get_shared_second_pass, prepare_second_pass
