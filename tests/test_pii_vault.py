"""Tests for PIIVaultStore: CRUD, deterministic tokens, cross-session isolation, TTL, encryption."""
from __future__ import annotations

import os
import tempfile

import pytest
from cryptography.fernet import Fernet

from traciora_pii.pii_vault import PIIVaultStore, REF_TOKEN_PATTERN


@pytest.fixture()
def vault(tmp_path):
    key = Fernet.generate_key().decode()
    db = tmp_path / "vault.db"
    v = PIIVaultStore(db_path=db, encryption_key=key)
    yield v
    v.close()


@pytest.fixture()
def session_key():
    return "manager:42:sess_abc123"


class TestSessionLifecycle:
    def test_open_session_returns_nonce(self, vault, session_key):
        nonce = vault.open_session(session_key)
        assert nonce and isinstance(nonce, str)

    def test_open_session_is_idempotent(self, vault, session_key):
        n1 = vault.open_session(session_key)
        n2 = vault.open_session(session_key)
        assert n1 == n2

    def test_close_and_reopen_gives_new_nonce(self, vault, session_key):
        n1 = vault.open_session(session_key)
        vault.close_session(session_key)
        n2 = vault.open_session(session_key)
        assert n2 != n1

    def test_resolve_fails_on_closed_session(self, vault, session_key):
        vault.open_session(session_key)
        ref = vault.get_or_create_token(session_key, "[PHONE]", "+79128565950")
        vault.close_session(session_key)
        assert vault.resolve_token(session_key, ref) is None


class TestDeterministicTokens:
    def test_same_value_same_session_returns_same_token(self, vault, session_key):
        vault.open_session(session_key)
        t1 = vault.get_or_create_token(session_key, "[PHONE]", "+79128565950")
        t2 = vault.get_or_create_token(session_key, "[PHONE]", "+79128565950")
        assert t1 == t2

    def test_same_value_normalized_variants(self, vault, session_key):
        vault.open_session(session_key)
        t1 = vault.get_or_create_token(session_key, "[PHONE]", "+7 (912) 856-59-50")
        t2 = vault.get_or_create_token(session_key, "[PHONE]", "+79128565950")
        assert t1 == t2

    @pytest.mark.parametrize("typed", [
        "8 912 345-67-89", "+7 (912) 345-67-89", "9123456789", "89123456789", "+79123456789", "8.912.345.67.89",
    ])
    def test_a_russian_number_in_any_format_is_one_token(self, vault, session_key, typed):
        vault.open_session(session_key)
        record = vault.get_or_create_token(session_key, "[PHONE]", "+7 (912) 345-67-89")
        assert vault.get_or_create_token(session_key, "[PHONE]", typed) == record
        # A second-pass finding carries a lemma; the number is still keyed on its digits.
        assert vault.get_or_create_token(session_key, "[PHONE]", typed, normalization_key=typed.lower()) == record
        assert vault.resolve_token(session_key, record) == "+7 (912) 345-67-89"

    def test_a_number_stored_under_the_old_key_is_reused(self, vault, session_key):
        # Before the digit key a phone was keyed on its normalized text alone.
        vault.open_session(session_key)
        raw = "8 (912) 345-67-89"
        vault._conn.execute(
            "INSERT INTO token_map (session_scope_key, ref_token, pii_type, normalized_hash, value_ciphertext, "
            "value_preview, first_seen_at, last_seen_at, source) VALUES (?, ?, ?, ?, ?, ?, '', '', 'test')",
            (session_key, "phone_ref:ph_0000beef", "[PHONE]", vault._key_hash(session_key, raw),
             vault._fernet.encrypt(raw.encode()), "8 (***89"),
        )
        vault._conn.commit()
        assert vault.get_or_create_token(session_key, "[PHONE]", raw) == "phone_ref:ph_0000beef"

    def test_two_numbers_stay_two_tokens(self, vault, session_key):
        vault.open_session(session_key)
        assert (vault.get_or_create_token(session_key, "[PHONE]", "8 912 345-67-89")
                != vault.get_or_create_token(session_key, "[PHONE]", "8 912 345-67-80"))

    @pytest.mark.parametrize(("value", "same_as_today"), [
        ("+7 912 345-67-89 доб. 12", "+7 912 345 67 89 доб. 12"),
        ("+7 912 345-67-89, 8 912 345-67-80", "+7 (912) 345-67-89, 8 (912) 345-67-80"),
        ("+81 3 1234 5678", "+81 3-1234-5678"),
    ])
    def test_other_numbers_keep_todays_key(self, vault, session_key, value, same_as_today):
        from traciora_pii.pii_vault import _phone_digits_key

        assert _phone_digits_key(value) is None
        vault.open_session(session_key)
        token = vault.get_or_create_token(session_key, "[PHONE]", value)
        assert vault.get_or_create_token(session_key, "[PHONE]", same_as_today) == token
        # +81 is Japan: never the Russian number its digits would read as after an 8.
        assert vault.get_or_create_token(session_key, "[PHONE]", "8 (131) 234-56-78") != token

    def test_different_values_give_different_tokens(self, vault, session_key):
        vault.open_session(session_key)
        t1 = vault.get_or_create_token(session_key, "[PHONE]", "+79128565950")
        t2 = vault.get_or_create_token(session_key, "[PHONE]", "+79031234567")
        assert t1 != t2

    def test_different_pii_types_give_different_tokens(self, vault, session_key):
        vault.open_session(session_key)
        t1 = vault.get_or_create_token(session_key, "[PHONE]", "value")
        t2 = vault.get_or_create_token(session_key, "[EMAIL]", "value")
        assert t1 != t2

    def test_token_format_matches_pattern(self, vault, session_key):
        vault.open_session(session_key)
        ref = vault.get_or_create_token(session_key, "[PHONE]", "+79128565950")
        assert REF_TOKEN_PATTERN.fullmatch(ref), f"Token {ref!r} does not match pattern"


class TestCrossSessionIsolation:
    def test_different_sessions_give_different_tokens(self, vault):
        k1, k2 = "customer:sess1", "customer:sess2"
        vault.open_session(k1)
        vault.open_session(k2)
        t1 = vault.get_or_create_token(k1, "[PHONE]", "+79128565950")
        t2 = vault.get_or_create_token(k2, "[PHONE]", "+79128565950")
        assert t1 != t2

    def test_resolve_in_wrong_session_returns_none(self, vault):
        k1, k2 = "customer:sess1", "customer:sess2"
        vault.open_session(k1)
        vault.open_session(k2)
        ref = vault.get_or_create_token(k1, "[PHONE]", "+79128565950")
        assert vault.resolve_token(k2, ref) is None


class TestEncryptionRoundtrip:
    def test_resolve_returns_original_value(self, vault, session_key):
        vault.open_session(session_key)
        raw = "+79128565950"
        ref = vault.get_or_create_token(session_key, "[PHONE]", raw)
        resolved = vault.resolve_token(session_key, ref)
        assert resolved == raw

    def test_resolve_all_tokens(self, vault, session_key):
        vault.open_session(session_key)
        vault.get_or_create_token(session_key, "[PHONE]", "+79128565950")
        vault.get_or_create_token(session_key, "[EMAIL]", "test@example.com")
        all_tokens = vault.resolve_all_tokens(session_key)
        assert len(all_tokens) == 2
        assert "+79128565950" in all_tokens.values()
        assert "test@example.com" in all_tokens.values()


class TestCleanup:
    def test_cleanup_expired_with_zero_ttl(self, vault, session_key):
        vault.open_session(session_key)
        vault.get_or_create_token(session_key, "[PHONE]", "+79128565950")
        count = vault.cleanup_expired(ttl_hours=0)
        assert count == 1

    def test_cleanup_does_not_expire_fresh(self, vault, session_key):
        vault.open_session(session_key)
        count = vault.cleanup_expired(ttl_hours=24)
        assert count == 0


class _CommitCounter:
    """Stands in for the sqlite3 connection and counts commits."""

    def __init__(self, conn):
        self._conn = conn
        self.commits = 0

    def commit(self):
        self.commits += 1
        self._conn.commit()

    def __getattr__(self, name):
        return getattr(self._conn, name)


class TestBatch:
    def test_batch_commits_once(self, vault, session_key):
        vault.open_session(session_key)
        counter = _CommitCounter(vault._conn)
        vault._conn = counter
        with vault.batch():
            for i in range(20):
                vault.get_or_create_token(session_key, "[EMAIL]", f"user{i}@example.com")
        assert counter.commits == 1

    def test_batch_rolls_back_on_error(self, vault, session_key):
        vault.open_session(session_key)
        refs = []
        with pytest.raises(RuntimeError, match="mid-batch"):
            with vault.batch():
                refs.append(vault.get_or_create_token(session_key, "[EMAIL]", "a@example.com"))
                refs.append(vault.get_or_create_token(session_key, "[EMAIL]", "b@example.com"))
                raise RuntimeError("mid-batch")
        assert len(refs) == 2
        assert all(vault.resolve_token(session_key, ref) is None for ref in refs)
        assert vault.resolve_all_tokens(session_key) == {}

    def test_outside_batch_each_token_commits(self, vault, session_key):
        vault.open_session(session_key)
        counter = _CommitCounter(vault._conn)
        vault._conn = counter
        vault.get_or_create_token(session_key, "[EMAIL]", "a@example.com")
        vault.get_or_create_token(session_key, "[EMAIL]", "b@example.com")
        assert counter.commits == 2


def _open_shared_vault(path, key, barrier, index):
    barrier.wait(timeout=20)
    vault = PIIVaultStore(path, key)
    try:
        scope = f"worker-{index}"
        vault.open_session(scope)
        vault.get_or_create_token(scope, "[EMAIL]", f"{scope}@example.org")
    finally:
        vault.close()


def test_concurrent_processes_can_open_and_write_a_new_vault(tmp_path):
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    path, key = tmp_path / "fresh.db", Fernet.generate_key()
    barrier = ctx.Barrier(6)
    children = [ctx.Process(target=_open_shared_vault, args=(path, key, barrier, i)) for i in range(6)]
    for child in children:
        child.start()
    try:
        for child in children:
            child.join(25)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join()
            child.close()
    vault = PIIVaultStore(path, key)
    try:
        for index in range(6):
            scope = f"worker-{index}"
            assert list(vault.resolve_all_tokens(scope).values()) == [f"{scope}@example.org"]
    finally:
        vault.close()


def test_a_read_lock_during_first_wal_switch_is_retried(tmp_path, monkeypatch):
    import sqlite3
    from traciora_pii import pii_vault

    path = tmp_path / "vault.db"
    reader = sqlite3.connect(path)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM sqlite_schema").fetchall()
    waits = []

    def release_reader(delay):
        waits.append(delay)
        reader.rollback()

    monkeypatch.setattr(pii_vault.time, "sleep", release_reader)
    try:
        vault = PIIVaultStore(path, Fernet.generate_key())
        vault.close()
        assert waits
    finally:
        reader.close()
    from contextlib import closing
    with closing(sqlite3.connect(path)) as reopened:
        assert reopened.execute("PRAGMA journal_mode").fetchone() == ("wal",)
