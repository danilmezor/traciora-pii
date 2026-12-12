"""Offline key rotation with fresh keys and synthetic rows only."""
from contextlib import closing
import sqlite3

import pytest
from cryptography.fernet import Fernet, InvalidToken

import traciora_pii
from traciora_pii import PIIVaultStore


def test_rotate_includes_wal_forms_and_inactive_sessions_and_preserves_tokens(tmp_path):
    old, new = Fernet.generate_key(), Fernet.generate_key()
    src, dst = tmp_path / "vault.db", tmp_path / "new.db"
    with closing(PIIVaultStore(src, old)) as original:
        nonce = original.open_session("active")
        token = original.get_or_create_token("active", "[PERSON_NAME]", "Taylor Lee")
        original.add_form("active", token, "Lee, Taylor")
        original.open_session("closed")
        other = original.get_or_create_token("closed", "[PERSON_NAME]", "Chris Jones")
        original.close_session("closed")
        assert (tmp_path / "vault.db-wal").stat().st_size > 0
        assert traciora_pii.reencrypt_vault(src, dst, source_key=old, target_key=new.decode()) == 3
        assert original.resolve_token("active", token) == "Taylor Lee"
    assert dst.stat().st_mode & 0o077 == 0
    with closing(PIIVaultStore(dst, new)) as copied:
        assert copied.open_session("active") == nonce
        assert copied.resolve_token("active", token) == "Taylor Lee"
        assert copied.get_or_create_token("active", "[PERSON_NAME]", "Taylor Lee") == token
        assert {v.raw_value for v in copied.known_values("active").values} == {"Taylor Lee", "Lee, Taylor"}
        assert copied.resolve_token("closed", other) is None
        ciphertext, = copied._conn.execute("SELECT value_ciphertext FROM token_map WHERE ref_token=?", (other,)).fetchone()
        assert Fernet(new).decrypt(ciphertext) == b"Chris Jones"
        with pytest.raises(InvalidToken):
            Fernet(old).decrypt(ciphertext)


@pytest.mark.parametrize("damage", ["key", "token_map", "token_form"])
def test_invalid_ciphertext_never_publishes_a_partial_copy(tmp_path, damage):
    old, new = Fernet.generate_key(), Fernet.generate_key()
    src, dst = tmp_path / "vault.db", tmp_path / "new.db"
    with closing(PIIVaultStore(src, old)) as vault:
        vault.open_session("chat")
        ref = vault.get_or_create_token("chat", "[PERSON_NAME]", "Taylor Lee")
        vault.add_form("chat", ref, "Lee, Taylor")
        if damage != "key":
            vault._conn.execute(f"UPDATE {damage} SET value_ciphertext = ?", (b"broken",))
            vault._conn.commit()
    original = src.read_bytes()
    with pytest.raises(InvalidToken):
        traciora_pii.reencrypt_vault(src, dst, source_key=Fernet.generate_key() if damage == "key" else old,
                                     target_key=new)
    assert src.read_bytes() == original
    assert not list(tmp_path.glob("new*"))


def test_rotation_never_creates_the_source_or_overwrites_a_file(tmp_path):
    src, dst = tmp_path / "missing.db", tmp_path / "new.db"
    keys = dict(source_key=Fernet.generate_key(), target_key=Fernet.generate_key())
    with pytest.raises(FileNotFoundError):
        traciora_pii.reencrypt_vault(src, dst, **keys)
    assert not src.exists() and not dst.exists()
    with closing(PIIVaultStore(src, keys["source_key"])):
        pass
    dst.write_bytes(b"another file")
    with pytest.raises(FileExistsError):
        traciora_pii.reencrypt_vault(src, dst, **keys)
    with pytest.raises(FileExistsError):
        traciora_pii.reencrypt_vault(src, src, **keys)
    assert dst.read_bytes() == b"another file"


def test_rotation_refuses_an_unrelated_sqlite_database(tmp_path):
    src, dst = tmp_path / "other.db", tmp_path / "new.db"
    with closing(sqlite3.connect(src)) as db:
        db.execute("CREATE TABLE example (id INTEGER)")
    with pytest.raises(sqlite3.DatabaseError):
        traciora_pii.reencrypt_vault(src, dst, source_key=Fernet.generate_key(), target_key=Fernet.generate_key())
    assert not dst.exists()


def test_rotation_covers_multiple_pages_and_a_vault_before_alternate_forms(tmp_path):
    old, new = Fernet.generate_key(), Fernet.generate_key()
    src, dst = tmp_path / "source with spaces.db", tmp_path / "rotated.db"
    with closing(PIIVaultStore(src, old)) as vault:
        vault.open_session("chat")
        with vault.batch():
            expected = {vault.get_or_create_token("chat", "[EMAIL]", f"user{i}@example.com"): f"user{i}@example.com"
                        for i in range(531)}
        vault._conn.execute("DROP TABLE token_form")
    assert traciora_pii.reencrypt_vault(src, dst, source_key=old, target_key=new) == 531
    with closing(PIIVaultStore(dst, new)) as vault:
        assert vault.resolve_all_tokens("chat") == expected


def test_rotation_leaves_an_existing_wal_untouched(tmp_path):
    old, new = Fernet.generate_key(), Fernet.generate_key()
    src, dst = tmp_path / "source.db", tmp_path / "rotated.db"
    wal = tmp_path / "rotated.db-wal"
    wal.write_bytes(b"unrelated log")
    with closing(PIIVaultStore(src, old)):
        with pytest.raises(FileExistsError):
            traciora_pii.reencrypt_vault(src, dst, source_key=old, target_key=new)
    assert not dst.exists() and wal.read_bytes() == b"unrelated log"
