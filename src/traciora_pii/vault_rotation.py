"""Offline vault rotation. The original remains readable with its original key."""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptography.fernet import Fernet


def _rotate_rows(db: sqlite3.Connection, old: Fernet, new: Fernet) -> int:
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    if not {"session_context", "token_map"} <= tables:
        raise sqlite3.DatabaseError("Expected a PII token vault")
    count = 0
    for table in ("token_map", "token_form"):
        if table not in tables:  # Older vaults predate alternate forms.
            continue
        # Page by immutable rowid. A large vault never has to fit in memory.
        last = None
        while True:
            page = db.execute(
                f"SELECT rowid, value_ciphertext FROM {table} "
                + ("WHERE rowid > ? " if last is not None else "")
                + "ORDER BY rowid LIMIT 256", () if last is None else (last,),
            ).fetchall()
            if not page:
                break
            db.executemany(
                f"UPDATE {table} SET value_ciphertext = ? WHERE rowid = ?",
                ((new.encrypt(old.decrypt(value)), rowid) for rowid, value in page),
            )
            last = page[-1][0]
            count += len(page)
        # Verify stored bytes before publishing, including inactive sessions.
        for (ciphertext,) in db.execute(f"SELECT value_ciphertext FROM {table}"):
            new.decrypt(ciphertext)
    return count


def reencrypt_vault(source: str | Path, destination: str | Path, *,
                    source_key: str | bytes, target_key: str | bytes) -> int:
    """Copy a persistent vault under a new Fernet key, returning the number of encrypted rows.

    Stop writers before taking this snapshot. All session states, token identities and
    alternate forms are preserved. The destination must be new. InvalidToken means the
    source key could not read every value. No file is published on failure.
    """
    old, new = Fernet(source_key), Fernet(target_key)
    uri = Path(source).resolve(strict=True).as_uri() + "?mode=ro"
    target = Path(destination)
    for suffix in ("", "-wal", "-shm", "-journal"):
        if os.path.lexists(str(target) + suffix):
            raise FileExistsError(str(target) + suffix)

    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "vault.db"
        staged.touch(mode=0o600)
        with closing(sqlite3.connect(staged)) as db:
            # SQLite backup includes committed rows still in the write-ahead log.
            with closing(sqlite3.connect(uri, uri=True)) as original:
                original.backup(db)
            db.execute("PRAGMA journal_mode=DELETE")
            with db:
                count = _rotate_rows(db, old, new)
            db.execute("VACUUM")
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise sqlite3.DatabaseError("Vault copy failed its integrity check")
        # A same-filesystem link publishes the completed database atomically and
        # refuses a destination another writer created during the copy.
        os.link(staged, target)
    return count
