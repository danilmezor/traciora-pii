"""SQLite-backed encrypted PII token vault.

Maps deterministic reference tokens to Fernet-encrypted raw PII values,
scoped per session. Tokens are stable within a session (same normalized
value always yields the same ref token) but different across sessions.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

from cryptography.fernet import Fernet, InvalidToken

import logging

logger = logging.getLogger(__name__)

# Placeholder -> ref-token prefix and the regex that matches emitted ref
# tokens are both derived from the union of all built-in regex policies,
# so the vault recognizes every category any locale's detector layer can
# produce. Single-policy runtimes still work — they just see a slightly
# broader regex than strictly necessary.
from .policies.loader import (
    build_partial_ref_token_pattern,
    build_placeholder_to_prefix,
    build_ref_token_pattern,
    load_multi_regex_policy,
)

_DEFAULT_REGEX_POLICY = load_multi_regex_policy(["en", "de", "ru"])
_PLACEHOLDER_TO_PREFIX: dict[str, str] = build_placeholder_to_prefix(_DEFAULT_REGEX_POLICY)
BARE_ID_PATTERN = re.compile(r"[a-z]{2}_[a-f0-9]{8}")


def id_letters(category: str) -> str:
    """The two letters a token's id starts with for ``category`` (``person_name`` -> ``pe``)."""
    return re.sub(r"[^a-z]", "", category.lower())[:2].ljust(2, "x")


# The letters and the ``<category>_ref:`` heads the vault writes: what tells a token's
# shape from an ordinary code such as ``po_12345678`` or ``booking_ref:`` (``token_shapes``).
ID_LETTERS: frozenset[str] = frozenset(id_letters(c) for c in _PLACEHOLDER_TO_PREFIX.values())
REF_HEADS: frozenset[str] = frozenset(f"{c}_ref:" for c in _PLACEHOLDER_TO_PREFIX.values())
REF_TOKEN_PATTERN = build_ref_token_pattern(_DEFAULT_REGEX_POLICY)
PARTIAL_REF_TOKEN_PATTERN = build_partial_ref_token_pattern(_DEFAULT_REGEX_POLICY)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS session_context (
    session_scope_key TEXT PRIMARY KEY,
    session_nonce     TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    last_accessed_at  TEXT NOT NULL,
    status            TEXT NOT NULL CHECK(status IN ('active','closed','expired'))
);

CREATE TABLE IF NOT EXISTS token_map (
    session_scope_key TEXT NOT NULL,
    ref_token         TEXT NOT NULL,
    pii_type          TEXT NOT NULL,
    normalized_hash   TEXT NOT NULL,
    value_ciphertext  BLOB NOT NULL,
    value_preview     TEXT NOT NULL,
    first_seen_at     TEXT NOT NULL,
    last_seen_at      TEXT NOT NULL,
    source            TEXT NOT NULL,
    PRIMARY KEY (session_scope_key, ref_token),
    UNIQUE (session_scope_key, pii_type, normalized_hash),
    FOREIGN KEY (session_scope_key) REFERENCES session_context(session_scope_key)
);

-- Every other form a token was given (a name typed in another case or order).
-- token_map holds the form the token shows; the known-value pass reads both.
CREATE TABLE IF NOT EXISTS token_form (
    session_scope_key TEXT NOT NULL,
    ref_token         TEXT NOT NULL,
    form_hash         TEXT NOT NULL,
    value_ciphertext  BLOB NOT NULL,
    first_seen_at     TEXT NOT NULL,
    UNIQUE (session_scope_key, ref_token, form_hash),
    FOREIGN KEY (session_scope_key, ref_token) REFERENCES token_map(session_scope_key, ref_token)
);
"""


# A person's token of its own made by the known-value pass for a window several
# known people fit, or one the plain-nominative rule refuses. It is never a
# record, so the source stays on it whatever later sightings say.
FRESH_NAME_SOURCE = "anonymize-known-fresh"
_KEEP_FRESH_SOURCE = "CASE WHEN source = ? THEN source ELSE ? END"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_preview(raw_value: str, pii_type: str) -> str:
    """Create a short, safe audit preview of a PII value."""
    if not raw_value:
        return ""
    v = raw_value.strip()
    if len(v) <= 4:
        return v[0] + "***"
    return v[:3] + "***" + v[-2:]


# Characters that do not change a value's identity: two values that differ
# only by these (and by case) share one token. The known-value pass in the
# virtualizer builds its matchers from the same class.
NORMALIZE_SEPARATORS = r"[\s\-\(\)]"
_SEPARATORS_RE = re.compile(NORMALIZE_SEPARATORS + "+")


def _normalize_value(raw_value: str) -> str:
    """Normalize a PII value for deterministic hashing (strip whitespace, dashes, parens)."""
    return _SEPARATORS_RE.sub("", raw_value.strip()).lower()


_PHONE_SHAPE_RE = re.compile(r"\+?[\d\s().\-]+")


def _phone_digits_key(raw_value: str) -> str | None:
    """A Russian number's identity: its 11 digits starting with 7, whatever the format.

    «8 912 345-67-89», «+7 (912) 345-67-89» and «9123456789» share one key. Only
    a value of digits, spaces and ``+ ( ) - .`` qualifies; a leading 8 reads as 7
    only without a ``+`` (+81 and +82 are other countries). Anything else, a
    number with an extension or two numbers in one finding, has no digit key.
    """
    value = raw_value.strip()
    if not _PHONE_SHAPE_RE.fullmatch(value):
        return None
    digits = re.sub(r"\D", "", value)
    if value.startswith("+"):
        return digits if len(digits) == 11 and digits[0] == "7" else None
    if len(digits) == 11 and digits[0] in "78":
        return "7" + digits[1:]
    if len(digits) == 10:
        return "7" + digits
    return None


class _SessionAnchor:
    """Stands for one cached run of a session's known values.

    The vault keeps the same anchor while it only appends rows to a session's
    cache, and makes a new one when it reloads or drops the session. A caller
    keys data that grows with the session (the virtualizer's name index) on it
    weakly, so the data dies with the cache entry.
    """

    __slots__ = ("__weakref__",)


class KnownValue(NamedTuple):
    """One value a session has tokenized: its token, placeholder and raw value."""

    ref_token: str
    pii_type: str
    raw_value: str


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class KnownValues:
    """A session's tokenized values, oldest first.

    The vault returns the same object until the session gains a token, so a
    caller can key derived data (such as a compiled matcher) on the object
    weakly: it is dropped with the vault's cache entry.
    """

    version: tuple[int, ...]
    values: tuple[KnownValue, ...]
    anchor: _SessionAnchor | None = None


_NO_KNOWN_VALUES = KnownValues((0, 0, 0, 0), ())


class PIIVaultStore:
    """Session-scoped encrypted PII token vault backed by SQLite."""

    def __init__(self, db_path: str | Path, encryption_key: str | bytes):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # Re-entrant so the thread that holds a batch can call the token
        # methods; other threads wait until the batch commits or rolls back.
        self._lock = threading.RLock()
        self._batch_depth = 0
        # Decrypted values per active session, so the known-value pass does not
        # decrypt the whole session on every call. Least recently used first.
        self._known: OrderedDict[str, KnownValues] = OrderedDict()

        if isinstance(encryption_key, str):
            encryption_key = encryption_key.encode() if encryption_key else Fernet.generate_key()
        self._fernet = Fernet(encryption_key)

        # SQLite can reject competing WAL switches immediately even with a
        # busy handler. Apply one deadline to the whole idempotent bootstrap.
        conn = sqlite3.connect(str(self._db_path), timeout=0, check_same_thread=False)
        try:
            deadline = time.monotonic() + 5
            while True:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA foreign_keys=ON")
                    conn.executescript(_SCHEMA_SQL)
                    break
                except sqlite3.OperationalError as exc:
                    code = exc.sqlite_errorcode & 0xff  # extended codes share their primary byte
                    if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
            conn.execute("PRAGMA busy_timeout=5000")  # restore sqlite3.connect's default for normal use
        except BaseException:
            conn.close()
            raise
        self._conn = conn

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Hold the vault for one transaction: commit once on exit, roll back on error.

        Every write made inside the block by this thread defers its commit, so a
        text with hundreds of values pays one commit, and a failure part-way leaves
        none of the block's tokens behind.
        """
        with self._lock:
            self._batch_depth += 1
            try:
                yield
            except BaseException:
                self._batch_depth -= 1
                if self._batch_depth == 0:
                    self._conn.rollback()
                    # A rolled-back row may have been cached, and its rowid
                    # can be reused by the next insert.
                    self._known.clear()
                raise
            self._batch_depth -= 1
            self._commit()

    def _commit(self) -> None:
        if self._batch_depth == 0:
            self._conn.commit()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def open_session(self, session_scope_key: str) -> str:
        """Open or resume a vault session. Returns the session nonce."""
        with self._lock:
            now = _now_iso()
            row = self._conn.execute(
                "SELECT session_nonce, status FROM session_context WHERE session_scope_key = ?",
                (session_scope_key,),
            ).fetchone()

            if row is not None:
                nonce, status = row
                if status == "active":
                    self._conn.execute(
                        "UPDATE session_context SET last_accessed_at = ? WHERE session_scope_key = ?",
                        (now, session_scope_key),
                    )
                    self._commit()
                    return nonce

            nonce = secrets.token_hex(16)
            self._conn.execute(
                "INSERT OR REPLACE INTO session_context "
                "(session_scope_key, session_nonce, created_at, last_accessed_at, status) "
                "VALUES (?, ?, ?, ?, 'active')",
                (session_scope_key, nonce, now, now),
            )
            self._commit()
            logger.debug("PII vault session opened: scope=%s", session_scope_key)
            return nonce

    def close_session(self, session_scope_key: str) -> None:
        """Mark session as closed. Tokens remain for audit but cannot be resolved."""
        with self._lock:
            self._conn.execute(
                "UPDATE session_context SET status = 'closed', last_accessed_at = ? "
                "WHERE session_scope_key = ?",
                (_now_iso(), session_scope_key),
            )
            self._commit()
            self._known.pop(session_scope_key, None)
            logger.debug("PII vault session closed: scope=%s", session_scope_key)

    def touch_session(self, session_scope_key: str) -> None:
        """Extend session TTL by updating last_accessed_at."""
        with self._lock:
            self._conn.execute(
                "UPDATE session_context SET last_accessed_at = ? "
                "WHERE session_scope_key = ? AND status = 'active'",
                (_now_iso(), session_scope_key),
            )
            self._commit()

    # ------------------------------------------------------------------
    # Token CRUD
    # ------------------------------------------------------------------

    def get_or_create_token(
        self,
        session_scope_key: str,
        pii_type: str,
        raw_value: str,
        source: str = "user_input",
        *,
        normalization_key: str | None = None,
    ) -> str:
        """Return a deterministic ref token for (session, pii_type, normalized_value).

        ``raw_value`` is what gets stored in the encrypted ciphertext — i.e.
        what a later ``resolve_token`` returns. ``normalization_key``, when
        provided, is what derives ``normalized_hash``. This split matters for
        detectors that emit a canonical form distinct from the surface span,
        such as an address lemma; the virtualizer keys a person's name on its
        folded words and matches other forms with ``same_name``. A ``[PHONE]``
        is keyed on its digits first (see ``_phone_digits_key``). When
        ``normalization_key`` is ``None`` or empty the hash falls back to
        ``raw_value`` — preserving the original surface-based behavior for
        regex-layer findings whose surface is already stable across turns.

        If a token already exists for this session+type+key, return it
        (storage is not rewritten with the new surface — the first-seen
        surface remains the canonical rehydration value). Otherwise create
        a new token and encrypt ``raw_value``.
        """
        prefix = _PLACEHOLDER_TO_PREFIX.get(pii_type, pii_type.strip("[]").lower())
        key_seed = normalization_key.strip() if normalization_key else ""
        norm_hash = self._key_hash(session_scope_key, key_seed or raw_value)
        # A phone is one token in any format. A token made before the digit key
        # existed is found by today's key, so an open conversation keeps it.
        hashes = [norm_hash]
        if pii_type == "[PHONE]":
            digits = _phone_digits_key(raw_value)
            if digits is not None:
                norm_hash = self._key_hash(session_scope_key, digits)
                hashes.insert(0, norm_hash)

        now = _now_iso()

        with self._lock:
            # Check existing
            row = None
            for candidate in hashes:
                row = self._conn.execute(
                    "SELECT ref_token FROM token_map "
                    "WHERE session_scope_key = ? AND pii_type = ? AND normalized_hash = ?",
                    (session_scope_key, pii_type, candidate),
                ).fetchone()
                if row is not None:
                    break

            if row is not None:
                ref_token = row[0]
                if pii_type == "[PHONE]":
                    # Another format of a known number is kept as a form, so the
                    # known-value pass and the leak guard know it next time.
                    self._keep_other_format(session_scope_key, ref_token, raw_value, now)
                self._conn.execute(
                    "UPDATE token_map SET last_seen_at = ?, source = " + _KEEP_FRESH_SOURCE +
                    " WHERE session_scope_key = ? AND ref_token = ?",
                    (now, FRESH_NAME_SOURCE, source, session_scope_key, ref_token),
                )
                self._conn.execute(
                    "UPDATE session_context SET last_accessed_at = ? "
                    "WHERE session_scope_key = ? AND status = 'active'",
                    (now, session_scope_key),
                )
                self._commit()
                return ref_token

            # Generate new short id
            short_id = self._generate_short_id(prefix)
            ref_token = f"{prefix}_ref:{short_id}"

            ciphertext = self._fernet.encrypt(raw_value.encode("utf-8"))
            preview = _make_preview(raw_value, pii_type)

            self._conn.execute(
                "INSERT INTO token_map "
                "(session_scope_key, ref_token, pii_type, normalized_hash, "
                " value_ciphertext, value_preview, first_seen_at, last_seen_at, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (session_scope_key, ref_token, pii_type, norm_hash,
                 ciphertext, preview, now, now, source),
            )
            self._conn.execute(
                "UPDATE session_context SET last_accessed_at = ? "
                "WHERE session_scope_key = ? AND status = 'active'",
                (now, session_scope_key),
            )
            self._commit()
            logger.debug(
                "PII vault token created: type=%s preview=%s ref=%s",
                pii_type, preview, ref_token,
            )
            return ref_token

    @staticmethod
    def _key_hash(session_scope_key: str, key_seed: str) -> str:
        return hashlib.sha256(f"{session_scope_key}:{_normalize_value(key_seed)}".encode()).hexdigest()[:16]

    def token_source(self, session_scope_key: str, ref_token: str) -> str | None:
        """The source a token was last seen from; :data:`FRESH_NAME_SOURCE` stays once set."""
        with self._lock:
            row = self._conn.execute(
                "SELECT source FROM token_map WHERE session_scope_key = ? AND ref_token = ?",
                (session_scope_key, ref_token),
            ).fetchone()
        return row[0] if row is not None else None

    def find_token(self, session_scope_key: str, pii_type: str, normalization_key: str) -> str | None:
        """The token stored under *normalization_key*, or None; nothing is created."""
        norm_hash = self._key_hash(session_scope_key, normalization_key.strip())
        with self._lock:
            row = self._conn.execute(
                "SELECT ref_token FROM token_map "
                "WHERE session_scope_key = ? AND pii_type = ? AND normalized_hash = ?",
                (session_scope_key, pii_type, norm_hash),
            ).fetchone()
        return row[0] if row is not None else None

    def add_form(self, session_scope_key: str, ref_token: str, raw_value: str, *,
                 show: bool = False, source: str = "anonymize") -> None:
        """Record another form of an existing token's value; with *show*, the token shows it.

        Every form stays: ``known_values`` returns each one under the token, so
        the known-value pass catches any form already seen. ``resolve_token``
        returns the shown form. When the shown form changes, the one it replaces
        is kept as a form too.
        """
        now = _now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT value_ciphertext FROM token_map WHERE session_scope_key = ? AND ref_token = ?",
                (session_scope_key, ref_token),
            ).fetchone()
            if row is None:
                raise KeyError(f"no token {ref_token} in this session")
            forms = [raw_value]
            if show:
                try:
                    forms.insert(0, self._fernet.decrypt(row[0]).decode("utf-8"))
                except InvalidToken:
                    logger.warning("PII vault decryption failed for ref=%s", ref_token)
            for form in forms:
                self._insert_form(session_scope_key, ref_token, form, now)
            update = "UPDATE token_map SET last_seen_at = ?, source = " + _KEEP_FRESH_SOURCE
            params: list = [now, FRESH_NAME_SOURCE, source]
            if show:
                update += ", value_ciphertext = ?, value_preview = ?"
                params += [self._fernet.encrypt(raw_value.encode("utf-8")), _make_preview(raw_value, "")]
            self._conn.execute(update + " WHERE session_scope_key = ? AND ref_token = ?",
                               (*params, session_scope_key, ref_token))
            self._conn.execute(
                "UPDATE session_context SET last_accessed_at = ? "
                "WHERE session_scope_key = ? AND status = 'active'",
                (now, session_scope_key),
            )
            self._commit()
            # The shown value changed in place, but the cache stays right: both the
            # old and the new value are rows of token_form, so this session's
            # known values are the same strings either way.

    def _keep_other_format(self, session_scope_key: str, ref_token: str, raw_value: str, now: str) -> None:
        shown = self._conn.execute(
            "SELECT value_ciphertext FROM token_map WHERE session_scope_key = ? AND ref_token = ?",
            (session_scope_key, ref_token),
        ).fetchone()
        try:
            if shown is not None and self._fernet.decrypt(shown[0]).decode("utf-8") == raw_value:
                return
        except InvalidToken:
            logger.warning("PII vault decryption failed for ref=%s", ref_token)
        self._insert_form(session_scope_key, ref_token, raw_value, now)

    def _insert_form(self, session_scope_key: str, ref_token: str, form: str, now: str) -> None:
        """Keep *form* under *ref_token*, once. Hashed as written: «ИВАНОВ ИВАН» and
        «иванов иван» are two forms, each caught as written by the known-value pass."""
        form_hash = hashlib.sha256(f"{session_scope_key}:{ref_token}\0{form}".encode()).hexdigest()[:16]
        self._conn.execute(
            "INSERT OR IGNORE INTO token_form "
            "(session_scope_key, ref_token, form_hash, value_ciphertext, first_seen_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_scope_key, ref_token, form_hash, self._fernet.encrypt(form.encode("utf-8")), now),
        )

    def resolve_token(self, session_scope_key: str, ref_token: str) -> str | None:
        """Resolve a ref token to its raw value. Returns None if not found or session inactive."""
        # Different categories can share a short prefix (person_name and
        # personal_id both use pe). Only a unique active-session match resolves.
        bare = BARE_ID_PATTERN.fullmatch(ref_token)
        comparison = "GLOB ?" if bare else "= ?"
        lookup = "*_ref:" + ref_token if bare else ref_token
        with self._lock:
            rows = self._conn.execute(
                "SELECT tm.value_ciphertext FROM token_map tm "
                "JOIN session_context sc ON tm.session_scope_key = sc.session_scope_key "
                f"WHERE tm.session_scope_key = ? AND tm.ref_token {comparison} "
                "AND sc.status = 'active' LIMIT 2",
                (session_scope_key, lookup),
            ).fetchall()
            if len(rows) != 1:
                return None

            self._conn.execute(
                "UPDATE session_context SET last_accessed_at = ? "
                "WHERE session_scope_key = ? AND status = 'active'",
                (_now_iso(), session_scope_key),
            )
            self._commit()
            ciphertext = rows[0][0]

        try:
            return self._fernet.decrypt(ciphertext).decode("utf-8")
        except InvalidToken:
            logger.warning("PII vault decryption failed for ref=%s", ref_token)
            return None

    def session_tokens(self, session_scope_key: str) -> list[str]:
        """Every token an active session issued, oldest first. Nothing is decrypted.

        Ids are random per session, so this is what tells an id this session issued
        from the same characters written anywhere else.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT tm.ref_token FROM token_map tm "
                "JOIN session_context sc ON tm.session_scope_key = sc.session_scope_key "
                "WHERE tm.session_scope_key = ? AND sc.status = 'active' ORDER BY tm.rowid",
                (session_scope_key,),
            ).fetchall()
        return [row[0] for row in rows]

    def resolve_all_tokens(self, session_scope_key: str) -> dict[str, str]:
        """Return all ref_token → raw_value mappings for an active session."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT tm.ref_token, tm.value_ciphertext FROM token_map tm "
                "JOIN session_context sc ON tm.session_scope_key = sc.session_scope_key "
                "WHERE tm.session_scope_key = ? AND sc.status = 'active'",
                (session_scope_key,),
            ).fetchall()

            self._conn.execute(
                "UPDATE session_context SET last_accessed_at = ? "
                "WHERE session_scope_key = ? AND status = 'active'",
                (_now_iso(), session_scope_key),
            )
            self._commit()

        result: dict[str, str] = {}
        for ref_token, ciphertext in rows:
            try:
                result[ref_token] = self._fernet.decrypt(ciphertext).decode("utf-8")
            except InvalidToken:
                logger.warning("PII vault decryption failed for ref=%s", ref_token)
        return result

    # Sessions whose decrypted values stay in memory at once.
    _KNOWN_CACHE_SESSIONS = 256

    def known_values(self, session_scope_key: str) -> KnownValues:
        """Return every value an active session has tokenized, oldest first.

        Every form a token was given is a value under that token. The decrypted
        values are cached per session. Each call costs one indexed query on the
        session's rows; only rows added since the last call are decrypted. A
        closed or expired session has no known values.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT sc.status, "
                "(SELECT COUNT(*) FROM token_map WHERE session_scope_key = sc.session_scope_key), "
                "(SELECT COALESCE(MAX(rowid), 0) FROM token_map WHERE session_scope_key = sc.session_scope_key), "
                "(SELECT COUNT(*) FROM token_form WHERE session_scope_key = sc.session_scope_key), "
                "(SELECT COALESCE(MAX(rowid), 0) FROM token_form WHERE session_scope_key = sc.session_scope_key) "
                "FROM session_context sc WHERE sc.session_scope_key = ?",
                (session_scope_key,),
            ).fetchone()
            status, count, max_rowid, form_count, max_form = row if row is not None else (None, 0, 0, 0, 0)
            if status != "active" or not count:
                self._known.pop(session_scope_key, None)
                return _NO_KNOWN_VALUES
            version = (count, max_rowid, form_count, max_form)
            cached = self._known.get(session_scope_key)
            if cached is not None and cached.version == version:
                self._known.move_to_end(session_scope_key)
                return cached

            # Rows are only ever added, so new rows sit above the cached max
            # rowids. Anything else (a rollback, an outside delete) reloads.
            tokens_query = (
                "SELECT ref_token, pii_type, value_ciphertext FROM token_map "
                "WHERE session_scope_key = ? AND rowid > ? ORDER BY rowid"
            )
            forms_query = (
                "SELECT f.ref_token, t.pii_type, f.value_ciphertext FROM token_form f "
                "JOIN token_map t ON t.session_scope_key = f.session_scope_key AND t.ref_token = f.ref_token "
                "WHERE f.session_scope_key = ? AND f.rowid > ? ORDER BY f.rowid"
            )
            values: list[KnownValue] = []
            rows = None
            anchor = None
            if cached is not None and cached.version[1] <= max_rowid and cached.version[3] <= max_form:
                new_tokens = self._conn.execute(tokens_query, (session_scope_key, cached.version[1])).fetchall()
                new_forms = self._conn.execute(forms_query, (session_scope_key, cached.version[3])).fetchall()
                if (cached.version[0] + len(new_tokens) == count
                        and cached.version[2] + len(new_forms) == form_count):
                    values = list(cached.values)
                    rows = new_tokens + new_forms
                    anchor = cached.anchor
            if rows is None:
                rows = (self._conn.execute(tokens_query, (session_scope_key, 0)).fetchall()
                        + self._conn.execute(forms_query, (session_scope_key, 0)).fetchall())
            for ref_token, pii_type, ciphertext in rows:
                try:
                    raw = self._fernet.decrypt(ciphertext).decode("utf-8")
                except InvalidToken:
                    logger.warning("PII vault decryption failed for ref=%s", ref_token)
                    continue
                values.append(KnownValue(ref_token, pii_type, raw))
            known = KnownValues(version, tuple(values), anchor or _SessionAnchor())
            self._known[session_scope_key] = known
            self._known.move_to_end(session_scope_key)
            while len(self._known) > self._KNOWN_CACHE_SESSIONS:
                self._known.popitem(last=False)
            return known

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def cleanup_expired(self, ttl_hours: int = 24) -> int:
        """Expire sessions older than ttl_hours and return count of expired sessions."""
        with self._lock:
            cutoff = (datetime.now(timezone.utc) - timedelta(hours=ttl_hours)).isoformat()
            cursor = self._conn.execute(
                "UPDATE session_context SET status = 'expired' "
                "WHERE status = 'active' AND last_accessed_at < ?",
                (cutoff,),
            )
            count = cursor.rowcount
            self._commit()
            if count:
                self._known.clear()
        if count:
            logger.info("PII vault expired %d sessions (ttl=%dh)", count, ttl_hours)
        return count

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_short_id(self, prefix: str) -> str:
        """Generate a short unique id: 2 letter chars from prefix + 8 hex chars."""
        prefix_letters = id_letters(prefix)
        hex_part = secrets.token_hex(4)
        return f"{prefix_letters}_{hex_part}"

    def close(self) -> None:
        """Close the underlying database connection."""
        with self._lock:
            self._known.clear()
            try:
                self._conn.close()
            except sqlite3.Error as exc:
                logger.warning("PIIVaultStore close failed: %s", exc)
