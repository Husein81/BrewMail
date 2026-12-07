"""Conversation state that survives restarts: one row per (user, thread), with a TTL.

SQLite for dev. Prod swaps this class for Postgres/Redis behind the same three calls
(acquire / save / release); nothing else in the app touches the database.

Keyed by (user_email, thread_id): another user who guesses a thread id gets an empty
conversation, never the original. The "pending cancellation" flag is stored with the
session, so a restart between "cancel my subscription" and "yes" keeps it.
"""
import json
import logging
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from google.genai import types

from brewmail.config import DB_PATH, SESSION_LEASE_S, SESSION_TTL_S
from brewmail.repos import User

log = logging.getLogger(__name__)


@dataclass
class Session:
    """Per-conversation state. Lives in code, never in the model's context."""
    thread_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    contents: list = field(default_factory=list)
    pending_cancellation: bool = False
    pending_since: float = 0.0   # when the flag was armed (epoch s); 0 means unknown -> treated as expired

    def arm(self, now: float) -> None:
        self.pending_cancellation = True
        self.pending_since = now

    def disarm(self) -> None:
        self.pending_cancellation = False
        self.pending_since = 0.0

    # -- JSON for storage. Gemini Content objects (thought signatures, function calls) round-trip.
    def to_json(self) -> str:
        contents = [types.Content.model_validate(c).model_dump(mode="json", exclude_none=True)
                    for c in self.contents]
        return json.dumps({"contents": contents, "pending_cancellation": self.pending_cancellation,
                           "pending_since": self.pending_since})

    @classmethod
    def from_json(cls, thread_id: str, raw: str) -> "Session":
        d = json.loads(raw)
        return cls(thread_id=thread_id,
                   contents=[types.Content.model_validate(c) for c in d["contents"]],
                   pending_cancellation=d["pending_cancellation"],
                   pending_since=d["pending_since"])


class SessionBusy(Exception):
    """Another request is already running a turn on this thread."""


def _connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)  # autocommit; we BEGIN explicitly
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _init_db(path: str) -> None:
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                user_email   TEXT NOT NULL,
                thread_id    TEXT NOT NULL,
                state        TEXT NOT NULL,
                updated_at   REAL NOT NULL,
                locked_until REAL NOT NULL DEFAULT 0,
                PRIMARY KEY (user_email, thread_id)
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                ts         REAL NOT NULL,
                user_email TEXT NOT NULL,
                thread_id  TEXT NOT NULL,
                action     TEXT NOT NULL,
                outcome    TEXT NOT NULL
            );
        """)


class SqliteSessionStore:
    def __init__(self, path: str = DB_PATH, ttl_s: float = SESSION_TTL_S,
                 lease_s: float = SESSION_LEASE_S, clock: Callable[[], float] = time.time):
        self.path, self.ttl_s, self.lease_s, self.clock = path, ttl_s, lease_s, clock
        _init_db(path)

    def acquire(self, user: User, thread_id: str) -> Session:
        """Load the thread (or start a fresh one) and lease it for one turn.
        Raises SessionBusy if another turn holds the lease. A crashed worker's lease
        frees itself after lease_s. A thread idle for longer than ttl_s starts over."""
        now = self.clock()
        with closing(_connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE")  # write lock: check-and-lease is atomic
            try:
                row = conn.execute(
                    "SELECT state, updated_at, locked_until FROM sessions WHERE user_email=? AND thread_id=?",
                    (user.email, thread_id)).fetchone()
                session = Session(thread_id=thread_id)
                if row is not None:
                    state, updated_at, locked_until = row
                    if locked_until > now:
                        raise SessionBusy(thread_id)
                    if now - updated_at <= self.ttl_s:
                        session = Session.from_json(thread_id, state)
                    else:
                        log.info("session expired for %s (idle %.0fs)", thread_id, now - updated_at)
                conn.execute(
                    "INSERT INTO sessions (user_email, thread_id, state, updated_at, locked_until) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(user_email, thread_id) DO UPDATE SET "
                    "state=excluded.state, updated_at=excluded.updated_at, locked_until=excluded.locked_until",
                    (user.email, thread_id, session.to_json(), now, now + self.lease_s))
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return session

    def save(self, user: User, session: Session) -> None:
        """Store the session and release the lease."""
        now = self.clock()
        with closing(_connect(self.path)) as conn:
            conn.execute(
                "UPDATE sessions SET state=?, updated_at=?, locked_until=0 WHERE user_email=? AND thread_id=?",
                (session.to_json(), now, user.email, session.thread_id))

    def release(self, user: User, thread_id: str) -> None:
        """Give the lease back without changing the stored state (the turn failed)."""
        with closing(_connect(self.path)) as conn:
            conn.execute("UPDATE sessions SET locked_until=0 WHERE user_email=? AND thread_id=?",
                         (user.email, thread_id))

    def purge_expired(self) -> int:
        """Delete threads idle past the TTL. Run from a periodic job."""
        cutoff = self.clock() - self.ttl_s
        with closing(_connect(self.path)) as conn:
            return conn.execute("DELETE FROM sessions WHERE updated_at < ? AND locked_until < ?",
                                (cutoff, self.clock())).rowcount


class SqliteAuditLog:
    """Append-only. The app never updates or deletes rows."""

    def __init__(self, path: str = DB_PATH, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        _init_db(path)

    def record(self, user: User, thread_id: str, action: str, outcome: str) -> None:
        with closing(_connect(self.path)) as conn:
            conn.execute(
                "INSERT INTO audit_log (ts, user_email, thread_id, action, outcome) VALUES (?, ?, ?, ?, ?)",
                (self.clock(), user.email, thread_id, action, outcome))

    def purge_older_than(self, days: float) -> int:
        """Retention job: the only thing that ever deletes audit rows."""
        with closing(_connect(self.path)) as conn:
            return conn.execute("DELETE FROM audit_log WHERE ts < ?", (self.clock() - days * 86400,)).rowcount

    def entries(self) -> list[dict]:
        with closing(_connect(self.path)) as conn:
            rows = conn.execute("SELECT ts, user_email, thread_id, action, outcome FROM audit_log ORDER BY id").fetchall()
        return [{"ts": r[0], "user": r[1], "thread_id": r[2], "action": r[3], "outcome": r[4]} for r in rows]
