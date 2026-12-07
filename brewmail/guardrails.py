"""Abuse protection at the front door: input hygiene, per-user rate limit, per-user and
global token budgets. Everything is stored in SQLite so limits survive restarts and are
shared by every worker on the same database (prod: same logic on Postgres/Redis).

admit() runs BEFORE a message reaches the agent; record_tokens() runs AFTER the turn.
"""
import logging
import sqlite3
import time
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from typing import Callable

from brewmail import messages
from brewmail.config import (
    ALARM_REPEAT_S, DB_PATH, GLOBAL_DAILY_TOKEN_ALARM, GLOBAL_DAILY_TOKEN_CAP, MAX_INPUT_CHARS,
    RATE_LIMIT_MESSAGES, RATE_LIMIT_WINDOW_S, USAGE_RETENTION_S, USER_DAILY_TOKEN_BUDGET,
)
from brewmail.repos import User
from brewmail.sessions import _connect, _init_db

log = logging.getLogger(__name__)
DAY_S = 24 * 3600


def sanitize(text: str) -> str:
    """Remove characters that carry no meaning for a customer but are used to hide or
    smuggle instructions: control characters (except newline and tab) and invisible
    'format' characters (zero-width, bidi overrides). Line endings become \\n."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    kept = [c for c in text if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf")]
    return "".join(kept).strip()


@dataclass
class Verdict:
    ok: bool
    text: str = ""      # cleaned message, when ok
    reply: str = ""     # fixed reply to show instead, when not ok
    reason: str = ""    # machine-readable: empty | too_long | rate_limited | user_budget | global_cap


def _default_alarm(total_tokens: int) -> None:
    log.critical("SPEND ALARM: %d tokens in the last 24h across all users (alarm at %d, hard cap %d)",
                 total_tokens, GLOBAL_DAILY_TOKEN_ALARM, GLOBAL_DAILY_TOKEN_CAP)


class Guardrails:
    def __init__(self, path: str = DB_PATH, clock: Callable[[], float] = time.time, *,
                 max_chars: int = MAX_INPUT_CHARS, rate_messages: int = RATE_LIMIT_MESSAGES,
                 rate_window_s: int = RATE_LIMIT_WINDOW_S, user_budget: int = USER_DAILY_TOKEN_BUDGET,
                 global_alarm: int = GLOBAL_DAILY_TOKEN_ALARM, global_cap: int = GLOBAL_DAILY_TOKEN_CAP,
                 on_alarm: Callable[[int], None] = _default_alarm):
        self.path, self.clock = path, clock
        self.max_chars, self.rate_messages, self.rate_window_s = max_chars, rate_messages, rate_window_s
        self.user_budget, self.global_alarm, self.global_cap = user_budget, global_alarm, global_cap
        self.on_alarm = on_alarm
        self._last_alarm = 0.0
        _init_db(path)
        with closing(_connect(path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS usage_events (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_email TEXT NOT NULL,
                    ts         REAL NOT NULL,
                    kind       TEXT NOT NULL,      -- 'msg' or 'tokens'
                    tokens     INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS usage_user_ts ON usage_events (user_email, ts);
            """)

    # -- before the turn ---------------------------------------------------------
    def admit(self, user: User, raw_text: str) -> Verdict:
        """Clean the message and decide whether this user may send it right now.
        An admitted message counts toward the rate limit; a refused one does not."""
        text = sanitize(raw_text)
        if not text:
            return Verdict(False, reply=messages.EMPTY_REPLY, reason="empty")
        if len(text) > self.max_chars:
            return Verdict(False, reply=messages.TOO_LONG_REPLY, reason="too_long")

        now = self.clock()
        with closing(_connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE")  # check-and-record must be atomic across workers
            try:
                verdict = self._decide(conn, user, now)
                if verdict is None:
                    conn.execute("INSERT INTO usage_events (user_email, ts, kind) VALUES (?, ?, 'msg')",
                                 (user.email, now))
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        if verdict is not None:
            log.warning("message refused (%s) for a user", verdict.reason)  # no email, no text
            return verdict
        return Verdict(True, text=text)

    def _decide(self, conn: sqlite3.Connection, user: User, now: float) -> Verdict | None:
        day_ago = now - DAY_S
        if self.global_cap and self._tokens(conn, None, day_ago) >= self.global_cap:
            return Verdict(False, reply=messages.UNAVAILABLE_REPLY, reason="global_cap")
        if self._tokens(conn, user.email, day_ago) >= self.user_budget:
            return Verdict(False, reply=messages.BUDGET_REPLY, reason="user_budget")
        sent = conn.execute(
            "SELECT COUNT(*) FROM usage_events WHERE user_email=? AND kind='msg' AND ts > ?",
            (user.email, now - self.rate_window_s)).fetchone()[0]
        if sent >= self.rate_messages:
            return Verdict(False, reply=messages.RATE_LIMIT_REPLY, reason="rate_limited")
        return None

    @staticmethod
    def _tokens(conn: sqlite3.Connection, email: str | None, since: float) -> int:
        if email is None:
            row = conn.execute("SELECT COALESCE(SUM(tokens), 0) FROM usage_events WHERE kind='tokens' AND ts > ?",
                               (since,)).fetchone()
        else:
            row = conn.execute("SELECT COALESCE(SUM(tokens), 0) FROM usage_events "
                               "WHERE user_email=? AND kind='tokens' AND ts > ?", (email, since)).fetchone()
        return row[0]

    # -- after the turn ----------------------------------------------------------
    def record_tokens(self, user: User, tokens: int) -> None:
        """Charge the turn's model tokens to the user; fire the global alarm if due."""
        if tokens <= 0:
            return
        now = self.clock()
        with closing(_connect(self.path)) as conn:
            conn.execute("INSERT INTO usage_events (user_email, ts, kind, tokens) VALUES (?, ?, 'tokens', ?)",
                         (user.email, now, tokens))
            total = self._tokens(conn, None, now - DAY_S)
        if self.global_alarm and total >= self.global_alarm and now - self._last_alarm >= ALARM_REPEAT_S:
            self._last_alarm = now
            self.on_alarm(total)

    # -- housekeeping (run from a periodic job) -----------------------------------
    def purge(self) -> int:
        """Drop usage rows older than the retention window (24 h of data is all the limits need)."""
        with closing(_connect(self.path)) as conn:
            return conn.execute("DELETE FROM usage_events WHERE ts < ?",
                                (self.clock() - USAGE_RETENTION_S,)).rowcount
