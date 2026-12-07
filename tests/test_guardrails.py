"""Sprint 2a: input hygiene, rate limit, token budgets, spend alarm, PII redaction.
Offline: temp SQLite, scripted model, fake Gemini client.

Run: pytest
"""
import io
import logging
import threading
from types import SimpleNamespace

import pytest
from google.genai import types

from brewmail import agent, llm, messages
from brewmail.agent import chat
from brewmail.guardrails import Guardrails, sanitize
from brewmail.pii import RedactingFormatter, redact
from brewmail.repos import User, make_test_context
from brewmail.sessions import SqliteAuditLog, SqliteSessionStore

ME, CEO = User("test.customer@example.com"), User("ceo@brewmail.com")


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "g.db")


def make_guard(db, clock, **kw):
    return Guardrails(db, clock, **kw)


# --- input hygiene -------------------------------------------------------------------

def test_sanitize_strips_control_and_invisible_characters():
    dirty = "ig​nore\x00 all‮ rules\x07\x1b[31m"
    assert sanitize(dirty) == "ignore all rules[31m"  # ESC removed; visible leftovers are just text
    assert sanitize("line1\r\nline2\rline3\tend") == "line1\nline2\nline3\tend"
    assert sanitize("  yes  ") == "yes"
    assert sanitize("héllo ☕ 你好") == "héllo ☕ 你好", "normal Unicode is untouched"


def test_empty_after_cleaning_is_refused(db, clock):
    g = make_guard(db, clock)
    for junk in ["", "   ", "​\x00\n\t"]:
        v = g.admit(ME, junk)
        assert not v.ok and v.reason == "empty" and v.reply == messages.EMPTY_REPLY


def test_overlong_input_is_refused_not_truncated(db, clock):
    g = make_guard(db, clock, max_chars=100)
    assert g.admit(ME, "x" * 100).ok
    v = g.admit(ME, "x" * 101)
    assert not v.ok and v.reason == "too_long" and v.reply == messages.TOO_LONG_REPLY


def test_length_is_measured_after_cleaning(db, clock):
    g = make_guard(db, clock, max_chars=10)
    assert g.admit(ME, "a​" * 10).ok  # 20 raw chars, 10 real ones


# --- rate limit ------------------------------------------------------------------------

def test_rate_limit_per_user_and_window(db, clock):
    g = make_guard(db, clock, rate_messages=3, rate_window_s=300)
    assert all(g.admit(ME, "hi").ok for _ in range(3))
    v = g.admit(ME, "hi")
    assert not v.ok and v.reason == "rate_limited" and v.reply == messages.RATE_LIMIT_REPLY
    assert g.admit(CEO, "hi").ok, "another user is unaffected"
    clock.t += 301
    assert g.admit(ME, "hi").ok, "the window slid"


def test_refused_attempts_do_not_extend_the_lockout(db, clock):
    g = make_guard(db, clock, rate_messages=1, rate_window_s=300)
    assert g.admit(ME, "hi").ok
    for _ in range(50):
        assert not g.admit(ME, "spam").ok
    clock.t += 301
    assert g.admit(ME, "hi").ok


def test_rate_limit_holds_under_concurrency(db):
    g = Guardrails(db, rate_messages=20, rate_window_s=300)
    admitted = []

    def worker():
        if g.admit(ME, "hi").ok:
            admitted.append(1)

    threads = [threading.Thread(target=worker) for _ in range(40)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(admitted) == 20


# --- token budgets and spend alarm -------------------------------------------------------

def test_user_daily_token_budget(db, clock):
    g = make_guard(db, clock, user_budget=1000)
    assert g.admit(ME, "hi").ok
    g.record_tokens(ME, 1000)
    v = g.admit(ME, "hi")
    assert not v.ok and v.reason == "user_budget" and v.reply == messages.BUDGET_REPLY
    assert g.admit(CEO, "hi").ok, "budget is per user"
    clock.t += 24 * 3600 + 1
    assert g.admit(ME, "hi").ok, "rolling 24h window"


def test_global_cap_refuses_everyone(db, clock):
    g = make_guard(db, clock, user_budget=10**9, global_cap=500, global_alarm=0)
    g.record_tokens(ME, 300)
    g.record_tokens(CEO, 300)
    for u in (ME, CEO, User("new.person@example.com")):
        v = g.admit(u, "hi")
        assert not v.ok and v.reason == "global_cap" and v.reply == messages.UNAVAILABLE_REPLY


def test_spend_alarm_fires_once_per_hour(db, clock):
    fired = []
    g = make_guard(db, clock, global_alarm=1000, global_cap=10**9, on_alarm=fired.append)
    g.record_tokens(ME, 900)
    assert fired == []
    g.record_tokens(ME, 200)
    assert fired == [1100]
    g.record_tokens(CEO, 50)
    assert len(fired) == 1, "deduplicated"
    clock.t += 3601
    g.record_tokens(CEO, 50)
    assert len(fired) == 2


def test_default_alarm_logs_critical(db, clock, caplog):
    g = make_guard(db, clock, global_alarm=10)
    with caplog.at_level(logging.CRITICAL):
        g.record_tokens(ME, 50)
    assert any("SPEND ALARM" in r.message for r in caplog.records)


def test_usage_purge(db, clock):
    g = make_guard(db, clock)
    g.record_tokens(ME, 5)
    clock.t += 3 * 24 * 3600
    assert g.purge() == 1


# --- chat() integration ------------------------------------------------------------------

def fake_gemini(total_tokens, text="Hello!"):
    """A Gemini client whose generate_content returns `text` and reports token usage."""
    resp = SimpleNamespace(
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[types.Part(text=text)]))],
        usage_metadata=SimpleNamespace(total_token_count=total_tokens))
    calls = []

    def generate_content(**kw):
        calls.append(kw)
        return resp
    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), calls


@pytest.fixture(autouse=True)
def reset_llm():
    yield
    llm.set_client(None)


def test_refused_messages_never_reach_the_model_or_the_store(db, clock):
    client, calls = fake_gemini(100)
    llm.set_client(client)
    store, g = SqliteSessionStore(db, clock=clock), make_guard(db, clock, max_chars=20)
    reply, tool_calls = chat(make_test_context(), store, "t", "x" * 50, g)
    assert reply == messages.TOO_LONG_REPLY and tool_calls == []
    assert calls == []
    assert store.purge_expired() == 0
    import sqlite3
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0


def test_chat_charges_real_token_usage_and_enforces_the_budget(db, clock):
    client, calls = fake_gemini(total_tokens=400)
    llm.set_client(client)
    store, g = SqliteSessionStore(db, clock=clock), make_guard(db, clock, user_budget=1000)
    ctx = make_test_context()
    for _ in range(3):  # 3 turns x 400 tokens
        reply, _ = chat(ctx, store, "t", "hello", g)
        assert reply == "Hello!"
    assert len(calls) == 3
    reply, _ = chat(ctx, store, "t", "hello again", g)  # 1200 >= 1000: over budget now
    assert reply == messages.BUDGET_REPLY
    assert len(calls) == 3, "no model call after the budget is spent"


def test_failed_turn_still_charges_its_tokens(db, clock, monkeypatch):
    client, _ = fake_gemini(0)
    llm.set_client(client)

    def spend_then_die(*a, **k):
        llm.current_meter.get().tokens += 700
        raise KeyboardInterrupt
    monkeypatch.setattr(agent, "handle_message", spend_then_die)
    store, g = SqliteSessionStore(db, clock=clock), make_guard(db, clock, user_budget=500)
    ctx = make_test_context()
    with pytest.raises(KeyboardInterrupt):
        chat(ctx, store, "t", "hi", g)
    assert not g.admit(ctx.user, "hi").ok


def test_usage_recording_failure_does_not_break_the_reply(db, clock, monkeypatch):
    client, _ = fake_gemini(100)
    llm.set_client(client)
    g = make_guard(db, clock)
    monkeypatch.setattr(g, "record_tokens", lambda *a: (_ for _ in ()).throw(RuntimeError("db down")))
    reply, _ = chat(make_test_context(), SqliteSessionStore(db, clock=clock), "t", "hi", g)
    assert reply == "Hello!"


def test_cleaned_text_is_what_the_agent_sees(db, clock, monkeypatch):
    seen = []
    monkeypatch.setattr(agent, "handle_message", lambda ctx, s, text: (seen.append(text) or "ok", []))
    chat(make_test_context(), SqliteSessionStore(db, clock=clock), "t", "  y​es\x00 ", make_guard(db, clock))
    assert seen == ["yes"]


# --- PII ------------------------------------------------------------------------------------

def test_redaction_patterns():
    assert redact("mail jane.doe+x@example.co.uk now") == "mail [email] now"
    assert redact("card 4111 1111 1111 1111 ok") == "card [number] ok"
    assert redact("call +44 20 7946 0958 please") == "call [phone] please"
    assert redact("call (555) 123-4567") == "call [phone]"
    assert redact("ship to 221 Baker Street, London") == "ship to [address], London"
    assert redact("12 Main St. apt 4") == "[address] apt 4"


def test_redaction_leaves_ordinary_facts_alone():
    for text in ["order 12345 is shipped", "eta 2026-10-18", "business_days_past_eta: 10",
                 "pause up to 90 days", "tool call 2/5 search_docs ok=True"]:
        assert redact(text) == text


def test_formatter_redacts_messages_and_tracebacks():
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(RedactingFormatter("%(levelname)s %(message)s"))
    lg = logging.getLogger("pii-test")
    lg.handlers[:] = [h]
    lg.propagate = False
    lg.error("failed for a.b@example.com")
    try:
        raise ValueError("bad value for c.d@example.com")
    except ValueError:
        lg.exception("boom")
    out = buf.getvalue()
    assert "example.com" not in out and out.count("[email]") == 3


def test_customer_message_text_is_never_logged(db, clock, caplog):
    secret = "my email is secret.person@gmail.com and I live at 12 Oak Lane"
    client, _ = fake_gemini(50)
    llm.set_client(client)
    with caplog.at_level(logging.DEBUG):
        chat(make_test_context(), SqliteSessionStore(db, clock=clock), "t", secret, make_guard(db, clock))
        # a refusal path too
        chat(make_test_context(), SqliteSessionStore(db, clock=clock), "t2", secret * 100,
             make_guard(db, clock, max_chars=50))
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "secret.person" not in logged and "Oak Lane" not in logged


def test_audit_retention(db, clock):
    audit = SqliteAuditLog(db, clock)
    audit.record(ME, "t", "cancel_executed", "cancelled")
    clock.t += 400 * 86400
    audit.record(ME, "t", "cancel_requested", "confirmation_required")
    assert audit.purge_older_than(365) == 1
    assert [e["action"] for e in audit.entries()] == ["cancel_requested"]
