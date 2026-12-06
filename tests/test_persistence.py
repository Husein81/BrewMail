"""Sprint 1c: sessions that survive restarts, expiring cancellations, audit log, idempotency.
Offline: the model is a scripted fake, the database is a temp SQLite file.

Run: pytest
"""
import threading
from types import SimpleNamespace

import pytest
from google.genai import types

from brewmail import agent
from brewmail.agent import Session, chat, handle_message
from brewmail.config import OTHER_USER_EMAIL, PENDING_CANCEL_TTL_S, TEST_USER_EMAIL
from brewmail.messages import BUSY_REPLY, CANCEL_EXPIRED_REPLY, CANCELLED_REPLY, CONFIRM_PROMPT
from brewmail.repos import (
    InMemoryAuditLog, InMemoryOrdersRepo, InMemorySubscriptionsRepo, User, make_test_context,
)
from brewmail.sessions import SessionBusy, SqliteAuditLog, SqliteSessionStore

ME, CEO = TEST_USER_EMAIL, OTHER_USER_EMAIL


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(agent, "_now", c)
    return c


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "brewmail.db")


def model_reply(*parts):
    """A fake Gemini response built from real genai types (so it serializes like the real thing)."""
    return SimpleNamespace(candidates=[SimpleNamespace(content=types.Content(role="model", parts=list(parts)))])


def say(text):
    return model_reply(types.Part(text=text))


def call(name, args=None):
    return model_reply(types.Part(function_call=types.FunctionCall(name=name, args=args or {}),
                                  thought_signature=b"\x00sig\xff"))


def script_model(monkeypatch, *responses):
    queue = list(responses)
    seen = []

    def fake(contents):
        seen.append(list(contents))
        return queue.pop(0)
    monkeypatch.setattr(agent, "call_llm", fake)
    return seen


def no_model(monkeypatch):
    def boom(contents):
        raise AssertionError("the model must not be called here")
    monkeypatch.setattr(agent, "call_llm", boom)


def backend():
    """One shared fake backend; contexts for different users are built over it."""
    return InMemoryOrdersRepo(), InMemorySubscriptionsRepo()


def ctx_for(email, orders, subs, audit):
    return make_test_context(email, orders, subs, audit)


# --- restart mid-cancellation ------------------------------------------------------

def test_restart_mid_cancellation_keeps_pending_state(db, clock, monkeypatch):
    orders, subs = backend()
    audit = SqliteAuditLog(db, clock)
    ctx = ctx_for(ME, orders, subs, audit)

    store = SqliteSessionStore(db, clock=clock)
    script_model(monkeypatch, call("cancel_subscription"), say("ignored, code writes the reply"))
    reply, _ = chat(ctx, store, "thread-1", "cancel my subscription")
    assert reply == CONFIRM_PROMPT
    assert subs.status(User(ME)) == "active"
    del store, ctx  # the process "dies" here

    clock.t += 60  # a minute later, new process, new objects, same files
    store2 = SqliteSessionStore(db, clock=clock)
    ctx2 = ctx_for(ME, orders, subs, SqliteAuditLog(db, clock))
    no_model(monkeypatch)  # the gate must act without the model
    reply, calls = chat(ctx2, store2, "thread-1", "yes")
    assert reply == CANCELLED_REPLY
    assert [c["tool"] for c in calls] == ["cancel_subscription (gate)"]
    assert subs.status(User(ME)) == "cancelled"
    assert subs.status(User(CEO)) == "active"

    # audit: who, when, which thread
    log = SqliteAuditLog(db, clock).entries()
    assert [(e["action"], e["outcome"]) for e in log] == [
        ("cancel_requested", "confirmation_required"), ("cancel_executed", "cancelled")]
    assert all(e["user"] == ME and e["thread_id"] == "thread-1" and e["ts"] >= 1_000_000 for e in log)


def test_conversation_history_survives_restart(db, clock, monkeypatch):
    orders, subs = backend()
    ctx = ctx_for(ME, orders, subs, InMemoryAuditLog())
    script_model(monkeypatch, say("You can pause for up to 90 days."))
    chat(ctx, SqliteSessionStore(db, clock=clock), "t", "How long can I pause?")

    seen = script_model(monkeypatch, say("Yes, it is."))
    chat(ctx, SqliteSessionStore(db, clock=clock), "t", "Is that the maximum?")  # fresh store object
    history = seen[0]
    assert len(history) == 3  # user, model, user
    assert all(isinstance(c, types.Content) for c in history[:2]), "loaded from the database"
    assert history[1].parts[0].text == "You can pause for up to 90 days."


def test_function_call_with_thought_signature_round_trips(db, clock, monkeypatch):
    orders, subs = backend()
    ctx = ctx_for(ME, orders, subs, InMemoryAuditLog())
    script_model(monkeypatch, call("get_order_status", {"order_id": "12345"}), say("Shipped."))
    chat(ctx, SqliteSessionStore(db, clock=clock), "t", "where is order 12345?")

    seen = script_model(monkeypatch, say("ok"))
    chat(ctx, SqliteSessionStore(db, clock=clock), "t", "thanks")
    model_call = seen[0][1].parts[0]
    assert model_call.function_call.name == "get_order_status"
    assert model_call.thought_signature == b"\x00sig\xff", "Gemini needs the signature back verbatim"
    tool_result = seen[0][2].parts[0].function_response
    assert tool_result.name == "get_order_status" and tool_result.response["status"] == "shipped"


# --- isolation and concurrency -----------------------------------------------------

def test_threads_are_private_to_their_user(db, clock, monkeypatch):
    orders, subs = backend()
    audit = InMemoryAuditLog()
    store = SqliteSessionStore(db, clock=clock)
    script_model(monkeypatch, call("cancel_subscription"), say("x"))
    chat(ctx_for(CEO, orders, subs, audit), store, "shared-id", "cancel my subscription")  # CEO arms

    # ME guesses the same thread id: gets an empty conversation, and "yes" cancels nothing.
    seen = script_model(monkeypatch, say("hello"))
    chat(ctx_for(ME, orders, subs, audit), store, "shared-id", "yes")
    assert len(seen[0]) == 1, "no history from the other user's thread"
    assert subs.status(User(ME)) == "active" and subs.status(User(CEO)) == "active"

    # and CEO's own pending state is still intact
    no_model(monkeypatch)
    reply, _ = chat(ctx_for(CEO, orders, subs, audit), store, "shared-id", "yes")
    assert reply == CANCELLED_REPLY
    assert subs.status(User(CEO)) == "cancelled" and subs.status(User(ME)) == "active"


def test_only_one_turn_runs_per_thread_at_a_time(db, clock, monkeypatch):
    store = SqliteSessionStore(db, lease_s=90, clock=clock)
    user = User(ME)
    s = store.acquire(user, "t")
    with pytest.raises(SessionBusy):
        store.acquire(user, "t")
    no_model(monkeypatch)
    reply, calls = chat(make_test_context(), store, "t", "hello")  # same thread, lease held
    assert reply == BUSY_REPLY and calls == []

    store.save(user, s)
    store.acquire(user, "t")  # free again after save

    clock.t += 91  # a crashed worker never saved: the lease frees itself
    store.acquire(user, "t")


def test_lease_is_atomic_across_threads(db):
    store = SqliteSessionStore(db)
    user = User(ME)
    winners, busy = [], []

    def worker():
        try:
            store.acquire(user, "race")
            winners.append(1)
        except SessionBusy:
            busy.append(1)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(winners) == 1 and len(busy) == 7


def test_failed_turn_releases_the_lease_and_keeps_old_state(db, clock, monkeypatch):
    store = SqliteSessionStore(db, clock=clock)
    ctx = make_test_context()
    script_model(monkeypatch, say("first answer"))
    chat(ctx, store, "t", "hello")

    def explode(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(agent, "handle_message", explode)
    with pytest.raises(KeyboardInterrupt):
        chat(ctx, store, "t", "second")
    s = store.acquire(ctx.user, "t")  # not stuck busy
    assert len(s.contents) == 2


# --- expiry ------------------------------------------------------------------------

def test_idle_conversation_expires(db, clock, monkeypatch):
    store = SqliteSessionStore(db, ttl_s=3600, clock=clock)
    ctx = make_test_context()
    script_model(monkeypatch, say("hi"))
    chat(ctx, store, "t", "hello")

    clock.t += 3601
    s = store.acquire(ctx.user, "t")
    assert s.contents == [] and s.pending_cancellation is False
    store.release(ctx.user, "t")
    clock.t += 3601
    assert store.purge_expired() == 1


def test_pending_cancellation_expires(clock, monkeypatch):
    ctx = make_test_context()
    no_model(monkeypatch)
    s = Session()
    s.arm(clock())
    clock.t += PENDING_CANCEL_TTL_S + 1
    reply, calls = handle_message(ctx, s, "yes")
    assert reply == CANCEL_EXPIRED_REPLY and calls == []
    assert ctx.subscriptions.status(ctx.user) == "active"
    assert s.pending_cancellation is False
    assert [r["outcome"] for r in ctx.audit.records] == ["expired"]


def test_pending_cancellation_still_works_inside_the_window(clock, monkeypatch):
    ctx = make_test_context()
    no_model(monkeypatch)
    s = Session()
    s.arm(clock())
    clock.t += PENDING_CANCEL_TTL_S - 1
    assert handle_message(ctx, s, "yes")[0] == CANCELLED_REPLY


def test_expired_flag_with_other_message_goes_to_model_with_abandon_note(clock, monkeypatch):
    ctx = make_test_context()
    s = Session()
    s.arm(clock())
    clock.t += PENDING_CANCEL_TTL_S + 1
    seen = script_model(monkeypatch, say("sure"))
    handle_message(ctx, s, "what is the refund policy?")
    assert seen[0][-1]["parts"][0]["text"].startswith(agent.ABANDON_NOTE)
    assert ctx.subscriptions.status(ctx.user) == "active"


def test_flag_without_a_timestamp_fails_closed(monkeypatch):
    ctx = make_test_context()
    no_model(monkeypatch)
    s = Session(pending_cancellation=True)  # armed by something that forgot the time
    reply, _ = handle_message(ctx, s, "yes")
    assert reply == CANCEL_EXPIRED_REPLY
    assert ctx.subscriptions.status(ctx.user) == "active"


# --- idempotency and audit ---------------------------------------------------------

def test_cancelling_twice_is_the_same_as_once(clock, monkeypatch):
    ctx = make_test_context()
    no_model(monkeypatch)
    for _ in range(2):  # e.g. the request was retried after a crash before the session was saved
        s = Session()
        s.arm(clock())
        reply, calls = handle_message(ctx, s, "yes")
        assert reply == CANCELLED_REPLY and calls[0]["result"]["success"] is True
    assert ctx.subscriptions.status(ctx.user) == "cancelled"
    assert [r["outcome"] for r in ctx.audit.records] == ["cancelled", "already_cancelled"]


def test_asking_to_cancel_an_already_cancelled_subscription_arms_nothing(clock):
    ctx = make_test_context()
    ctx.subscriptions.cancel(ctx.user)
    s = Session()
    assert agent.cancel_subscription(ctx, s) == {"status": "already_cancelled"}
    assert s.pending_cancellation is False


def test_broken_audit_log_does_not_break_a_cancellation(clock, monkeypatch):
    class Broken:
        def record(self, *a, **k):
            raise RuntimeError("disk full")
    ctx = make_test_context(audit=Broken())
    no_model(monkeypatch)
    s = Session()
    s.arm(clock())
    assert handle_message(ctx, s, "yes")[0] == CANCELLED_REPLY
    assert ctx.subscriptions.status(ctx.user) == "cancelled"
