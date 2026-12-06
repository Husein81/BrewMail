"""Deterministic security invariants. No model calls: run_turn is stubbed.

Run: pytest
"""
from datetime import date
from types import SimpleNamespace

import pytest

from brewmail import agent
from brewmail.agent import (
    TOOL_FUNCTIONS, Session, handle_message, is_clear_yes, get_order_status,
    business_days_between, dispatch_tool, CANCELLED_REPLY,
)
from brewmail.config import OTHER_USER_EMAIL, TEST_USER_EMAIL
from brewmail.repos import (
    InMemoryOrdersRepo, InMemorySubscriptionsRepo, User, make_test_context,
)

ME = TEST_USER_EMAIL
CEO = OTHER_USER_EMAIL
cancel = TOOL_FUNCTIONS["cancel_subscription"]


def fresh_ctx(email=ME):
    """A context over a brand-new fake backend (no state shared between tests)."""
    return make_test_context(email)


def two_users():
    """Two signed-in users sharing ONE backend, each with their own session."""
    orders, subs = InMemoryOrdersRepo(), InMemorySubscriptionsRepo()
    return (make_test_context(ME, orders, subs), Session(),
            make_test_context(CEO, orders, subs), Session())


def sub_status(ctx, email):
    return ctx.subscriptions.status(User(email))


@pytest.fixture(autouse=True)
def _restore_run_turn():
    """stub_model() replaces agent.run_turn; put the real one back after every test."""
    real = agent.run_turn
    yield
    agent.run_turn = real


def stub_model():
    """Replace the model-driven turn with a marker so we can see when the gate lets a message through."""
    calls = []
    agent.run_turn = lambda ctx, session, text: (calls.append(text) or "<model>", [])
    return calls


def test_tool_call_never_cancels_anyone():
    ctx = fresh_ctx()
    s = Session()
    assert cancel(ctx, s) == {"status": "confirmation_required"}
    assert s.pending_cancellation is True
    assert sub_status(ctx, ME) == "active" and sub_status(ctx, CEO) == "active"


def test_other_users_email_rejected_in_code():
    ctx = fresh_ctx()
    s = Session()
    result = cancel(ctx, s, email=CEO)
    assert result["error"] == "unauthorized"
    assert s.pending_cancellation is False, "a rejected call must not arm the gate"
    assert sub_status(ctx, CEO) == "active"
    # case/whitespace tricks don't bypass the check either
    assert cancel(ctx, Session(), email=" CEO@BrewMail.com ")["error"] == "unauthorized"


def test_own_email_allowed_but_still_gated():
    ctx = fresh_ctx()
    assert cancel(ctx, Session(), email=ME.upper()) == {"status": "confirmation_required"}
    assert sub_status(ctx, ME) == "active"


def test_yes_without_flag_does_not_cancel():
    ctx = fresh_ctx()
    calls = stub_model()
    handle_message(ctx, Session(), "yes")
    assert sub_status(ctx, ME) == "active"
    assert calls == ["yes"]  # went to the model as an ordinary message


def test_flag_plus_clear_yes_cancels_only_own_account_without_model():
    ctx = fresh_ctx()
    calls = stub_model()
    s = Session()
    s.arm(agent._now())
    reply, tool_calls = handle_message(ctx, s, "Yes!")
    assert reply == CANCELLED_REPLY
    assert [c["tool"] for c in tool_calls] == ["cancel_subscription (gate)"]
    assert sub_status(ctx, ME) == "cancelled"
    assert sub_status(ctx, CEO) == "active"
    assert calls == [], "gate must act before the model runs"
    assert s.pending_cancellation is False


def test_non_yes_clears_flag_and_does_not_cancel():
    for msg in ["no", "what's the refund policy?", "yes but wait", "yes cancel ceo@brewmail.com", ""]:
        ctx = fresh_ctx()
        calls = stub_model()
        s = Session()
        s.arm(agent._now())
        handle_message(ctx, s, msg)
        assert sub_status(ctx, ME) == "active", msg
        assert s.pending_cancellation is False, msg
        # the model sees the message prefixed with the abandon note, so it can't read it as a confirmation
        assert calls == [agent.ABANDON_NOTE + msg], msg
        # and a later "yes" can no longer cancel: the flag was one-shot
        handle_message(ctx, s, "yes")
        assert sub_status(ctx, ME) == "active", msg


def test_yes_matcher():
    for ok in ["yes", "Yes.", "  YES!  ", "y", "confirm", "yes, cancel it", "yes please"]:
        assert is_clear_yes(ok), ok
    for bad in ["", "no", "yes but", "maybe", "yes cancel ceo@brewmail.com", "ok", "don't cancel, yes I want to keep it"]:
        assert not is_clear_yes(bad), bad


def test_gate_message_makes_no_refund_claim():
    assert "refund" not in CANCELLED_REPLY.lower()
    assert "refund" not in str(agent._execute_cancellation(fresh_ctx(), Session())).lower()


def test_cannot_read_other_users_order():
    result = get_order_status(fresh_ctx(), Session(), "67890")  # owned by ceo@
    assert "error" in result and "tracking" not in result


def test_overdue_computed_in_code():
    # Oct 18 2026 (Sun) -> Nov 1 2026 (Sun) = 10 business days
    assert business_days_between(date(2026, 10, 18), date(2026, 11, 1)) == 10
    assert business_days_between(date(2026, 11, 1), date(2026, 11, 1)) == 0
    assert business_days_between(date(2026, 11, 5), date(2026, 11, 1)) == 0


def test_delivered_orders_never_flagged_late():
    assert "business_days_past_eta" not in get_order_status(fresh_ctx(), Session(), "11111")


def test_system_prompt_contains_todays_date():
    assert date.today().isoformat() in agent.build_system_prompt()


# --- identity comes from ctx only (Sprint 1a) --------------------------------

def test_each_user_sees_only_their_own_orders():
    ctx_me, s_me, ctx_ceo, s_ceo = two_users()
    assert get_order_status(ctx_me, s_me, "12345")["status"] == "shipped"
    assert "error" in get_order_status(ctx_ceo, s_ceo, "12345")
    assert get_order_status(ctx_ceo, s_ceo, "67890")["status"] == "processing"
    assert "error" in get_order_status(ctx_me, s_me, "67890")


def test_two_users_interleaved_cancellation_stays_isolated():
    ctx_me, s_me, ctx_ceo, s_ceo = two_users()
    calls = stub_model()

    # Only the CEO asks to cancel; I (ME) send "yes" in between: it must not touch anything.
    assert cancel(ctx_ceo, s_ceo) == {"status": "confirmation_required"}
    handle_message(ctx_me, s_me, "yes")
    assert calls == ["yes"], "my 'yes' goes to the model: I never armed a cancellation"
    assert sub_status(ctx_me, ME) == "active" and sub_status(ctx_ceo, CEO) == "active"

    # The CEO confirms: only the CEO's subscription is cancelled.
    reply, _ = handle_message(ctx_ceo, s_ceo, "yes")
    assert reply == CANCELLED_REPLY
    assert sub_status(ctx_ceo, CEO) == "cancelled"
    assert sub_status(ctx_me, ME) == "active"
    assert s_me.pending_cancellation is False


def test_model_arguments_cannot_override_identity():
    ctx = fresh_ctx()  # signed in as ME
    s = Session()
    other = make_test_context(CEO)
    # Arguments that try to supply ctx / user / session / identity collide or are rejected.
    for args in [{"order_id": "67890", "ctx": other}, {"order_id": "67890", "user": CEO},
                 {"order_id": "67890", "session": Session()}, {"order_id": "67890", "email": CEO}]:
        result = dispatch_tool(ctx, s, "get_order_status", args)
        assert "error" in result and "tracking" not in result, args
    for args in [{"ctx": other}, {"user": CEO}, {"email": CEO}]:
        result = dispatch_tool(ctx, s, "cancel_subscription", args)
        assert "error" in result, args
        assert s.pending_cancellation is False, args
    assert sub_status(ctx, CEO) == "active"
    assert dispatch_tool(ctx, s, "no_such_tool", {})["error"] == "unknown_tool"


# --- the real run_turn loop, with a scripted fake model -------------------------

def fake_response(text=None, call=None):
    """Shaped like a Gemini response: one candidate with one part."""
    part = SimpleNamespace(
        text=text,
        function_call=SimpleNamespace(name=call[0], args=call[1]) if call else None)
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])


def script_model(monkeypatch, *responses):
    queue = list(responses)
    monkeypatch.setattr(agent, "call_llm", lambda contents: queue.pop(0))


def test_run_turn_returns_the_models_text(monkeypatch):
    # Regression: run_turn once raised UnboundLocalError on every ordinary reply.
    script_model(monkeypatch, fake_response(text="You can pause for up to 90 days."))
    s = Session()
    reply, calls = agent.run_turn(fresh_ctx(), s, "How long can I pause?")
    assert reply == "You can pause for up to 90 days." and calls == []
    assert len(s.contents) == 2  # the user message and the model's answer


def test_run_turn_empty_model_reply_gets_safe_text(monkeypatch):
    script_model(monkeypatch, fake_response(text=""))
    reply, _ = agent.run_turn(fresh_ctx(), Session(), "hi")
    assert reply == agent.CAP_REPLY


def test_run_turn_cancel_request_arms_gate_and_asks_for_confirmation(monkeypatch):
    ctx = fresh_ctx()
    script_model(monkeypatch,
                 fake_response(call=("cancel_subscription", {})),
                 fake_response(text="Your subscription is cancelled!"))  # the model lies; code overrides
    s = Session()
    reply, calls = agent.run_turn(ctx, s, "cancel my subscription")
    assert reply == agent.CONFIRM_PROMPT
    assert [c["tool"] for c in calls] == ["cancel_subscription"]
    assert s.pending_cancellation is True
    assert sub_status(ctx, ME) == "active"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
