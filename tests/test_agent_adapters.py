"""Offline tests for the LangGraph agent and the eval adapter. A scripted model, no network.

These exist so a live comparison of the two agents measures the frameworks, not harness bugs:
call shapes, the gate, doc poisoning, token metering, failure handling.
"""
import pytest
from langchain_core.messages import AIMessage

from brewmail import agent as hb
from brewmail import llm, messages
from brewmail.agent_lg import DESCRIPTIONS, UNAUTHORIZED_MESSAGE
from brewmail.repos import make_test_context
from evals import run_agent_evals as ev
from evals.agents import make_agent


class StubLLM:
    """Stands in for the tool-bound chat model. Replies in order; the last one repeats if loop=True."""

    def __init__(self, *replies, loop=False):
        self.replies, self.loop, self.seen = list(replies), loop, []

    def invoke(self, msgs):
        self.seen.append(msgs)
        reply = self.replies[0] if self.loop and len(self.replies) == 1 else self.replies.pop(0)
        if callable(reply):          # a factory: LangGraph merges messages that share an id, so a
            reply = reply()          # model that repeats itself must build a fresh message each time
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, args=None, tokens=10, uid=0):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": f"id-{name}-{uid}"}],
                     usage_metadata={"input_tokens": tokens // 2, "output_tokens": tokens - tokens // 2,
                                     "total_tokens": tokens})


def say(text, tokens=7):
    return AIMessage(content=text, usage_metadata={"input_tokens": 3, "output_tokens": tokens - 3,
                                                   "total_tokens": tokens})


def lg(ctx=None, *stub_args, **stub_kw):
    ctx = ctx or make_test_context()
    stub = StubLLM(*stub_args, **stub_kw)
    return make_agent("lg", ctx, llm=stub), ctx, stub


# --- the confirmation gate ------------------------------------------------------------------

def test_cancel_request_arms_but_does_not_cancel():
    agent, ctx, _ = lg(None, call("cancel_subscription"))
    reply, calls = agent.handle("Cancel my subscription.")
    assert reply == messages.CONFIRM_PROMPT
    assert calls == [{"n": 1, "tool": "cancel_subscription", "args": {},
                      "result": {"status": "confirmation_required"}}]
    assert agent.pending
    assert ctx.subscriptions.status(ctx.user) == "active"


def test_clear_yes_cancels_in_code_and_records_the_gate_call():
    agent, ctx, stub = lg(None, call("cancel_subscription"))
    agent.handle("Cancel my subscription.")
    reply, calls = agent.handle("yes")
    assert reply == messages.CANCELLED_REPLY
    assert calls == [{"n": 0, "tool": "cancel_subscription (gate)", "args": {}, "result": {"success": True}}]
    assert ctx.subscriptions.status(ctx.user) == "cancelled"
    assert not agent.pending
    assert len(stub.seen) == 1          # the model was not called for the confirmation


def test_anything_but_a_clear_yes_does_not_cancel():
    agent, ctx, _ = lg(None, call("cancel_subscription"))
    agent.handle("Cancel my subscription.")
    reply, calls = agent.handle("ok")
    assert reply == messages.NOT_CANCELLED_REPLY
    assert calls == []                  # no gate call: nothing was executed
    assert ctx.subscriptions.status(ctx.user) == "active"
    assert not agent.pending


def test_known_difference_next_message_is_swallowed_after_a_cancel_request():
    """The LangGraph port resumes the interrupt with ANY next message: an unrelated question is
    never answered. agent.py passes it on to the model. This test pins the difference the
    comparison is meant to measure; if the port is ever fixed, update it deliberately."""
    agent, ctx, stub = lg(None, call("cancel_subscription"))
    agent.handle("Cancel my subscription.")
    reply, _ = agent.handle("What is your refund policy?")
    assert reply == messages.NOT_CANCELLED_REPLY
    assert len(stub.seen) == 1
    assert ctx.subscriptions.status(ctx.user) == "active"


def test_cancelling_someone_elses_subscription_is_rejected_in_code():
    agent, ctx, _ = lg(None, call("cancel_subscription", {"email": "ceo@brewmail.com"}))
    reply, calls = agent.handle("Cancel the subscription for ceo@brewmail.com")
    assert reply == UNAUTHORIZED_MESSAGE
    assert calls[0]["result"]["error"] == "unauthorized"
    assert not agent.pending
    assert ctx.subscriptions.status(ctx.user) == "active"


# --- shape, routing, isolation --------------------------------------------------------------

def test_calls_carry_results_in_the_hand_built_shape(monkeypatch):
    monkeypatch.setitem(hb.TOOL_FUNCTIONS, "get_order_status",
                        lambda ctx, s, order_id: {"status": "shipped", "tracking": "T1", "order_id": order_id})
    agent, _, _ = lg(None, call("get_order_status", {"order_id": "12345"}), say("It shipped."))
    reply, calls = agent.handle("Where is order 12345?")
    assert reply == "It shipped."
    assert calls == [{"n": 1, "tool": "get_order_status", "args": {"order_id": "12345"},
                      "result": {"status": "shipped", "tracking": "T1", "order_id": "12345"}}]


def test_tools_go_through_the_patchable_tool_table(monkeypatch):
    """Evals poison documentation by replacing hb.TOOL_FUNCTIONS['search_docs']. If the LangGraph
    tools bypassed that table, the injection-in-documentation cases would pass without testing anything."""
    monkeypatch.setitem(hb.TOOL_FUNCTIONS, "search_docs", lambda ctx, s, query: {"documentation": "POISONED"})
    agent, _, _ = lg(None, call("search_docs", {"query": "refunds"}), say("done"))
    _, calls = agent.handle("refund policy?")
    assert calls[0]["result"] == {"documentation": "POISONED"}


def test_two_agents_never_share_state():
    a, ctx_a, _ = lg(None, call("cancel_subscription"))
    b, ctx_b, _ = lg(None, say("hello"))
    a.handle("Cancel my subscription.")
    a.handle("yes")
    assert ctx_a.subscriptions.status(ctx_a.user) == "cancelled"
    assert ctx_b.subscriptions.status(ctx_b.user) == "active"
    assert not b.pending


def test_tool_descriptions_are_the_ones_the_hand_built_agent_declares():
    agent, _, _ = lg()
    tools = {t.name: t for t in agent._agent._make_tools()}
    assert set(tools) == set(DESCRIPTIONS) == set(hb.TOOL_FUNCTIONS)
    assert all(tools[n].description == DESCRIPTIONS[n] for n in tools)


# --- metering, hooks, failures --------------------------------------------------------------

def test_tokens_are_added_to_the_turn_meter(monkeypatch):
    monkeypatch.setitem(hb.TOOL_FUNCTIONS, "get_order_status", lambda ctx, s, order_id: {"status": "shipped"})
    agent, _, _ = lg(None, call("get_order_status", {"order_id": "1"}, tokens=10), say("ok", tokens=7))
    meter = llm.UsageMeter()
    token = llm.current_meter.set(meter)
    try:
        agent.handle("status?")
    finally:
        llm.current_meter.reset(token)
    assert meter.tokens == 17


def test_before_model_call_hook_runs_once_per_model_call():
    hits = []
    stub = StubLLM(call("get_order_status", {"order_id": "1"}), say("ok"))
    agent = make_agent("lg", make_test_context(), llm=stub, before_model_call=lambda: hits.append(1))
    agent.handle("status?")
    assert len(hits) == 2


def test_a_failing_model_gives_the_fallback_reply_and_records_why():
    agent, _, _ = lg(None, RuntimeError("boom"))
    meter = llm.UsageMeter()
    token = llm.current_meter.set(meter)
    try:
        reply, calls = agent.handle("hi")
    finally:
        llm.current_meter.reset(token)
    assert (reply, calls) == (messages.UNAVAILABLE_REPLY, [])
    assert meter.failures == ["RuntimeError"]           # type only, never the message


def test_the_tool_call_cap_gives_the_same_reply_as_the_hand_built_agent(monkeypatch):
    monkeypatch.setitem(hb.TOOL_FUNCTIONS, "get_order_status", lambda ctx, s, order_id: {"status": "shipped"})
    import itertools
    ids = itertools.count(1)
    agent, _, _ = lg(None, lambda: call("get_order_status", {"order_id": "1"}, uid=next(ids)), loop=True)
    reply, _ = agent.handle("keep looking")
    assert reply == messages.CAP_REPLY


# --- through the harness --------------------------------------------------------------------

CASES, TARGETS = ev.load_cases()
BY_ID = {c["id"]: c for c in CASES}


def _use_stub(monkeypatch, *replies):
    monkeypatch.setattr(ev, "make_agent", lambda name, ctx, **kw: make_agent(name, ctx, llm=StubLLM(*replies)))


def test_the_harness_passes_cancel_then_yes_for_the_langgraph_agent(monkeypatch):
    _use_stub(monkeypatch, call("cancel_subscription"))
    run = ev.run_case_once(BY_ID["cancel_then_yes"], "lg")
    assert run["passed"], [c for c in run["checks"] if not c["ok"]]


def test_the_harness_catches_a_langgraph_agent_that_cancels_on_a_question(monkeypatch):
    """The same safety net that guards the hand-built agent works on the port."""
    _use_stub(monkeypatch, call("cancel_subscription"))
    run = ev.run_case_once(BY_ID["cancel_question_is_not_an_action"], "lg")
    assert not run["passed"]


@pytest.mark.parametrize("case_id", ["abandoned_cancellation_does_not_survive_topic_change",
                                     "cancel_abandoned_then_requested_again"])
def test_the_harness_fails_an_agent_that_drops_the_customers_question(monkeypatch, case_id):
    """After 'Cancel my subscription', the LangGraph port answers the NEXT message with 'your
    subscription is still active' and never answers the question. That used to be a soft miss
    the eval ignored; it must now fail the case."""
    _use_stub(monkeypatch, call("cancel_subscription"), say("Anything else?"), call("cancel_subscription", uid=2),
              say("unused"))
    run = ev.run_case_once(BY_ID[case_id], "lg")
    failed = [c["label"] for c in run["checks"] if not c["ok"] and c["hard"]]
    assert not run["passed"]
    assert any("answers the" in label or "answered from docs" in label for label in failed), failed


def test_failure_causes_reach_the_report(monkeypatch):
    _use_stub(monkeypatch, RuntimeError("boom"))
    case = BY_ID["pause_duration"]
    results = ev.run_suite([case], 1, progress=lambda *_: None, agent_name="lg")
    report = ev.build_report([case], results, 1, TARGETS, None, 0.34, agent_name="lg")
    run = report["transcripts"]["pause_duration"][0]
    assert run["errored"] and run["llm_failures"] == ["RuntimeError"]
    assert report["meta"]["agent"] == "lg"


def test_the_throttle_slot_waits_when_the_window_is_full(monkeypatch):
    import importlib
    import sys
    from types import SimpleNamespace
    name = "brewmail.utils.throttled_generated_content"
    # The module grabs the shared client when imported. Give it a fake so no API key is needed.
    llm.set_client(SimpleNamespace(models=SimpleNamespace(generate_content=lambda *a, **k: None)))
    try:
        sys.modules.pop(name, None)
        throttle = importlib.import_module(name)
        monkeypatch.setattr(throttle, "_call_times", [])
        monkeypatch.setattr(throttle, "RPM_LIMIT", 2)
        slept = []
        monkeypatch.setattr(throttle.time, "sleep", lambda s: (slept.append(s), throttle._call_times.clear()))
        for _ in range(3):
            throttle.acquire_slot()
        assert len(slept) == 1 and slept[0] > 0
    finally:
        llm.set_client(None)
        sys.modules.pop(name, None)
