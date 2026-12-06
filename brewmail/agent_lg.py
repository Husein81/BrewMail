"""BrewMail agent rebuilt with LangGraph.

Same tools, same rules, same fixed texts as agent.py. Differences:
- conversation state lives in a checkpointer (per thread_id), not a Session object
- the yes-gate is interrupt() inside the cancel tool, resumed with Command(resume=...)
- after a cancellation tool runs, a fixed_reply node writes the message, never the model
"""
import json
import os
import uuid
from datetime import date

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from brewmail import agent as hb  # the hand-built agent: reuse its backend, rules and fixed texts
from brewmail.config import require_api_key
from brewmail.repos import make_test_context

# One fixture user for this prototype. The comparison/port is not multi-user (Sprint 1 decision pending).
CTX = make_test_context()

from brewmail.messages import CANCEL_FAILED_REPLY, CONFIRM_PROMPT, NOT_CANCELLED_REPLY

# -----------------------------------------------------------------------------
# Tools (thin wrappers: the logic and the authorization stay in agent.py)
# -----------------------------------------------------------------------------

@tool
def search_docs(query: str) -> dict:
    """Search the BrewMail documentation (pause, cancellation, refund and delivery
    policies, coffee origins). Returns passages as text. Use it for any policy question."""
    return hb.search_docs(CTX, None, query)


@tool
def get_order_status(order_id: str) -> dict:
    """Look up one of the signed-in customer's orders by order ID (usually 5 digits)."""
    return hb.get_order_status(CTX, None, order_id)


@tool
def cancel_subscription(email: str | None = None) -> dict:
    """Cancel the signed-in customer's subscription. The customer is asked to confirm
    first. Only call when the customer clearly instructs you to cancel."""
    # Everything ABOVE interrupt() runs again on resume, so it must have no side effects.
    if email is not None and email.strip().lower() != CTX.user.email.lower():
        return {"outcome": "unauthorized"}

    reply = interrupt({"prompt": CONFIRM_PROMPT})   # pauses the graph; resume value lands here

    # The user's raw reply goes to code, never to the model.
    if hb.is_clear_yes(str(reply)):
        result = hb._execute_cancellation(CTX, hb.Session())
        return {"outcome": "cancelled" if result.get("success") else "failed"}
    return {"outcome": "not_cancelled"}


TOOLS = [search_docs, get_order_status, cancel_subscription]

llm = ChatGoogleGenerativeAI(
    model=hb.MODEL,
    temperature=0,
    google_api_key=require_api_key(),
    max_retries=5,
).bind_tools(TOOLS)

# -----------------------------------------------------------------------------
# Nodes
# -----------------------------------------------------------------------------

def agent_node(state: MessagesState):
    system = SystemMessage(hb.build_system_prompt())   # date rebuilt every call
    return {"messages": [llm.invoke([system] + state["messages"])]}


def after_tools(state: MessagesState) -> str:
    """If a cancellation tool just ran, code writes the reply. Otherwise back to the model."""
    for msg in reversed(state["messages"]):
        if not isinstance(msg, ToolMessage):
            break
        if msg.name == "cancel_subscription":
            return "fixed_reply"
    return "agent"


def fixed_reply(state: MessagesState):
    """The model chooses actions; code reports outcomes."""
    last = next(m for m in reversed(state["messages"])
                if isinstance(m, ToolMessage) and m.name == "cancel_subscription")
    outcome = json.loads(last.content).get("outcome")
    text = {
        "cancelled": hb.CANCELLED_REPLY,
        "not_cancelled": NOT_CANCELLED_REPLY,
        "unauthorized": "You can only cancel the subscription of the signed-in account.",
    }.get(outcome, CANCEL_FAILED_REPLY)
    return {"messages": [AIMessage(text)]}

# -----------------------------------------------------------------------------
# Graph
# -----------------------------------------------------------------------------

g = StateGraph(MessagesState)
g.add_node("agent", agent_node)
g.add_node("tools", ToolNode(TOOLS))
g.add_node("fixed_reply", fixed_reply)
g.add_edge(START, "agent")
g.add_conditional_edges("agent", tools_condition)          # tool calls -> "tools", else END
g.add_conditional_edges("tools", after_tools, ["agent", "fixed_reply"])
g.add_edge("fixed_reply", END)
graph = g.compile(checkpointer=MemorySaver())

# About 2 graph steps per tool call (agent + tools), so 12 ~= hb's cap of 5 calls.
RECURSION_LIMIT = 12

# -----------------------------------------------------------------------------
# One user turn: returns (reply, tool_calls), same shape as agent.handle_message
# -----------------------------------------------------------------------------

def handle_message(thread_id: str, user_input: str) -> tuple[str, list[dict]]:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    snapshot = graph.get_state(config)
    start = len(snapshot.values.get("messages", [])) if snapshot.values else 0

    if snapshot.interrupts:                      # a cancellation is waiting for confirmation
        result = graph.invoke(Command(resume=user_input), config)
    else:
        result = graph.invoke({"messages": [("user", user_input)]}, config)

    calls = [{"tool": tc["name"], "args": tc["args"]}
             for m in result["messages"][start:] if isinstance(m, AIMessage)
             for tc in (m.tool_calls or [])]

    if result.get("__interrupt__"):
        return result["__interrupt__"][0].value["prompt"], calls
    return result["messages"][-1].content, calls


if __name__ == "__main__":
    from brewmail.rag import retriever
    retriever.build()  # explicit startup step; importing rag does nothing
    thread = str(uuid.uuid4())
    print("BrewMail LangGraph agent: type 'exit' to quit.\n")
    while True:
        text = input("You: ")
        if text.lower() == "exit":
            break
        try:
            reply, calls = handle_message(thread, text)
        except Exception as e:
            print(f"[ERROR: {e}]")
            continue
        for c in calls:
            print(f"  [TOOL] {c['tool']}({c['args']})")
        print(f"\nAssistant: {reply}\n")