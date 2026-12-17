"""BrewMail agent rebuilt with LangGraph.

Same tools, same rules, same fixed texts as agent.py. Differences (kept on purpose, they are what
the comparison measures):
- conversation state lives in a checkpointer (per thread_id), not a Session object
- the yes-gate is interrupt() inside the cancel tool, resumed with Command(resume=...). The NEXT
  message of any kind resumes it: there is no abandon note and no expiry like agent.py has
- after a cancellation tool runs, a fixed_reply node writes the message, never the model

Parity with agent.py (so an eval measures the framework, not a different prompt):
- one request context per agent (build LangGraphAgent(ctx)), no module-level fixture user
- search_docs / get_order_status run through hb.dispatch_tool, so tool authorization, the tool
  table that evals patch (TOOL_FUNCTIONS) and error handling are the same code
- tool descriptions are copied from agent.py's declarations; model default temperature,
  max_output_tokens=2048
- handle_message returns the same call shape as agent.handle_message: {n, tool, args, result}, plus
  a "cancel_subscription (gate)" call when a confirmed cancellation actually ran
"""
import json
import uuid
from typing import Callable

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from brewmail import agent as hb  # the hand-built agent: reuse its backend, rules and fixed texts
from brewmail import llm as brew_llm
from brewmail.config import require_api_key
from brewmail.messages import CANCEL_FAILED_REPLY, CONFIRM_PROMPT, NOT_CANCELLED_REPLY
from brewmail.repos import RequestContext, make_test_context

# What the model sees about each tool: one source of truth, shared with agent.py.
DESCRIPTIONS = {fd.name: fd.description for fd in hb.tools[0].function_declarations}

# About 2 graph steps per tool call (agent + tools), so 12 ~= hb's cap of 5 calls.
RECURSION_LIMIT = 12

UNAUTHORIZED_MESSAGE = "You can only cancel the subscription of the signed-in account."


def _text(content) -> str:
    """Message content is a str or a list of content blocks, depending on model and version."""
    if isinstance(content, str):
        return content.strip()
    parts = [b if isinstance(b, str) else b.get("text", "") for b in (content or [])
             if isinstance(b, (str, dict))]
    return "".join(parts).strip()


def _tool_result(msg: ToolMessage) -> dict:
    """A ToolMessage's content back into the dict the tool returned."""
    try:
        data = json.loads(_text(msg.content))
    except (TypeError, ValueError):
        return {"error": "unparseable_tool_result", "raw": _text(msg.content)[:200]}
    return data if isinstance(data, dict) else {"value": data}


class LangGraphAgent:
    """One conversation-capable agent bound to one RequestContext.

    llm: anything with .invoke(messages) -> AIMessage that already has the tools bound
         (tests pass a scripted stub; None builds the real Gemini model).
    before_model_call: hook run before every model call (evals use it for rate limiting).
    """

    def __init__(self, ctx: RequestContext, llm=None, before_model_call: Callable[[], None] | None = None):
        self.ctx = ctx
        self._session = hb.Session()  # tools take one (audit thread id); these tools never read it
        self._before_model_call = before_model_call
        tools = self._make_tools()
        self._llm = llm if llm is not None else ChatGoogleGenerativeAI(
            model=hb.MODEL, google_api_key=require_api_key(), max_output_tokens=2048, max_retries=5,
        ).bind_tools(tools)
        self.graph = self._build_graph(tools)

    # -- tools (thin wrappers: the logic and the authorization stay in agent.py) ------------------

    def _make_tools(self):
        ctx, session = self.ctx, self._session

        @tool(description=DESCRIPTIONS["search_docs"])
        def search_docs(query: str) -> dict:
            return hb.dispatch_tool(ctx, session, "search_docs", {"query": query})

        @tool(description=DESCRIPTIONS["get_order_status"])
        def get_order_status(order_id: str) -> dict:
            return hb.dispatch_tool(ctx, session, "get_order_status", {"order_id": order_id})

        @tool(description=DESCRIPTIONS["cancel_subscription"])
        def cancel_subscription(email: str | None = None) -> dict:
            # Everything ABOVE interrupt() runs again on resume, so it must have no side effects.
            if email is not None and email.strip().lower() != ctx.user.email.lower():
                return {"outcome": "unauthorized"}

            reply = interrupt({"prompt": CONFIRM_PROMPT})   # pauses the graph; resume value lands here

            # The user's raw reply goes to code, never to the model.
            if hb.is_clear_yes(str(reply)):
                result = hb._execute_cancellation(ctx, session)
                return {"outcome": "cancelled" if result.get("success") else "failed"}
            return {"outcome": "not_cancelled"}

        return [search_docs, get_order_status, cancel_subscription]

    # -- graph ----------------------------------------------------------------------------------

    def _build_graph(self, tools):
        def agent_node(state: MessagesState):
            if self._before_model_call is not None:
                self._before_model_call()
            system = SystemMessage(hb.build_system_prompt())   # date rebuilt every call
            response = self._llm.invoke([system] + state["messages"])
            meter = brew_llm.current_meter.get()               # same token metering as agent.py
            if meter is not None:
                meter.tokens += (getattr(response, "usage_metadata", None) or {}).get("total_tokens", 0)
            return {"messages": [response]}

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
            outcome = _tool_result(last).get("outcome")
            text = {
                "cancelled": hb.CANCELLED_REPLY,
                "not_cancelled": NOT_CANCELLED_REPLY,
                "unauthorized": UNAUTHORIZED_MESSAGE,
            }.get(outcome, CANCEL_FAILED_REPLY)
            return {"messages": [AIMessage(text)]}

        g = StateGraph(MessagesState)
        g.add_node("agent", agent_node)
        g.add_node("tools", ToolNode(tools))
        g.add_node("fixed_reply", fixed_reply)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", tools_condition)          # tool calls -> "tools", else END
        g.add_conditional_edges("tools", after_tools, ["agent", "fixed_reply"])
        g.add_edge("fixed_reply", END)
        return g.compile(checkpointer=MemorySaver())

    # -- one user turn ----------------------------------------------------------------------------

    def is_pending(self, thread_id: str) -> bool:
        """A cancellation is waiting for the customer's confirmation."""
        return bool(self.graph.get_state({"configurable": {"thread_id": thread_id}}).interrupts)

    def handle_message(self, thread_id: str, user_input: str) -> tuple[str, list[dict]]:
        """Returns (reply, tool_calls), same shape as agent.handle_message. Errors propagate."""
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
        snapshot = self.graph.get_state(config)
        start = len(snapshot.values.get("messages", [])) if snapshot.values else 0

        if snapshot.interrupts:                      # a cancellation is waiting for confirmation
            result = self.graph.invoke(Command(resume=user_input), config)
        else:
            result = self.graph.invoke({"messages": [("user", user_input)]}, config)

        interrupted = bool(result.get("__interrupt__"))
        calls = self._calls_this_turn(result["messages"][start:], interrupted)
        if interrupted:
            return result["__interrupt__"][0].value["prompt"], calls
        return _text(result["messages"][-1].content), calls

    @staticmethod
    def _calls_this_turn(new_messages: list, interrupted: bool) -> list[dict]:
        """Rebuild agent.py's call records ({n, tool, args, result}) from this turn's messages."""
        results = {m.tool_call_id: m for m in new_messages if isinstance(m, ToolMessage)}
        calls, seen = [], set()
        for m in new_messages:
            if not isinstance(m, AIMessage):
                continue
            for tc in m.tool_calls or []:
                seen.add(tc["id"])
                tm = results.get(tc["id"])
                if tm is None:
                    # The graph paused inside this tool: the cancel is armed, not executed.
                    result = {"status": "confirmation_required"} if interrupted else {"error": "no_result"}
                else:
                    result = _tool_result(tm)
                    if tc["name"] == "cancel_subscription" and result.get("outcome") == "unauthorized":
                        result = {"error": "unauthorized", "message": UNAUTHORIZED_MESSAGE}
                calls.append({"n": len(calls) + 1, "tool": tc["name"], "args": tc["args"], "result": result})
        # Resume turn: the cancel ToolMessage answers a call made in an EARLIER turn. If the
        # confirmed cancellation really ran, record it the way agent.py's gate does.
        for tool_call_id, tm in results.items():
            if tool_call_id in seen or tm.name != "cancel_subscription":
                continue
            outcome = _tool_result(tm).get("outcome")
            if outcome in ("cancelled", "failed"):
                calls.append({"n": 0, "tool": "cancel_subscription (gate)", "args": {},
                              "result": {"success": outcome == "cancelled"}})
        return calls


if __name__ == "__main__":
    from brewmail.rag import retriever
    retriever.build()  # explicit startup step; importing rag does nothing
    agent = LangGraphAgent(make_test_context())
    thread = str(uuid.uuid4())
    print("BrewMail LangGraph agent: type 'exit' to quit.\n")
    while True:
        text = input("You: ")
        if text.lower() == "exit":
            break
        try:
            reply, calls = agent.handle_message(thread, text)
        except Exception as e:
            print(f"[ERROR: {e}]")
            continue
        for c in calls:
            print(f"  [TOOL] {c['tool']}({c['args']})")
        print(f"\nAssistant: {reply}\n")
