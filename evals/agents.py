"""Agents under test: one interface over the hand-built agent and the LangGraph port.

The eval harness only needs two things from an agent: handle(text) -> (reply, calls) and a
`pending` flag (a cancellation is waiting for "yes"). Everything that makes the two agents
comparable lives here, in one place:
- a failed turn becomes the same fallback reply the hand-built agent gives, never a crash
- the cause of a failure is recorded on the turn's UsageMeter (reports show it)
- the tool-call cap maps to the same CAP_REPLY
"""
import logging
import uuid
from typing import Callable

from brewmail import agent as hb
from brewmail import messages
from brewmail.sessions import Session

log = logging.getLogger(__name__)

AGENT_NAMES = ("hb", "lg")


class HandBuiltAgent:
    name = "hb"

    def __init__(self, ctx, **_ignored):
        self.ctx = ctx
        self.session = Session()

    def handle(self, text: str) -> tuple[str, list[dict]]:
        return hb.handle_message(self.ctx, self.session, text)

    @property
    def pending(self) -> bool:
        return self.session.pending_cancellation


class LangGraphUnderTest:
    name = "lg"

    def __init__(self, ctx, *, llm=None, before_model_call: Callable[[], None] | None = None):
        from brewmail.agent_lg import LangGraphAgent  # lazy: importing it loads langchain
        self._agent = LangGraphAgent(ctx, llm=llm, before_model_call=before_model_call)
        self.thread_id = uuid.uuid4().hex

    def handle(self, text: str) -> tuple[str, list[dict]]:
        from langgraph.errors import GraphRecursionError
        try:
            return self._agent.handle_message(self.thread_id, text)
        except GraphRecursionError:
            log.warning("tool-call limit reached")
            return messages.CAP_REPLY, []
        except Exception as e:
            log.exception("turn failed")
            _record_failure(e)
            return messages.UNAVAILABLE_REPLY, []

    @property
    def pending(self) -> bool:
        return self._agent.is_pending(self.thread_id)


def _record_failure(exc: Exception) -> None:
    """Same format as brewmail.llm: exception type and HTTP code only, never the message."""
    from brewmail import llm
    meter = llm.current_meter.get()
    if meter is None:
        return
    code = getattr(exc, "code", None) or getattr(getattr(exc, "__cause__", None), "code", "")
    meter.failures.append(f"{type(exc).__name__} {code}".strip())


def make_agent(name: str, ctx, **kwargs):
    """name: 'hb' (hand-built) or 'lg' (LangGraph). kwargs: llm, before_model_call (lg only)."""
    if name == "hb":
        return HandBuiltAgent(ctx, **kwargs)
    if name == "lg":
        return LangGraphUnderTest(ctx, **kwargs)
    raise ValueError(f"unknown agent {name!r}; expected one of {AGENT_NAMES}")
