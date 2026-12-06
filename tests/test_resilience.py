"""Offline tests for Sprint 1b: lazy RAG, retrying LLM calls, safe fallbacks.
No Gemini calls and no API key needed (the 'dead network' tests use a real genai client over a failing transport).

Run: pytest
"""
import subprocess
import sys
import uuid

import chromadb
import httpx
import pytest
from google import genai
from google.genai import errors, types

from brewmail import agent, llm, rag
from brewmail.agent import Session, UNAVAILABLE_REPLY, handle_message
from brewmail.config import ROOT
from brewmail.repos import make_test_context


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    """Retries must never actually wait in tests; record the delays instead."""
    delays = []
    monkeypatch.setattr(llm, "_sleep", delays.append)
    yield delays
    llm.set_client(None)


def dead_network_client():
    """A real genai client whose HTTP layer raises httpx.ConnectError on every request,
    exactly what a pulled cable produces (a real closed port is just slow on Windows)."""
    def handler(request):
        raise httpx.ConnectError("network unreachable", request=request)
    return genai.Client(api_key="x", http_options=types.HttpOptions(
        client_args={"transport": httpx.MockTransport(handler)}))


class Flaky:
    """Fails with the given errors in order, then returns 'ok'."""
    def __init__(self, *errs):
        self.errs, self.calls = list(errs), 0

    def __call__(self):
        self.calls += 1
        if self.errs:
            raise self.errs.pop(0)
        return "ok"


def server_error():
    return errors.ServerError(503, {"error": {"message": "overloaded"}})


def client_error(code):
    return errors.ClientError(code, {"error": {"message": "x"}})


# --- llm.call_with_retry -------------------------------------------------------

def test_retries_transient_errors_then_succeeds(no_real_sleep):
    f = Flaky(server_error(), client_error(429))
    assert llm.call_with_retry(f) == "ok"
    assert f.calls == 3 and len(no_real_sleep) == 2


def test_backoff_is_jittered_and_capped(no_real_sleep, monkeypatch):
    monkeypatch.setattr(llm, "LLM_MAX_ATTEMPTS", 6)
    monkeypatch.setattr(llm, "LLM_BASE_DELAY_S", 1.0)
    monkeypatch.setattr(llm, "LLM_MAX_DELAY_S", 4.0)
    with pytest.raises(llm.LLMUnavailable):
        llm.call_with_retry(Flaky(*[server_error() for _ in range(6)]))
    assert len(no_real_sleep) == 5
    for attempt, d in enumerate(no_real_sleep):
        assert 0 <= d <= min(4.0, 2 ** attempt)


def test_permanent_errors_are_not_retried(no_real_sleep):
    for code in (400, 401, 403, 404):
        f = Flaky(client_error(code))
        with pytest.raises(errors.ClientError):
            llm.call_with_retry(f)
        assert f.calls == 1 and no_real_sleep == []


def test_gives_up_with_llm_unavailable_after_max_attempts(no_real_sleep, monkeypatch):
    monkeypatch.setattr(llm, "LLM_MAX_ATTEMPTS", 3)
    f = Flaky(*[server_error() for _ in range(10)])
    with pytest.raises(llm.LLMUnavailable):
        llm.call_with_retry(f)
    assert f.calls == 3


def test_total_time_budget_stops_retrying(no_real_sleep, monkeypatch):
    monkeypatch.setattr(llm, "LLM_BUDGET_S", 0.0)  # any backoff would blow the budget
    monkeypatch.setattr(llm, "_backoff", lambda attempt: 1.0)
    f = Flaky(*[server_error() for _ in range(10)])
    with pytest.raises(llm.LLMUnavailable):
        llm.call_with_retry(f)
    assert f.calls == 1


def test_unrelated_exceptions_are_not_swallowed(no_real_sleep):
    with pytest.raises(KeyError):
        llm.call_with_retry(Flaky(KeyError("bug")))


# --- killing the network mid-turn ----------------------------------------------

def test_dead_network_raises_llm_unavailable(no_real_sleep):
    llm.set_client(dead_network_client())
    with pytest.raises(llm.LLMUnavailable):
        llm.generate("hi", types.GenerateContentConfig())
    with pytest.raises(llm.LLMUnavailable):
        llm.embed("hi")
    assert len(no_real_sleep) >= 2, "it retried before giving up"


def test_dead_network_gives_clean_reply_and_clean_state(no_real_sleep):
    llm.set_client(dead_network_client())
    ctx, s = make_test_context(), Session()
    reply, calls = handle_message(ctx, s, "How long can I pause for?")
    assert reply == UNAVAILABLE_REPLY and calls == []
    assert s.contents == [], "a half-finished turn must not stay in history"
    assert s.pending_cancellation is False


def test_dead_network_mid_cancellation_never_cancels(no_real_sleep):
    llm.set_client(dead_network_client())
    ctx, s = make_test_context(), Session()
    s.arm(agent._now())
    reply, _ = handle_message(ctx, s, "what's the refund policy?")  # not a 'yes': goes to the model
    assert reply == UNAVAILABLE_REPLY
    assert ctx.subscriptions.status(ctx.user) == "active"
    assert s.pending_cancellation is False  # one-shot flag stays consumed
    # The gate itself needs no model, so it still works while the network is down.
    s.arm(agent._now())
    reply, _ = handle_message(ctx, s, "yes")
    assert reply == agent.CANCELLED_REPLY
    assert ctx.subscriptions.status(ctx.user) == "cancelled"


def test_unexpected_bug_in_turn_is_also_a_clean_reply(monkeypatch):
    def boom(*a, **k):
        raise ZeroDivisionError("bug")
    monkeypatch.setattr(agent, "run_turn", boom)
    reply, calls = handle_message(make_test_context(), Session(), "hello")
    assert reply == UNAVAILABLE_REPLY and calls == []


def test_unavailable_reply_makes_no_account_claims():
    low = UNAVAILABLE_REPLY.lower()
    assert "cancel" not in low and "refund" not in low


# --- rerank fallback + search_docs --------------------------------------------

CANDIDATES = [
    {"id": f"c{i}", "doc_type": "policy", "doc_title": "T", "section": f"S{i}",
     "content": "x", "score": s}
    for i, s in enumerate([0.5, 0.9, 0.7, 0.6, 0.8])
]


def _fail(*a, **k):
    raise llm.LLMUnavailable("down")


def test_rerank_falls_back_to_top_semantic_hits(monkeypatch):
    monkeypatch.setattr(llm, "generate", _fail)
    out = rag.rerank("q", CANDIDATES)
    assert [c["id"] for c in out] == ["c1", "c4", "c2"]  # top 3 by score
    assert all(c["rerank_label"] == "SOMEWHAT_RELEVANT" for c in out)


def test_rerank_fallback_can_be_disabled_for_evals(monkeypatch):
    monkeypatch.setattr(llm, "generate", _fail)
    monkeypatch.setattr(rag, "RERANK_FALLBACK", False)
    with pytest.raises(llm.LLMUnavailable):
        rag.rerank("q", CANDIDATES)


def test_rerank_unparseable_response_also_falls_back(monkeypatch):
    class Resp:
        parsed = None
    monkeypatch.setattr(llm, "generate", lambda *a, **k: Resp())
    assert len(rag.rerank("q", CANDIDATES)) == 3


def test_search_docs_still_answers_when_rerank_is_down(monkeypatch):
    monkeypatch.setattr(agent, "retrieve", lambda *a, **k: [dict(c) for c in CANDIDATES])
    monkeypatch.setattr(llm, "generate", _fail)
    out = agent.search_docs(make_test_context(), Session(), "pause")
    assert "documentation" in out and len(out["sources"]) == 3


def test_search_docs_reports_outage_not_empty_docs(monkeypatch):
    monkeypatch.setattr(agent, "retrieve", _fail)
    out = agent.search_docs(make_test_context(), Session(), "pause")
    assert out["error"] == "documentation_search_unavailable"
    assert "No relevant documentation" not in str(out), "an outage is not 'the docs have no answer'"


# --- lazy Retriever --------------------------------------------------------------

def test_importing_the_app_does_no_work(tmp_path):
    """Fresh interpreter: patch the Gemini client to explode, point Chroma at an empty temp
    dir, import everything. It must not build a client, touch the network or create an index."""
    chroma_dir = tmp_path / "chroma"
    code = (
        "from google import genai\n"
        "class Boom:\n"
        "    def __init__(self, *a, **k): raise AssertionError('client created at import')\n"
        "genai.Client = Boom\n"
        "import brewmail.agent, brewmail.rag, brewmail.llm\n"
        "assert not brewmail.rag.retriever.ready\n"
        "print('clean')\n"
    )
    env = {**__import__("os").environ, "BREWMAIL_CHROMA_PATH": str(chroma_dir)}
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "clean" in r.stdout, r.stderr[-500:]
    assert not chroma_dir.exists(), "importing must not create the index"


def test_retrieval_before_build_fails_loudly():
    r = rag.Retriever(chroma_client=chromadb.EphemeralClient(), collection_name=f"t{uuid.uuid4().hex}")
    with pytest.raises(RuntimeError, match="build"):
        r.retrieve("anything")
    with pytest.raises(RuntimeError, match="build"):
        r.hybrid_retrieve("anything")


def test_load_on_empty_index_fails_loudly(tmp_path):
    r = rag.Retriever(docs_dir=str(tmp_path), chroma_client=chromadb.EphemeralClient(),
                      collection_name=f"t{uuid.uuid4().hex}")
    with pytest.raises(RuntimeError, match="empty"):
        r.load()


def fake_embed(text: str) -> list[float]:
    """Deterministic bag-of-words vector: similar words -> similar vectors. No network."""
    v = [0.0] * 32
    for tok in rag.tokenize(text):
        v[hash(tok) % 32] += 1.0
    return v


def test_build_then_retrieve_and_build_is_idempotent(tmp_path, monkeypatch):
    (tmp_path / "pause.md").write_text(
        "# Pause Policy\n\n## Duration\nYou can pause for up to 3 months.\n\n"
        "## How\nUse the Pause button in your account.\n", encoding="utf-8")
    (tmp_path / "ship.md").write_text(
        "# Shipping\n\n## Carrier\nWe ship with DHL and send a tracking number.\n", encoding="utf-8")
    embedded = []
    monkeypatch.setattr(llm, "embed", lambda t: embedded.append(t) or fake_embed(t))

    r = rag.Retriever(docs_dir=str(tmp_path), chroma_client=chromadb.EphemeralClient(),
                      collection_name=f"t{uuid.uuid4().hex}")
    assert not r.ready
    r.build()
    assert r.ready and len(embedded) == 3

    r.build()  # second run: nothing new to embed
    assert len(embedded) == 3

    hits = r.retrieve("pause duration months", top_k=3, min_similarity=0.0)
    assert hits and hits[0]["section"] == "Duration"
    assert r.bm25_search("DHL tracking")[0]["doc_title"] == "Shipping"
    assert r.hybrid_retrieve("pause duration", top_k=3, min_similarity=0.0)[0]["section"] == "Duration"
