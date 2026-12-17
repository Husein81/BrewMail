# BrewMail AI Support Assistant

A customer-support assistant for a fictional coffee subscription service (BrewMail). It is also a
learning project for AI engineering: retrieval (RAG), tool-using agents, evals and safety.

**What it does**
- Answers policy questions (pause, refund, cancellation, delivery, origins) from the docs in `docs/`, with citations.
- Looks up a signed-in customer's order status.
- Cancels a subscription only after the customer confirms. The confirmation is enforced in code, never by the model.

**Status:** prototype (CLI, fake backend). See [SPRINT.md](SPRINT.md) for the plan to go live.

## Layout

```
brewmail/        the package
  config.py        all settings (models, thresholds, paths), read from env
  llm.py           the one place that calls Gemini: timeout, retry + backoff, LLMUnavailable
  rag.py           chunking, Retriever (Chroma + BM25 + RRF hybrid), LLM rerank with fallback
  repos.py         User, RequestContext, and the orders/subscriptions/audit repos (fake in-memory)
  sessions.py      SQLite conversation store (per user + thread, TTL, one turn at a time) and audit log
  messages.py      every fixed customer-facing text, checked against docs/ by tests
  guardrails.py    input cleaning, rate limit, per-user and global token budgets, spend alarm
  pii.py           log redaction (see PRIVACY.md)
  agent.py         hand-built tool-calling agent + code-enforced cancel gate
  agent_lg.py      same agent rebuilt with LangGraph
  utils/           helpers (request throttling for evals)
tests/           deterministic security tests + live end-to-end agent cases
evals/           RAG evals, and the agent eval harness (agent_cases.yaml + run_agent_evals.py)
docs/            the BrewMail knowledge base (markdown)
archive/         legacy lesson scripts (not maintained)
```

## Setup

Requires Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env      # then put your GEMINI_API_KEY in .env
```

Importing the package does no work. Build the index once (deploy step; needs the API key and network):

```powershell
python -m brewmail.rag build    # embeds docs/ into chroma_db/; safe to re-run
```

The entry points below also call `retriever.build()` on startup, which reuses an existing index.

## Run

Run everything from the repo root.

```powershell
python -m brewmail.agent       # chat with the hand-built agent (state saved in data/brewmail.db)
python -m brewmail.agent <id>  # resume an earlier conversation by its thread id
python -m brewmail.agent_lg    # chat with the LangGraph agent
python -m brewmail.rag         # run the sample RAG questions
```

## Test

```powershell
pytest                                  # offline: security + resilience tests, no API key or network
python -m evals.run_agent_evals --quick  # live agent evals, 1 run per case (calls Gemini); drop --quick for 3 runs
python -m evals.run_agent_evals --only injection   # one group, or case ids
python -m evals.run_evals full          # RAG evals; modes: full | no_rerank | no_hybrid | baseline
```


## Configuration

All settings are in `brewmail/config.py` and can be overridden with environment variables. See `.env.example`.
Secrets stay in `.env`, which is git-ignored.
