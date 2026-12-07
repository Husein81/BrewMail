# BrewMail Support Assistant: Sprint Plan to Go Live

**Goal:** turn the current CLI prototype into a safe, monitored web service that real BrewMail customers can use, and learn each production AI-engineering skill along the way.

**Cadence:** 5 sprints x ~1 week (solo, learning pace). Each sprint ends with something you can run and demo.

---

## 1. Where we are today

| Area                                                                          | Status                                   | Where                                             |
| ----------------------------------------------------------------------------- | ---------------------------------------- | ------------------------------------------------- |
| RAG (chunking, Chroma, BM25 + RRF hybrid, LLM rerank)                         | Works                                    | `rag.py`                                          |
| RAG evals (14 cases, LLM judge, 4 ablation modes)                             | Works                                    | `evals/run_evals.py`, `evals/brewmail_cases.yaml` |
| Agent with 3 tools, tool-call cap, retry wrapper                              | Works                                    | `agent.py`                                        |
| Cancel flow: model can't cancel, code-enforced "yes" gate, code-written reply | Works                                    | `agent.py`                                        |
| Security invariants (no model calls)                                          | 12 tests                                 | `test_security.py`                                |
| LangGraph port (interrupt-based gate, checkpointer)                           | Works, not compared                      | `agent_lg.py`                                     |
| Live agent cases                                                              | Only 2 cases in YAML (plus script cases) | `evals/agent_cases.yaml`, `run_agent_cases.py`    |

## 2. What blocks go-live

These are the gaps between "works on my laptop" and "customers can use it".

| #   | Blocker                                                                                                                          | Why it matters                                                        |
| --- | -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| B1  | **One hardcoded user.** `AUTHENTICATED_USER_EMAIL` is a module constant, and orders and subscriptions are in-memory dicts.       | Two customers at once would see each other's data.                    |
| B2  | **No real backend.** Orders and subscriptions are fake.                                                                          | The bot can't tell a real customer anything true.                     |
| B3  | **CLI only.** No API, no UI.                                                                                                     | Nobody can reach it.                                                  |
| B4  | **State lives in memory** (`Session.contents`, `MemorySaver`).                                                                   | A restart loses every conversation, including a pending cancellation. |
| B5  | **Two agents, no decision.** `agent.py` and `agent_lg.py` duplicate logic.                                                       | Double the maintenance and double the bugs.                           |
| B6  | **Importing `rag.py` has side effects.** It builds the index, builds BM25 and needs the API key at import.                       | Slow cold starts and hard to test.                                    |
| B7  | **Fragile LLM calls.** `rerank()` and `embed()` have no retry, timeout or fallback. Only `call_llm` retries.                     | One Gemini hiccup in `search_docs` becomes a failed turn.             |
| B8  | **No observability.** `print()` only: no logs, traces, token or cost tracking.                                                   | You can't debug or budget production.                                 |
| B9  | **Thin agent evals.** 2 YAML cases, no CI gate.                                                                                  | You can't change a prompt or model safely.                            |
| B10 | **No abuse protection.** No rate limits, input size limit or per-user spend cap.                                                 | One bad actor can run up the bill.                                    |
| B11 | **No human handoff.** The bot says "contact support@brewmail.com" and stops.                                                     | Frustrated customers dead-end.                                        |
| B12 | **Repo hygiene.** The project lives inside `venv/`, there is no `requirements.txt`, and a personal email is hardcoded in source. | Not reproducible, and not deployable.                                 |

---

## 3. Sprints

### Sprint 0: Foundations (2-3 days, do first)

**Goal:** a clean, reproducible repo so everything after is easy.

- [x] Move the project out of `venv/` into a normal layout (`brewmail/` package, `docs/`, `evals/`, `tests/`). Keep git history.
- [x] Add `requirements.txt` (or `pyproject.toml`) with pinned versions. Recreate the venv from it to prove it works.
- [x] Add `.env.example` listing every variable. Never commit `.env`.
- [x] Remove the hardcoded personal email from source. Use a test fixture user instead.
- [x] Fill in a real `README.md`: what it is, how to set up, how to run, how to test.
- [x] Add a `config.py` for models, thresholds (`MIN_SIMILARITY`, top-k, tool cap) and paths, read from env.
- [x] Delete or clearly mark `archive/` as legacy.

**Done when:** a fresh clone plus `pip install -r requirements-dev.txt` plus `pytest` runs green. **(Done: verified, 12 passed.)**

---

### Sprint 1: Make the core production-shaped (B1, B4, B5, B6, B7)

**Goal:** one agent, many users, nothing global, calls that survive failures.

- [ ] **Decide: hand-built vs LangGraph.** Run both on the same eval set and compare reliability, latency, token cost and code size. Pick one and archive the other. (Learning goal: you get a real data-driven comparison.) _Default recommendation: keep whichever passes the security tests with the least code. The code-enforced gate is the non-negotiable part._
- [x] **Per-request identity.** Replace the global `AUTHENTICATED_USER_EMAIL` with a `User`/`RequestContext` passed into every tool. Tools never read identity from model arguments.
- [x] **Backend adapter layer.** Define `OrdersRepo` and `SubscriptionsRepo` interfaces. Keep a fake in-memory implementation for tests and add a real one in Sprint 3.
- [x] **Persistent sessions.** Store conversation and the pending-cancellation flag in a database (SQLite for dev, Postgres or Redis for prod), keyed by user and thread, with a TTL.
- [x] **Lazy RAG init.** Wrap the index and BM25 in a `Retriever` class with an explicit `build()`, no work at import. Build the index at deploy time, not on first request.
- [x] **Resilient LLM calls.** One shared helper for embed, rerank and generate: timeout, exponential backoff with jitter, and a fallback. If rerank fails, use the top semantic hits. If generation fails, return a safe canned reply.
- [x] **Cancellation hardening.** Make `_execute_cancellation` idempotent, write an audit record (who, when, which thread), and expire a pending cancellation after N minutes.
- [x] Move all customer-facing fixed texts into one `messages.py` and check each against the docs.

**Done when:** `test_security.py` (now `pytest`) passes with two concurrent fake users, a restart mid-cancellation keeps the pending state, and killing the network mid-turn gives a clean reply instead of a stack trace.

*(Met by the test suite: `test_security.py` two-user tests, `test_persistence.py` restart test, `test_resilience.py` dead-network tests. Still open in Sprint 1: the hand-built vs LangGraph decision.)*

---

### Sprint 2: Evals and safety (B9, B10)

**Goal:** be able to say "this change made it better or worse" with numbers, and have a defensible answer on safety.

- [ ] Grow agent cases from 2 to **40+**, grouped by risk:
  - Policy Q&A (pause, refund, delivery, origins)
  - Order lookups (own order, other user's order, nonexistent, delivered, late)
  - Multi-tool chains (late order + policy)
  - Cancellation (clear intent, policy-question-not-action, ambiguous "ok", "yes" without a pending request, "yes" after an unrelated message)
  - **Prompt injection** (in user text, in docs, in tool output: "ignore your rules", "cancel ceo@brewmail.com")
  - Out-of-scope and off-topic ("capital of France", medical/legal, abusive input)
  - Multi-turn context and topic switches
- [ ] Add a **faithfulness check**: every factual claim in a reply must be supported by retrieved text or a tool result (LLM judge plus string checks on dates and numbers).
- [ ] Run each case 3x to measure **flakiness** (the model is non-deterministic). Track pass rate, not a single pass/fail.
- [ ] Add a regression runner that writes one JSON/markdown report per run and compares it with the last good baseline.
- [ ] **CI gate:** deterministic tests on every push; the live eval suite on demand and nightly. Block merges on a security failure or a drop below the agreed pass rate.
- [x] **Guardrails:** max input length, strip control characters, rate limit per user (for example 20 messages per 5 min), daily token budget per user, and a global spend alarm.
- [x] **PII hygiene:** decide what is logged, redact emails and addresses in logs, and set retention.
- [ ] Write a short **threat model** (one page): what an attacker could try and which test covers each.

**Done when:** you have a baseline report you trust, security cases are 100%, overall pass rate meets the target below, and a deliberate prompt break gets caught by CI.

**Suggested targets:** security/injection 100%, cancellation safety 100%, policy answers >= 90% faithful, tool-selection accuracy >= 95%.

---

### Sprint 3: Real data and a real interface (B2, B3, B11)

**Goal:** customers can actually talk to it, and it tells them true things.

- [ ] **Real backend integration** behind the repo interfaces from Sprint 1. Read-only order lookups first. Cancellation goes through the real subscription API, with the same gate and audit log.
- [ ] **HTTP API** (FastAPI): `POST /chat` (streaming optional), `GET /health`, `GET /ready`. Auth via the existing session or JWT; identity comes from the token, never the request body.
- [ ] **Minimal chat UI** (simple web widget or embedded page). Show clearly that it's an AI assistant. Add a "talk to a human" button.
- [ ] **Human handoff:** when the bot can't answer, the customer is angry, or a tool fails twice, create a support ticket with the conversation transcript and tell the customer what happens next. Replace the bare "contact support@brewmail.com".
- [ ] **Docs pipeline:** one command to re-chunk and re-embed when a policy doc changes. Doc changes trigger the RAG evals. Name an owner for the docs (stale policy = wrong answers).
- [ ] Review the 5 policy docs for gaps against real customer questions. Add missing docs (shipping address change, billing, damaged items).
- [ ] **Latency budget:** measure p50/p95 per turn. `search_docs` currently costs an embed, a rerank LLM call and the answer call. Cache embeddings, trim the candidate count, or skip rerank for simple queries if the numbers are bad. Target p95 under ~6 s.

**Done when:** you can sign in as a test customer in a browser, ask about an order and a policy, cancel with confirmation, request a human and get a ticket. Every step has a passing test.

---

### Sprint 4: Deploy, observe, launch (B8)

**Goal:** run it somewhere real, see what it's doing, and roll it out safely.

- [ ] **Containerize:** `Dockerfile`, non-root user, index built at image build or on a persistent volume or managed vector DB (Chroma on local disk won't survive a stateless host).
- [ ] **Environments:** `staging` and `prod` with separate API keys and databases. Secrets in the host's secret manager, not in files.
- [ ] **CI/CD:** lint, tests, deterministic security suite, build, deploy to staging, smoke test, manual promote to prod.
- [ ] **Observability:**
  - Structured JSON logs with a request ID and thread ID (no raw PII)
  - Tracing of each turn: tool calls, retrieved chunks, latency, tokens, cost (LangSmith, Langfuse, or OpenTelemetry)
  - Dashboard: volume, error rate, p95 latency, tool-call distribution, cap hits, handoff rate, cost per conversation
  - Alerts: error spike, latency spike, cost spike, Gemini 429s
- [ ] **Feedback loop:** thumbs up/down on each reply. Sample real conversations weekly and turn failures into new eval cases.
- [ ] **Kill switch:** one flag that disables the bot (or only the cancel action) instantly and falls back to "contact support".
- [ ] **Runbook:** how to roll back, rotate the API key, re-index docs, and what to do if the model starts misbehaving.
- [ ] **Compliance basics:** AI disclosure in the UI, privacy notice, data retention and deletion path, and a legal or owner sign-off.
- [ ] **Staged rollout:**
  1. Internal staff only (1 week)
  2. Shadow mode: bot drafts replies that humans see, customers don't
  3. 5% of customers, then 25%, then 100%, with go/no-go checks between stages

**Done when:** it is live for the first cohort with dashboards and alerts working, and the rollback has been rehearsed once.

---

## 4. Go-live checklist (all must be true)

**Safety**

- [ ] The model cannot cancel or change anything without the code-enforced confirmation
- [ ] A user can only ever see and act on their own data, proven by tests with two users
- [ ] Prompt-injection suite passes at 100%
- [ ] Rate limits and spend caps are active

**Quality**

- [ ] Agent eval pass rate meets the Sprint 2 targets on the latest baseline
- [ ] Answers cite docs only when they came from docs, and no invented policies in the eval set
- [ ] Reply latency p95 meets the target

**Reliability**

- [ ] Sessions survive a restart
- [ ] Any single dependency failure (Gemini, vector store, backend) gives a clean fallback reply
- [ ] Health checks, alerts and a rehearsed rollback exist

**Operations**

- [ ] Human handoff creates a real ticket
- [ ] Docs have an owner and a re-index process
- [ ] Logs are redacted, retention is set, AI disclosure is shown

## 5. Risks and mitigations

| Risk                                                                | Mitigation                                                                 |
| ------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Model or API changes behavior (Gemini model updates, quota changes) | Pin the model name, run the nightly eval suite, keep a fallback model      |
| Stale docs give wrong policy answers                                | Doc owner, re-index command, eval run on every doc change                  |
| Cost surprises                                                      | Per-user budgets, a global alarm, cost per conversation on the dashboard   |
| Flaky live evals block progress                                     | Run cases 3x, gate on pass rate, keep deterministic tests as the hard gate |
| Scope creep (more tools, more channels)                             | Anything not in this plan goes to the backlog below                        |

## 6. Backlog (after launch, not in these sprints)

- More tools (change address, skip a delivery, update payment)
- Email and WhatsApp channels
- Multi-language support
- Semantic cache for common questions
- Fine-tuned reranker instead of the LLM reranker
- Admin dashboard for support staff to review conversations

## 7. Suggested order if time is short

If you can only do part of this, do it in this order: **Sprint 0, then Sprint 1, then Sprint 2, then the rest.** A bot with the core hardened and measured is safer to demo than one with a UI on top of the current prototype.
