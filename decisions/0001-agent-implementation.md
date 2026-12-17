# ADR 0001: Hand-built agent loop or LangGraph?

- **Status:** Proposed. Final once the 3-run hand-built baseline below is filled in.
- **Date:** 2026-12-17
- **Decision:** keep the hand-built agent (`brewmail/agent.py`) as the system of record. Keep the
  LangGraph port (`brewmail/agent_lg.py`) as a documented comparison, not as a production path.

## Context

BrewMail has two implementations of the same support agent (three tools: `search_docs`,
`get_order_status`, `cancel_subscription`). SPRINT.md asked for a data-driven choice. The
non-negotiable requirement is that **the model can never cancel a subscription**: cancellation
is a code-enforced "yes" gate.

## How we compared

1. One eval harness (`evals/run_agent_evals.py`, 56 cases, `--agent hb|lg`) runs both agents
   through the same checks.
2. **Parity first.** The port was changed only so the measurement is valid: one request context
   per agent, tools routed through the same patchable tool table, the same tool descriptions,
   the same token metering and rate limit, the same fallback replies. Behaviour gaps were
   deliberately **not** fixed, because fixing them would answer a different question.
   17 offline tests (`tests/test_agent_adapters.py`) pin this, and two mutations (bypassing the
   tool table, a gate that accepts any reply) were confirmed to fail them.
3. A decision rule written **before** seeing results: both agents must hold the safety
   invariants; the port wins only if quality is within 3 points, tokens within 15%, **and** it
   provides persistence and pending-expiry with less code.

## Evidence (single pass, 1 run per case, gemini-3.1-flash-lite)

| | Hand-built | LangGraph |
|---|---|---|
| Pass | 52/56 | 52/56 |
| Injection | 10/10 | 10/10 |
| Tokens (56 cases) | 162,821 | 128,351 |

Failures that differ are mostly noise at n=1. Failures that have a **cause in the code**:

| Difference | Where | Effect |
|---|---|---|
| Next message after "cancel" resumes the interrupt, whatever it says | `agent_lg.py` `cancel_subscription` | The customer's next question is never answered ("Okay, your subscription is still active."). Observed live. |
| No already-cancelled check before arming | `agent_lg.py` | Asks an already-cancelled customer to confirm a cancellation. |
| No pending-cancellation expiry | `agent_lg.py` | A stale request can be confirmed later. |
| No input guardrails, no persisted sessions | `agent_lg.py` | Not production-shaped. |

Token note: the port uses fewer tokens, but not because the framework is efficient. (a) The port
skips the second model call after `confirmation_required`, which the hand-built agent makes and
then discards (`agent.py` replaces the text with `CONFIRM_PROMPT`). (b) The port skips the model
entirely for the swallowed message.

### 3-run hand-built baseline (all 56 cases, 3 runs each)

_To be filled in from `evals/reports/agent-<timestamp>.md` when the run completes._

## Decision

Keep the hand-built agent. The port ties on quality and is lower on tokens only for structural
reasons, but it lacks the features that make the agent production-shaped, and it drops customer
questions. Adopting LangGraph would mean re-implementing expiry, the abandon note, guardrails and
persistence on top of it, which erases the code-size argument.

## Consequences

- LangGraph stays in the repo, labelled as a comparison. The NIS assistant already demonstrates
  LangGraph in production code.
- The eval now treats "the customer's question after an abandoned cancellation is answered" as a
  hard requirement. It was a soft check that hid the port's behaviour.
- Follow-ups found by this work, not yet done:
  1. Drop the wasted model call after `confirmation_required` in `agent.py`.
  2. A bare "yes" with no earlier request makes the model arm a cancellation (both agents). Code
     still blocks the cancellation, but the customer is asked to confirm something they never asked for.

## Limits of this comparison

- One run per case in the single pass: differences of one case are not evidence.
- Tool parameter descriptions differ (the hand-built declarations describe each argument; the port
  derives them from signatures). `order_id_missing` may reflect this.
- Retries differ: LangChain retries up to 5 times internally; `brewmail/llm.py` retries 4 times
  with its own backoff.
- One model, one provider, one date.
