# Privacy and logging policy

What the assistant stores, where, for how long, and what never reaches a log.
Enforced by `tests/test_guardrails.py` (and `tests/test_persistence.py` for expiry).

## What is stored

| Data | Where | Kept for | Why |
|---|---|---|---|
| Conversation (customer messages, replies, tool results) | `sessions` table | **24 h idle**, then forgotten (`BREWMAIL_SESSION_TTL_S`; `purge_expired()` deletes) | Needed so a follow-up or a "yes" has context |
| Audit records (who, when, which thread, what: cancel requested / executed / expired) | `audit_log` table, append-only | **365 days** (`BREWMAIL_AUDIT_RETENTION_DAYS`; `purge_older_than()` is the only deleter) | Disputes: "I never cancelled" |
| Message counts and token usage per user | `usage_events` table | **48 h** (`purge()`); limits only need 24 h | Rate limit and spend caps |
| Docs knowledge base | `docs/`, `chroma_db/` | n/a | Public policy text, no customer data |

The audit log holds the customer's email and a thread id, never message text.

## What is logged

- **Never**: the text of a customer message or a model reply. Tests assert this.
- **INFO**: events and outcomes only: tool name and `ok=True/False`, gate decisions, refusal *reasons* (no user identity).
- **DEBUG** (off in production): tool arguments and a result preview.
- **Safety net**: every log line, including tracebacks, goes through `brewmail/pii.py` `redact()`, which masks emails, card-shaped numbers, phone numbers and street addresses. This is pattern matching and will miss things; the real protection is the rule above.
- Entry points call `setup_logging()`. Library code must use `logging`, not `print`, on the request path.

## Known gaps

- Tracking numbers and order ids are not redacted (they are not directly identifying without the account).
- The sessions table holds raw conversation text for up to 24 h. In production it needs encryption at rest and access control at the database level.
- Eval reports (Sprint 2b) will contain transcripts of *synthetic* test users only. Never point the eval runner at real customer conversations.
