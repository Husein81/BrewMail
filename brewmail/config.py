"""Central settings. Everything tunable lives here and can be overridden by an env var.

Secrets (GEMINI_API_KEY) come from the environment or a local .env file, never from code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(env_name: str, default: str) -> str:
    """A path from env (absolute, or relative to the repo root)."""
    p = Path(os.getenv(env_name, default))
    return str(p if p.is_absolute() else ROOT / p)


# --- Secrets -----------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # required; checked by require_api_key()

# --- Models ------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("BREWMAIL_EMBEDDING_MODEL", "gemini-embedding-001")
GENERATION_MODEL = os.getenv("BREWMAIL_GENERATION_MODEL", "gemini-3.1-flash-lite")

# --- Paths -------------------------------------------------------------------
CHROMA_PATH = _path("BREWMAIL_CHROMA_PATH", "chroma_db")
DOCS_DIR = _path("BREWMAIL_DOCS_DIR", "docs")
COLLECTION_NAME = os.getenv("BREWMAIL_COLLECTION", "brewmail_docs")

# --- Retrieval thresholds ----------------------------------------------------
MIN_SIMILARITY = 0.6            # default cut-off for retrieve()
RETRIEVAL_TOP_K = 10            # candidates fetched before reranking
RETRIEVAL_MIN_SIMILARITY = 0.4  # looser cut-off used by the agent and rag.answer()

# --- LLM call resilience (see brewmail/llm.py) ---------------------------------
LLM_TIMEOUT_S = float(os.getenv("BREWMAIL_LLM_TIMEOUT_S", "30"))        # per HTTP request
LLM_MAX_ATTEMPTS = int(os.getenv("BREWMAIL_LLM_MAX_ATTEMPTS", "4"))     # tries per call
LLM_BASE_DELAY_S = float(os.getenv("BREWMAIL_LLM_BASE_DELAY_S", "1.0"))  # backoff: base * 2**n
LLM_MAX_DELAY_S = float(os.getenv("BREWMAIL_LLM_MAX_DELAY_S", "10.0"))  # cap on one backoff
LLM_BUDGET_S = float(os.getenv("BREWMAIL_LLM_BUDGET_S", "45"))          # give up after this long in total

# --- State: sessions, audit log, expiry --------------------------------------------
DB_PATH = _path("BREWMAIL_DB_PATH", "data/brewmail.db")                      # SQLite (dev); Postgres/Redis in prod
SESSION_TTL_S = int(os.getenv("BREWMAIL_SESSION_TTL_S", str(24 * 3600)))      # idle conversation is forgotten after this
PENDING_CANCEL_TTL_S = int(os.getenv("BREWMAIL_PENDING_CANCEL_TTL_S", "300"))  # a "reply yes" request goes stale after 5 min
SESSION_LEASE_S = int(os.getenv("BREWMAIL_SESSION_LEASE_S", "90"))            # one turn per thread at a time; lease frees itself

# --- Abuse protection (brewmail/guardrails.py) ---------------------------------
MAX_INPUT_CHARS = int(os.getenv("BREWMAIL_MAX_INPUT_CHARS", "2000"))
RATE_LIMIT_MESSAGES = int(os.getenv("BREWMAIL_RATE_LIMIT_MESSAGES", "20"))     # per user ...
RATE_LIMIT_WINDOW_S = int(os.getenv("BREWMAIL_RATE_LIMIT_WINDOW_S", "300"))    # ... per 5 minutes
USER_DAILY_TOKEN_BUDGET = int(os.getenv("BREWMAIL_USER_DAILY_TOKENS", "300000"))   # rolling 24 h; one turn can overshoot
GLOBAL_DAILY_TOKEN_ALARM = int(os.getenv("BREWMAIL_GLOBAL_TOKEN_ALARM", "2000000"))  # log CRITICAL (wire to paging)
GLOBAL_DAILY_TOKEN_CAP = int(os.getenv("BREWMAIL_GLOBAL_TOKEN_CAP", "5000000"))      # hard stop: refuse new turns
ALARM_REPEAT_S = 3600                                                          # re-alarm at most hourly

# --- Retention (see PRIVACY.md) -------------------------------------------------
AUDIT_RETENTION_DAYS = int(os.getenv("BREWMAIL_AUDIT_RETENTION_DAYS", "365"))
USAGE_RETENTION_S = 2 * 24 * 3600

# --- Agent limits ------------------------------------------------------------
MAX_TOOL_CALLS_PER_TURN = int(os.getenv("BREWMAIL_MAX_TOOL_CALLS", "5"))

# --- Dev / test identity (replaced by real auth in Sprint 1) ------------------
TEST_USER_EMAIL = os.getenv("BREWMAIL_TEST_USER_EMAIL", "test.customer@example.com")
OTHER_USER_EMAIL = "ceo@brewmail.com"


def require_api_key() -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return GEMINI_API_KEY
