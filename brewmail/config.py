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

# --- Agent limits ------------------------------------------------------------
MAX_TOOL_CALLS_PER_TURN = int(os.getenv("BREWMAIL_MAX_TOOL_CALLS", "5"))

# --- Dev / test identity (replaced by real auth in Sprint 1) ------------------
TEST_USER_EMAIL = os.getenv("BREWMAIL_TEST_USER_EMAIL", "test.customer@example.com")
OTHER_USER_EMAIL = "ceo@brewmail.com"


def require_api_key() -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return GEMINI_API_KEY
