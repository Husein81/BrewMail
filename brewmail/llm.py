"""The one place that talks to Gemini: lazy client, timeout, retry with backoff + jitter.

Every model call (generate, embed) goes through call_with_retry(), so a flaky network or
a rate limit costs a short delay instead of a crash. When retries run out it raises
LLMUnavailable; callers decide the fallback (rerank -> top semantic hits, agent -> canned reply).
"""
import contextvars
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Callable, TypeVar

import httpx
from google import genai
from google.genai import errors, types

from brewmail.config import (
    EMBEDDING_MODEL, GENERATION_MODEL, LLM_BASE_DELAY_S, LLM_BUDGET_S, LLM_MAX_ATTEMPTS,
    LLM_MAX_DELAY_S, LLM_TIMEOUT_S, require_api_key,
)

log = logging.getLogger(__name__)
T = TypeVar("T")

_client: genai.Client | None = None


@dataclass
class UsageMeter:
    """Counts model tokens for one customer turn. chat() sets it; generate() adds to it."""
    tokens: int = 0
    failures: list[str] = field(default_factory=list)  # e.g. "ClientError 429": why a call failed, for eval reports


# Embedding calls report no token counts, so only generate_content is metered
# (embeddings are a tiny fraction of the cost).
current_meter: contextvars.ContextVar[UsageMeter | None] = contextvars.ContextVar("current_meter", default=None)


class LLMUnavailable(Exception):
    """The model could not be reached after retrying (network, timeout, 5xx, rate limit)."""


def get_client() -> genai.Client:
    """The shared client, created on first use (so importing this module needs no API key)."""
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=require_api_key(),
            http_options=types.HttpOptions(timeout=int(LLM_TIMEOUT_S * 1000)),
        )
    return _client


def set_client(client: genai.Client | None) -> None:
    """Swap the shared client (tests point it at a dead server). None resets it."""
    global _client
    _client = client


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, errors.ServerError):                  # 5xx
        return True
    if isinstance(exc, errors.ClientError):                  # 4xx: only "slow down" / "timed out"
        return exc.code in (408, 429)
    return isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError))


def _backoff(attempt: int) -> float:
    """Exponential backoff with full jitter: random in [0, min(cap, base * 2**attempt)]."""
    return random.uniform(0, min(LLM_MAX_DELAY_S, LLM_BASE_DELAY_S * 2 ** attempt))


# Tests replace this so retries don't actually sleep.
_sleep: Callable[[float], None] = time.sleep


def call_with_retry(fn: Callable[[], T], *, what: str = "LLM call") -> T:
    """Run fn(); retry transient failures. Permanent errors (bad request, bad key) raise as-is."""
    start = time.monotonic()
    last: Exception | None = None
    for attempt in range(LLM_MAX_ATTEMPTS):
        try:
            return fn()
        except Exception as e:
            meter = current_meter.get()
            if meter is not None:  # record the cause (type + HTTP code only, never the message)
                meter.failures.append(f"{type(e).__name__} {getattr(e, 'code', '')}".strip())
            if not _is_retryable(e):
                raise
            last = e
            delay = _backoff(attempt)
            out_of_tries = attempt == LLM_MAX_ATTEMPTS - 1
            out_of_time = time.monotonic() - start + delay > LLM_BUDGET_S
            log.warning("%s failed (%s: %s); attempt %d/%d", what, type(e).__name__,
                        str(e)[:120], attempt + 1, LLM_MAX_ATTEMPTS)
            if out_of_tries or out_of_time:
                break
            _sleep(delay)
    raise LLMUnavailable(f"{what} failed after retries: {type(last).__name__}") from last


def generate(contents, config: types.GenerateContentConfig, model: str = GENERATION_MODEL):
    """generate_content with retries. Tokens are added to the current UsageMeter, if any."""
    response = call_with_retry(
        lambda: get_client().models.generate_content(model=model, contents=contents, config=config),
        what="generate_content",
    )
    meter = current_meter.get()
    if meter is not None:
        meter.tokens += getattr(getattr(response, "usage_metadata", None), "total_token_count", 0) or 0
    return response


def embed(text: str) -> list[float]:
    """Embed a string with retries. Returns a plain Python list (Chroma doesn't take numpy)."""
    response = call_with_retry(
        lambda: get_client().models.embed_content(model=EMBEDDING_MODEL, contents=text),
        what="embed_content",
    )
    return list(response.embeddings[0].values)
