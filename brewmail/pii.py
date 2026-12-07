"""PII hygiene for logs. See PRIVACY.md for the full policy.

Rule 1: customer message text is never logged (it lives only in the sessions table, which
expires). Rule 2: anything that is logged passes through redact() as a safety net, because
exception messages and tool results can still carry an email or phone number.
Redaction is best-effort pattern matching, not a guarantee; Rule 1 is the real protection.
"""
import logging
import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# 13-19 digits, optionally grouped by spaces or dashes: payment-card shaped.
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
# Phone shapes: optional +country code, then 8+ digits in groups (so 5-digit order ids and
# ISO dates like 2026-10-18 are left alone).
_PHONE = re.compile(
    r"(?<![\w-])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)")
_ADDRESS = re.compile(
    r"\b\d{1,5}\s+(?:[A-Za-z][\w.'-]*\s+){1,3}"
    r"(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr|boulevard|blvd|court|ct|way|place|pl)\b\.?",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    text = _EMAIL.sub("[email]", text)
    text = _CARD.sub("[number]", text)
    text = _ADDRESS.sub("[address]", text)
    text = _PHONE.sub("[phone]", text)
    return text


class RedactingFormatter(logging.Formatter):
    """Redacts the whole rendered record, including the traceback."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def setup_logging(level: int = logging.INFO) -> None:
    """Call once from each entry point. Every log line goes through redact()."""
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingFormatter("%(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
