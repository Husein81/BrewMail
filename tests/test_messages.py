"""Fixed customer-facing texts: one home (messages.py), and they stay inside what docs/ says."""
import re
from pathlib import Path

from brewmail import agent, messages
from brewmail.config import DOCS_DIR, ROOT

TEXTS = {n: v for n, v in vars(messages).items() if n.isupper() and isinstance(v, str)}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def docs_text():
    return "\n".join(p.read_text(encoding="utf-8") for p in Path(DOCS_DIR).glob("*.md"))


def test_every_email_in_a_fixed_text_appears_in_the_docs():
    docs = docs_text()
    for name, text in TEXTS.items():
        for email in (e.rstrip(".") for e in EMAIL.findall(text)):
            assert email in docs, f"{name} mentions {email}, which no doc does"


def test_fixed_texts_make_no_money_or_refund_promises():
    for name, text in TEXTS.items():
        assert not re.search(r"refund|\$|£|€|\d+\s*(days|hours)", text, re.IGNORECASE), name


def test_cancelled_reply_claims_match_the_cancellation_policy():
    policy = (Path(DOCS_DIR) / "cancellation_policy.md").read_text(encoding="utf-8").lower()
    for phrase in ["dispatched", "processing", "new subscription"]:
        assert phrase in policy and phrase in messages.CANCELLED_REPLY.lower(), phrase


def test_agent_reexports_the_same_texts():
    for name in ["CANCELLED_REPLY", "CONFIRM_PROMPT", "CAP_REPLY", "UNAVAILABLE_REPLY",
                 "CANCEL_EXPIRED_REPLY", "CANCEL_FAILED_REPLY", "BUSY_REPLY"]:
        assert getattr(agent, name) is getattr(messages, name), name


def test_no_other_module_defines_its_own_fixed_reply():
    for f in Path(ROOT, "brewmail").rglob("*.py"):
        if f.name == "messages.py":
            continue
        assert not re.search(r"^[A-Z_]+_REPLY\s*=", f.read_text(encoding="utf-8"), re.MULTILINE), f
