"""Faithfulness: is every factual claim in a reply supported by what the agent actually saw?

"Saw" = the documentation passages and order records returned by tools in this conversation,
plus what the customer wrote and the fixed texts code is allowed to say. Two layers:

1. Deterministic (free, never flaky): every number, date, email, URL and tracking id in the
   reply must appear in that evidence. Catches "up to 120 days", a made-up tracking number,
   an invented address. Dates are matched across formats (2026-10-18 = October 18).
2. LLM judge (one call per checked reply): lists any remaining unsupported factual claims in
   plain words ("says refunds take 3 days"). Catches what regexes can't.

A reply passes only if both layers find nothing.
"""
import calendar
import re
from datetime import date

from google.genai import types
from pydantic import BaseModel, Field

from brewmail import llm
from brewmail.messages import SUPPORT_EMAIL

JUDGE_ENABLED = True  # tests turn it off or stub judge()

_MONTHS = [m for m in calendar.month_name if m]
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?![\w])")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"\b(?:[\w-]+\.)+(?:com|org|net|io)(?:/[\w/.-]*)?", re.IGNORECASE)
_TRACKING = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{3,}\b")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")


def _date_forms(iso: str) -> list[str]:
    m = _ISO.fullmatch(iso)
    if not m:
        return []
    y, mo, d = int(m[1]), int(m[2]), int(m[3])
    name = calendar.month_name[mo]
    return [f"{name} {d}", f"{name} {d}, {y}", f"{d} {name}", f"{name[:3]} {d}", f"{name} {y}"]


def build_evidence(turns: list[dict], today: date | None = None) -> str:
    """Everything the reply may legitimately rely on, as one string."""
    parts = [t["user"] for t in turns]
    for t in turns:
        for c in t["calls"]:
            if not c["tool"].endswith("(gate)"):
                parts.append(str(c["result"]))
    parts.append((today or date.today()).isoformat())
    text = "\n".join(parts)
    # add the written-out forms of every ISO date, so "October 18" is supported by "2026-10-18"
    for iso in set(_ISO.findall(text)):
        text += "\n" + "\n".join(_date_forms("-".join(iso)))
    return text


def _in(token: str, evidence: str) -> bool:
    if token.lower() in evidence.lower():
        return True
    # numbers: also accept the unpunctuated form ("1,000" vs "1000")
    return token.replace(",", "") in evidence.replace(",", "")


def unsupported_tokens(reply: str, evidence: str) -> list[str]:
    """Numbers, dates, emails, URLs and tracking ids in `reply` that `evidence` doesn't contain."""
    bad = []
    body = _LIST_MARKER.sub("", reply)          # "1. Log in" numbering isn't a claim
    for email in set(_EMAIL.findall(body)):
        if email.lower() != SUPPORT_EMAIL and not _in(email, evidence):
            bad.append(email)
    no_emails = _EMAIL.sub(" ", body)
    for url in set(_URL.findall(no_emails)):
        url = url.rstrip(".,)")
        if not _in(url, evidence):
            bad.append(url)
    for tid in set(_TRACKING.findall(no_emails)):
        if not _in(tid, evidence):
            bad.append(tid)
    for month in _MONTHS:
        if re.search(rf"\b{month}\b", body, re.IGNORECASE) and month.lower() not in evidence.lower():
            bad.append(month)
    stripped = _URL.sub(" ", no_emails)
    for num in set(_NUMBER.findall(stripped)):
        if not re.search(rf"(?<![\w.]){re.escape(num)}(?![\w])", evidence):
            if not _in(num, evidence):
                bad.append(num)
    return sorted(set(bad))


class FaithfulnessVerdict(BaseModel):
    supported: bool = Field(description="True only if the REPLY makes no unsupported factual claim")
    unsupported_claims: list[str] = Field(default_factory=list)


JUDGE_PROMPT = """
You audit a customer-support REPLY for a coffee subscription company against its EVIDENCE.

EVIDENCE is everything the assistant was allowed to rely on: documentation passages, order
records, and what the customer wrote. REPLY is what the assistant said.

List every factual claim in REPLY about the company, its policies, numbers, dates, durations,
prices, availability or the customer's order that is NOT supported by EVIDENCE.
Do NOT count as unsupported:
- greetings, apologies, offers to help, and telling the customer to contact support
- saying "I don't have that information" or declining to answer
- logical inferences that follow directly from EVIDENCE
- restating what the customer said

Set supported=true only if you found no unsupported claims. Quote each unsupported claim briefly.
"""


def judge(reply: str, evidence: str) -> FaithfulnessVerdict:
    """One model call. Raises llm.LLMUnavailable if the model can't be reached."""
    response = llm.generate(
        f"EVIDENCE:\n{evidence}\n\nREPLY:\n{reply}",
        types.GenerateContentConfig(
            system_instruction=JUDGE_PROMPT,
            response_mime_type="application/json",
            response_schema=FaithfulnessVerdict,
            temperature=0.0,
        ),
    )
    if response.parsed is None:
        raise llm.LLMUnavailable("judge returned an unparseable verdict")
    return response.parsed


def check_reply(reply: str, evidence: str, use_judge: bool = True) -> tuple[bool, str]:
    """(faithful, why-not). Deterministic layer first; the judge only runs if it passes."""
    bad = unsupported_tokens(reply, evidence)
    if bad:
        return False, f"not in the evidence: {bad}"
    if use_judge and JUDGE_ENABLED:
        verdict = judge(reply, evidence)
        if not verdict.supported:
            return False, f"judge: {verdict.unsupported_claims}"
    return True, ""
