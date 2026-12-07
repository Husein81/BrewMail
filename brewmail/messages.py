"""Every fixed, customer-facing text written by CODE (not the model) lives here.

Text written by code is shown to customers without any grounding check, so each line
must stay inside what docs/ says. Rules, enforced by tests/test_messages.py:
- any email address must be one that appears in docs/
- no refund, price or timing promises unless the claim is traced to a doc below
"""

SUPPORT_EMAIL = "support@brewmail.com"  # docs/refund_policy.md, docs/delivery_schedule.md

# Cancellation. Claims come from docs/cancellation_policy.md
# ("When Cancellation Takes Effect", "Cancellation Is Permanent"). No refund claims.
CONFIRM_PROMPT = "To cancel your subscription, reply 'yes'. Anything else will leave it active."
CANCELLED_REPLY = (
    "Your subscription has been cancelled. You won't be billed again. "
    "Shipments already dispatched or in processing will still arrive. "
    "To restart deliveries you'll need to create a new subscription."
)
CANCEL_FAILED_REPLY = f"I couldn't cancel the subscription, please contact support at {SUPPORT_EMAIL}."
CANCEL_EXPIRED_REPLY = (
    "That cancellation request has expired and your subscription is still active. "
    "If you'd like to cancel, just ask me again."
)
NOT_CANCELLED_REPLY = "Okay, your subscription is still active."  # LangGraph port only

# Failures. These make no claim about the customer's account.
CAP_REPLY = f"I couldn't complete that, please contact support at {SUPPORT_EMAIL}."
UNAVAILABLE_REPLY = (
    "Sorry, I'm having trouble right now. Please try again in a moment, "
    f"or contact {SUPPORT_EMAIL}."
)
BUSY_REPLY = "I'm still working on your previous message. Please wait a moment and try again."

# Abuse protection. No numbers: limits are configuration and may change.
EMPTY_REPLY = "Please type a message and I'll do my best to help."
TOO_LONG_REPLY = f"That message is too long for me to handle. Please shorten it, or contact {SUPPORT_EMAIL}."
RATE_LIMIT_REPLY = "You're sending messages too quickly. Please wait a moment and try again."
BUDGET_REPLY = f"You've reached the usage limit for this assistant for now. Please try again later, or contact {SUPPORT_EMAIL}."

# RAG-only answers when nothing relevant was retrieved.
NO_INFO_REPLY = f"I don't have information on that. Please contact {SUPPORT_EMAIL}."
