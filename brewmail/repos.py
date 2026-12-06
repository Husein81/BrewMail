"""Identity and backend access.

The agent never reaches data through globals. Every tool receives a RequestContext
built by the caller from the auth system (session / JWT), never from the model or the
user's message. The repos enforce ownership themselves, so a tool that forgets a check
still can't leak another customer's data.

InMemory* classes are the fake backend for dev and tests. A real implementation
(Sprint 3) only has to satisfy the same two Protocols.
"""
import time
from dataclasses import dataclass
from typing import Protocol

from brewmail.config import OTHER_USER_EMAIL, TEST_USER_EMAIL


@dataclass(frozen=True)
class User:
    email: str


class OrdersRepo(Protocol):
    def get_for_user(self, user: User, order_id: str) -> dict | None:
        """The order's fields (status, tracking, eta), or None if it doesn't exist
        OR belongs to someone else. Callers can't tell the two apart, on purpose."""


class SubscriptionsRepo(Protocol):
    def status(self, user: User) -> str | None:
        """The user's own subscription status, or None if they have none."""

    def cancel(self, user: User) -> dict:
        """Cancel the user's own subscription. Idempotent: cancelling twice is the same as
        once. {"success": True} (plus "already_cancelled": True on a repeat) or {"error": ...}."""


class AuditLog(Protocol):
    def record(self, user: User, thread_id: str, action: str, outcome: str) -> None:
        """Append who did what, in which conversation, and how it ended. Never updated or deleted."""


@dataclass(frozen=True)
class RequestContext:
    """Everything a tool may know about who is asking. Passed into every tool."""
    user: User
    orders: OrdersRepo
    subscriptions: SubscriptionsRepo
    audit: AuditLog


# -----------------------------------------------------------------------------
# Fake in-memory backend
# -----------------------------------------------------------------------------

def _default_orders() -> dict:
    return {
        "12345": {"status": "shipped", "tracking": "DHL-ABC123", "eta": "2026-10-18",
                  "owner": TEST_USER_EMAIL},
        "67890": {"status": "processing", "tracking": None, "eta": "2026-10-22",
                  "owner": OTHER_USER_EMAIL},
        "11111": {"status": "delivered", "tracking": "DHL-ZZZ999", "eta": "2026-10-10",
                  "owner": TEST_USER_EMAIL},
    }


class InMemoryOrdersRepo:
    def __init__(self, orders: dict | None = None):
        self._orders = orders if orders is not None else _default_orders()

    def get_for_user(self, user: User, order_id: str) -> dict | None:
        order = self._orders.get(order_id)
        if order is None or order["owner"] != user.email:
            return None
        return {k: v for k, v in order.items() if k != "owner"}


class InMemorySubscriptionsRepo:
    def __init__(self, statuses: dict[str, str] | None = None):
        # email -> status. One subscription per customer.
        self._status = statuses if statuses is not None else {
            TEST_USER_EMAIL: "active", OTHER_USER_EMAIL: "active"}

    def status(self, user: User) -> str | None:
        return self._status.get(user.email)

    def cancel(self, user: User) -> dict:
        if user.email not in self._status:
            return {"error": "subscription_not_found"}
        if self._status[user.email] == "cancelled":
            return {"success": True, "already_cancelled": True}
        self._status[user.email] = "cancelled"
        return {"success": True}


class InMemoryAuditLog:
    def __init__(self):
        self.records: list[dict] = []

    def record(self, user: User, thread_id: str, action: str, outcome: str) -> None:
        self.records.append({"ts": time.time(), "user": user.email, "thread_id": thread_id,
                             "action": action, "outcome": outcome})


def make_test_context(email: str = TEST_USER_EMAIL,
                      orders: OrdersRepo | None = None,
                      subscriptions: SubscriptionsRepo | None = None,
                      audit: AuditLog | None = None) -> RequestContext:
    """A context over the fake backend. Pass the same repos to two contexts to model
    two signed-in users sharing one backend."""
    return RequestContext(
        user=User(email=email),
        orders=orders if orders is not None else InMemoryOrdersRepo(),
        subscriptions=subscriptions if subscriptions is not None else InMemorySubscriptionsRepo(),
        audit=audit if audit is not None else InMemoryAuditLog(),
    )
