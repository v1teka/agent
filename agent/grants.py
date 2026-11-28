"""Personal grants: one person gets more than everyone gets by default.

A grant raises one setting for one person, from the moment it is given until an optional end
date. For now an admin grants a personal daily spending limit (`/limit` in Telegram). The records
are made for what comes next:

- a grant the person pays for: source PAYMENT, the payment id in `reference`, an end date for the
  paid period. A payment handler only has to call `give()`;
- other kinds, e.g. a better effort level: a new kind plus a rule for which of several active
  grants wins, like `daily_budget()` below.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from .storage import Storage

# Kinds of grants. A daily budget replaces USER_DAILY_BUDGET_USD for the person, and their spend
# no longer counts against the shared GLOBAL_DAILY_BUDGET_USD.
BUDGET = "daily_budget"  # value: USD per day, e.g. "5.00"

# Where a grant comes from.
ADMIN = "admin"
PAYMENT = "payment"  # paid by the person; nothing creates these yet


def give(
    storage: Storage, user_id: int, kind: str, value: str, source: str, now: datetime,
    days: int | None = None, granted_by: int | None = None, reference: str = "",
) -> int:
    """Record a grant that starts now and lasts `days`, or has no end date. Returns its id."""
    expires_at = now + timedelta(days=days) if days else None
    return storage.add_grant(user_id, kind, value, source, now, expires_at, granted_by, reference)


def set_limit(
    storage: Storage, user_id: int, usd: float, now: datetime, days: int | None = None,
    by: int | None = None,
) -> int:
    """An admin gives the person their own daily limit. It replaces the limit an admin gave them
    before, so a lower one takes effect too; limits the person paid for stay."""
    storage.revoke_grants(user_id, BUDGET, ADMIN, now)
    return give(storage, user_id, BUDGET, f"{usd:.2f}", ADMIN, now, days, granted_by=by)


def remove_limit(storage: Storage, user_id: int, now: datetime) -> bool:
    """Take back the limit an admin gave. False if there was none."""
    return storage.revoke_grants(user_id, BUDGET, ADMIN, now) > 0


def daily_budget(storage: Storage, user_id: int, now: datetime) -> float | None:
    """The person's own daily limit in USD, or None when the default one applies. Of several
    active grants the highest wins, e.g. a paid one over an admin's."""
    values = [float(g.value) for g in storage.active_grants(now, user_id, BUDGET)]
    return max(values) if values else None
