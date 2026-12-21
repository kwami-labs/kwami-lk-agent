"""Whether a provider's error means its account has no money or no quota left.

The voice already moves to the next model on any error; this only decides what
the app says about it. A spent account (Anthropic "credit balance is too low",
OpenAI "insufficient_quota", DeepSeek 402, a Google free tier's RESOURCE_EXHAUSTED)
will not come back by itself, so the user hears that it needs topping up rather
than "a hiccup".
"""

from __future__ import annotations

from typing import Any

#: Words the providers use for a spent account, lower case.
_SIGNS = (
    "credit balance",
    "insufficient_quota",
    "insufficient quota",
    "insufficient balance",
    "insufficient credit",
    "insufficient funds",
    "exceeded your current quota",
    "quota_exceeded",
    "quota exceeded",
    "resource_exhausted",
    "out of credit",
    "payment required",
    "billing",
)


def is_out_of_credit(error: Any) -> bool:
    """True for an error that says the account has no money or quota left."""
    if error is None:
        return False
    if getattr(error, "status_code", None) == 402:
        return True
    text = f"{error} {getattr(error, 'body', '') or ''}".lower()
    return any(sign in text for sign in _SIGNS)
