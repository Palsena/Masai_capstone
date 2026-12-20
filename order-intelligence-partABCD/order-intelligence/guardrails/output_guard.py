"""Output guardrails: PII redaction (email, 10-digit phone, 16-digit card) and link allow-listing."""

from __future__ import annotations

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {
    "help.orderintel.example",
    "status.orderintel.example",
}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# 16-digit card-like numbers (plain or grouped by spaces/hyphens)
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)")
# 10-digit mobile numbers (optionally preceded by +91 or 91 with space/hyphen)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[-\s]?)?(?:\d{10}|\d{5}[-\s]\d{5}|\d{3}[-\s]\d{3}[-\s]\d{4})(?!\d)")
URL_RE = re.compile(r"(?:https?://[^\s<>()\"']+|www\.[^\s<>()\"']+)", re.IGNORECASE)


def _filter_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in ".,;:!?)":
        trailing = raw[-1] + trailing
        raw = raw[:-1]
    parse_target = raw if raw.lower().startswith(("http://", "https://")) else f"https://{raw}"
    host = (urlparse(parse_target).hostname or "").lower()
    if host in ALLOWED_DOMAINS:
        return raw + trailing
    return "[LINK_REMOVED]" + trailing


def sanitize_output(text: str) -> str:
    """Mask PII (emails, 16-digit card numbers, 10-digit phone numbers) and strip non-allow-listed links."""
    out = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    out = CARD_RE.sub("[REDACTED_CARD]", out)
    out = PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = URL_RE.sub(_filter_url, out)
    return out
