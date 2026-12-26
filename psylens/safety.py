"""Privacy and safety guards for text that leaves the device boundary."""
from __future__ import annotations

import re

_PATTERNS = {
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "long digit run": re.compile(r"(?<!\d)(?:\d[ -]?){12,}\d(?!\d)"),
    "phone like number": re.compile(r"(?<!\d)(?:\+?\d{1,3}[ -]?)?(?:\d{3,4}[ -]?){2}\d{3,4}(?!\d)"),
    "secret like token": re.compile(r"\b(?:sk|ghp|github_pat|AKIA)[A-Za-z0-9_\-]{8,}\b"),
}


def scan_text(text: str) -> list[str]:
    """Return the kinds of sensitive pattern found. Values are never echoed."""
    return [name for name, pattern in _PATTERNS.items() if pattern.search(text or "")]


def redact_text(text: str) -> str:
    result = text or ""
    for name, pattern in _PATTERNS.items():
        result = pattern.sub(f"[redacted {name}]", result)
    return result


def guard_export(text: str) -> str:
    """Redact before any results file is written or shared."""
    return redact_text(text)
