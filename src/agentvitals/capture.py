"""Turn whatever an agent passes around into stored text, with secrets removed first."""

from __future__ import annotations

import json
import re
from typing import Any

LIMIT = 20_000

_SECRETS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S), "[private key]"),
    (re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}"), "[api key]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[aws key]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"), "[google key]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"), "[github token]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "[slack token]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+"), "[jwt]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*"), "Bearer [token]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"), "[email]"),
]
_SECRET_KEY = re.compile(
    r"(?i)^(?:.*[_-])?(?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|authorization|credentials?)$"
)


def redact(text: str) -> str:
    for pattern, label in _SECRETS:
        text = pattern.sub(label, text)
    return text


def _plain(obj: Any, depth: int = 0) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if depth > 8:
        return repr(obj)[:200]
    if isinstance(obj, dict):
        return {
            str(k): "[secret]" if v and _SECRET_KEY.match(str(k)) else _plain(v, depth + 1)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_plain(v, depth + 1) for v in obj]
    if hasattr(obj, "page_content"):  # LangChain Document
        return {"text": obj.page_content, **_plain(getattr(obj, "metadata", {}), depth + 1)}
    if hasattr(obj, "type") and hasattr(obj, "content"):  # LangChain message
        out = {"role": str(obj.type), "content": _plain(obj.content, depth + 1)}
        if calls := getattr(obj, "tool_calls", None):
            if isinstance(calls, (list, tuple)):
                out["tool_calls"] = [
                    {"name": c.get("name"), "args": _plain(c.get("args"), depth + 1)}
                    for c in calls if isinstance(c, dict)
                ]
        return out
    if hasattr(obj, "model_dump"):
        try:
            return _plain(obj.model_dump(exclude_none=True), depth + 1)
        except Exception:
            pass
    return repr(obj)


def to_text(obj: Any, clean: bool = True) -> str | None:
    if obj is None:
        return None
    plain = _plain(obj)
    text = plain if isinstance(plain, str) else json.dumps(plain, ensure_ascii=False)
    if clean:
        text = redact(text)
    # Lone surrogates can't be stored as UTF-8.
    text = text.encode("utf-8", "replace").decode("utf-8")
    if len(text) > LIMIT:
        text = text[:LIMIT] + f"\n[cut: {len(text) - LIMIT:,} more characters]"
    return text
