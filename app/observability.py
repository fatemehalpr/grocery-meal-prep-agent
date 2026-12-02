"""Strictly synthetic observability helpers: PII redaction, structured logging, and pre-action intent."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "email",
    "phone",
    "ssn",
    "social_security",
    "credit_card",
    "card_number",
    "cvv",
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "address",
    "customer_name",
    "full_name",
)

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED_CARD]"),
    (
        re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
    (
        re.compile(
            r"\b\d{1,5}\s+[A-Za-z0-9.\-]+(?:\s+[A-Za-z0-9.\-]+){0,3}\s+"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way)\b\.?",
            re.IGNORECASE,
        ),
        "[REDACTED_ADDRESS]",
    ),
    (
        re.compile(
            r"\b(?:AIza[0-9A-Za-z\-_]{16,}|sk-[0-9A-Za-z\-_]{16,}|Bearer\s+[A-Za-z0-9\-._~+/]+=*)\b"
        ),
        "[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)\b(api[_-]?key|password|secret|token)\s*[:=]\s*[^\s,;\"']+"),
        r"\1=[REDACTED_SECRET]",
    ),
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(token in lowered for token in SENSITIVE_KEY_TOKENS)


def redact_text(text: str) -> str:
    """Mask PII and credential-like patterns inside freeform text."""
    redacted = text
    for pattern, replacement in _REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def redact_sensitive_data(value: Any) -> Any:
    """Recursively redact sensitive keys/patterns and sanitize non-finite floats."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = redact_sensitive_data(item)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        return [redact_sensitive_data(item) for item in value]
    return redact_text(str(value))


def set_redacted_span_attribute(span: Any, key: str, value: Any) -> None:
    """Attach a redacted attribute value to an OpenTelemetry span or test stub."""
    if _is_sensitive_key(key):
        span.set_attribute(key, "[REDACTED]")
        return

    safe_value = redact_sensitive_data(value)
    if isinstance(safe_value, (str, bool, int, float)):
        span.set_attribute(key, safe_value)
    elif isinstance(safe_value, list) and all(
        isinstance(item, (str, bool, int, float)) for item in safe_value
    ):
        span.set_attribute(key, safe_value)
    else:
        span.set_attribute(key, json.dumps(safe_value, sort_keys=True))


def log_structured_event(
    log: logging.Logger,
    level: int,
    event: str,
    **fields: Any,
) -> dict[str, Any]:
    """Emit a PII-redacted structured JSON log entry and return the redacted payload."""
    payload = redact_sensitive_data({"event": event, **fields})
    log.log(
        level,
        json.dumps(payload, sort_keys=True),
        extra={"structured_fields": payload},
    )
    return payload


def record_pre_action_intent(
    *,
    log: logging.Logger,
    span: Any,
    tool_name: str,
    intent: str,
    planned_args: dict[str, Any],
    agent_name: str | None = None,
    requires_hitl_check: bool = False,
) -> dict[str, Any]:
    """Trace and log explicit pre-action intent before executing a tool."""
    redacted_intent = redact_text(intent)
    redacted_args = redact_sensitive_data(planned_args)

    set_redacted_span_attribute(span, "agent.pre_action_tool", tool_name)
    set_redacted_span_attribute(span, "agent.pre_action_intent", redacted_intent)
    set_redacted_span_attribute(span, "agent.pre_action_planned_args", redacted_args)
    set_redacted_span_attribute(span, "agent.requires_hitl_check", requires_hitl_check)
    if agent_name:
        set_redacted_span_attribute(span, "agent.name", agent_name)

    if hasattr(span, "add_event"):
        span.add_event(
            "pre_action_intent",
            {
                "tool_name": tool_name,
                "intent": redacted_intent,
                "requires_hitl_check": requires_hitl_check,
            },
        )

    return log_structured_event(
        log,
        logging.INFO,
        f"{tool_name}.pre_action_intent",
        tool_name=tool_name,
        agent_name=agent_name,
        intent=redacted_intent,
        planned_args=redacted_args,
        requires_hitl_check=requires_hitl_check,
    )
