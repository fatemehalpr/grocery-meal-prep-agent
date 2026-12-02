"""Unit tests for pre-action intent tracing/logging and PII/sensitive-data redaction."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Any

import pytest

import app.agent as agent_module
from app.agent import check_pantry_and_plan, prepare_grocery_order
from app.observability import (
    log_structured_event,
    redact_sensitive_data,
    redact_text,
    set_redacted_span_attribute,
)


class FakeToolContext:
    def __init__(self) -> None:
        self.state: dict[str, Any] = {}
        self.input_requests: list[dict[str, Any]] = []

    def request_input(self, **kwargs: Any) -> None:
        self.input_requests.append(kwargs)


class DetailedSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append((name, dict(attributes or {})))


class DetailedTracer:
    def __init__(self) -> None:
        self.spans: list[DetailedSpan] = []

    @contextmanager
    def start_as_current_span(self, name: str):
        span = DetailedSpan(name)
        self.spans.append(span)
        yield span


def test_redact_text_and_sensitive_data_masks_all_pii_and_secrets() -> None:
    sample = (
        "Contact test.user@example.com or 555-019-2834 at 123 Maple Street, "
        "SSN 123-45-6789, card 4000-0000-0000-0000, api_key=synthetic_demo_key_12345, "
        "Bearer syntheticTokenValue98765."
    )
    cleaned = redact_text(sample)
    for forbidden in (
        "test.user@example.com",
        "555-019-2834",
        "123 Maple Street",
        "123-45-6789",
        "4000-0000-0000-0000",
        "synthetic_demo_key_12345",
        "syntheticTokenValue98765",
    ):
        assert forbidden not in cleaned

    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_ADDRESS]" in cleaned
    assert "[REDACTED_SSN]" in cleaned
    assert "[REDACTED_CARD]" in cleaned
    assert "[REDACTED_SECRET]" in cleaned

    nested = {
        "email": "test.user@example.com",
        "authorization": "Bearer abc123",
        "items": ["garlic", "note for 555-019-2834"],
        "bad_float": float("nan"),
    }
    redacted_nested = redact_sensitive_data(nested)
    assert redacted_nested["email"] == "[REDACTED]"
    assert redacted_nested["authorization"] == "[REDACTED]"
    assert redacted_nested["items"] == ["garlic", "note for [REDACTED_PHONE]"]
    assert redacted_nested["bad_float"] == "nan"


def test_pre_action_intent_logged_and_traced_before_tool_completion_with_redaction(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    recording_tracer = DetailedTracer()
    monkeypatch.setattr(agent_module, "tracer", recording_tracer)
    ctx = FakeToolContext()

    sensitive_pantry = [
        "garlic",
        "delivery note test.user@example.com 555-019-2834",
    ]
    with caplog.at_level(logging.INFO, logger=agent_module.__name__):
        plan = check_pantry_and_plan(1, "balanced", sensitive_pantry, ctx)
        order = prepare_grocery_order(["broccoli", "spinach"], 80.0, ctx)

    assert plan["status"] == "ok"
    assert order["status"] == "approval_required"

    # Verify strict pre-action intent ordering in structured logs
    events = [json.loads(record.getMessage())["event"] for record in caplog.records]
    assert events == [
        "check_pantry_and_plan.pre_action_intent",
        "check_pantry_and_plan.completed",
        "prepare_grocery_order.pre_action_intent",
        "prepare_grocery_order.approval_required",
    ]

    # Verify span attributes and span events record pre-action intent
    assert len(recording_tracer.spans) == 2
    plan_span, order_span = recording_tracer.spans
    assert plan_span.attributes["agent.pre_action_tool"] == "check_pantry_and_plan"
    assert "Plan 1 synthetic meal(s)" in plan_span.attributes["agent.pre_action_intent"]
    assert plan_span.events[0][0] == "pre_action_intent"
    assert order_span.attributes["agent.pre_action_tool"] == "prepare_grocery_order"
    assert order_span.attributes["agent.requires_hitl_check"] is True
    assert order_span.events[0][0] == "pre_action_intent"

    # Verify zero PII leakage in logs or span attributes
    all_logs = "\n".join(record.getMessage() for record in caplog.records)
    all_span_attrs = json.dumps([s.attributes for s in recording_tracer.spans])
    for forbidden in ("test.user@example.com", "555-019-2834"):
        assert forbidden not in all_logs
        assert forbidden not in all_span_attrs
    assert "[REDACTED_EMAIL]" in all_logs
    assert "[REDACTED_PHONE]" in all_logs


def test_span_attribute_and_log_helpers_redact_sensitive_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    span = DetailedSpan("test.span")
    set_redacted_span_attribute(span, "user.email", "test.user@example.com")
    set_redacted_span_attribute(span, "notes", "call 555-019-2834")
    assert span.attributes["user.email"] == "[REDACTED]"
    assert span.attributes["notes"] == "call [REDACTED_PHONE]"

    test_logger = logging.getLogger("test.redaction")
    with caplog.at_level(logging.INFO, logger="test.redaction"):
        payload = log_structured_event(
            test_logger,
            logging.INFO,
            "synthetic.check",
            customer_name="Jane Synthetic",
            detail="email test.user@example.com",
        )
    assert payload["customer_name"] == "[REDACTED]"
    assert payload["detail"] == "email [REDACTED_EMAIL]"
    assert "Jane Synthetic" not in caplog.records[0].getMessage()
