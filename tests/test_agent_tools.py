"""Unit tests for the strictly synthetic Grocery & Meal Prep Helper agent tools."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import contextmanager
from typing import Any

import pytest

import app.agent as agent_module
from app.agent import (
    APPROVAL_THRESHOLD_USD,
    SYNTHETIC_INGREDIENT_PRICES_USD,
    app as adk_app,
    check_pantry_and_plan,
    persist_preferences_callback,
    prepare_grocery_order,
    root_agent,
)
from app.agent_runtime_app import app as runtime_fastapi_app
from app.agent_runtime_app import create_agent_runtime_runner


class FakeToolContext:
    """Minimal ToolContext double supporting state and request_input."""

    def __init__(self) -> None:
        self.state: dict[str, Any] = {}
        self.input_requests: list[dict[str, Any]] = []

    def request_input(self, **kwargs: Any) -> None:
        self.input_requests.append(kwargs)


class FakeConfirmationToolContext:
    """ToolContext double matching ADK 2.x request_confirmation API."""

    def __init__(self) -> None:
        self.state: dict[str, Any] = {}
        self.confirmation_requests: list[dict[str, Any]] = []

    def request_confirmation(self, *, hint: str | None = None, payload: Any = None) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


class FakeCallbackContext:
    """Minimal CallbackContext double for testing memory persistence."""

    def __init__(self, *, raise_missing_memory: bool = False) -> None:
        self.state: dict[str, Any] = {"dietary_focus": "vegetarian"}
        self.memory_calls: int = 0
        self._raise_missing_memory = raise_missing_memory

    async def add_session_to_memory(self) -> None:
        self.memory_calls += 1
        if self._raise_missing_memory:
            raise ValueError("Memory service is not available.")


class RecordingSpan:
    """Lightweight span stub to assert OpenTelemetry instrumentation."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


class RecordingTracer:
    """Lightweight tracer stub recording span names and attributes."""

    def __init__(self) -> None:
        self.spans: list[RecordingSpan] = []

    @contextmanager
    def start_as_current_span(self, name: str):
        span = RecordingSpan(name)
        self.spans.append(span)
        yield span


def test_check_pantry_and_plan_generates_synthetic_plan_and_updates_state() -> None:
    ctx = FakeToolContext()

    result = check_pantry_and_plan(
        meals_count=2,
        dietary_focus="balanced",
        pantry_items=[],
        tool_context=ctx,
    )

    assert result["status"] == "ok"
    assert result["synthetic_data"] is True
    assert result["dietary_focus"] == "balanced"
    assert result["meals_count"] == 2
    assert len(result["meal_plan"]) == 2
    assert result["available_in_pantry"] == []
    assert result["estimated_total_usd"] == 37.30
    assert ctx.state["current_meal_plan"] == result["meal_plan"]
    assert ctx.state["missing_items"] == result["missing_items"]
    assert ctx.state["estimated_missing_total_usd"] == 37.30


def test_check_pantry_and_plan_filters_pantry_items_case_insensitively() -> None:
    ctx = FakeToolContext()

    result = check_pantry_and_plan(
        meals_count=2,
        dietary_focus="balanced",
        pantry_items=["Olive Oil", "  garlic  ", "BROWN RICE", "unused item"],
        tool_context=ctx,
    )

    assert result["status"] == "ok"
    assert result["available_in_pantry"] == ["brown rice", "garlic", "olive oil"]
    assert result["missing_items"] == [
        "broccoli",
        "chicken breast",
        "lemon",
        "salmon fillet",
        "spinach",
    ]
    expected_total = round(
        sum(SYNTHETIC_INGREDIENT_PRICES_USD[item] for item in result["missing_items"]), 2
    )
    assert result["estimated_total_usd"] == expected_total == 26.40


def test_check_pantry_and_plan_normalizes_dietary_focus_and_handles_full_pantry() -> None:
    ctx = FakeToolContext()

    result = check_pantry_and_plan(
        meals_count=1,
        dietary_focus="High-Protein",
        pantry_items=["chicken breast", "quinoa", "broccoli", "olive oil", "lemon"],
        tool_context=ctx,
    )

    assert result["status"] == "ok"
    assert result["dietary_focus"] == "high_protein"
    assert result["missing_items"] == []
    assert result["estimated_total_usd"] == 0.0


@pytest.mark.parametrize(
    ("meals_count", "dietary_focus", "pantry_items"),
    [
        (0, "balanced", []),
        (8, "balanced", []),
        (True, "balanced", []),
        (2, "unknown_plan", []),
        (2, "", []),
        (2, "vegan", "garlic"),  # type: ignore[arg-type]
        (2, "vegan", [123]),  # type: ignore[list-item]
    ],
)
def test_check_pantry_and_plan_validation_errors(
    meals_count: Any,
    dietary_focus: Any,
    pantry_items: Any,
) -> None:
    ctx = FakeToolContext()

    result = check_pantry_and_plan(
        meals_count=meals_count,
        dietary_focus=dietary_focus,
        pantry_items=pantry_items,
        tool_context=ctx,
    )

    assert result["status"] == "error"
    assert isinstance(result["message"], str) and len(result["message"]) > 0
    assert "current_meal_plan" not in ctx.state


def test_prepare_grocery_order_confirms_below_hitl_threshold() -> None:
    ctx = FakeToolContext()

    result = prepare_grocery_order(
        items=["broccoli", "spinach", "tofu"],
        estimated_total_usd=74.99,
        tool_context=ctx,
    )

    assert result["status"] == "confirmed_synthetic"
    assert result["synthetic_order"] is True
    assert result["estimated_total_usd"] == 74.99
    assert ctx.input_requests == []
    assert ctx.state["order_state"]["status"] == "confirmed_synthetic"


@pytest.mark.parametrize("total_usd", [APPROVAL_THRESHOLD_USD, 112.50])
def test_prepare_grocery_order_triggers_hitl_at_or_above_threshold(total_usd: float) -> None:
    ctx = FakeToolContext()

    result = prepare_grocery_order(
        items=["salmon fillet", "chicken breast", "olive oil"],
        estimated_total_usd=total_usd,
        tool_context=ctx,
    )

    assert result["status"] == "approval_required"
    assert result["threshold_usd"] == APPROVAL_THRESHOLD_USD
    assert result["estimated_total_usd"] == total_usd
    assert len(ctx.input_requests) == 1
    assert ctx.input_requests[0]["payload"]["estimated_total_usd"] == total_usd
    assert ctx.state["order_state"]["status"] == "approval_required"


def test_prepare_grocery_order_falls_back_to_request_confirmation() -> None:
    ctx = FakeConfirmationToolContext()

    result = prepare_grocery_order(
        items=["salmon fillet", "quinoa"],
        estimated_total_usd=80.0,
        tool_context=ctx,
    )

    assert result["status"] == "approval_required"
    assert len(ctx.confirmation_requests) == 1
    assert ctx.confirmation_requests[0]["payload"]["estimated_total_usd"] == 80.0


@pytest.mark.parametrize(
    ("items", "estimated_total_usd"),
    [
        ([], 25.0),
        (["   "], 25.0),
        (["spinach"], 0.0),
        (["spinach"], -10.0),
        (["spinach"], float("nan")),
        (["spinach"], True),
    ],
)
def test_prepare_grocery_order_validation_errors(
    items: Any,
    estimated_total_usd: Any,
) -> None:
    ctx = FakeToolContext()

    result = prepare_grocery_order(
        items=items,
        estimated_total_usd=estimated_total_usd,
        tool_context=ctx,
    )

    assert result["status"] == "error"
    assert isinstance(result["message"], str) and len(result["message"]) > 0
    assert ctx.input_requests == []
    assert "order_state" not in ctx.state


def test_persist_preferences_callback_persists_to_memory() -> None:
    cb_ctx = FakeCallbackContext()
    outcome = asyncio.run(persist_preferences_callback(cb_ctx))  # type: ignore[arg-type]
    assert outcome is None
    assert cb_ctx.memory_calls == 1

    cb_ctx_no_mem = FakeCallbackContext(raise_missing_memory=True)
    outcome_no_mem = asyncio.run(
        persist_preferences_callback(cb_ctx_no_mem)  # type: ignore[arg-type]
    )
    assert outcome_no_mem is None
    assert cb_ctx_no_mem.memory_calls == 1


def test_observability_spans_and_structured_logging(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    recording_tracer = RecordingTracer()
    monkeypatch.setattr(agent_module, "tracer", recording_tracer)
    ctx = FakeToolContext()

    with caplog.at_level(logging.INFO, logger=agent_module.__name__):
        check_pantry_and_plan(2, "vegan", ["tofu"], ctx)
        prepare_grocery_order(["red lentils", "spinach"], 75.0, ctx)

    span_names = [span.name for span in recording_tracer.spans]
    assert span_names == ["tool.check_pantry_and_plan", "tool.prepare_grocery_order"]
    assert recording_tracer.spans[0].attributes["tool.status"] == "ok"
    assert recording_tracer.spans[1].attributes["grocery_order.hitl_triggered"] is True

    logged_events = [json.loads(record.getMessage())["event"] for record in caplog.records]
    assert "check_pantry_and_plan.completed" in logged_events
    assert "prepare_grocery_order.approval_required" in logged_events


def test_adk_app_and_runtime_entrypoint_wiring() -> None:
    assert adk_app.name == "app"
    assert adk_app.root_agent is root_agent
    assert runtime_fastapi_app.title == "Grocery & Meal Prep Helper (Synthetic)"
    runner = create_agent_runtime_runner()
    assert runner.app is adk_app
