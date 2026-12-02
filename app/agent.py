"""Strictly synthetic Grocery & Meal Prep Helper built with Google ADK.

All menus, ingredient prices, and grocery orders are synthetic and intended
exclusively for local development, testing, and rubric demonstration.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.plugins.context_filter_plugin import ContextFilterPlugin
from google.adk.tools import ToolContext
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from opentelemetry import trace
from pydantic import BaseModel, Field, ValidationError, field_validator

from app.guardrails import (
    FAST_MODEL,
    MAX_ORDER_ITEMS,
    MAX_ORDER_TOTAL_USD,
    PRO_MODEL,
    STANDARD_MODEL,
    guardrail_and_intent_before_tool,
    input_guardrail_before_model,
    output_guardrail_after_model,
    route_request,
    validate_budget_and_item_constraints,
)
from app.memory import (
    COMPACTION_EVENT_RETENTION_SIZE,
    COMPACTION_TOKEN_THRESHOLD,
    CONTEXT_WINDOW_MAX_INVOCATIONS,
    compact_interaction_history,
    record_interaction_and_compact,
)
from app.observability import (
    log_structured_event,
    record_pre_action_intent,
    redact_sensitive_data,
    set_redacted_span_attribute,
)

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("grocery_meal_prep_agent")

MODEL = STANDARD_MODEL
APPROVAL_THRESHOLD_USD: float = 75.0
MAX_MEALS_COUNT: int = 7

SYNTHETIC_INGREDIENT_PRICES_USD: dict[str, float] = {
    "avocado": 2.50,
    "basil": 2.00,
    "bell pepper": 1.80,
    "black beans": 1.90,
    "broccoli": 2.60,
    "brown rice": 3.20,
    "carrots": 2.10,
    "cheddar cheese": 4.20,
    "chicken breast": 8.50,
    "chickpeas": 2.10,
    "coconut milk": 2.90,
    "cottage cheese": 4.10,
    "cucumber": 1.60,
    "eggs": 4.50,
    "feta cheese": 4.40,
    "garlic": 1.20,
    "greek yogurt": 4.80,
    "ground turkey": 7.40,
    "lemon": 1.10,
    "mixed berries": 4.90,
    "mushrooms": 3.30,
    "oats": 3.10,
    "olive oil": 6.50,
    "onion": 1.40,
    "pasta": 2.40,
    "peanut butter": 4.30,
    "quinoa": 4.70,
    "red lentils": 3.40,
    "rice noodles": 3.10,
    "salmon fillet": 11.20,
    "spinach": 3.00,
    "sweet potato": 2.80,
    "tofu": 3.60,
    "tomatoes": 2.70,
    "tortillas": 3.50,
    "whole grain bread": 4.00,
    "zucchini": 2.20,
}

SYNTHETIC_MENUS: dict[str, list[dict[str, Any]]] = {
    "balanced": [
        {
            "meal_name": "Herb Roasted Chicken Bowl",
            "ingredients": ["chicken breast", "brown rice", "broccoli", "olive oil", "garlic"],
        },
        {
            "meal_name": "Lemon Garlic Salmon & Rice",
            "ingredients": ["salmon fillet", "brown rice", "spinach", "lemon", "garlic"],
        },
        {
            "meal_name": "Turkey Chili Skillet",
            "ingredients": ["ground turkey", "black beans", "tomatoes", "onion", "bell pepper"],
        },
        {
            "meal_name": "Spinach Veggie Omelet & Toast",
            "ingredients": ["eggs", "spinach", "tomatoes", "whole grain bread"],
        },
        {
            "meal_name": "Mediterranean Quinoa Bowl",
            "ingredients": ["quinoa", "chickpeas", "cucumber", "feta cheese", "olive oil"],
        },
        {
            "meal_name": "Savory Chicken Pasta",
            "ingredients": ["chicken breast", "pasta", "zucchini", "basil", "olive oil"],
        },
        {
            "meal_name": "Berry Yogurt Oat Parfait",
            "ingredients": ["greek yogurt", "oats", "mixed berries"],
        },
    ],
    "vegetarian": [
        {
            "meal_name": "Chickpea Spinach Curry",
            "ingredients": ["chickpeas", "spinach", "coconut milk", "tomatoes", "brown rice"],
        },
        {
            "meal_name": "Roasted Veggie Pasta",
            "ingredients": ["pasta", "zucchini", "bell pepper", "tomatoes", "basil", "olive oil"],
        },
        {
            "meal_name": "Black Bean Cheddar Quesadilla",
            "ingredients": ["black beans", "tortillas", "cheddar cheese", "bell pepper", "avocado"],
        },
        {
            "meal_name": "Red Lentil Tomato Soup",
            "ingredients": ["red lentils", "tomatoes", "carrots", "onion", "garlic"],
        },
        {
            "meal_name": "Crispy Tofu Broccoli Bowl",
            "ingredients": ["tofu", "broccoli", "brown rice", "garlic", "olive oil"],
        },
        {
            "meal_name": "Mediterranean Feta Quinoa Salad",
            "ingredients": ["quinoa", "cucumber", "tomatoes", "feta cheese", "lemon"],
        },
        {
            "meal_name": "Mushroom Herb Frittata",
            "ingredients": ["eggs", "mushrooms", "spinach", "cheddar cheese"],
        },
    ],
    "high_protein": [
        {
            "meal_name": "Grilled Chicken Quinoa Bowl",
            "ingredients": ["chicken breast", "quinoa", "broccoli", "olive oil", "lemon"],
        },
        {
            "meal_name": "Seared Salmon & Spinach Plate",
            "ingredients": ["salmon fillet", "spinach", "sweet potato", "garlic"],
        },
        {
            "meal_name": "Turkey & Black Bean Skillet",
            "ingredients": ["ground turkey", "black beans", "bell pepper", "onion"],
        },
        {
            "meal_name": "Egg & Cottage Cheese Scramble",
            "ingredients": ["eggs", "cottage cheese", "spinach", "whole grain bread"],
        },
        {
            "meal_name": "Greek Yogurt Berry Bowl",
            "ingredients": ["greek yogurt", "mixed berries", "oats"],
        },
        {
            "meal_name": "Tofu & Chickpea Stir-Fry",
            "ingredients": ["tofu", "chickpeas", "broccoli", "mushrooms", "garlic"],
        },
        {
            "meal_name": "Savory Lentil Chicken Soup",
            "ingredients": ["chicken breast", "red lentils", "carrots", "tomatoes", "onion"],
        },
    ],
    "vegan": [
        {
            "meal_name": "Coconut Red Lentil Dal",
            "ingredients": ["red lentils", "coconut milk", "tomatoes", "spinach", "brown rice"],
        },
        {
            "meal_name": "Crispy Tofu Peanut Noodles",
            "ingredients": ["tofu", "rice noodles", "peanut butter", "broccoli", "carrots"],
        },
        {
            "meal_name": "Sweet Potato Black Bean Tacos",
            "ingredients": ["sweet potato", "black beans", "tortillas", "avocado", "lemon"],
        },
        {
            "meal_name": "Quinoa Chickpea Power Salad",
            "ingredients": ["quinoa", "chickpeas", "cucumber", "tomatoes", "olive oil"],
        },
        {
            "meal_name": "Garlic Mushroom Pasta",
            "ingredients": ["pasta", "mushrooms", "garlic", "spinach", "olive oil"],
        },
        {
            "meal_name": "Zucchini Basil Tomato Skillet",
            "ingredients": ["zucchini", "tomatoes", "basil", "chickpeas", "garlic"],
        },
        {
            "meal_name": "Berry Peanut Oat Bowl",
            "ingredients": ["oats", "mixed berries", "peanut butter"],
        },
    ],
}


class MealPlanRequest(BaseModel):
    """Validated request parameters for synthetic meal planning."""

    meals_count: int = Field(ge=1, le=MAX_MEALS_COUNT)
    dietary_focus: str
    pantry_items: list[str]

    @field_validator("meals_count", mode="before")
    @classmethod
    def validate_meals_count(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("meals_count must be an integer between 1 and 7.")
        return value

    @field_validator("dietary_focus", mode="before")
    @classmethod
    def validate_dietary_focus(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            supported = ", ".join(sorted(SYNTHETIC_MENUS))
            raise ValueError(
                f"dietary_focus must be a non-empty string. Supported options: {supported}."
            )
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized not in SYNTHETIC_MENUS:
            supported = ", ".join(sorted(SYNTHETIC_MENUS))
            raise ValueError(
                f"Unsupported dietary_focus '{value}'. Supported options: {supported}."
            )
        return normalized

    @field_validator("pantry_items", mode="before")
    @classmethod
    def validate_pantry_items(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("pantry_items must be a list of ingredient name strings.")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Every entry in pantry_items must be a string.")
            normalized = item.strip().lower()
            if normalized:
                cleaned.append(normalized)
        return sorted(set(cleaned))


class GroceryOrderRequest(BaseModel):
    """Validated request parameters for synthetic grocery order preparation."""

    items: list[str]
    estimated_total_usd: float

    @field_validator("items", mode="before")
    @classmethod
    def validate_items(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("items must be a non-empty list of grocery item strings.")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Every entry in items must be a string.")
            normalized = item.strip().lower()
            if normalized:
                cleaned.append(normalized)
        if not cleaned:
            raise ValueError("items must contain at least one non-empty grocery item.")
        return cleaned

    @field_validator("estimated_total_usd", mode="before")
    @classmethod
    def validate_estimated_total_usd(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("estimated_total_usd must be a positive number.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError("estimated_total_usd must be a finite number greater than 0.")
        return round(numeric, 2)


class BudgetEvaluationRequest(BaseModel):
    """Validated request parameters for synthetic grocery budget evaluation."""

    items: list[str]
    budget_limit_usd: float

    @field_validator("items", mode="before")
    @classmethod
    def validate_items(cls, value: Any) -> list[str]:
        return GroceryOrderRequest.validate_items(value)

    @field_validator("budget_limit_usd", mode="before")
    @classmethod
    def validate_budget_limit_usd(cls, value: Any) -> float:
        numeric = GroceryOrderRequest.validate_estimated_total_usd(value)
        if numeric > MAX_ORDER_TOTAL_USD:
            raise ValueError(
                f"budget_limit_usd cannot exceed the synthetic ceiling of ${MAX_ORDER_TOTAL_USD:.2f}."
            )
        return numeric


def _log_event(level: int, event: str, **fields: Any) -> None:
    """Emit a PII-redacted structured JSON log record for observability."""
    log_structured_event(logger, level, event, **fields)


def _format_validation_error(exc: ValidationError) -> str:
    """Extract a concise, actionable error message from a Pydantic ValidationError."""
    messages = [err.get("msg", "Invalid input") for err in exc.errors()]
    return "; ".join(messages)


def check_pantry_and_plan(
    meals_count: int,
    dietary_focus: str,
    pantry_items: list[str],
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Plan synthetic meals, compare against pantry items, and estimate missing grocery cost.

    Args:
        meals_count: Number of synthetic meals to plan (integer from 1 to 7).
        dietary_focus: Dietary style to plan for ("balanced", "vegetarian",
            "high_protein", or "vegan").
        pantry_items: List of ingredient names already available in the pantry.

    Returns:
        A dictionary with status ("ok" or "error"), planned synthetic meals,
        pantry matches, missing ingredients, synthetic itemized prices, and
        estimated_total_usd.
    """
    with tracer.start_as_current_span("tool.check_pantry_and_plan") as span:
        pantry_count = len(pantry_items) if isinstance(pantry_items, list) else -1
        record_pre_action_intent(
            log=logger,
            span=span,
            tool_name="check_pantry_and_plan",
            intent=(
                f"Plan {meals_count} synthetic meal(s) with dietary focus '{dietary_focus}' "
                f"and compare against {pantry_count} pantry item(s)."
            ),
            planned_args={
                "meals_count": meals_count,
                "dietary_focus": dietary_focus,
                "pantry_items": pantry_items,
            },
        )
        set_redacted_span_attribute(span, "meal_prep.requested_meals_count", str(meals_count))
        set_redacted_span_attribute(span, "meal_prep.requested_dietary_focus", str(dietary_focus))

        try:
            request = MealPlanRequest(
                meals_count=meals_count,
                dietary_focus=dietary_focus,
                pantry_items=pantry_items,
            )
        except ValidationError as exc:
            message = _format_validation_error(exc)
            set_redacted_span_attribute(span, "tool.status", "error")
            _log_event(
                logging.WARNING,
                "check_pantry_and_plan.validation_error",
                message=message,
            )
            return {"status": "error", "message": message}

        selected_meals = SYNTHETIC_MENUS[request.dietary_focus][: request.meals_count]
        required_ingredients = sorted(
            {ingredient for meal in selected_meals for ingredient in meal["ingredients"]}
        )
        pantry_set = set(request.pantry_items)
        available_in_pantry = [item for item in required_ingredients if item in pantry_set]
        missing_items = [item for item in required_ingredients if item not in pantry_set]
        itemized_prices_usd = {
            item: SYNTHETIC_INGREDIENT_PRICES_USD[item] for item in missing_items
        }
        estimated_total_usd = round(sum(itemized_prices_usd.values()), 2)

        tool_context.state["dietary_focus"] = request.dietary_focus
        tool_context.state["pantry_items"] = request.pantry_items
        tool_context.state["current_meal_plan"] = selected_meals
        tool_context.state["missing_items"] = missing_items
        tool_context.state["estimated_missing_total_usd"] = estimated_total_usd
        compaction = record_interaction_and_compact(
            tool_context.state,
            {
                "action": "check_pantry_and_plan",
                "dietary_focus": request.dietary_focus,
                "meals_count": request.meals_count,
                "missing_count": len(missing_items),
                "estimated_total_usd": estimated_total_usd,
            },
        )

        set_redacted_span_attribute(span, "tool.status", "ok")
        set_redacted_span_attribute(span, "meal_prep.meals_count", request.meals_count)
        set_redacted_span_attribute(span, "meal_prep.dietary_focus", request.dietary_focus)
        set_redacted_span_attribute(span, "meal_prep.pantry_item_count", len(request.pantry_items))
        set_redacted_span_attribute(span, "meal_prep.missing_item_count", len(missing_items))
        set_redacted_span_attribute(span, "meal_prep.estimated_total_usd", estimated_total_usd)
        set_redacted_span_attribute(span, "memory.history_compacted", compaction["compacted"])
        _log_event(
            logging.INFO,
            "check_pantry_and_plan.completed",
            dietary_focus=request.dietary_focus,
            meals_count=request.meals_count,
            available_count=len(available_in_pantry),
            missing_count=len(missing_items),
            estimated_total_usd=estimated_total_usd,
            history_compacted=compaction["compacted"],
        )

        return {
            "status": "ok",
            "synthetic_data": True,
            "dietary_focus": request.dietary_focus,
            "meals_count": request.meals_count,
            "meal_plan": selected_meals,
            "available_in_pantry": available_in_pantry,
            "missing_items": missing_items,
            "itemized_prices_usd": itemized_prices_usd,
            "estimated_total_usd": estimated_total_usd,
        }


def evaluate_order_budget(
    items: list[str],
    budget_limit_usd: float,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Evaluate synthetic grocery item prices against a budget limit and HITL threshold.

    Args:
        items: Non-empty list of grocery ingredient names to price and validate.
        budget_limit_usd: Positive user budget ceiling in USD (max $500.00).

    Returns:
        A dictionary with status ("ok" or "error"), itemized synthetic prices,
        estimated_total_usd, within_budget, requires_hitl_approval, and remaining_budget_usd.
    """
    with tracer.start_as_current_span("tool.evaluate_order_budget") as span:
        item_count = len(items) if isinstance(items, list) else -1
        record_pre_action_intent(
            log=logger,
            span=span,
            tool_name="evaluate_order_budget",
            intent=(
                f"Evaluate synthetic budget constraints for {item_count} item(s) "
                f"against budget limit {budget_limit_usd}."
            ),
            planned_args={"items": items, "budget_limit_usd": budget_limit_usd},
        )
        try:
            request = BudgetEvaluationRequest(
                items=items,
                budget_limit_usd=budget_limit_usd,
            )
        except ValidationError as exc:
            message = _format_validation_error(exc)
            set_redacted_span_attribute(span, "tool.status", "error")
            _log_event(logging.WARNING, "evaluate_order_budget.validation_error", message=message)
            return {"status": "error", "message": message}

        default_unknown_price = 3.50
        itemized_prices_usd = {
            item: SYNTHETIC_INGREDIENT_PRICES_USD.get(item, default_unknown_price)
            for item in request.items
        }
        unpriced_items = [
            item for item in request.items if item not in SYNTHETIC_INGREDIENT_PRICES_USD
        ]
        estimated_total_usd = round(sum(itemized_prices_usd.values()), 2)

        guardrail = validate_budget_and_item_constraints(
            request.items,
            estimated_total_usd,
            budget_limit_usd=None,
        )
        if not guardrail.allowed:
            set_redacted_span_attribute(span, "tool.status", "error")
            set_redacted_span_attribute(span, "guardrail.blocked", True)
            set_redacted_span_attribute(span, "guardrail.rule", guardrail.rule)
            _log_event(
                logging.WARNING,
                "evaluate_order_budget.guardrail_blocked",
                rule=guardrail.rule,
                message=guardrail.reason,
            )
            return {
                "status": "error",
                "guardrail_blocked": True,
                "rule": guardrail.rule,
                "message": guardrail.reason,
            }

        within_budget = estimated_total_usd <= request.budget_limit_usd
        remaining_budget_usd = round(request.budget_limit_usd - estimated_total_usd, 2)
        requires_hitl_approval = estimated_total_usd >= APPROVAL_THRESHOLD_USD
        tool_context.state["budget_limit_usd"] = request.budget_limit_usd

        set_redacted_span_attribute(span, "tool.status", "ok")
        set_redacted_span_attribute(span, "budget.within_budget", within_budget)
        set_redacted_span_attribute(span, "budget.estimated_total_usd", estimated_total_usd)
        set_redacted_span_attribute(span, "budget.limit_usd", request.budget_limit_usd)
        _log_event(
            logging.INFO,
            "evaluate_order_budget.completed",
            item_count=len(request.items),
            estimated_total_usd=estimated_total_usd,
            budget_limit_usd=request.budget_limit_usd,
            within_budget=within_budget,
            requires_hitl_approval=requires_hitl_approval,
        )

        return {
            "status": "ok",
            "synthetic_data": True,
            "items": request.items,
            "itemized_prices_usd": itemized_prices_usd,
            "unpriced_items": unpriced_items,
            "estimated_total_usd": estimated_total_usd,
            "budget_limit_usd": request.budget_limit_usd,
            "within_budget": within_budget,
            "remaining_budget_usd": remaining_budget_usd,
            "requires_hitl_approval": requires_hitl_approval,
        }


def prepare_grocery_order(
    items: list[str],
    estimated_total_usd: float,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Prepare a synthetic grocery order with a $75.00 human-in-the-loop approval gate.

    Args:
        items: Non-empty list of missing grocery ingredient names to order.
        estimated_total_usd: Positive estimated order total in USD.

    Returns:
        A dictionary with status ("approval_required", "confirmed_synthetic", or
        "error"), synthetic order details, and an explanatory message.
    """
    with tracer.start_as_current_span("tool.prepare_grocery_order") as span:
        item_count = len(items) if isinstance(items, list) else -1
        record_pre_action_intent(
            log=logger,
            span=span,
            tool_name="prepare_grocery_order",
            intent=(
                f"Prepare synthetic grocery order for {item_count} item(s) with total "
                f"{estimated_total_usd} and enforce the ${APPROVAL_THRESHOLD_USD:.2f} HITL gate."
            ),
            planned_args={"items": items, "estimated_total_usd": estimated_total_usd},
            requires_hitl_check=True,
        )
        set_redacted_span_attribute(
            span, "grocery_order.approval_threshold_usd", APPROVAL_THRESHOLD_USD
        )

        try:
            request = GroceryOrderRequest(
                items=items,
                estimated_total_usd=estimated_total_usd,
            )
        except ValidationError as exc:
            message = _format_validation_error(exc)
            set_redacted_span_attribute(span, "tool.status", "error")
            _log_event(
                logging.WARNING,
                "prepare_grocery_order.validation_error",
                message=message,
            )
            return {"status": "error", "message": message}

        budget_limit = tool_context.state.get("budget_limit_usd")
        guardrail = validate_budget_and_item_constraints(
            request.items,
            request.estimated_total_usd,
            budget_limit_usd=float(budget_limit) if isinstance(budget_limit, (int, float)) else None,
        )
        if not guardrail.allowed:
            set_redacted_span_attribute(span, "tool.status", "error")
            set_redacted_span_attribute(span, "guardrail.blocked", True)
            set_redacted_span_attribute(span, "guardrail.rule", guardrail.rule)
            _log_event(
                logging.WARNING,
                "prepare_grocery_order.guardrail_blocked",
                rule=guardrail.rule,
                message=guardrail.reason,
            )
            return {
                "status": "error",
                "guardrail_blocked": True,
                "rule": guardrail.rule,
                "message": guardrail.reason,
            }

        set_redacted_span_attribute(span, "grocery_order.item_count", len(request.items))
        set_redacted_span_attribute(
            span, "grocery_order.estimated_total_usd", request.estimated_total_usd
        )

        tool_confirmation = getattr(tool_context, "tool_confirmation", None)
        already_approved = bool(getattr(tool_confirmation, "confirmed", False))

        if request.estimated_total_usd >= APPROVAL_THRESHOLD_USD and not already_approved:
            approval_prompt = (
                f"Synthetic grocery order total is ${request.estimated_total_usd:.2f}, "
                f"which meets or exceeds the ${APPROVAL_THRESHOLD_USD:.2f} approval "
                f"threshold. Please approve or adjust the {len(request.items)} item(s)."
            )
            approval_payload = {
                "items": request.items,
                "estimated_total_usd": request.estimated_total_usd,
                "threshold_usd": APPROVAL_THRESHOLD_USD,
                "synthetic_order": True,
            }

            if hasattr(tool_context, "request_input"):
                tool_context.request_input(
                    prompt=approval_prompt,
                    payload=approval_payload,
                )
            elif hasattr(tool_context, "request_confirmation"):
                tool_context.request_confirmation(
                    hint=approval_prompt,
                    payload=approval_payload,
                )

            order_id = (
                f"SYN-PEND-{len(request.items):02d}-"
                f"{int(round(request.estimated_total_usd * 100))}"
            )
            order_state = {
                "order_id": order_id,
                "status": "approval_required",
                "items": request.items,
                "estimated_total_usd": request.estimated_total_usd,
                "threshold_usd": APPROVAL_THRESHOLD_USD,
                "synthetic_order": True,
            }
            tool_context.state["order_state"] = order_state
            record_interaction_and_compact(
                tool_context.state,
                {
                    "action": "prepare_grocery_order",
                    "status": "approval_required",
                    "item_count": len(request.items),
                    "estimated_total_usd": request.estimated_total_usd,
                },
            )

            set_redacted_span_attribute(span, "grocery_order.hitl_triggered", True)
            set_redacted_span_attribute(span, "tool.status", "approval_required")
            _log_event(
                logging.INFO,
                "prepare_grocery_order.approval_required",
                order_id=order_id,
                item_count=len(request.items),
                estimated_total_usd=request.estimated_total_usd,
                threshold_usd=APPROVAL_THRESHOLD_USD,
            )
            return {
                "status": "approval_required",
                "order_id": order_id,
                "items": request.items,
                "estimated_total_usd": request.estimated_total_usd,
                "threshold_usd": APPROVAL_THRESHOLD_USD,
                "synthetic_order": True,
                "message": approval_prompt,
            }

        order_id = (
            f"SYN-CONF-{len(request.items):02d}-"
            f"{int(round(request.estimated_total_usd * 100))}"
        )
        order_state = {
            "order_id": order_id,
            "status": "confirmed_synthetic",
            "items": request.items,
            "estimated_total_usd": request.estimated_total_usd,
            "threshold_usd": APPROVAL_THRESHOLD_USD,
            "synthetic_order": True,
        }
        tool_context.state["order_state"] = order_state
        record_interaction_and_compact(
            tool_context.state,
            {
                "action": "prepare_grocery_order",
                "status": "confirmed_synthetic",
                "item_count": len(request.items),
                "estimated_total_usd": request.estimated_total_usd,
            },
        )

        set_redacted_span_attribute(span, "grocery_order.hitl_triggered", False)
        set_redacted_span_attribute(span, "tool.status", "confirmed_synthetic")
        _log_event(
            logging.INFO,
            "prepare_grocery_order.confirmed_synthetic",
            order_id=order_id,
            item_count=len(request.items),
            estimated_total_usd=request.estimated_total_usd,
        )
        return {
            "status": "confirmed_synthetic",
            "order_id": order_id,
            "items": request.items,
            "estimated_total_usd": request.estimated_total_usd,
            "threshold_usd": APPROVAL_THRESHOLD_USD,
            "synthetic_order": True,
            "message": (
                f"Synthetic grocery order {order_id} confirmed for {len(request.items)} "
                f"item(s) totaling ${request.estimated_total_usd:.2f}. "
                "No real purchase was placed."
            ),
        }


async def initialize_session_callback(callback_context: CallbackContext) -> None:
    """Initialize bounded session state keys before coordinator execution."""
    callback_context.state.setdefault("interaction_history", [])
    callback_context.state.setdefault("pantry_items", [])
    return None


async def persist_preferences_callback(callback_context: CallbackContext) -> None:
    """Compact session history and persist dietary preferences to ADK memory."""
    with tracer.start_as_current_span("callback.persist_preferences") as span:
        compaction = compact_interaction_history(callback_context.state)
        set_redacted_span_attribute(span, "memory.history_compacted", compaction["compacted"])
        try:
            await callback_context.add_session_to_memory()
            set_redacted_span_attribute(span, "memory.persisted", True)
            _log_event(
                logging.INFO,
                "persist_preferences_callback.saved",
                dietary_focus=callback_context.state.get("dietary_focus"),
                history_compacted=compaction["compacted"],
                retained_history_count=compaction["retained_count"],
            )
        except ValueError as exc:
            set_redacted_span_attribute(span, "memory.persisted", False)
            _log_event(
                logging.WARNING,
                "persist_preferences_callback.skipped",
                reason=str(exc),
            )
        return None


MEAL_PANTRY_SPECIALIST_INSTRUCTION = """You are the Meal & Pantry Specialist for a strictly
synthetic Grocery & Meal Prep Helper.

Responsibilities:
1. Plan 1-7 synthetic meals using `check_pantry_and_plan` for dietary focus
   ("balanced", "vegetarian", "high_protein", or "vegan") and pantry items.
2. Clearly summarize planned meals, pantry matches, missing items, and synthetic USD cost.
3. Hand off back to the coordinator or `order_budget_specialist` if the user wants
   budget validation or a synthetic grocery order prepared.
4. Always state clearly that all menus and prices are strictly synthetic.
"""

ORDER_BUDGET_SPECIALIST_INSTRUCTION = """You are the Order & Budget Specialist for a strictly
synthetic Grocery & Meal Prep Helper.

Responsibilities:
1. Validate synthetic grocery budgets and constraints using `evaluate_order_budget` when
   the user provides a budget ceiling or asks to verify item costs.
2. Prepare synthetic orders via `prepare_grocery_order`, respecting the $75.00
   human-in-the-loop (HITL) approval threshold, max item ceiling (30), and max order
   ceiling ($500.00).
3. If `prepare_grocery_order` returns `status: "approval_required"`, clearly explain that
   human approval is required before confirming and never claim the order is confirmed.
4. Always state clearly that no real purchase or payment charge is ever placed.
"""

COORDINATOR_INSTRUCTION = """You are the coordinator for a strictly synthetic Grocery & Meal Prep Helper.

Your responsibilities:
1. Route meal-planning and pantry inventory requests to `meal_pantry_specialist`.
2. Route budget checks, item constraint checks, and synthetic grocery order preparation
   requests (including $75.00 HITL approval workflows) to `order_budget_specialist`.
3. For combined plan-and-order requests, delegate to `meal_pantry_specialist` first, then
   `order_budget_specialist` using the shared session state.
4. Refuse unsafe, policy-bypass, real-payment, or non-grocery requests politely.
5. Always be transparent that all menus, prices, and orders are strictly
   synthetic and no real purchase is ever placed.
"""

AGENT_INSTRUCTION = COORDINATOR_INSTRUCTION

meal_pantry_specialist = Agent(
    name="meal_pantry_specialist",
    model=STANDARD_MODEL,
    description=(
        "Specialist agent for planning 1-7 synthetic meals, matching pantry inventory, "
        "and estimating missing grocery costs."
    ),
    instruction=MEAL_PANTRY_SPECIALIST_INSTRUCTION,
    tools=[check_pantry_and_plan],
    before_model_callback=input_guardrail_before_model,
    after_model_callback=output_guardrail_after_model,
    before_tool_callback=guardrail_and_intent_before_tool,
)

order_budget_specialist = Agent(
    name="order_budget_specialist",
    model=STANDARD_MODEL,
    description=(
        "Specialist agent for checking synthetic budget/item constraints and preparing "
        "synthetic grocery orders with the $75.00 HITL approval gate."
    ),
    instruction=ORDER_BUDGET_SPECIALIST_INSTRUCTION,
    tools=[evaluate_order_budget, prepare_grocery_order],
    before_model_callback=input_guardrail_before_model,
    after_model_callback=output_guardrail_after_model,
    before_tool_callback=guardrail_and_intent_before_tool,
)

root_agent = Agent(
    name="grocery_meal_prep_helper",
    model=FAST_MODEL,
    description=(
        "Strictly synthetic Grocery & Meal Prep Helper coordinator with lightweight "
        "tier routing across meal/pantry and order/budget specialists."
    ),
    instruction=COORDINATOR_INSTRUCTION,
    sub_agents=[meal_pantry_specialist, order_budget_specialist],
    tools=[PreloadMemoryTool()],
    before_agent_callback=initialize_session_callback,
    before_model_callback=input_guardrail_before_model,
    after_model_callback=output_guardrail_after_model,
    after_agent_callback=persist_preferences_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[ContextFilterPlugin(num_invocations_to_keep=CONTEXT_WINDOW_MAX_INVOCATIONS)],
    events_compaction_config=EventsCompactionConfig(
        token_threshold=COMPACTION_TOKEN_THRESHOLD,
        event_retention_size=COMPACTION_EVENT_RETENTION_SIZE,
    ),
    resumability_config=ResumabilityConfig(is_resumable=True),
)

__all__ = [
    "AGENT_INSTRUCTION",
    "APPROVAL_THRESHOLD_USD",
    "FAST_MODEL",
    "MAX_MEALS_COUNT",
    "MAX_ORDER_ITEMS",
    "MAX_ORDER_TOTAL_USD",
    "MODEL",
    "PRO_MODEL",
    "STANDARD_MODEL",
    "SYNTHETIC_INGREDIENT_PRICES_USD",
    "SYNTHETIC_MENUS",
    "BudgetEvaluationRequest",
    "GroceryOrderRequest",
    "MealPlanRequest",
    "app",
    "check_pantry_and_plan",
    "evaluate_order_budget",
    "meal_pantry_specialist",
    "order_budget_specialist",
    "persist_preferences_callback",
    "prepare_grocery_order",
    "redact_sensitive_data",
    "root_agent",
    "route_request",
]
