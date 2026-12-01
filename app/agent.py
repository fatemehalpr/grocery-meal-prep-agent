"""Strictly synthetic Grocery & Meal Prep Helper built with Google ADK.

All menus, ingredient prices, and grocery orders are synthetic and intended
exclusively for local development, testing, and rubric demonstration.
"""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Any

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.tools import ToolContext
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from opentelemetry import trace
from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("grocery_meal_prep_agent")

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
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


def _log_event(level: int, event: str, **fields: Any) -> None:
    """Emit a structured JSON log record for observability."""
    payload = {"event": event, **fields}
    logger.log(level, json.dumps(payload, sort_keys=True), extra={"structured_fields": payload})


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
        span.set_attribute("meal_prep.requested_meals_count", str(meals_count))
        span.set_attribute("meal_prep.requested_dietary_focus", str(dietary_focus))

        try:
            request = MealPlanRequest(
                meals_count=meals_count,
                dietary_focus=dietary_focus,
                pantry_items=pantry_items,
            )
        except ValidationError as exc:
            message = _format_validation_error(exc)
            span.set_attribute("tool.status", "error")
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

        span.set_attribute("tool.status", "ok")
        span.set_attribute("meal_prep.meals_count", request.meals_count)
        span.set_attribute("meal_prep.dietary_focus", request.dietary_focus)
        span.set_attribute("meal_prep.pantry_item_count", len(request.pantry_items))
        span.set_attribute("meal_prep.missing_item_count", len(missing_items))
        span.set_attribute("meal_prep.estimated_total_usd", estimated_total_usd)
        _log_event(
            logging.INFO,
            "check_pantry_and_plan.completed",
            dietary_focus=request.dietary_focus,
            meals_count=request.meals_count,
            available_count=len(available_in_pantry),
            missing_count=len(missing_items),
            estimated_total_usd=estimated_total_usd,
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
        span.set_attribute("grocery_order.approval_threshold_usd", APPROVAL_THRESHOLD_USD)

        try:
            request = GroceryOrderRequest(
                items=items,
                estimated_total_usd=estimated_total_usd,
            )
        except ValidationError as exc:
            message = _format_validation_error(exc)
            span.set_attribute("tool.status", "error")
            _log_event(
                logging.WARNING,
                "prepare_grocery_order.validation_error",
                message=message,
            )
            return {"status": "error", "message": message}

        span.set_attribute("grocery_order.item_count", len(request.items))
        span.set_attribute("grocery_order.estimated_total_usd", request.estimated_total_usd)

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

            span.set_attribute("grocery_order.hitl_triggered", True)
            span.set_attribute("tool.status", "approval_required")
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

        span.set_attribute("grocery_order.hitl_triggered", False)
        span.set_attribute("tool.status", "confirmed_synthetic")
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


async def persist_preferences_callback(callback_context: CallbackContext) -> None:
    """Persist the completed session context and dietary preferences to ADK memory."""
    with tracer.start_as_current_span("callback.persist_preferences") as span:
        try:
            await callback_context.add_session_to_memory()
            span.set_attribute("memory.persisted", True)
            _log_event(
                logging.INFO,
                "persist_preferences_callback.saved",
                dietary_focus=callback_context.state.get("dietary_focus"),
            )
        except ValueError as exc:
            span.set_attribute("memory.persisted", False)
            _log_event(
                logging.WARNING,
                "persist_preferences_callback.skipped",
                reason=str(exc),
            )
        return None


AGENT_INSTRUCTION = """You are a strictly synthetic Grocery & Meal Prep Helper.

Your responsibilities:
1. Help the user plan weekly meals using `check_pantry_and_plan` based on their
   meal count (1-7), dietary focus ("balanced", "vegetarian", "high_protein",
   or "vegan"), and current pantry ingredients.
2. Clearly list the planned meals, which ingredients are already in their pantry,
   which ingredients are missing, and the synthetic estimated cost.
3. When the user wants to prepare an order for missing ingredients, call
   `prepare_grocery_order` with the missing items and estimated USD total.
4. If `prepare_grocery_order` returns `status: "approval_required"` (totals of
   $75.00 or more), explain that human approval is required before finalizing
   the synthetic order.
5. Always be transparent that all menus, prices, and orders are strictly
   synthetic and no real purchase is ever placed.
"""

root_agent = Agent(
    name="grocery_meal_prep_helper",
    model=MODEL,
    description=(
        "Strictly synthetic Grocery & Meal Prep Helper that plans meals, filters "
        "pantry ingredients, estimates synthetic grocery totals, and gates "
        "orders at or above $75.00 for human approval."
    ),
    instruction=AGENT_INSTRUCTION,
    tools=[check_pantry_and_plan, prepare_grocery_order, PreloadMemoryTool()],
    after_agent_callback=persist_preferences_callback,
)

app = App(root_agent=root_agent, name="app")
