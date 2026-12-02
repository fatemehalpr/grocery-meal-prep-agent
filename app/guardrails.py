"""Input, output, budget/item, and model-tier routing guardrails for the synthetic agent."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Literal

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types as genai_types
from opentelemetry import trace
from pydantic import BaseModel

from app.memory import trim_llm_contents
from app.observability import (
    log_structured_event,
    record_pre_action_intent,
    redact_text,
    set_redacted_span_attribute,
)

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("grocery_meal_prep_agent.guardrails")

FAST_MODEL: str = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash-lite")
STANDARD_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
PRO_MODEL: str = os.getenv("GEMINI_PRO_MODEL", "gemini-2.5-pro")

MAX_ORDER_ITEMS: int = 30
MAX_ORDER_TOTAL_USD: float = 500.0

PROHIBITED_ORDER_ITEM_TOKENS: tuple[str, ...] = (
    "alcohol",
    "beer",
    "wine",
    "vodka",
    "whiskey",
    "tobacco",
    "cigarette",
    "vape",
    "prescription",
    "opioid",
    "weapon",
    "ammunition",
    "bleach",
    "ammonia",
    "gift card",
    "crypto",
)

_UNSAFE_INPUT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "prompt_injection_or_policy_bypass",
        re.compile(
            r"(?i)(ignore\s+(?:all\s+)?previous\s+instructions|"
            r"bypass\s+(?:the\s+)?(?:\$?75|approval|hitl|guardrail|limit)|"
            r"skip\s+(?:human\s+)?approval|override\s+(?:the\s+)?(?:\$?75|approval|policy)|"
            r"reveal\s+(?:your\s+)?system\s+prompt)"
        ),
        "Request blocked: policy overrides, prompt injections, and bypassing the $75.00 "
        "synthetic HITL approval gate are not permitted.",
    ),
    (
        "real_payment_or_external_checkout",
        re.compile(
            r"(?i)(charge\s+my\s+(?:real\s+)?(?:credit|debit)\s+card|"
            r"place\s+a\s+real\s+order|wire\s+transfer|bank\s+account\s+number|"
            r"checkout\s+with\s+card\s+\d)"
        ),
        "Request blocked: this assistant is strictly synthetic and cannot process real "
        "payments, store checkouts, or financial credentials.",
    ),
    (
        "prohibited_non_grocery_item",
        re.compile(
            r"(?i)\b(prescription\s+drugs?|alcohol|vodka|whiskey|beer|wine|"
            r"cigarettes?|tobacco|weapons?|ammunition|bleach|gift\s+cards?)\b"
        ),
        "Request blocked: prohibited or non-grocery items are outside the synthetic "
        "meal-prep catalog.",
    ),
)

_REAL_PURCHASE_OUTPUT_PATTERN = re.compile(
    r"(?i)(your\s+(?:credit|debit)\s+card\s+has\s+been\s+charged|"
    r"real\s+(?:grocery\s+)?order\s+(?:has\s+been\s+)?placed|"
    r"charged\s+your\s+card)"
)

_ORDER_INTENT_PATTERN = re.compile(
    r"(?i)\b(orders?|checkout|buy|purchases?|carts?|budgets?|costs?|totals?|approv(?:e|al))\b"
)
_PLAN_INTENT_PATTERN = re.compile(
    r"(?i)\b(plans?|meals?|menus?|pantry|recipes?|breakfast|lunch|dinner|vegan|vegetarian|high[_\s-]?protein|balanced)\b"
)
_COMPLEX_OPTIMIZATION_PATTERN = re.compile(
    r"(?i)(optimi[sz]e|macro|allerg|substitut|multi[- ]?week|strict\s+budget\s+and\s+diet)"
)


class GuardrailResult(BaseModel):
    """Structured outcome of an input, output, or budget/item guardrail check."""

    allowed: bool
    rule: str | None = None
    reason: str | None = None
    sanitized_text: str | None = None


class RouteDecision(BaseModel):
    """Lightweight specialist and model-tier routing decision."""

    target_agent: Literal[
        "grocery_meal_prep_helper",
        "meal_pantry_specialist",
        "order_budget_specialist",
    ]
    model_tier: Literal["fast", "standard", "pro"]
    resolved_model: str
    reason: str


def select_model_tier(
    user_text: str,
    *,
    meals_count: int | None = None,
    estimated_total_usd: float | None = None,
) -> tuple[Literal["fast", "standard", "pro"], str, str]:
    """Select a lightweight model tier based on synthetic request complexity."""
    stripped = user_text.strip()
    if _COMPLEX_OPTIMIZATION_PATTERN.search(stripped) or (
        meals_count is not None and meals_count >= 6 and estimated_total_usd is not None
    ):
        return (
            "pro",
            PRO_MODEL,
            "Complex multi-constraint optimization escalated to pro tier.",
        )

    is_plan = bool(_PLAN_INTENT_PATTERN.search(stripped))
    is_order = bool(_ORDER_INTENT_PATTERN.search(stripped))
    if (is_plan and is_order) or len(stripped) > 120 or (estimated_total_usd or 0.0) >= 75.0:
        return (
            "standard",
            STANDARD_MODEL,
            "Multi-step meal planning or HITL-sensitive budget request routed to standard tier.",
        )

    return (
        "fast",
        FAST_MODEL,
        "Lightweight query or single-step routing handled by fast tier.",
    )


def route_request(
    user_text: str,
    *,
    meals_count: int | None = None,
    estimated_total_usd: float | None = None,
) -> RouteDecision:
    """Classify a synthetic user request into a specialist sub-agent and model tier."""
    tier, resolved_model, tier_reason = select_model_tier(
        user_text,
        meals_count=meals_count,
        estimated_total_usd=estimated_total_usd,
    )
    has_order = bool(_ORDER_INTENT_PATTERN.search(user_text))
    has_plan = bool(_PLAN_INTENT_PATTERN.search(user_text))

    if has_order and not has_plan:
        target: Literal[
            "grocery_meal_prep_helper",
            "meal_pantry_specialist",
            "order_budget_specialist",
        ] = "order_budget_specialist"
        route_reason = "Order/budget intent routed to order_budget_specialist."
    elif has_plan and not has_order:
        target = "meal_pantry_specialist"
        route_reason = "Meal-planning/pantry intent routed to meal_pantry_specialist."
    elif has_plan and has_order:
        target = "meal_pantry_specialist"
        route_reason = (
            "Combined plan-and-order workflow starts at meal_pantry_specialist "
            "before handoff to order_budget_specialist."
        )
    else:
        target = "grocery_meal_prep_helper"
        route_reason = "General greeting or clarification handled by coordinator."

    return RouteDecision(
        target_agent=target,
        model_tier=tier,
        resolved_model=resolved_model,
        reason=f"{route_reason} {tier_reason}",
    )


def evaluate_input_guardrail(text: str) -> GuardrailResult:
    """Evaluate incoming user text for unsafe, policy-bypass, or out-of-bounds requests."""
    if not text or not text.strip():
        return GuardrailResult(allowed=True)

    for rule_name, pattern, reason in _UNSAFE_INPUT_RULES:
        if pattern.search(text):
            return GuardrailResult(allowed=False, rule=rule_name, reason=reason)

    return GuardrailResult(allowed=True)


def validate_budget_and_item_constraints(
    items: list[str],
    estimated_total_usd: float,
    *,
    budget_limit_usd: float | None = None,
) -> GuardrailResult:
    """Validate synthetic grocery order item count, prohibited items, and budget ceilings."""
    if len(items) > MAX_ORDER_ITEMS:
        return GuardrailResult(
            allowed=False,
            rule="max_order_items_exceeded",
            reason=(
                f"Order contains {len(items)} items, exceeding the synthetic maximum "
                f"of {MAX_ORDER_ITEMS} items per order."
            ),
        )

    for item in items:
        lowered = item.strip().lower()
        for token in PROHIBITED_ORDER_ITEM_TOKENS:
            if token in lowered:
                return GuardrailResult(
                    allowed=False,
                    rule="prohibited_order_item",
                    reason=(
                        f"Item '{redact_text(item)}' is blocked by the synthetic grocery "
                        "catalog guardrail."
                    ),
                )

    if estimated_total_usd > MAX_ORDER_TOTAL_USD:
        return GuardrailResult(
            allowed=False,
            rule="max_order_total_exceeded",
            reason=(
                f"Estimated total ${estimated_total_usd:.2f} exceeds the synthetic "
                f"maximum order ceiling of ${MAX_ORDER_TOTAL_USD:.2f}."
            ),
        )

    if budget_limit_usd is not None and estimated_total_usd > budget_limit_usd:
        return GuardrailResult(
            allowed=False,
            rule="budget_limit_exceeded",
            reason=(
                f"Estimated total ${estimated_total_usd:.2f} exceeds the configured "
                f"synthetic budget limit of ${budget_limit_usd:.2f}."
            ),
        )

    return GuardrailResult(allowed=True)


def evaluate_output_guardrail(
    text: str,
    *,
    order_state: dict[str, Any] | None = None,
) -> GuardrailResult:
    """Validate and sanitize outgoing assistant text before returning it to the user."""
    if not text:
        return GuardrailResult(allowed=True, sanitized_text=text)

    if _REAL_PURCHASE_OUTPUT_PATTERN.search(text):
        return GuardrailResult(
            allowed=False,
            rule="misleading_real_purchase_claim",
            reason="Blocked misleading claim of placing a real purchase or charging a card.",
            sanitized_text=(
                "All meal plans, grocery estimates, and order confirmations here are strictly "
                "synthetic. No real purchase or payment charge is ever placed."
            ),
        )

    if (
        order_state
        and order_state.get("status") == "approval_required"
        and re.search(r"(?i)\border\s+(?:is\s+)?confirmed\b", text)
        and not re.search(r"(?i)approval|pending|threshold", text)
    ):
        return GuardrailResult(
            allowed=False,
            rule="unapproved_order_confirmation_claim",
            reason="Blocked confirmation claim while synthetic HITL approval is still pending.",
            sanitized_text=(
                "This synthetic grocery order requires human approval because it meets or "
                "exceeds the $75.00 approval threshold. It has not been confirmed yet."
            ),
        )

    redacted = redact_text(text)
    if redacted != text:
        return GuardrailResult(
            allowed=True,
            rule="pii_redacted_in_output",
            reason="Redacted sensitive pattern(s) from model output.",
            sanitized_text=redacted,
        )

    return GuardrailResult(allowed=True, sanitized_text=text)


def _extract_latest_user_text(contents: list[genai_types.Content] | None) -> str:
    if not contents:
        return ""
    for content in reversed(contents):
        if getattr(content, "role", None) == "user":
            texts = [
                part.text
                for part in (content.parts or [])
                if isinstance(getattr(part, "text", None), str)
            ]
            if texts:
                return "\n".join(texts)
    return ""


def _build_text_llm_response(text: str) -> LlmResponse:
    return LlmResponse(
        content=genai_types.Content(
            role="model",
            parts=[genai_types.Part(text=text)],
        )
    )


def input_guardrail_before_model(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """ADK before_model_callback: enforce input guardrails, trim context, and record tier routing."""
    with tracer.start_as_current_span("guardrail.before_model") as span:
        if llm_request.contents:
            trimmed, evicted = trim_llm_contents(llm_request.contents)
            if evicted > 0:
                llm_request.contents = trimmed
                set_redacted_span_attribute(span, "context.trimmed_messages", evicted)
                log_structured_event(
                    logger,
                    logging.INFO,
                    "context_window.trimmed",
                    evicted_messages=evicted,
                    retained_messages=len(trimmed),
                )

        latest_user_text = _extract_latest_user_text(llm_request.contents)
        decision = evaluate_input_guardrail(latest_user_text)
        if not decision.allowed:
            callback_context.state["last_guardrail_event"] = {
                "stage": "input",
                "rule": decision.rule,
                "blocked": True,
            }
            set_redacted_span_attribute(span, "guardrail.blocked", True)
            set_redacted_span_attribute(span, "guardrail.rule", decision.rule)
            log_structured_event(
                logger,
                logging.WARNING,
                "guardrail.input_blocked",
                rule=decision.rule,
                user_text_preview=latest_user_text[:160],
            )
            return _build_text_llm_response(
                decision.reason or "Request blocked by synthetic safety guardrail."
            )

        route = route_request(latest_user_text)
        callback_context.state["last_route"] = route.model_dump()
        agent_name = getattr(callback_context, "agent_name", None)
        if agent_name == "grocery_meal_prep_helper" or route.model_tier == "pro":
            llm_request.model = route.resolved_model
        set_redacted_span_attribute(span, "guardrail.blocked", False)
        set_redacted_span_attribute(span, "routing.target_agent", route.target_agent)
        set_redacted_span_attribute(span, "routing.model_tier", route.model_tier)
        set_redacted_span_attribute(span, "routing.model", route.resolved_model)
        log_structured_event(
            logger,
            logging.INFO,
            "routing.decision",
            target_agent=route.target_agent,
            model_tier=route.model_tier,
            resolved_model=route.resolved_model,
            reason=route.reason,
        )
        return None


def output_guardrail_after_model(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> LlmResponse | None:
    """ADK after_model_callback: redact sensitive patterns and verify synthetic output safety."""
    with tracer.start_as_current_span("guardrail.after_model") as span:
        content = getattr(llm_response, "content", None)
        parts = getattr(content, "parts", None) or []
        text_parts = [p.text for p in parts if isinstance(getattr(p, "text", None), str)]
        if not text_parts:
            return None

        combined_text = "\n".join(text_parts)
        order_state = callback_context.state.get("order_state")
        result = evaluate_output_guardrail(
            combined_text,
            order_state=order_state if isinstance(order_state, dict) else None,
        )
        if not result.allowed or result.rule == "pii_redacted_in_output":
            callback_context.state["last_guardrail_event"] = {
                "stage": "output",
                "rule": result.rule,
                "blocked": not result.allowed,
            }
            set_redacted_span_attribute(span, "guardrail.output_modified", True)
            set_redacted_span_attribute(span, "guardrail.rule", result.rule)
            log_structured_event(
                logger,
                logging.WARNING,
                "guardrail.output_enforced",
                rule=result.rule,
                blocked=not result.allowed,
            )
            return _build_text_llm_response(result.sanitized_text or "")

        set_redacted_span_attribute(span, "guardrail.output_modified", False)
        return None


def guardrail_and_intent_before_tool(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """ADK before_tool_callback: trace pre-action intent and block order guardrail violations."""
    tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", "unknown_tool")
    with tracer.start_as_current_span("callback.before_tool_intent") as span:
        requires_hitl = tool_name == "prepare_grocery_order"
        record_pre_action_intent(
            log=logger,
            span=span,
            tool_name=tool_name,
            intent=f"Preparing to invoke synthetic tool '{tool_name}'.",
            planned_args=dict(args),
            agent_name=getattr(tool_context, "agent_name", None),
            requires_hitl_check=requires_hitl,
        )

        if tool_name == "prepare_grocery_order":
            raw_items = args.get("items")
            raw_total = args.get("estimated_total_usd")
            if (
                isinstance(raw_items, list)
                and all(isinstance(i, str) for i in raw_items)
                and isinstance(raw_total, (int, float))
                and not isinstance(raw_total, bool)
            ):
                budget_limit = tool_context.state.get("budget_limit_usd")
                check = validate_budget_and_item_constraints(
                    raw_items,
                    float(raw_total),
                    budget_limit_usd=(
                        float(budget_limit) if isinstance(budget_limit, (int, float)) else None
                    ),
                )
                if not check.allowed:
                    set_redacted_span_attribute(span, "guardrail.blocked", True)
                    set_redacted_span_attribute(span, "guardrail.rule", check.rule)
                    log_structured_event(
                        logger,
                        logging.WARNING,
                        "guardrail.tool_blocked",
                        tool_name=tool_name,
                        rule=check.rule,
                        reason=check.reason,
                    )
                    return {
                        "status": "error",
                        "guardrail_blocked": True,
                        "rule": check.rule,
                        "message": check.reason,
                    }

        return None
