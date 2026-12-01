# Grocery & Meal Prep Helper (Synthetic Google ADK Agent)

A strictly synthetic Grocery & Meal Prep Helper agent built with **Google ADK (`google-adk`)**.

> **Synthetic-Only Guarantee:** All recipes, ingredient catalogs, prices, and order confirmations are 100% synthetic. This repository contains zero real customer data, zero external store integrations, zero secrets or API keys, and zero internal URLs or code.

## Problem & Solution

Weekly meal prep often breaks down between recipe selection, pantry inventory checks, and grocery cart budgeting—leading to duplicate purchases or unexpected order totals.

This agent demonstrates an end-to-end ADK implementation that:
- Plans `1–7` synthetic meals for a chosen dietary focus (`balanced`, `vegetarian`, `high_protein`, or `vegan`).
- Compares required ingredients against the user's current pantry (case-insensitive) to surface only missing items and a deterministic synthetic USD estimate.
- Prepares a synthetic grocery order while enforcing a **$75.00 human-in-the-loop (HITL) approval threshold** before confirming high-value orders.

## Assessment Rubric Mapping

| Rubric Criterion | Implementation Details | Primary Files |
| --- | --- | --- |
| **1. Tool & Interface Design** | Typed tool functions (`check_pantry_and_plan`, `prepare_grocery_order`) with LLM-ready docstrings, Pydantic v2 input validation (`MealPlanRequest`, `GroceryOrderRequest`), and structured `{"status": "error", "message": ...}` responses. | `app/agent.py` |
| **2. Context & Memory** | Persists `dietary_focus`, `current_meal_plan`, `pantry_items`, `missing_items`, and `order_state` in `tool_context.state`. Registers `after_agent_callback=persist_preferences_callback` calling `await callback_context.add_session_to_memory()` alongside `PreloadMemoryTool()`. | `app/agent.py` |
| **3. Orchestration & Logic** | Plans meals, filters pantry items from needed ingredients, and gates `prepare_grocery_order` at `estimated_total_usd >= 75.0` via `tool_context.request_input(...)` (with `request_confirmation(...)` fallback for ADK 2.x `ToolContext`), returning `status: "approval_required"` vs `status: "confirmed_synthetic"`. | `app/agent.py` |
| **4. Observability & Tracing** | Wraps tools and memory callback in OpenTelemetry spans (`tracer.start_as_current_span(...)`) with domain span attributes and emits structured JSON `logging` events. | `app/agent.py` |
| **5. Infrastructure & CI/CD** | Root-level `pyproject.toml`, ADK `App` (`app/agent.py`), Agent Runtime FastAPI entrypoint (`app/agent_runtime_app.py`), synthetic `deployment_metadata.json`, unit tests (`tests/test_agent_tools.py`), and GitHub Actions CI (`.github/workflows/ci.yml`). | `pyproject.toml`, `app/`, `deployment_metadata.json`, `tests/`, `.github/workflows/ci.yml` |

## Repository Structure

```text
grocery-meal-prep-agent/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── __init__.py
│   ├── agent.py
│   └── agent_runtime_app.py
├── tests/
│   └── test_agent_tools.py
├── deployment_metadata.json
├── pyproject.toml
└── README.md
```

## Local Setup & Testing

Install dependencies with `uv` and run the offline unit test suite (no API keys required):

```bash
uv sync
uv run pytest -q
```

## Running Locally

To converse with the agent locally using Gemini, export your own local credentials (never commit keys to the repository):

```bash
export GEMINI_API_KEY="your-local-api-key"
# Optional: override the default Gemini model (defaults to gemini-2.5-flash)
# export GEMINI_MODEL="gemini-2.5-flash"
```

Run interactively with the ADK CLI:

```bash
uv run adk run app
# or launch the local ADK web UI:
uv run adk web .
```

Or start the Agent Runtime FastAPI entrypoint directly:

```bash
uv run uvicorn app.agent_runtime_app:app --host 0.0.0.0 --port 8000
```
