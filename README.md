# Grocery & Meal Prep Helper (Synthetic Google ADK Agent)

A strictly synthetic multi-agent Grocery & Meal Prep Helper built with **Google ADK (`google-adk`)**.

> **Synthetic-Only Guarantee:** All recipes, ingredient catalogs, prices, order confirmations, evaluation fixtures, and Terraform defaults are 100% synthetic. This repository contains zero real customer data, zero external store integrations, zero secrets or API keys, and zero internal URLs or code.

## Problem & Architecture

Weekly meal prep often breaks down across recipe selection, pantry inventory checks, budget compliance, and grocery cart approval—leading to duplicate purchases, unbounded context growth, or unexpected totals.

This repository implements an end-to-end Google ADK multi-agent system:
- **Coordinator (`grocery_meal_prep_helper`, fast tier default `gemini-2.5-flash-lite`)**: classifies intent, enforces input/output guardrails, applies lightweight model-tier routing (`fast` / `standard` / `pro`), and delegates to domain specialists.
- **Meal & Pantry Specialist (`meal_pantry_specialist`, standard tier `gemini-2.5-flash`)**: plans `1–7` synthetic meals (`balanced`, `vegetarian`, `high_protein`, or `vegan`), performs case-insensitive pantry matching, and computes deterministic synthetic missing-ingredient costs via `check_pantry_and_plan`.
- **Order & Budget Specialist (`order_budget_specialist`, standard tier `gemini-2.5-flash`)**: validates synthetic budget/item constraints via `evaluate_order_budget` and prepares orders via `prepare_grocery_order` with a mandatory **$75.00 human-in-the-loop (HITL) approval gate**.

## Assessment Rubric Mapping

| Rubric Criterion | Implementation Details | Primary Files |
| --- | --- | --- |
| **1. Tool & Interface Design** | Typed tool functions (`check_pantry_and_plan`, `evaluate_order_budget`, `prepare_grocery_order`) with LLM-ready docstrings, Pydantic v2 validation (`MealPlanRequest`, `BudgetEvaluationRequest`, `GroceryOrderRequest`), and structured `{"status": ..., "message": ...}` payloads. | `app/agent.py` |
| **2. Context & Memory** | Compacts older session turns via `compact_interaction_history` / `record_interaction_and_compact` into `compacted_history_summary`, trims long LLM message windows via `trim_llm_contents`, enables ADK `EventsCompactionConfig`, `ContextFilterPlugin`, and `ResumabilityConfig`, and supports configurable **SQLite** persistence (`SqliteSessionService`, `SqliteMemoryService`, `SqliteStateStore`) alongside in-memory defaults. | `app/memory.py`, `app/agent.py`, `app/agent_runtime_app.py` |
| **3. Orchestration & Logic** | Multi-agent coordinator + specialist sub-agents (`meal_pantry_specialist`, `order_budget_specialist`) with lightweight model-tier routing (`route_request`, `select_model_tier`), input/output ADK callbacks (`input_guardrail_before_model`, `output_guardrail_after_model`), tool/budget/item guardrails (`validate_budget_and_item_constraints`, `guardrail_and_intent_before_tool`), and `$75.00` HITL gating. | `app/guardrails.py`, `app/agent.py` |
| **4. Observability & Tracing** | Records explicit pre-action intent (`record_pre_action_intent`) as structured logs, span attributes, and span events **before** tool execution, and applies recursive PII/sensitive-data redaction (`redact_sensitive_data`, `redact_text`) to all structured JSON logs and OpenTelemetry span attributes. | `app/observability.py`, `app/agent.py`, `app/guardrails.py` |
| **5. Infrastructure & CI/CD** | Offline synthetic golden-dataset evaluator (`evals/golden_dataset.json`, `evals/run_eval.py`) with pytest trajectory & rubric coverage, minimal Terraform IaC (`infra/main.tf`, `infra/variables.tf`, `infra/outputs.tf`), FastAPI Agent Runtime entrypoint, and GitHub Actions CI running pytest, eval gates, and Terraform validation. | `evals/`, `infra/`, `tests/`, `.github/workflows/ci.yml`, `deployment_metadata.json` |

## Repository Structure

```text
grocery-meal-prep-agent/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── __init__.py
│   ├── agent.py
│   ├── agent_runtime_app.py
│   ├── guardrails.py
│   ├── memory.py
│   └── observability.py
├── evals/
│   ├── golden_dataset.json
│   └── run_eval.py
├── infra/
│   ├── main.tf
│   ├── outputs.tf
│   └── variables.tf
├── tests/
│   ├── test_agent_tools.py
│   ├── test_context_and_memory.py
│   ├── test_golden_evals.py
│   ├── test_observability.py
│   └── test_orchestration_and_guardrails.py
├── deployment_metadata.json
├── pyproject.toml
└── README.md
```

## Local Setup, Unit Tests & Golden Evals

Install dependencies with `uv` and run the full offline unit + golden-dataset test suite (no API keys required):

```bash
uv sync
uv run pytest -v
```

Run the standalone golden-dataset trajectory and rubric evaluation gate:

```bash
uv run python evals/run_eval.py --min-score 1.0
# Optional JSON output:
uv run python evals/run_eval.py --json
```

## Running Locally & Storage Configuration

By default, sessions, memory, and state use in-memory backends. To enable persistent local SQLite storage across restarts:

```bash
export MEAL_PREP_STORAGE_BACKEND="sqlite"
export MEAL_PREP_SQLITE_DIR=".synthetic_data"
```

To converse with the agent locally using Gemini, export your own local credentials (never commit keys to the repository):

```bash
export GEMINI_API_KEY="your-local-api-key"
# Optional model tier overrides:
# export GEMINI_FAST_MODEL="gemini-2.5-flash-lite"
# export GEMINI_MODEL="gemini-2.5-flash"
# export GEMINI_PRO_MODEL="gemini-2.5-pro"
```

Run interactively with the ADK CLI or start the FastAPI Agent Runtime directly:

```bash
uv run adk run app
# or launch the local ADK web UI:
uv run adk web .
# or start the FastAPI runtime directly:
uv run uvicorn app.agent_runtime_app:app --host 0.0.0.0 --port 8000
```

## Synthetic Infrastructure (Terraform)

Minimal Terraform IaC for a synthetic Cloud Run v2 runtime, least-privilege service account, IAM bindings, and Cloud Storage state bucket lives under `infra/`:

```bash
terraform -chdir=infra fmt -check -recursive
terraform -chdir=infra init -backend=false
terraform -chdir=infra validate
```
