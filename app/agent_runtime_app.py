"""Agent Runtime HTTP and local runner entrypoint for the Grocery & Meal Prep Helper."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner

from app.agent import app as adk_app
from app.agent import meal_pantry_specialist, order_budget_specialist, root_agent
from app.memory import (
    StorageConfig,
    create_memory_service,
    create_session_service,
    create_state_store,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_agent_runtime_runner(
    storage_config: StorageConfig | None = None,
) -> Runner:
    """Build an ADK Runner with configurable in-memory (default) or SQLite services."""
    cfg = storage_config or StorageConfig.from_env()
    return Runner(
        app=adk_app,
        session_service=create_session_service(cfg),
        memory_service=create_memory_service(cfg),
    )


def create_runtime_app(
    *,
    web: bool = False,
    otel_to_cloud: bool | None = None,
    storage_config: StorageConfig | None = None,
    session_service_uri: str | None = None,
    memory_service_uri: str | None = None,
) -> FastAPI:
    """Create the FastAPI application exposing the ADK app for Agent Runtime."""
    cfg = storage_config or StorageConfig.from_env()
    if otel_to_cloud is None:
        otel_to_cloud = os.environ.get(
            "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", ""
        ).lower() in ("true", "1")

    resolved_session_uri = (
        session_service_uri
        or os.environ.get("SESSION_SERVICE_URI")
        or cfg.session_service_uri()
    )
    resolved_memory_uri = (
        memory_service_uri
        or os.environ.get("MEMORY_SERVICE_URI")
        or cfg.memory_service_uri()
    )

    kwargs: dict[str, Any] = {
        "agents_dir": str(PROJECT_ROOT),
        "web": web,
        "otel_to_cloud": otel_to_cloud,
    }
    if resolved_session_uri:
        kwargs["session_service_uri"] = resolved_session_uri
    if resolved_memory_uri:
        kwargs["memory_service_uri"] = resolved_memory_uri
    if "use_local_storage" in inspect.signature(get_fast_api_app).parameters:
        kwargs["use_local_storage"] = cfg.storage_backend == "sqlite" and not resolved_session_uri

    runtime_app = get_fast_api_app(**kwargs)
    runtime_app.title = "Grocery & Meal Prep Helper (Synthetic)"
    runtime_app.description = (
        "Strictly synthetic Google ADK Agent Runtime entrypoint for meal planning "
        "and grocery order preparation."
    )

    @runtime_app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": adk_app.name,
            "synthetic": True,
            "storage_backend": cfg.storage_backend,
            "sub_agents": [meal_pantry_specialist.name, order_budget_specialist.name],
        }

    return runtime_app


app: FastAPI = create_runtime_app()

__all__ = [
    "StorageConfig",
    "adk_app",
    "app",
    "create_agent_runtime_runner",
    "create_runtime_app",
    "create_state_store",
    "root_agent",
]

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
