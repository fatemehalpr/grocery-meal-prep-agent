"""Agent Runtime HTTP and local runner entrypoint for the Grocery & Meal Prep Helper."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.memory import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

from app.agent import app as adk_app
from app.agent import root_agent

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_agent_runtime_runner() -> Runner:
    """Build an in-memory ADK Runner configured with session and memory services."""
    return Runner(
        app=adk_app,
        session_service=InMemorySessionService(),
        memory_service=InMemoryMemoryService(),
    )


def create_runtime_app(
    *,
    web: bool = False,
    otel_to_cloud: bool | None = None,
) -> FastAPI:
    """Create the FastAPI application exposing the ADK app for Agent Runtime."""
    if otel_to_cloud is None:
        otel_to_cloud = os.environ.get(
            "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", ""
        ).lower() in ("true", "1")

    kwargs: dict[str, Any] = {
        "agents_dir": str(PROJECT_ROOT),
        "web": web,
        "otel_to_cloud": otel_to_cloud,
    }
    if "use_local_storage" in inspect.signature(get_fast_api_app).parameters:
        kwargs["use_local_storage"] = False

    runtime_app = get_fast_api_app(**kwargs)
    runtime_app.title = "Grocery & Meal Prep Helper (Synthetic)"
    runtime_app.description = (
        "Strictly synthetic Google ADK Agent Runtime entrypoint for meal planning "
        "and grocery order preparation."
    )

    @runtime_app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "app": adk_app.name, "synthetic": True}

    return runtime_app


app: FastAPI = create_runtime_app()

__all__ = ["adk_app", "app", "create_agent_runtime_runner", "create_runtime_app", "root_agent"]

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
