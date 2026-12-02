"""Unit tests for context compaction, window trimming, and configurable SQLite/in-memory storage."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from google.adk.memory import InMemoryMemoryService, SqliteMemoryService
from google.adk.sessions import InMemorySessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types as genai_types

from app.agent import app as adk_app
from app.agent import check_pantry_and_plan, persist_preferences_callback
from app.agent_runtime_app import create_agent_runtime_runner, create_runtime_app
from app.memory import (
    HISTORY_COMPACTION_THRESHOLD,
    HISTORY_RETENTION_COUNT,
    MAX_PANTRY_ITEMS_STORED,
    InMemoryStateStore,
    SqliteStateStore,
    StorageConfig,
    compact_interaction_history,
    create_memory_service,
    create_session_service,
    create_state_store,
    trim_llm_contents,
)


class FakeToolContext:
    def __init__(self) -> None:
        self.state: dict[str, Any] = {}


class FakeCallbackContext:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.memory_calls = 0

    async def add_session_to_memory(self) -> None:
        self.memory_calls += 1


def test_compact_interaction_history_triggers_above_threshold_and_accumulates() -> None:
    state: dict[str, Any] = {"interaction_history": []}
    ctx = FakeToolContext()
    ctx.state = state

    focuses = ["balanced", "vegetarian", "vegan", "high_protein", "balanced", "vegan", "vegetarian"]
    for idx, focus in enumerate(focuses, start=1):
        res = check_pantry_and_plan(meals_count=(idx % 3) + 1, dietary_focus=focus, pantry_items=[], tool_context=ctx)
        assert res["status"] == "ok"

    assert len(state["interaction_history"]) == HISTORY_RETENTION_COUNT
    summary = state["compacted_history_summary"]
    assert summary["compacted_entry_count"] == len(focuses) - HISTORY_RETENTION_COUNT
    assert summary["total_meals_planned"] > 0
    assert "Compacted" in summary["summary_text"]

    # Trigger a second compaction pass and verify counters accumulate
    for _ in range(HISTORY_COMPACTION_THRESHOLD):
        state["interaction_history"].append(
            {
                "action": "prepare_grocery_order",
                "estimated_total_usd": 25.0,
            }
        )
    outcome = compact_interaction_history(state)
    assert outcome["compacted"] is True
    assert len(state["interaction_history"]) == HISTORY_RETENTION_COUNT
    assert state["compacted_history_summary"]["orders_prepared"] >= 1


def test_compact_interaction_history_caps_oversized_pantry_items() -> None:
    state: dict[str, Any] = {
        "pantry_items": [f"ingredient_{idx:03d}" for idx in range(MAX_PANTRY_ITEMS_STORED + 15)],
        "interaction_history": [],
    }
    compact_interaction_history(state)
    assert len(state["pantry_items"]) == MAX_PANTRY_ITEMS_STORED
    assert state["pantry_items_trimmed_count"] == 15


def test_persist_preferences_callback_compacts_before_saving_memory() -> None:
    state: dict[str, Any] = {
        "dietary_focus": "vegan",
        "interaction_history": [
            {"action": "check_pantry_and_plan", "dietary_focus": "vegan", "meals_count": 2, "estimated_total_usd": 12.0}
            for _ in range(HISTORY_COMPACTION_THRESHOLD + 2)
        ],
    }
    cb_ctx = FakeCallbackContext(state)
    asyncio.run(persist_preferences_callback(cb_ctx))  # type: ignore[arg-type]
    assert cb_ctx.memory_calls == 1
    assert len(state["interaction_history"]) == HISTORY_RETENTION_COUNT
    assert "compacted_history_summary" in state


def test_trim_llm_contents_trims_by_message_and_character_thresholds() -> None:
    messages = [
        genai_types.Content(role="user", parts=[genai_types.Part(text=f"Turn {idx}: plan meal {idx}")])
        for idx in range(10)
    ]
    trimmed, evicted = trim_llm_contents(messages, max_messages=4, max_chars=5000)
    assert evicted == 7
    assert len(trimmed) == 4
    assert "Compacted context notice" in (trimmed[0].parts[0].text or "")
    assert trimmed[-1].parts[0].text == "Turn 9: plan meal 9"

    # Character threshold trimming
    long_messages = [
        genai_types.Content(role="user", parts=[genai_types.Part(text="A" * 200)])
        for _ in range(4)
    ]
    trimmed_chars, evicted_chars = trim_llm_contents(long_messages, max_messages=10, max_chars=300)
    assert evicted_chars >= 2
    assert "Compacted context notice" in (trimmed_chars[0].parts[0].text or "")


def test_storage_config_defaults_to_in_memory_and_supports_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MEAL_PREP_STORAGE_BACKEND", raising=False)
    default_cfg = StorageConfig.from_env()
    assert default_cfg.storage_backend == "memory"
    assert isinstance(create_session_service(default_cfg), InMemorySessionService)
    assert isinstance(create_memory_service(default_cfg), InMemoryMemoryService)
    assert isinstance(create_state_store(default_cfg), InMemoryStateStore)

    sqlite_cfg = StorageConfig(storage_backend="sqlite", sqlite_dir=str(tmp_path / "db"))
    session_service = create_session_service(sqlite_cfg)
    memory_service = create_memory_service(sqlite_cfg)
    state_store = create_state_store(sqlite_cfg)

    assert isinstance(session_service, SqliteSessionService)
    assert isinstance(memory_service, SqliteMemoryService)
    assert isinstance(state_store, SqliteStateStore)

    # Verify cross-instance SQLite state persistence
    state_store.save_state("synthetic_user_1", {"dietary_focus": "high_protein", "budget_limit_usd": 65.0})
    reloaded_store = SqliteStateStore(sqlite_cfg.state_db_path())
    assert reloaded_store.load_state("synthetic_user_1") == {
        "dietary_focus": "high_protein",
        "budget_limit_usd": 65.0,
    }
    reloaded_store.delete_state("synthetic_user_1")
    assert reloaded_store.load_state("synthetic_user_1") == {}

    # Verify ADK SQLite session & memory services persist across reads
    async def _round_trip() -> None:
        session = await session_service.create_session(
            app_name="app",
            user_id="syn_user",
            session_id="syn_sess_1",
            state={"dietary_focus": "vegetarian"},
        )
        fetched = await session_service.get_session(
            app_name="app",
            user_id="syn_user",
            session_id="syn_sess_1",
        )
        assert fetched is not None
        assert fetched.state["dietary_focus"] == "vegetarian"
        await memory_service.add_session_to_memory(session)

    asyncio.run(_round_trip())

    # Verify Runner & FastAPI runtime factory honor SQLite config
    runner = create_agent_runtime_runner(storage_config=sqlite_cfg)
    assert isinstance(runner.session_service, SqliteSessionService)
    assert isinstance(runner.memory_service, SqliteMemoryService)

    runtime_app = create_runtime_app(storage_config=sqlite_cfg)
    assert runtime_app.title == "Grocery & Meal Prep Helper (Synthetic)"


def test_adk_app_configures_compaction_plugin_and_resumability() -> None:
    assert adk_app.events_compaction_config is not None
    assert adk_app.events_compaction_config.token_threshold == 8000
    assert adk_app.events_compaction_config.event_retention_size == 4
    assert adk_app.resumability_config is not None
    assert adk_app.resumability_config.is_resumable is True
    assert any(plugin.name == "context_filter_plugin" for plugin in adk_app.plugins)
