"""Context compaction, context-window trimming, and configurable storage (in-memory / SQLite)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Literal, Protocol

from google.adk.memory import BaseMemoryService, InMemoryMemoryService, SqliteMemoryService
from google.adk.sessions import BaseSessionService, InMemorySessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types as genai_types
from pydantic import BaseModel, Field

HISTORY_COMPACTION_THRESHOLD: int = 6
HISTORY_RETENTION_COUNT: int = 3
MAX_PANTRY_ITEMS_STORED: int = 50
MAX_CONTEXT_MESSAGES: int = 8
MAX_CONTEXT_CHARS: int = 6000
COMPACTION_TOKEN_THRESHOLD: int = 8000
COMPACTION_EVENT_RETENTION_SIZE: int = 4
CONTEXT_WINDOW_MAX_INVOCATIONS: int = 6


class StorageConfig(BaseModel):
    """Configuration for session, memory, and state persistence."""

    storage_backend: Literal["memory", "sqlite"] = "memory"
    sqlite_dir: str = Field(default=".synthetic_data")
    session_db_filename: str = Field(default="sessions.db")
    memory_db_filename: str = Field(default="memory.db")
    state_db_filename: str = Field(default="state_store.db")

    @classmethod
    def from_env(cls) -> StorageConfig:
        raw_backend = os.getenv("MEAL_PREP_STORAGE_BACKEND", "memory").strip().lower()
        backend: Literal["memory", "sqlite"] = "sqlite" if raw_backend == "sqlite" else "memory"
        sqlite_dir = os.getenv("MEAL_PREP_SQLITE_DIR", ".synthetic_data").strip() or ".synthetic_data"
        return cls(storage_backend=backend, sqlite_dir=sqlite_dir)

    def session_db_path(self) -> Path:
        return Path(self.sqlite_dir).resolve() / self.session_db_filename

    def memory_db_path(self) -> Path:
        return Path(self.sqlite_dir).resolve() / self.memory_db_filename

    def state_db_path(self) -> Path:
        return Path(self.sqlite_dir).resolve() / self.state_db_filename

    def session_service_uri(self) -> str | None:
        if self.storage_backend != "sqlite":
            return None
        path = self.session_db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path}"

    def memory_service_uri(self) -> str | None:
        if self.storage_backend != "sqlite":
            return None
        path = self.memory_db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path}"


class StateStoreProtocol(Protocol):
    """Minimal key-value synthetic state store protocol."""

    def save_state(self, namespace: str, state: dict[str, Any]) -> None: ...
    def load_state(self, namespace: str) -> dict[str, Any]: ...
    def delete_state(self, namespace: str) -> None: ...


class InMemoryStateStore:
    """Default ephemeral state store for tests and local runs."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}

    def save_state(self, namespace: str, state: dict[str, Any]) -> None:
        self._records[namespace] = json.loads(json.dumps(state))

    def load_state(self, namespace: str) -> dict[str, Any]:
        return json.loads(json.dumps(self._records.get(namespace, {})))

    def delete_state(self, namespace: str) -> None:
        self._records.pop(namespace, None)


class SqliteStateStore:
    """Lightweight stdlib sqlite3 state store for synthetic cross-restart persistence."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS synthetic_state (
                    namespace TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def save_state(self, namespace: str, state: dict[str, Any]) -> None:
        serialized = json.dumps(state, sort_keys=True)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO synthetic_state (namespace, payload_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(namespace) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (namespace, serialized),
            )
            conn.commit()

    def load_state(self, namespace: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM synthetic_state WHERE namespace = ?",
                (namespace,),
            ).fetchone()
        return json.loads(row[0]) if row else {}

    def delete_state(self, namespace: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM synthetic_state WHERE namespace = ?", (namespace,))
            conn.commit()


def create_session_service(config: StorageConfig | None = None) -> BaseSessionService:
    """Create either InMemorySessionService (default) or ADK SqliteSessionService."""
    cfg = config or StorageConfig.from_env()
    if cfg.storage_backend == "sqlite":
        path = cfg.session_db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        return SqliteSessionService(db_path=str(path))
    return InMemorySessionService()


def create_memory_service(config: StorageConfig | None = None) -> BaseMemoryService:
    """Create either InMemoryMemoryService (default) or ADK SqliteMemoryService."""
    cfg = config or StorageConfig.from_env()
    if cfg.storage_backend == "sqlite":
        path = cfg.memory_db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        return SqliteMemoryService(db_path=path)
    return InMemoryMemoryService()


def create_state_store(config: StorageConfig | None = None) -> StateStoreProtocol:
    """Create either InMemoryStateStore (default) or SqliteStateStore."""
    cfg = config or StorageConfig.from_env()
    if cfg.storage_backend == "sqlite":
        return SqliteStateStore(db_path=cfg.state_db_path())
    return InMemoryStateStore()


def record_interaction_and_compact(
    state: dict[str, Any],
    entry: dict[str, Any],
    *,
    max_entries: int = HISTORY_COMPACTION_THRESHOLD,
    keep_recent: int = HISTORY_RETENTION_COUNT,
) -> dict[str, Any]:
    """Append an interaction entry to session state and compact older entries when needed."""
    history = list(state.get("interaction_history", []))
    history.append(entry)
    state["interaction_history"] = history
    return compact_interaction_history(
        state,
        max_entries=max_entries,
        keep_recent=keep_recent,
    )


def compact_interaction_history(
    state: dict[str, Any],
    *,
    max_entries: int = HISTORY_COMPACTION_THRESHOLD,
    keep_recent: int = HISTORY_RETENTION_COUNT,
) -> dict[str, Any]:
    """Compact older session interaction history and cap pantry item storage."""
    if keep_recent < 1:
        raise ValueError("keep_recent must be at least 1.")
    if max_entries < keep_recent:
        raise ValueError("max_entries must be greater than or equal to keep_recent.")

    compacted = False
    evicted_count = 0

    pantry = state.get("pantry_items")
    if isinstance(pantry, list) and len(pantry) > MAX_PANTRY_ITEMS_STORED:
        trimmed_pantry = sorted(set(pantry))
        trimmed_count = max(0, len(trimmed_pantry) - MAX_PANTRY_ITEMS_STORED)
        state["pantry_items"] = trimmed_pantry[:MAX_PANTRY_ITEMS_STORED]
        state["pantry_items_trimmed_count"] = (
            int(state.get("pantry_items_trimmed_count", 0)) + trimmed_count
        )

    history = list(state.get("interaction_history", []))
    if len(history) > max_entries:
        evicted = history[:-keep_recent]
        retained = history[-keep_recent:]
        evicted_count = len(evicted)
        compacted = True

        existing = dict(state.get("compacted_history_summary", {}))
        dietary_focuses = set(existing.get("dietary_focuses_seen", []))
        total_meals_planned = int(existing.get("total_meals_planned", 0))
        orders_prepared = int(existing.get("orders_prepared", 0))
        cumulative_usd = float(existing.get("cumulative_estimated_usd", 0.0))
        prev_count = int(existing.get("compacted_entry_count", 0))
        actions_seen = list(existing.get("recent_compacted_actions", []))

        for item in evicted:
            action = str(item.get("action", "unknown"))
            actions_seen.append(action)
            focus = item.get("dietary_focus")
            if isinstance(focus, str) and focus:
                dietary_focuses.add(focus)
            meals = item.get("meals_count")
            if isinstance(meals, int):
                total_meals_planned += meals
            if action == "prepare_grocery_order":
                orders_prepared += 1
            est = item.get("estimated_total_usd")
            if isinstance(est, (int, float)):
                cumulative_usd += float(est)

        new_count = prev_count + evicted_count
        sorted_focuses = sorted(dietary_focuses)
        summary_text = (
            f"Compacted {new_count} older synthetic turn(s): "
            f"{total_meals_planned} meal(s) planned across "
            f"{', '.join(sorted_focuses) or 'unspecified'} focus(es), "
            f"{orders_prepared} order(s) prepared, "
            f"cumulative synthetic estimate ${round(cumulative_usd, 2):.2f}."
        )
        state["compacted_history_summary"] = {
            "compacted_entry_count": new_count,
            "dietary_focuses_seen": sorted_focuses,
            "total_meals_planned": total_meals_planned,
            "orders_prepared": orders_prepared,
            "cumulative_estimated_usd": round(cumulative_usd, 2),
            "recent_compacted_actions": actions_seen[-5:],
            "summary_text": summary_text,
        }
        state["interaction_history"] = retained

    return {
        "compacted": compacted,
        "evicted_count": evicted_count,
        "retained_count": len(state.get("interaction_history", [])),
    }


def _content_char_length(content: genai_types.Content) -> int:
    total = 0
    for part in content.parts or []:
        text = getattr(part, "text", None)
        if isinstance(text, str):
            total += len(text)
    return total


def trim_llm_contents(
    contents: list[genai_types.Content],
    *,
    max_messages: int = MAX_CONTEXT_MESSAGES,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> tuple[list[genai_types.Content], int]:
    """Trim older LLM conversation messages when exceeding message or character thresholds."""
    if not contents:
        return [], 0

    total_chars = sum(_content_char_length(item) for item in contents)
    if len(contents) <= max_messages and total_chars <= max_chars:
        return list(contents), 0

    retained: list[genai_types.Content] = []
    running_chars = 0
    message_budget = max(1, max_messages - 1)
    for idx in range(len(contents) - 1, -1, -1):
        msg = contents[idx]
        msg_chars = _content_char_length(msg)
        if retained and (len(retained) >= message_budget or running_chars + msg_chars > max_chars):
            break
        retained.append(msg)
        running_chars += msg_chars

    retained.reverse()
    evicted_count = len(contents) - len(retained)
    if evicted_count <= 0:
        return list(contents), 0

    summary_content = genai_types.Content(
        role="user",
        parts=[
            genai_types.Part(
                text=(
                    f"[Compacted context notice: {evicted_count} earlier synthetic message(s) "
                    "trimmed to stay within the active context window.]"
                )
            )
        ],
    )
    return [summary_content, *retained], evicted_count
