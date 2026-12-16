"""Tests for the memory.* JSON-RPC methods over the dreamer's memory store."""

from typing import Any
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_mini_conversation_app import prompts as prompts_mod
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.memory import MemoryManager, rebuild_index
from reachy_mini_conversation_app.memory_routes import MAX_FACTS, register_memory_methods


DOG_ID = "2026-12-01_dog-mochi_a1b"
FRENCH_ID = "2026-12-10_reply-language_c2d"


def _rpc_call(client: TestClient, method: str, params: dict[str, object] | None = None) -> dict[str, Any]:
    with client.websocket_connect("/rpc") as websocket:
        websocket.send_json({"jsonrpc": "2.0", "id": "1", "method": method, "params": params or {}})
        response: dict[str, Any] = websocket.receive_json()
        return response


def _manager(tmp_path: Path) -> MemoryManager:
    manager = MemoryManager(data_dir=tmp_path)
    manager.write_memory(
        DOG_ID,
        "Has a dog named Mochi.\nMentioned while talking about walks.",
        kind="fact",
        tags=["pets"],
        sources=["2026-12-01_09-00.log"],
    )
    manager.write_memory(
        FRENCH_ID,
        "Prefers replies in French.",
        kind="preference",
        tags=["language"],
        sources=["2026-12-10_18-30.log"],
    )
    rebuild_index(manager)
    return manager


def _client(
    manager: MemoryManager | None,
    enabled_calls: list[bool] | None = None,
    refreshed: list[bool] | None = None,
    live: bool = True,
) -> TestClient:
    app = FastAPI()
    rpc = JsonRpcServer()

    def _set_enabled(enabled: bool) -> None:
        if enabled_calls is not None:
            enabled_calls.append(enabled)
        config.MEMORY_ENABLED = enabled

    async def _refresh_instructions() -> bool:
        if refreshed is not None:
            refreshed.append(True)
        return live

    register_memory_methods(
        rpc,
        memory_manager=manager,
        set_enabled=_set_enabled,
        refresh_instructions=_refresh_instructions,
    )
    rpc.mount(app)
    return TestClient(app)


def test_list_returns_memories_newest_conversation_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The client sees one fact per memory: its id, its one-line summary, its conversation date."""
    monkeypatch.setattr(config, "MEMORY_ENABLED", True)
    result = _rpc_call(_client(_manager(tmp_path)), "memory.list")["result"]

    assert [fact["text"] for fact in result["facts"]] == ["Prefers replies in French.", "Has a dog named Mochi."]
    assert result["facts"][0]["id"] == FRENCH_ID
    assert result["facts"][0]["createdAt"] > result["facts"][1]["createdAt"] > 0
    assert result["max_facts"] == MAX_FACTS
    assert result["enabled"] is True


def test_forget_by_id_deletes_the_file_and_refreshes(tmp_path: Path) -> None:
    """A list-and-tap client removes the exact memory it displayed, and the index follows."""
    manager = _manager(tmp_path)
    refreshed: list[bool] = []

    result = _rpc_call(_client(manager, refreshed=refreshed), "memory.forget", {"id": FRENCH_ID})["result"]

    assert result["removed"]["id"] == FRENCH_ID
    assert [m["id"] for m in manager.list_memories()] == [DOG_ID]
    assert "French" not in manager.active_memory_path.read_text(encoding="utf-8")
    assert result["applied_live"] is True
    assert refreshed == [True]


def test_forget_of_nothing_leaves_the_session_alone(tmp_path: Path) -> None:
    """No memory removed means no prompt change worth pushing."""
    refreshed: list[bool] = []

    result = _rpc_call(
        _client(_manager(tmp_path), refreshed=refreshed), "memory.forget", {"id": "2026-01-01_missing_abc"}
    )["result"]

    assert result == {"ok": True, "removed": None, "applied_live": False}
    assert refreshed == []


def test_forget_by_query_needs_a_single_match(tmp_path: Path) -> None:
    """A query removes a memory only when exactly one summary matches it."""
    manager = _manager(tmp_path)

    result = _rpc_call(_client(manager), "memory.forget", {"query": "mochi"})["result"]
    assert result["removed"]["text"] == "Has a dog named Mochi."

    ambiguous = _rpc_call(_client(_manager(tmp_path / "b")), "memory.forget", {"query": "e"})["result"]
    assert ambiguous["removed"] is None


def test_forget_without_target_is_invalid(tmp_path: Path) -> None:
    """Refusing an empty forget avoids deleting an arbitrary memory."""
    error = _rpc_call(_client(_manager(tmp_path)), "memory.forget")["error"]

    assert error["data"]["reason"] == "invalid_params"


def test_clear_erases_memories_index_and_transcripts(tmp_path: Path) -> None:
    """Erasing must also drop the logs, or the next dream would rebuild what the user erased."""
    manager = _manager(tmp_path)
    (manager.pending_logs_dir / "2026-12-12_10-00.log").write_text("10:00:00 user: hi\n", encoding="utf-8")
    refreshed: list[bool] = []

    result = _rpc_call(_client(manager, refreshed=refreshed), "memory.clear")["result"]

    assert result == {"ok": True, "applied_live": True}
    assert manager.list_memories() == []
    assert manager.list_pending_logs(exclude_session=False) == []
    assert manager.get_memory_block() == ""
    assert refreshed == [True]


def test_clear_reports_when_no_session_was_live(tmp_path: Path) -> None:
    """With no connection the store is still emptied; the next session rebuilds."""
    manager = _manager(tmp_path)

    result = _rpc_call(_client(manager, live=False), "memory.clear")["result"]

    assert result == {"ok": True, "applied_live": False}
    assert manager.list_memories() == []


def test_set_enabled_stops_prompt_injection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Turning memory off keeps the memories but drops the index from the prompt."""
    monkeypatch.setattr(config, "MEMORY_ENABLED", True)
    manager = _manager(tmp_path)
    assert "Mochi" in prompts_mod.get_session_instructions(memory_manager=manager)

    calls: list[bool] = []
    refreshed: list[bool] = []
    result = _rpc_call(_client(manager, calls, refreshed), "memory.set_enabled", {"enabled": False})["result"]

    assert calls == [False]
    # Read live, so a prompt refresh applies it without a reconnect.
    assert result == {"enabled": False, "applied_live": True}
    assert refreshed == [True]
    assert "Mochi" not in prompts_mod.get_session_instructions(memory_manager=manager)
    assert len(manager.list_memories()) == 2


def test_set_enabled_rejects_non_boolean(tmp_path: Path) -> None:
    """A malformed toggle must not silently disable memory."""
    error = _rpc_call(_client(_manager(tmp_path)), "memory.set_enabled", {"enabled": "yes"})["error"]

    assert error["data"]["reason"] == "invalid_params"


def test_methods_fail_cleanly_without_a_store() -> None:
    """No memory manager means an explicit error, never a crash."""
    error = _rpc_call(_client(None), "memory.list")["error"]

    assert error["data"]["reason"] == "memory_unavailable"


def test_forget_also_removes_the_versions_it_replaced(tmp_path: Path) -> None:
    """Superseded memories are hidden from the list, so forgetting must take them along."""
    manager = _manager(tmp_path)
    manager.write_memory(
        "2026-12-12_reply-language_e5f",
        "Prefers replies in English again.",
        kind="preference",
        tags=["language"],
        sources=["2026-12-12_09-00.log"],
        supersedes=FRENCH_ID,
    )
    manager.update_memory(FRENCH_ID, frontmatter_updates={"superseded_by": "2026-12-12_reply-language_e5f"})

    _rpc_call(_client(manager), "memory.forget", {"id": "2026-12-12_reply-language_e5f"})

    assert [m["id"] for m in manager.list_memories(include_superseded=True)] == [DOG_ID]
