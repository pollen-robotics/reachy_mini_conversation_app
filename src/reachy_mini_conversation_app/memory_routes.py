"""JSON-RPC methods for long-term memory.

The mobile app shows the robot's memory as a list of short facts. Here each
fact is one dreamer-written memory: its id, its one-line summary, and the date
of the conversation it came from. Only the dreamer writes memories; these
methods let the user read them, delete one, erase everything, or switch memory
off.
"""

import asyncio
import logging
from typing import Any
from collections.abc import Callable, Awaitable

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.memory.dates import event_date
from reachy_mini_conversation_app.memory.index_renderer import rebuild_index


logger = logging.getLogger(__name__)

# Kept for clients that show a capacity. The dreamer has no hard cap: the index
# folds older topics instead, so this is only a display hint.
MAX_FACTS = 200


def _str_param(params: dict[str, Any], name: str) -> str | None:
    value = params.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise JsonRpcError(f"{name} must be a non-empty string", reason="invalid_params", code=-32602)
    return value.strip()


def _created_at_ms(memory: dict[str, Any]) -> int:
    """Milliseconds since the epoch for the latest conversation this memory came from."""
    when = event_date(memory)
    return int(when.timestamp() * 1000) if when is not None else 0


def memory_to_fact_json(memory: dict[str, Any]) -> dict[str, object]:
    """Return the fact shape the mobile app reads: ``{id, text, createdAt}``."""
    return {"id": memory["id"], "text": memory.get("summary") or "", "createdAt": _created_at_ms(memory)}


def register_memory_methods(
    rpc: JsonRpcServer,
    *,
    memory_manager: Any | None,
    set_enabled: Callable[[bool], None],
    refresh_instructions: Callable[[], Awaitable[bool]],
) -> None:
    """Register memory.* methods for clients that manage stored memories."""

    async def _refresh() -> bool:
        # The index lives in the prompt, so the model only sees a change once its
        # instructions are replaced. Best-effort: the store is already written,
        # and the next session rebuilds them regardless.
        try:
            return await refresh_instructions()
        except Exception:
            logger.exception("Memory changed but the live session could not be refreshed")
            return False

    def _require_manager() -> Any:
        if memory_manager is None:
            raise JsonRpcError("memory store unavailable", reason="memory_unavailable")
        return memory_manager

    def _list_newest_first() -> list[dict[str, Any]]:
        memories = _require_manager().list_memories(include_superseded=False)
        return sorted(memories, key=_created_at_ms, reverse=True)

    async def _list(_params: dict[str, Any]) -> dict[str, object]:
        try:
            memories = await asyncio.to_thread(_list_newest_first)
        except OSError as exc:
            logger.exception("Failed to read memories")
            raise JsonRpcError(str(exc), reason="memory_unavailable") from exc
        return {
            "facts": [memory_to_fact_json(m) for m in memories],
            "max_facts": MAX_FACTS,
            "enabled": config.MEMORY_ENABLED,
        }

    def _forget_sync(memory_id: str | None, query: str | None) -> dict[str, Any] | None:
        manager = _require_manager()
        memories = manager.list_memories(include_superseded=False)
        target: dict[str, Any] | None = None
        if memory_id is not None:
            target = next((m for m in memories if m["id"] == memory_id), None)
        elif query is not None:
            needle = query.casefold()
            matches = [m for m in memories if needle in (m.get("summary") or "").casefold()]
            target = matches[0] if len(matches) == 1 else None
        if target is None or not manager.delete_memory(target["id"]):
            return None
        # The versions it replaced go too: hidden from the list, they would
        # otherwise keep what the user asked to forget.
        everything = manager.list_memories(include_superseded=True)
        doomed = {target["id"]}
        while True:
            older = {m["id"] for m in everything if m.get("superseded_by") in doomed and m["id"] not in doomed}
            if not older:
                break
            for memory_id in older:
                manager.delete_memory(memory_id)
            doomed |= older
        rebuild_index(manager)
        return target

    async def _forget(params: dict[str, Any]) -> dict[str, object]:
        memory_id = _str_param(params, "id")
        query = _str_param(params, "query")
        if memory_id is None and query is None:
            raise JsonRpcError("forget requires 'id' or 'query'", reason="invalid_params", code=-32602)
        try:
            removed = await asyncio.to_thread(_forget_sync, memory_id, query)
        except OSError as exc:
            logger.exception("Failed to forget a memory")
            raise JsonRpcError(str(exc), reason="memory_unavailable") from exc
        applied = await _refresh() if removed else False
        return {
            "ok": True,
            "removed": memory_to_fact_json(removed) if removed else None,
            "applied_live": applied,
        }

    async def _clear(_params: dict[str, Any]) -> dict[str, object]:
        try:
            await asyncio.to_thread(lambda: _require_manager().clear())
        except OSError as exc:
            logger.exception("Failed to clear memory")
            raise JsonRpcError(str(exc), reason="memory_unavailable") from exc
        return {"ok": True, "applied_live": await _refresh()}

    async def _set_enabled(params: dict[str, Any]) -> dict[str, object]:
        enabled = params.get("enabled")
        if not isinstance(enabled, bool):
            raise JsonRpcError("enabled must be a boolean", reason="invalid_params", code=-32602)
        set_enabled(enabled)
        if not enabled and memory_manager is not None:
            # A dream running now stops before its next write.
            memory_manager.cancel_dreams()
        return {"enabled": config.MEMORY_ENABLED, "applied_live": await _refresh()}

    rpc.register("memory.list", _list)
    rpc.register("memory.forget", _forget)
    rpc.register("memory.clear", _clear)
    rpc.register("memory.set_enabled", _set_enabled)
