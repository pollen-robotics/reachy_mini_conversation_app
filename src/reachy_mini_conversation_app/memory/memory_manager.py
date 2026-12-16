"""On-disk memory storage for the Reachy Mini conversation app."""

from __future__ import annotations
import os
import re
import json
import time
import shutil
import logging
import tempfile
import threading
from typing import Any, Iterator
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

from reachy_mini_conversation_app.memory.frontmatter import (
    dump_frontmatter,
    parse_frontmatter,
)


logger = logging.getLogger(__name__)

MAX_DREAM_ATTEMPTS = 3
# The former remember/forget store, in the app instance directory.
LEGACY_FACTS_FILENAME = "memory.v1.json"
# A reconnect within this many seconds of the last logged line continues the same log.
SESSION_CONTINUE_S = 600.0
ALLOWED_KINDS = {"fact", "preference", "event", "skill", "relationship", "goal", "other"}
# The 3-hex suffix keeps the slug/date split unambiguous.
_MEMORY_ID_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}_[a-z0-9][a-z0-9_-]*_[0-9a-f]{3}$")


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_name = tmp.name
    os.replace(tmp_name, path)


def _one_line_summary(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("---"):
            continue
        return stripped
    return ""


_LOG_VALUE_MAX_CHARS = 500
_LOG_LINE_MAX_CHARS = 1500


def _clip(text: str, limit: int = _LOG_LINE_MAX_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"... <{len(text) - limit} chars cut>"


def _without_long_values(value: Any) -> Any:
    """Copy ``value`` with long strings (images, pages) replaced by a short marker."""
    if isinstance(value, dict):
        return {k: _without_long_values(v) for k, v in value.items() if k != "b64_im"}
    if isinstance(value, list):
        return [_without_long_values(v) for v in value]
    if isinstance(value, str) and len(value) > _LOG_VALUE_MAX_CHARS:
        return f"<{len(value)} chars omitted>"
    return value


def _memory_ids_in(value: Any) -> set[str]:
    """Every memory id found anywhere in a recall tool's result."""
    found: set[str] = set()
    if isinstance(value, dict):
        mem_id = value.get("id")
        if isinstance(mem_id, str) and _MEMORY_ID_PATTERN.fullmatch(mem_id):
            found.add(mem_id)
        for v in value.values():
            found |= _memory_ids_in(v)
    elif isinstance(value, list):
        for v in value:
            found |= _memory_ids_in(v)
    return found


def _clean_tags(tags: Any) -> list[str]:
    """Tags as the index uses them: lowercase single tokens, no duplicates.

    A tag becomes a heading in the index, so whitespace and newlines inside one
    turn into hyphens; empty tags are dropped.
    """
    out: list[str] = []
    for tag in tags if isinstance(tags, list) else []:
        cleaned = "-".join(str(tag).lower().split()).strip("-")
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def default_memory_data_dir(instance_path: str | Path | None) -> Path:
    """Folder that holds ``memory/``: the override, else the app instance folder.

    ``REACHY_MINI_DATA_DIRECTORY`` wins; otherwise memory sits beside the app's
    other user data (settings, profiles) in its instance directory, or in the
    XDG data home when the app runs without one.
    """
    from reachy_mini_conversation_app.config import config

    if config.DATA_DIRECTORY is not None:
        return Path(config.DATA_DIRECTORY)
    if instance_path is not None:
        return Path(instance_path).expanduser()
    data_home = os.getenv("XDG_DATA_HOME")
    data_root = Path(data_home).expanduser() if data_home else Path.home() / ".local" / "share"
    return data_root / "reachy_mini_conversation_app"


class DreamCancelled(RuntimeError):
    """The user erased memory or turned it off while a dream was running."""


class MemoryManager:
    """Owns on-disk memory storage for the conversation app."""

    def __init__(self, data_dir: Path) -> None:
        """Initialize memory under ``data_dir``."""
        self._data_dir = data_dir
        self._memory_dir = data_dir / "memory"
        self._active_path = self._memory_dir / "active_memory.md"
        self._memories_dir = self._memory_dir / "memories"
        self._logs_dir = self._memory_dir / "logs"
        self._pending_logs_dir = self._logs_dir / "pending"
        self._processed_logs_dir = self._logs_dir / "processed"
        self._session_log_path: Path | None = None
        self._session_log_header: str = ""
        # One dream at a time per store, whichever handler launched it (a backend
        # restart builds a new handler over the same MemoryManager).
        self._dreaming = threading.Lock()
        # Erase and "memory off" bump the generation; a dream started under an
        # older one stops before its next write. Writes and erase share a lock,
        # so a check and its write cannot straddle an erase.
        self._write_lock = threading.RLock()
        self._generation = 0
        self._ensure_dirs()
        self._migrate_legacy_layout()
        self._import_legacy_facts()
        self._ensure_index()
        self._start_session_log()
        logger.info("MemoryManager initialized: data_dir=%s", data_dir)

    def _ensure_dirs(self) -> None:
        for d in (
            self._memory_dir,
            self._memories_dir,
            self._logs_dir,
            self._pending_logs_dir,
            self._processed_logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def _migrate_legacy_layout(self) -> None:
        moved = 0
        for entry in self._logs_dir.iterdir():
            if entry.is_file() and entry.suffix == ".log":
                target = self._pending_logs_dir / entry.name
                if target.exists():
                    logger.warning("Legacy log already in pending/: %s", entry.name)
                    continue
                shutil.move(str(entry), str(target))
                moved += 1
        if moved:
            logger.info("Migrated %d legacy log(s) to logs/pending/", moved)

        archive_dir = self._memory_dir / "archive"
        if archive_dir.exists():
            try:
                shutil.rmtree(archive_dir)
                logger.info("Removed legacy archive/ directory")
            except OSError as e:
                logger.warning("Failed to remove legacy archive/: %s", e)

    def _import_legacy_facts(self) -> None:
        """Hand facts saved by the former ``remember`` tool to the next dream, once.

        Main's earlier memory kept up to 60 short facts in ``memory.v1.json``
        beside the app's settings. Each fact becomes a user line in a pending
        log dated the day it was saved, so the dreamer folds it in like any
        conversation; the file is then renamed ``.imported`` (erase deletes it).
        """
        legacy = self._data_dir / LEGACY_FACTS_FILENAME
        if not legacy.is_file():
            return
        try:
            facts = json.loads(legacy.read_text(encoding="utf-8")).get("facts") or []
        except (OSError, ValueError, AttributeError) as e:
            logger.warning("Could not read legacy memory facts %s: %s", legacy, e)
            return
        by_day: dict[str, list[str]] = {}
        for fact in facts:
            if not isinstance(fact, dict) or not str(fact.get("text") or "").strip():
                continue
            created_ms = fact.get("createdAt")
            when = (
                datetime.fromtimestamp(created_ms / 1000, tz=timezone.utc)
                if isinstance(created_ms, (int, float))
                else _now_utc()
            )
            by_day.setdefault(when.strftime("%Y-%m-%d"), []).append(" ".join(str(fact["text"]).split()))
        for day, texts in sorted(by_day.items()):
            lines = [f"--- session {day} 00:00 UTC (facts kept by the previous memory, imported) ---", ""]
            lines += [f"00:00:00 user: Something you saved about me earlier: {text}" for text in texts]
            _atomic_write(self._pending_logs_dir / f"{day}_00-00_imported-facts.log", "\n".join(lines) + "\n")
        legacy.rename(legacy.with_name(LEGACY_FACTS_FILENAME + ".imported"))
        logger.info("Imported %d legacy memory fact(s) for the next dream.", sum(len(t) for t in by_day.values()))

    def _ensure_index(self) -> None:
        if self._active_path.exists():
            return
        if not any(self._memories_dir.glob("*.md")):
            return
        try:
            from reachy_mini_conversation_app.memory.index_renderer import rebuild_index

            rebuild_index(self)
            logger.info("Rebuilt missing active_memory.md from existing memories.")
        except Exception as e:
            logger.warning("Failed to rebuild missing active_memory.md: %s", e)

    def new_session(self, *, continue_within_s: float = SESSION_CONTINUE_S) -> None:
        """Rotate the live session log file, unless the conversation just reconnected.

        A websocket drop or a personality change reconnects the realtime session
        within seconds. Rotating then would cut one conversation in two and let
        a dream start mid-chat over its first half, so a log written to less
        than ``continue_within_s`` ago is kept.
        """
        current = self._session_log_path
        if current is not None and continue_within_s > 0 and current.is_file():
            idle_s = time.time() - current.stat().st_mtime
            if idle_s < continue_within_s:
                logger.info("MemoryManager continues session %s (last line %.0f s ago).", current.name, idle_s)
                return
        self._start_session_log()
        logger.info(
            "MemoryManager new session: %s",
            self._session_log_path.name if self._session_log_path else "?",
        )

    def _start_session_log(self) -> None:
        now = _now_utc()
        base = now.strftime("%Y-%m-%d_%H-%M")
        path = self._pending_logs_dir / f"{base}.log"
        suffix = 2
        while path.exists():
            path = self._pending_logs_dir / f"{base}_{suffix}.log"
            suffix += 1
        self._session_log_path = path
        self._session_log_header = f"--- session {now.strftime('%Y-%m-%d %H:%M')} UTC ---\n\n"

    def _append_log(self, line: str) -> None:
        if self._session_log_path is None:
            return
        try:
            with open(self._session_log_path, "a", encoding="utf-8") as f:
                if f.tell() == 0:
                    f.write(self._session_log_header)
                f.write(line + "\n")
        except OSError as e:
            logger.warning("Failed to write conversation log: %s", e)

    def log_turn(self, role: str, content: str) -> None:
        """Log a user or assistant transcript turn."""
        if not content or not content.strip():
            return
        ts = _now_utc().strftime("%H:%M:%S")
        self._append_log(f"{ts} {role}: {content.strip()}")

    def log_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        """Log a completed tool call, in a form safe to keep and to send to the dreamer.

        Recall results are logged as the ids they returned, never the memory
        bodies: a memory the user deleted must not come back from a transcript.
        Long values (a camera frame in base64, a web page) are cut out.
        """
        ts = _now_utc().strftime("%H:%M:%S")
        args_str = _clip(json.dumps(args or {}, ensure_ascii=False))
        if tool_name.startswith("recall_"):
            loggable: Any = {"recalled_ids": sorted(_memory_ids_in(result or {}))}
        else:
            loggable = _without_long_values(result or {})
        result_str = _clip(json.dumps(loggable, ensure_ascii=False))
        self._append_log(f"{ts} tool: {tool_name}({args_str}) -> {result_str}")

    def read_current_session_log(self) -> str:
        """Return the whole current session log, or empty string if none."""
        if self._session_log_path is None or not self._session_log_path.exists():
            return ""
        try:
            return self._session_log_path.read_text(encoding="utf-8")
        except OSError as e:
            logger.warning("Failed to read current session log: %s", e)
            return ""

    def list_pending_logs(self, exclude_session: bool = True) -> list[str]:
        """Return pending log filenames in chronological order."""
        try:
            names = sorted(p.name for p in self._pending_logs_dir.glob("*.log"))
        except OSError:
            return []
        if exclude_session and self._session_log_path is not None:
            active = self._session_log_path.name
            names = [n for n in names if n != active]
        return names

    def read_pending_log(self, filename: str) -> str:
        """Read a pending log file. Raises FileNotFoundError if missing."""
        path = self._pending_logs_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"pending log not found: {filename}")
        return path.read_text(encoding="utf-8")

    def mark_log_processed(self, filename: str) -> None:
        """Move a pending log to processed logs."""
        if self._session_log_path is not None and filename == self._session_log_path.name:
            raise RuntimeError(f"cannot mark active session log as processed: {filename}")
        src = self._pending_logs_dir / filename
        dst = self._processed_logs_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"pending log not found: {filename}")
        shutil.move(str(src), str(dst))

    def record_failed_dream(self, filename: str) -> int:
        """Count one failed dream over a pending log; retire it after a few attempts.

        A log the endpoint keeps failing on (too long, malformed) would otherwise
        be retried, and paid for, at every session start. After
        ``MAX_DREAM_ATTEMPTS`` it moves to ``logs/failed/``, kept for inspection.
        Returns the number of attempts so far.
        """
        attempts_path = self._logs_dir / "attempts.json"
        try:
            attempts: dict[str, int] = json.loads(attempts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            attempts = {}
        count = int(attempts.get(filename, 0)) + 1
        attempts[filename] = count
        if count >= MAX_DREAM_ATTEMPTS:
            failed_dir = self._logs_dir / "failed"
            failed_dir.mkdir(parents=True, exist_ok=True)
            src = self._pending_logs_dir / filename
            if src.is_file():
                shutil.move(str(src), str(failed_dir / filename))
                logger.warning("[DREAM] %s failed %d times; moved to logs/failed/.", filename, count)
            attempts.pop(filename, None)
        _atomic_write(attempts_path, json.dumps(attempts, indent=1))
        return count

    def _memory_path(self, memory_id: str) -> Path:
        if not _MEMORY_ID_PATTERN.fullmatch(memory_id):
            raise ValueError(
                f"invalid memory id: {memory_id!r}. Expected format: YYYY-MM-DD_<slug>_<3-hex>, ASCII lowercase."
            )
        return self._memories_dir / f"{memory_id}.md"

    def _load_memory(self, memory_id: str) -> tuple[dict[str, Any], str]:
        path = self._memory_path(memory_id)
        if not path.is_file():
            raise FileNotFoundError(f"memory not found: {memory_id}")
        text = path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(text)
        if not meta or meta.get("id") != memory_id:
            logger.warning("Memory %s has missing/mismatched id in frontmatter", memory_id)
        return meta, body

    def read_memory(self, memory_id: str) -> dict[str, Any]:
        """Return ``{id, frontmatter, body}`` for an existing memory file."""
        meta, body = self._load_memory(memory_id)
        return {"id": memory_id, "frontmatter": meta, "body": body}

    def memory_exists(self, memory_id: str) -> bool:
        """Return True if a memory file exists on disk."""
        try:
            return self._memory_path(memory_id).is_file()
        except ValueError:
            return False

    def write_memory(
        self,
        memory_id: str,
        body: str,
        *,
        kind: str,
        tags: list[str],
        sources: list[str] | None = None,
        related_to: list[str] | None = None,
        pinned: bool = False,
        supersedes: str | None = None,
        superseded_by: str | None = None,
        created: datetime | None = None,
    ) -> Path:
        """Create a new memory file. Raises ``FileExistsError`` if it exists."""
        path = self._memory_path(memory_id)
        if path.exists():
            raise FileExistsError(f"memory already exists: {memory_id}")
        if kind not in ALLOWED_KINDS:
            raise ValueError(f"invalid kind: {kind!r}. One of {sorted(ALLOWED_KINDS)}")
        meta: dict[str, Any] = {
            "id": memory_id,
            "created": (created or _now_utc()).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sources": list(sources or []),
            "kind": kind,
            "tags": _clean_tags(tags),
            "related_to": list(related_to or []),
            "pinned": bool(pinned),
            "supersedes": supersedes,
            "superseded_by": superseded_by,
        }
        _atomic_write(path, dump_frontmatter(meta, body.strip() + "\n"))
        return path

    def update_memory(
        self,
        memory_id: str,
        *,
        body: str | None = None,
        frontmatter_updates: dict[str, Any] | None = None,
        add_sources: list[str] | None = None,
    ) -> Path:
        """Overwrite an existing memory. Merges ``frontmatter_updates`` over the existing frontmatter.

        ``add_sources`` is added to the existing ``sources`` (never replacing them):
        each source is a conversation the memory was discussed in.
        """
        meta, existing_body = self._load_memory(memory_id)
        if add_sources:
            sources = [str(x) for x in meta.get("sources") or []]
            sources.extend(x for x in add_sources if x and x not in sources)
            meta["sources"] = sources
        if frontmatter_updates:
            new_kind = frontmatter_updates.get("kind", meta.get("kind"))
            if new_kind is not None and new_kind not in ALLOWED_KINDS:
                raise ValueError(f"invalid kind: {new_kind!r}")
            meta.update(frontmatter_updates)
            if "tags" in frontmatter_updates:
                meta["tags"] = _clean_tags(frontmatter_updates["tags"])
        meta["id"] = memory_id  # never let callers rename via update
        new_body = (body if body is not None else existing_body).strip() + "\n"
        path = self._memory_path(memory_id)
        _atomic_write(path, dump_frontmatter(meta, new_body))
        return path

    def list_memories(
        self,
        *,
        tag: str | None = None,
        kind: str | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """List memory summaries, optionally filtered by tag and/or kind."""
        out: list[dict[str, Any]] = []
        for path in sorted(self._memories_dir.glob("*.md")):
            try:
                text = path.read_text(encoding="utf-8")
                meta, body = parse_frontmatter(text)
            except (OSError, ValueError) as e:
                logger.warning("Skipping unreadable memory %s: %s", path.name, e)
                continue
            mem_id = meta.get("id") or path.stem
            if not include_superseded and meta.get("superseded_by"):
                continue
            tags_val = meta.get("tags") or []
            if tag is not None and tag not in tags_val:
                continue
            if kind is not None and meta.get("kind") != kind:
                continue
            out.append(
                {
                    "id": mem_id,
                    "summary": _one_line_summary(body),
                    "tags": list(tags_val),
                    "kind": meta.get("kind"),
                    "pinned": bool(meta.get("pinned", False)),
                    "created": meta.get("created"),
                    "sources": list(meta.get("sources") or []),
                    "superseded_by": meta.get("superseded_by"),
                }
            )
        return out

    @property
    def generation(self) -> int:
        """Counter bumped by every erase or cancel; dreams compare it before writing."""
        return self._generation

    def cancel_dreams(self) -> None:
        """Stop any running dream before its next write (memory turned off)."""
        with self._write_lock:
            self._generation += 1

    @contextmanager
    def dream_write(self, generation: int) -> Iterator[None]:
        """Hold the write lock for one dreamer write; raise if the dream was cancelled."""
        with self._write_lock:
            if generation != self._generation:
                raise DreamCancelled("memory was erased or turned off during the dream")
            yield

    def try_begin_dream(self) -> bool:
        """Claim the store for one dream; False when another dream is running."""
        return self._dreaming.acquire(blocking=False)

    def end_dream(self) -> None:
        """Release the claim taken by ``try_begin_dream``."""
        self._dreaming.release()

    def delete_memory(self, memory_id: str) -> bool:
        """Delete one memory file (user request from settings). Returns whether it existed.

        The dreamer stays the only *author* of memories; deletion is the one
        user-driven write, and ``os.remove`` is atomic, so no lock is needed.
        Memories that pointed at it keep a dangling id, which readers skip.
        """
        try:
            path = self._memory_path(memory_id)
        except ValueError:
            return False
        with self._write_lock:
            try:
                path.unlink()
            except FileNotFoundError:
                return False
        return True

    def clear(self) -> None:
        """Erase everything the robot remembers: memories, index and transcripts.

        Logs go too, so a later dream cannot rebuild what the user erased. The
        open session keeps logging into a fresh file after this.
        """
        with self._write_lock:
            self._generation += 1
            for folder in (
                self._memories_dir,
                self._pending_logs_dir,
                self._processed_logs_dir,
                self._logs_dir / "failed",
            ):
                for path in folder.glob("*"):
                    if path.is_file():
                        path.unlink(missing_ok=True)
            (self._logs_dir / "attempts.json").unlink(missing_ok=True)
            for legacy in (LEGACY_FACTS_FILENAME, LEGACY_FACTS_FILENAME + ".imported"):
                (self._data_dir / legacy).unlink(missing_ok=True)
            self._atomic_write_active("")

    def find_related_memories(
        self,
        *,
        query: str = "",
        tags: list[str] | None = None,
        limit: int = 10,
        body_preview_chars: int = 0,
    ) -> list[dict[str, Any]]:
        """Rank memories by substring matches over query and tags."""
        needles: list[str] = []
        if query:
            needles.extend(tok for tok in query.lower().split() if tok)
        if tags:
            needles.extend(t.lower() for t in tags if t)
        if not needles:
            return []

        scored: list[tuple[int, dict[str, Any]]] = []
        for path in sorted(self._memories_dir.glob("*.md")):
            try:
                text = path.read_text(encoding="utf-8")
                meta, body = parse_frontmatter(text)
            except (OSError, ValueError) as e:
                logger.warning("Skipping unreadable memory %s: %s", path.name, e)
                continue
            if meta.get("superseded_by"):
                continue
            mem_id = meta.get("id") or path.stem
            tags_val = meta.get("tags") or []
            summary = _one_line_summary(body)
            haystack = " ".join(
                [
                    mem_id,
                    " ".join(tags_val),
                    str(meta.get("kind") or ""),
                    summary,
                    body,
                ]
            ).lower()
            score = sum(1 for needle in needles if needle in haystack)
            if score == 0:
                continue
            entry: dict[str, Any] = {
                "id": mem_id,
                "summary": summary,
                "tags": list(tags_val),
                "kind": meta.get("kind"),
                "pinned": bool(meta.get("pinned", False)),
                "created": meta.get("created"),
                "score": score,
            }
            if body_preview_chars > 0:
                stripped = body.strip()
                entry["body_preview"] = (
                    stripped if len(stripped) <= body_preview_chars else stripped[:body_preview_chars].rstrip() + "…"
                )
            scored.append((score, entry))
        scored.sort(key=lambda sc: (-sc[0], sc[1]["id"]))
        return [entry for _, entry in scored[: max(1, limit)]]

    def get_memory_block(self) -> str:
        """Return the formatted memory block for system prompt injection."""
        if not self._active_path.exists():
            return ""
        try:
            content = self._active_path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
        if not content:
            return ""
        return (
            "\n\n## MEMORY\n"
            "This is your own memory of the user, curated between sessions. "
            "Answer from it directly whenever you can. If you need a detail it doesn't hold, "
            "call `recall_memories(tag=...)` — you may query several tags in one go — or "
            "`recall_memory(id)` for a specific entry; dates refer to when something was discussed. "
            "One search is usually enough; never chain more than two rounds of lookups before you answer.\n\n"
            + content
        )

    @property
    def memories_dir(self) -> Path:
        """Return the memory-file directory."""
        return self._memories_dir

    @property
    def active_memory_path(self) -> Path:
        """Return the rendered index path."""
        return self._active_path

    @property
    def pending_logs_dir(self) -> Path:
        """Return the pending-log directory."""
        return self._pending_logs_dir

    @property
    def session_log_path(self) -> Path | None:
        """Return the current live log path, if any."""
        return self._session_log_path

    def _atomic_write_active(self, content: str) -> None:
        _atomic_write(self._active_path, content)
