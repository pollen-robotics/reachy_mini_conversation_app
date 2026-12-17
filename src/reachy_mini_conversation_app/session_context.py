"""Remember where and when the last conversation happened, so each new one can open differently."""

import os
import json
import asyncio
import logging
import threading
from typing import Any
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from dataclasses import field, asdict, replace, dataclass

import httpx
from huggingface_hub import whoami, get_token
from huggingface_hub.errors import HfHubHTTPError

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.memory import (
    SESSION_CONTEXT_FILENAME,
    normalize_memory_text,
    memory_path_for_instance,
)
from reachy_mini_conversation_app.daemon_api import DaemonApiError, daemon_request
from reachy_mini_conversation_app.tools.get_time import load_timezone, lookup_ip_timezone
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


logger = logging.getLogger(__name__)

MAX_RECENT_OPENINGS = 3
MAX_TOPICS = 8

_STORE_LOCK = threading.Lock()


@dataclass(frozen=True)
class SessionContext:
    """What the robot knew about its surroundings when the last conversation started."""

    session_count: int = 0
    last_started_at: int | None = None  # epoch ms
    recent_openings: list[str] = field(default_factory=list)
    timezone: str | None = None
    owner: str | None = None
    network: str | None = None
    place: str | None = None
    scene: str | None = None
    # "YYYY-MM-DD: topic" of the conversation going on, noted by the model as it goes.
    current_topic: str | None = None
    topics: list[str] = field(default_factory=list)  # past conversations, newest first


def _context_path(instance_path: str | Path | None) -> Path:
    return memory_path_for_instance(instance_path).with_name(SESSION_CONTEXT_FILENAME)


def read_context(instance_path: str | Path | None) -> SessionContext:
    """Return the stored context, or an empty one when the file is missing or unreadable."""
    path = _context_path(instance_path)
    try:
        stored: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return SessionContext()
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read session context at %s: %s", path, exc)
        return SessionContext()
    if not isinstance(stored, dict):
        return SessionContext()
    try:
        return SessionContext(**{key: stored[key] for key in SessionContext.__dataclass_fields__ if key in stored})
    except TypeError as exc:
        logger.warning("Ignoring malformed session context at %s: %s", path, exc)
        return SessionContext()


def update_context(instance_path: str | Path | None, **changes: Any) -> SessionContext:
    """Apply ``changes`` to the stored context and write it back atomically."""
    path = _context_path(instance_path)
    with _STORE_LOCK:
        updated = replace(read_context(instance_path), **changes)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            tmp_path.write_text(json.dumps(asdict(updated), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)
    return updated


def _seconds_since_start(previous: SessionContext, now: datetime) -> float | None:
    if previous.last_started_at is None:
        return None
    return now.timestamp() - previous.last_started_at / 1000


def _local_zone(context: SessionContext) -> ZoneInfo | None:
    # An explicit process TZ wins over the zone looked up from the robot's IP.
    return load_timezone(os.environ.get("TZ", "").removeprefix(":") or context.timezone or "")


def _local_today(context: SessionContext) -> str:
    # The robot clock's zone may not be the user's: date topics in the user's zone when known.
    return datetime.now(_local_zone(context)).date().isoformat()


def record_session_start(
    instance_path: str | Path | None, previous: SessionContext, *, now: datetime, network: str | None
) -> None:
    """Count a new conversation and file the topic of the last one if it never went to sleep."""
    update_context(
        instance_path,
        session_count=previous.session_count + 1,
        last_started_at=int(now.timestamp() * 1000),
        network=network or previous.network,
        # A conversation that stopped without going to sleep never filed its topic.
        topics=[previous.current_topic, *previous.topics][:MAX_TOPICS] if previous.current_topic else previous.topics,
        current_topic=None,
    )


def record_opening(instance_path: str | Path | None, opening: str) -> None:
    """Keep the robot's latest opening lines so the next greeting can avoid them."""
    opening = normalize_memory_text(opening)
    if not opening:
        return
    try:
        previous = read_context(instance_path).recent_openings
        update_context(instance_path, recent_openings=[opening, *previous][:MAX_RECENT_OPENINGS])
    except OSError as exc:
        logger.warning("Failed to record the opening line: %s", exc)


def record_topic(instance_path: str | Path | None, topic: str, finished: str) -> None:
    """Note what the conversation is about now, and file the topic it moved on from."""
    topic, finished = normalize_memory_text(topic), normalize_memory_text(finished)
    current = read_context(instance_path)
    today = _local_today(current)
    changes: dict[str, Any] = {}
    if topic:
        changes["current_topic"] = f"{today}: {topic}"
    # With no topic noted yet, a "finished" one is made up ("no specific subject").
    if finished and current.current_topic:
        changes["topics"] = [f"{today}: {finished}", *current.topics][:MAX_TOPICS]
    update_context(instance_path, **changes)


def replace_topics(instance_path: str | Path | None, topics: list[str]) -> None:
    """Store the consolidated list of past topics; the current one is now part of it."""
    cleaned = [topic for topic in map(normalize_memory_text, topics) if topic]
    update_context(instance_path, topics=cleaned[:MAX_TOPICS], current_topic=None)


def topic_note_request(context: SessionContext) -> str:
    """Return the instruction for the silent topic note taken every few exchanges."""
    return (
        f'Your note of the current topic: "{context.current_topic or "none yet"}". Call note_topic with what '
        "the conversation is about now. If it moved on from the noted topic, also summarize that one in one "
        "sentence as finished. Do not speak."
    )


def wrap_up_request(context: SessionContext) -> str:
    """Return the instruction for the consolidation run before going to sleep."""
    stored = "\n".join(f"- {topic}" for topic in context.topics) or "(none)"
    return (
        f"The conversation is over. Your stored topics, newest first:\n{stored}\n"
        f'Current topic note: "{context.current_topic or "none"}".\n'
        "Call save_topics with the updated list: first a summary of this conversation in one or two "
        f'sentences, starting with "{_local_today(context)}: ", then the older ones. Merge '
        "duplicates, drop trivial ones and anything that only went over earlier conversations (a recap "
        f"is not a topic), keep at most {MAX_TOPICS}, newest first. If this conversation was only a recap, "
        "leave it out. Do not speak."
    )


def read_network(deps: ToolDependencies) -> str | None:
    """Return the Wi-Fi network the robot is on, or None when the daemon does not report one."""
    try:
        status = daemon_request(deps.reachy_mini, "/wifi/status")
    except DaemonApiError as exc:
        logger.info("No Wi-Fi status from the daemon: %s", exc)
        return None
    network = status.get("connected_network") if isinstance(status, dict) else None
    return network if isinstance(network, str) and network else None


async def refresh_identity(instance_path: str | Path | None, previous: SessionContext, network: str | None) -> None:
    """Look up the local timezone and the signed-in account for the next conversation."""
    # The geo-IP lookup goes to a third party: only when no zone is known or the robot changed networks.
    moved = bool(network and previous.network and network != previous.network)
    if not os.environ.get("TZ") and (previous.timezone is None or moved):
        zone = await lookup_ip_timezone()
        # A lookup that falls back to UTC must not replace a real zone found earlier.
        if zone is not None and zone.key != "UTC":
            update_context(instance_path, timezone=zone.key)

    token = config.HF_TOKEN or get_token()
    if not token:
        return
    try:
        account = await asyncio.to_thread(whoami, token=token)
    except (HfHubHTTPError, httpx.HTTPError, OSError, ValueError) as exc:
        logger.warning("Could not resolve the signed-in Hugging Face account: %s", exc)
        return
    owner = account.get("fullname") or account.get("name")
    if isinstance(owner, str) and owner:
        update_context(instance_path, owner=owner)


def _describe_gap(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 2:
        return "a minute ago"
    if minutes < 60:
        return f"{minutes} minutes ago"
    hours = minutes // 60
    if hours < 24:
        return "an hour ago" if hours == 1 else f"{hours} hours ago"
    days = hours // 24
    return "yesterday" if days == 1 else f"{days} days ago"


def _part_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    if 18 <= hour < 22:
        return "evening"
    return "night"


def build_greeting_context(
    previous: SessionContext, *, now: datetime, network: str | None, has_image: bool, continuing: bool = False
) -> str:
    """Return the briefing sent with the greeting prompt, from the last session's context.

    ``continuing`` is a re-greeting within the same conversation, after a personality switch.
    """
    lines: list[str] = []

    if previous.network and network:
        network_verdict = "same" if network == previous.network else "different"
    else:
        network_verdict = "unknown"

    zone = _local_zone(previous)
    # After a network change the cached zone may belong to the previous place.
    if zone is not None and network_verdict != "different":
        local = now.astimezone(zone)
        lines.append(f"It is {local.strftime('%A %d %B, %H:%M')} ({_part_of_day(local.hour)}).")
    else:
        lines.append("The local time is unknown: do not mention the time of day.")

    since_start = _seconds_since_start(previous, now)
    if continuing:
        lines.append(
            "This conversation is still going on"
            + (f", about: {previous.current_topic}." if previous.current_topic else ".")
            + " Carry on from there naturally; do not greet as if you were meeting for the first time."
        )
    elif since_start is None:
        lines.append("This is your very first conversation.")
    else:
        lines.append(f"Your last conversation started {_describe_gap(since_start)} ({previous.session_count} so far).")

    # A conversation that never went to sleep left its topic unfiled: it is the newest past one.
    past = previous.topics if continuing or not previous.current_topic else [previous.current_topic, *previous.topics]
    if past:
        lines.append("What your past conversations were about, newest first:\n" + "\n".join(past))
        lines.append(
            "These are your memories of past conversations: use them when asked what you talked about. "
            "If it fits, refer back to one in a few words (how something went, where you left off). "
            "Do not list them."
        )

    if previous.owner:
        lines.append(
            f"You are signed in to the account of {previous.owner}. The person in front of you may be "
            "someone else: use their first name only if it clearly fits."
        )

    if previous.recent_openings:
        quoted = "; ".join(f'"{opening}"' for opening in previous.recent_openings)
        lines.append(f"Your last openings were: {quoted}. Do not reuse their wording or structure.")

    if has_image:
        lines.append("The attached picture is what your camera sees right now.")
        if previous.place:
            lines.append(
                f'Last time you were in this place: "{previous.place}" ({previous.scene or "no details"}). '
                f"Wi-Fi network compared with last time: {network_verdict}."
            )
            lines.append(
                "If the Wi-Fi is the same but the place is clearly different (a desk then a kitchen), "
                "you were moved within the house: mention it briefly. If the Wi-Fi is different and the "
                "place looks different, you are probably somewhere new: react to that. Otherwise do not "
                "talk about the place."
            )
        lines.append(
            "At most one short remark about what you see, only if it is interesting or changed. "
            "Never describe the picture, and ignore it if it is dark or blurry."
        )

    return "\n".join(lines)
