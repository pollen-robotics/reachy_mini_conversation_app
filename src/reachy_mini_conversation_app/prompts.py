"""Resolve active profile prompts, voice and language settings."""

import logging
from typing import Any
from pathlib import Path
from datetime import datetime, timezone

from reachy_mini_conversation_app.config import HF_SPEECH_LANGUAGES, config, get_default_voice
from reachy_mini_conversation_app.profile_store import (
    DEFAULT_PROFILE_NAME,
    ProfileDefinition,
    ProfileFormatError,
    read_profile,
    canonical_profile_name,
    read_packaged_default_profile,
)
from reachy_mini_conversation_app.profile_voices import read_profile_voice


logger = logging.getLogger(__name__)

DEFAULT_GREETING_PROMPT = (
    "Start the conversation now with a brief, spontaneous greeting in character. "
    "Keep it to one sentence, invite the user in naturally, and vary the wording each time."
)


def _current_date_line() -> str:
    """One-line current-date anchor for the model, in UTC.

    LLMs don't reliably know today's date; this gives them an anchor so they can
    resolve "yesterday" / "a few weeks ago" into concrete dates for recall_memories.
    UTC matches the memory system's clock: session logs and memory event dates are
    all UTC (see memory/dates.py). Near local midnight "today" can differ from the
    user's wall-clock day. Any failure degrades to "unknown" rather than crashing.
    """
    try:
        return f"The current date is {datetime.now(timezone.utc).strftime('%Y-%m-%d')} (UTC)."
    except Exception as e:  # pragma: no cover - clock failures are exceptional
        logger.warning("Could not read current date: %s", e)
        return "The current date is unknown."


def _active_profile() -> ProfileDefinition:
    return read_profile(config.REACHY_MINI_CUSTOM_PROFILE)


def get_session_language() -> str:
    """Return the language saved for the active profile, else the one saved for all profiles."""
    profile_name = canonical_profile_name(config.REACHY_MINI_CUSTOM_PROFILE)
    return config.PROFILE_LANGUAGES.get(profile_name, config.REALTIME_TRANSCRIPTION_LANGUAGE)


def get_session_instructions(instance_path: str | Path | None = None, memory_manager: Any | None = None) -> str:
    """Return instructions for the active profile with its language, the date and the memory index.

    ``instance_path`` is kept for callers that still pass it; memory now comes
    from ``memory_manager`` (the dreamer-curated index, see memory/), appended
    only while ``config.MEMORY_ENABLED`` is on.
    """
    selected_profile = config.REACHY_MINI_CUSTOM_PROFILE
    profile_name = selected_profile or DEFAULT_PROFILE_NAME
    try:
        profile = _active_profile()
        instructions = profile.instructions.strip()
    except (FileNotFoundError, ProfileFormatError) as exc:
        logger.warning("Failed to load profile %r: %s", profile_name, exc)
        instructions = ""

    if not instructions and selected_profile and selected_profile != DEFAULT_PROFILE_NAME:
        logger.warning("Using bundled default instructions because profile %r is incomplete", selected_profile)
        try:
            instructions = read_packaged_default_profile().instructions.strip()
        except (FileNotFoundError, ProfileFormatError) as exc:
            raise RuntimeError("Default profile has no usable instructions") from exc
    if not instructions:
        raise RuntimeError("Default profile has no usable instructions")

    # The backend forces speech recognition and synthesis to this language, but not the model's replies.
    language = get_session_language()
    if language != "auto":
        language_name = next(
            (choice.name for choice in HF_SPEECH_LANGUAGES if choice.code == language),
            f"the language with ISO 639-1 code {language!r}",
        )
        instructions = (
            f"{instructions}\n\nSpeak only {language_name}, starting with your first greeting, "
            "whatever language these instructions are written in."
        )

    if memory_manager is not None and config.MEMORY_ENABLED:
        # Anchor the model to today's date, so recall_memories can turn
        # "yesterday" or "last week" into a date range.
        instructions += "\n\n" + _current_date_line()
        try:
            memory_block = memory_manager.get_memory_block()
        except Exception as e:
            logger.warning("Failed to inject memory block: %s", e)
        else:
            if memory_block:
                instructions += memory_block
    return instructions


def get_session_voice(default: str | None = None) -> str:
    """Return the active profile's effective voice, or the backend default.

    The instance-local override wins over the voice the profile document
    authors; see :mod:`profile_voices`.
    """
    fallback = get_default_voice() if default is None else default
    try:
        return read_profile_voice(config.REACHY_MINI_CUSTOM_PROFILE, config.INSTANCE_PATH) or fallback
    except (FileNotFoundError, ProfileFormatError, OSError, RuntimeError) as exc:
        logger.warning("Failed to load the active profile voice: %s", exc)
        return fallback


def get_session_greeting_prompt() -> str:
    """Return the active profile greeting prompt or the app default."""
    try:
        return _active_profile().greeting or DEFAULT_GREETING_PROMPT
    except (FileNotFoundError, ProfileFormatError) as exc:
        logger.warning("Failed to load the active profile greeting: %s", exc)
        return DEFAULT_GREETING_PROMPT
