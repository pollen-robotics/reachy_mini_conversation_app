import re
import logging
from copy import deepcopy
from typing import Any, Dict

from reachy_mini_conversation_app.config import (
    LOCKED_PROFILE,
    USER_PERSONALITIES_DIRNAME,
    config,
    get_default_voice,
    get_available_voices,
)
from reachy_mini_conversation_app.personality import save_user_personality
from reachy_mini_conversation_app.personality_tag import to_tag_token
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolSpec, ToolDependencies


logger = logging.getLogger(__name__)

# Tools of a personality created from an accessory. This tool is left out on purpose:
# core_tools offers it to every profile while a reader is attached.
_DEFAULT_TOOLS = (
    "camera",
    "dance",
    "head_tracking",
    "move_head",
    "play_emotion",
    "stop_dance",
    "stop_emotion",
)


def _sanitize_name(name: str) -> str:
    """Coerce a model-supplied name into a valid profile folder name."""
    sanitized = re.sub(r"\s+", "_", name.strip())
    return re.sub(r"[^a-zA-Z0-9_-]", "", sanitized)


class CreateAccessoryPersonality(Tool):
    """Create a new personality profile and write its NFC code to the blank tag on the reader."""

    name = "create_accessory_personality"
    description = (
        "Create a new personality profile from a name and a system-prompt, "
        "then write its unique code onto the accessory currently placed on the head. "
        "Call this only after the user has confirmed they want to create a new personality "
        "and has described what it should be like. "
        "If it answers status 'exists', the user already has a personality with that name: "
        "ask whether to put that one on the accessory (call again with reuse_existing=true) "
        "or to create a new one (call again with another name). Never change an existing personality."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": (
                    "Short identifier for the personality (e.g. 'pirate', 'chef'). "
                    "Used as the profile folder name — letters, digits, hyphens and underscores only."
                ),
            },
            "instructions": {
                "type": "string",
                "description": (
                    "Full system-prompt for this personality, crafted from the user's description. "
                    "Should be concise and capture the character, tone and language rules."
                ),
            },
            "voice": {
                "type": "string",
                "description": "TTS voice to use for this personality.",
            },
            "reuse_existing": {
                "type": "boolean",
                "description": (
                    "Put the user's existing personality with this name on the accessory, "
                    "without changing it. Only after a status 'exists' answer and the user's choice."
                ),
            },
        },
        "required": ["name"],
    }

    def spec(self) -> ToolSpec:
        """Resolve the voice choices when the session opens, since the backend can change."""
        spec = deepcopy(super().spec())
        spec["parameters"]["properties"]["voice"]["enum"] = get_available_voices()
        return spec

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Save the personality, then write its token to the accessory on the reader."""
        if LOCKED_PROFILE is not None:
            return {"error": "Personalities are locked on this robot."}

        name = (kwargs.get("name") or "").strip()
        instructions = (kwargs.get("instructions") or "").strip()
        voice = (kwargs.get("voice") or "").strip() or get_default_voice()
        reuse_existing = bool(kwargs.get("reuse_existing", False))

        if not name:
            return {"error": "name is required"}

        name_s = _sanitize_name(name)
        if not name_s:
            return {"error": f"Invalid personality name: {name!r}"}

        existing = f"{USER_PERSONALITIES_DIRNAME}/{name_s}"
        exists = (config.user_personalities_root() / name_s).is_dir()

        if reuse_existing:
            if not exists:
                return {"error": f"No personality named {name_s!r} to reuse."}
            personality = existing
            logger.info("create_accessory_personality: reusing existing profile %r", personality)
        elif exists:
            return {
                "status": "exists",
                "personality": existing,
                "message": (
                    f"The user already has a personality called {name_s!r}. "
                    "Ask whether to put that one on this accessory, or to create a new one."
                ),
            }
        else:
            if not instructions:
                return {"error": "instructions are required to create a personality"}
            logger.info("create_accessory_personality: creating profile %r voice=%r", name_s, voice)
            try:
                personality = save_user_personality(
                    name_s,
                    instructions,
                    voice=voice,
                    default_tools=_DEFAULT_TOOLS,
                )
            except Exception as exc:
                logger.error("create_accessory_personality: failed to write profile: %s", exc)
                return {"error": f"Failed to write profile: {exc}"}

        code = to_tag_token(personality)
        if code is None:
            return {"error": f"Cannot write personality {personality!r} to a tag"}

        if deps.blank_tag_present and deps.nfc_client is not None:
            # The write-tag move and the welcome speech follow a successful write (see rfid_routes).
            deps.pending_nfc_write = None
            deps.recently_written_codes.add(code)
            deps.nfc_client.write_tag_in_background(code)
            logger.info("create_accessory_personality: writing %r to the accessory", code)
            return {"status": "writing", "personality": personality, "code": code}

        # No blank accessory on the reader: rfid_routes writes it on the next detection.
        deps.pending_nfc_write = {"code": code, "personality": personality}
        logger.info("create_accessory_personality: no blank tag present — stored pending write for %r", personality)
        return {
            "status": "waiting_for_tag",
            "personality": personality,
            "code": code,
            "message": (
                "No accessory on the head right now. "
                "Ask the user to place the accessory back on the head to program it."
            ),
        }
