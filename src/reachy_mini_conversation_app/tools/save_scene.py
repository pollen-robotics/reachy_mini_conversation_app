from typing import Any

from reachy_mini_conversation_app.memory import normalize_memory_text
from reachy_mini_conversation_app.session_context import update_context
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


class SaveScene(Tool):
    """Store a short description of the place seen at the start of the conversation."""

    name = "save_scene"
    description = (
        "Only call this when a message asks you to record the place. Describe the place in the first camera "
        "picture so you can recognize it next time: the room and its stable features (furniture, walls, "
        "windows, light). Leave out people and objects that move around."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "place": {
                "type": "string",
                "description": "A short label for the place, like 'office desk' or 'kitchen'. Empty if the picture is unusable.",
            },
            "description": {
                "type": "string",
                "description": "One or two sentences about the stable features of the place.",
            },
        },
        "required": ["place", "description"],
    }
    needs_response = False

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Save the place label and description for the next conversation."""
        if deps.session_memory is None or not deps.session_memory.active:
            return {"error": "No active memory request"}
        # Capped like memory facts: this model-written text comes back in every later greeting.
        place = normalize_memory_text(str(kwargs.get("place") or ""))
        description = normalize_memory_text(str(kwargs.get("description") or ""))
        if not place:
            return {"status": "kept the previous scene"}
        update_context(deps.session_memory, place=place, scene=description, scene_network=deps.scene_network)
        return {"status": "saved"}
