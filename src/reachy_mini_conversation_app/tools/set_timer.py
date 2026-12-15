import asyncio
import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

# task_status keeps finished tasks for an hour, so a longer timer could not be recalled.
_MAX_SECONDS = 3600


class SetTimer(Tool):
    """Ring after a number of seconds, in the background."""

    name = "set_timer"
    description = (
        "Start a timer that runs in the background while the conversation goes on; "
        "when it ends, tell the user it is done and what it was for. "
        f"Use it for requests like 'remind me in 5 minutes' or 'set a timer for the pasta'. Up to {_MAX_SECONDS} seconds."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "seconds": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_SECONDS,
                "description": "Duration in seconds.",
            },
            "label": {"type": "string", "default": "", "description": "What the timer is for, e.g. 'pasta'."},
        },
        "required": ["seconds"],
    }
    long_running = True

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Sleep for the requested time, then report the timer as done."""
        try:
            seconds = int(kwargs["seconds"])
        except (KeyError, TypeError, ValueError):
            return {"error": "seconds must be a whole number"}
        if not 1 <= seconds <= _MAX_SECONDS:
            return {"error": f"seconds must be between 1 and {_MAX_SECONDS}"}
        label = str(kwargs.get("label") or "").strip()
        logger.info("Tool call: set_timer seconds=%d label=%s", seconds, label)
        await asyncio.sleep(seconds)
        return {"done": True, "seconds": seconds, "label": label}
