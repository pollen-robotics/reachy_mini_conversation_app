import logging
from typing import Any

from reachy_mini_conversation_app.session_context import record_topic
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class NoteTopic(Tool):
    """Keep a note of what the conversation is about, so the next one can pick it up."""

    name = "note_topic"
    description = "Only call this when a message asks you to note the topic."
    parameters_schema = {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "What the conversation is about now, in a few words.",
            },
            "finished": {
                "type": "string",
                "description": "One-sentence summary of the noted topic the conversation moved on from. Empty if it did not.",
            },
        },
        "required": ["topic"],
    }
    needs_response = False

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Store the current topic and file the finished one."""
        topic = str(kwargs.get("topic") or "")
        finished = str(kwargs.get("finished") or "")
        logger.info("Tool call: note_topic topic=%s finished=%s", topic[:120], finished[:120])
        record_topic(deps.instance_path, topic, finished)
        return {"status": "noted"}
