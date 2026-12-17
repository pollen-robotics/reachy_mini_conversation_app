import logging
from typing import Any

from reachy_mini_conversation_app.session_context import replace_topics
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class SaveTopics(Tool):
    """Store the consolidated list of what past conversations were about."""

    name = "save_topics"
    description = "Only call this when a message asks you to save your topics."
    parameters_schema = {
        "type": "object",
        "properties": {
            "topics": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Dated one-sentence summaries, newest first, like '2026-01-31: talked about ...'.",
            },
        },
        "required": ["topics"],
    }
    needs_response = False

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Replace the stored topics with the consolidated list."""
        topics = kwargs.get("topics")
        logger.info("Tool call: save_topics topics=%s", topics)
        # An empty or malformed list would wipe every topic: keep the old ones instead.
        if not isinstance(topics, list) or not any(isinstance(topic, str) and topic.strip() for topic in topics):
            return {"status": "kept the previous topics"}
        replace_topics(deps.instance_path, [topic for topic in topics if isinstance(topic, str)])
        return {"status": "saved"}
