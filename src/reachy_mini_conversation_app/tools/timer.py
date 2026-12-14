import logging
from typing import Any
from datetime import datetime

from reachy_mini_conversation_app.timers import Timer, next_clock_time
from reachy_mini_conversation_app.quick_commands import guess_language
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


def _describe(timer: Timer, now: datetime) -> dict[str, Any]:
    due = datetime.fromtimestamp(timer.due).astimezone()
    return {
        "kind": timer.kind,
        "label": timer.label,
        "goes_off_at": due.strftime("%H:%M"),
        "tomorrow": due.date() > now.date(),
        "minutes_left": round((due - now).total_seconds() / 60.0, 1),
    }


class TimerTool(Tool):
    """Timers and alarms: set one, say which are running, or cancel them."""

    name = "timer"
    description = (
        "Timers and alarms. action set with minutes for a timer ('10 minutos para la pasta'), or with at (24-hour "
        "HH:MM, home time) for an alarm at a clock time, the next time it comes; label is a word or two naming it "
        "and speak is the one short sentence you will say when it goes off, in the person's language ('¡Ya está la "
        "pasta!'). With nobody talking to you then, it chimes and you say it again every few seconds until someone "
        "says 'para' or touches your head or an antenna (5 minutes at most). action list says which are running; "
        "action cancel drops those whose label matches (all with an empty label). Anyone, kids included, may use it. "
        "Say when it goes off in plain words."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["set", "list", "cancel"]},
            "minutes": {"type": "number", "description": "Timer length in minutes (0.5 is 30 seconds)."},
            "at": {"type": "string", "description": "Alarm clock time, 24-hour HH:MM."},
            "label": {"type": "string", "description": "A word or two naming it ('pasta', 'despertar')."},
            "speak": {"type": "string", "description": "What to say when it goes off, in the person's language."},
        },
        "required": ["action"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Set, list or cancel timers and alarms."""
        timers = deps.timers
        if timers is None:
            return {"error": "Timers are not available on this Reachy."}
        action = str(kwargs.get("action") or "")
        label = str(kwargs.get("label") or "").strip()
        logger.info("Tool call: timer action=%s", action)
        now = datetime.now().astimezone()
        if action == "list":
            return {"running": [_describe(timer, now) for timer in timers.pending()]}
        if action == "cancel":
            cancelled = timers.cancel(label)
            return {"cancelled": [_describe(timer, now) for timer in cancelled]}
        if action != "set":
            return {"error": f"Unknown action {action!r}; use set, list or cancel."}
        speak = str(kwargs.get("speak") or "").strip() or label or "¡Ring!"
        minutes, at = kwargs.get("minutes"), str(kwargs.get("at") or "").strip()
        if at:
            try:
                due = next_clock_time(at, now)
            except ValueError:
                return {"error": f"Alarm time {at!r} is not HH:MM."}
            kind = "alarm"
        elif isinstance(minutes, (int, float)) and minutes > 0:
            due, kind = datetime.fromtimestamp(now.timestamp() + float(minutes) * 60.0).astimezone(), "timer"
        else:
            return {"error": "Give minutes for a timer or at (HH:MM) for an alarm."}
        timer = timers.add(kind, due.timestamp(), label, speak, guess_language(speak, default="es"))
        return {"status": "set", **_describe(timer, now)}
