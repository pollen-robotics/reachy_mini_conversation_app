from pathlib import Path
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.timers import Timers
from reachy_mini_conversation_app.tools.timer import TimerTool
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


def _deps(timers: Timers | None) -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), timers=timers)


@pytest.fixture
def timers(tmp_path: Path) -> Timers:
    """Timers kept in a temporary file, ringing nowhere."""
    return Timers(tmp_path / "timers.json", lambda timer: None)


@pytest.mark.asyncio
async def test_set_a_timer_list_it_and_cancel_it(timers: Timers) -> None:
    """A ten-minute pasta timer is kept with its sentence and language, listed, then cancelled by name."""
    tool = TimerTool()
    result = await tool(_deps(timers), action="set", minutes=10, label="pasta", speak="¡Ya está la pasta!")

    assert result["status"] == "set" and result["kind"] == "timer"
    assert 9.9 <= result["minutes_left"] <= 10.0
    [kept] = timers.pending()
    assert (kept.speak, kept.language) == ("¡Ya está la pasta!", "es")
    assert [item["label"] for item in (await tool(_deps(timers), action="list"))["running"]] == ["pasta"]
    assert len((await tool(_deps(timers), action="cancel", label="pasta"))["cancelled"]) == 1
    assert timers.pending() == []


@pytest.mark.asyncio
async def test_set_an_alarm_at_a_clock_time(timers: Timers) -> None:
    """An alarm at HH:MM is kept for the next time that clock time comes."""
    result = await TimerTool()(_deps(timers), action="set", at="07:00", label="despertar", speak="¡Buenos días!")

    assert result["kind"] == "alarm" and result["goes_off_at"] == "07:00"
    due = datetime.fromtimestamp(timers.pending()[0].due)
    assert (due.hour, due.minute) == (7, 0) and due > datetime.now()


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{"action": "set"}, {"action": "set", "at": "siete"}, {"action": "snooze"}])
async def test_unusable_requests_return_an_error(timers: Timers, arguments: dict[str, str]) -> None:
    """No time, a malformed time or an unknown action is an error for Gemini to fix, and nothing is kept."""
    assert "error" in await TimerTool()(_deps(timers), **arguments)
    assert timers.pending() == []


@pytest.mark.asyncio
async def test_without_timers_the_tool_says_so() -> None:
    """A Reachy without the hybrid runtime has no timers."""
    assert "error" in await TimerTool()(_deps(None), action="list")
