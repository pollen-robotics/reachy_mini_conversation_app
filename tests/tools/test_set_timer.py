import asyncio
from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.tools.set_timer import SetTimer
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


def _deps() -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


@pytest.mark.asyncio
async def test_set_timer_waits_then_reports_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """The timer sleeps for the requested time and returns its label."""
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    result = await SetTimer()(_deps(), seconds=90, label="pasta")
    assert slept == [90]
    assert result == {"done": True, "seconds": 90, "label": "pasta"}


@pytest.mark.parametrize("seconds", [0, 3601, "soon", None])
@pytest.mark.asyncio
async def test_set_timer_rejects_bad_durations(seconds: object) -> None:
    """Out-of-range or non-numeric durations return an error at once."""
    result = await SetTimer()(_deps(), seconds=seconds)
    assert "error" in result


def test_set_timer_is_long_running() -> None:
    """The call is answered at once and the result comes back later."""
    assert SetTimer.long_running
