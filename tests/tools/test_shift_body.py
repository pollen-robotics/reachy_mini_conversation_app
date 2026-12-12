import math
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.shift_body import ShiftBody


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "degrees", "target"),
    [(25, -12.5, 12.5), (145, 270, 160), (-150, -90, -160), (-160, 360, 160), (160, -270, -110)],
)
async def test_shift_body_turns_from_measured_yaw(start: float, degrees: float, target: float) -> None:
    """The queued turn follows the signed path and preserves antenna positions."""
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([math.radians(start)] + [0] * 6, [0.1, -0.2])
    robot.get_current_head_pose.return_value = create_head_pose(yaw=start)
    manager = MagicMock()
    result = await ShiftBody()(ToolDependencies(robot, manager), degrees=degrees)

    assert result["shift_degrees"] == pytest.approx(target - start)
    assert result["target_degrees"] == pytest.approx(target)
    manager.queue_move.assert_called_once()
    move = manager.queue_move.call_args.args[0]
    manager.set_moving_state.assert_called_once_with(move.duration)
    for fraction, expected in [(0, start), (0.5, (start + target) / 2), (1, target)]:
        head, antennas, yaw = move.evaluate(fraction * move.duration)
        assert math.degrees(yaw) == pytest.approx(expected)
        np.testing.assert_allclose(head, create_head_pose(yaw=expected), atol=1e-7)
        np.testing.assert_allclose(antennas, [0.1, -0.2])


@pytest.mark.asyncio
@pytest.mark.parametrize(("start", "degrees"), [(160, 10), (-160, -10), (40, 0)])
async def test_shift_body_stays_put(start: int, degrees: int) -> None:
    """Zero travel leaves the movement queue alone."""
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([math.radians(start)] + [0] * 6, [0, 0])
    manager = MagicMock()
    result = await ShiftBody()(ToolDependencies(robot, manager), degrees=degrees)
    assert result["shift_degrees"] == 0
    manager.queue_move.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("degrees", [None, True, "90", math.nan, math.inf, -math.inf])
async def test_shift_body_rejects_invalid_angles(degrees: object) -> None:
    """Invalid angles fail before accessing the robot."""
    robot = MagicMock()
    result = await ShiftBody()(ToolDependencies(robot, MagicMock()), degrees=degrees)
    assert "error" in result
    robot.get_current_joint_positions.assert_not_called()


@pytest.mark.asyncio
async def test_shift_body_reports_read_failure() -> None:
    """A failed pose read leaves the movement queue alone."""
    robot = MagicMock()
    robot.get_current_joint_positions.side_effect = RuntimeError("disconnected")
    manager = MagicMock()
    result = await ShiftBody()(ToolDependencies(robot, manager), degrees=45)
    assert "error" in result
    manager.queue_move.assert_not_called()
