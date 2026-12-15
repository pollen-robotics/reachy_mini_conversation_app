import math
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import SettleMove, BreathingMove, MovementManager
from reachy_mini_conversation_app.gestures import GestureMove
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.shift_body import ShiftBody
from reachy_mini_conversation_app.tools.sweep_look import SweepLook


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
    manager = MagicMock(pending_turn=None)
    result = await ShiftBody()(ToolDependencies(robot, manager), degrees=degrees)

    assert result["shift_degrees"] == pytest.approx(target - start)
    assert result["target_degrees"] == pytest.approx(target)
    manager.queue_turn.assert_called_once()
    move = manager.queue_turn.call_args.args[0]
    manager.set_moving_state.assert_called_once_with(move.duration)
    for fraction, expected in [(0, start), (0.5, (start + target) / 2), (1, target)]:
        head, antennas, yaw = move.evaluate(fraction * move.duration)
        assert math.degrees(yaw) == pytest.approx(expected)
        np.testing.assert_allclose(head, create_head_pose(yaw=expected), atol=1e-7)
        np.testing.assert_allclose(antennas, [0.1, -0.2])


@pytest.mark.asyncio
@pytest.mark.parametrize(("start", "degrees"), [(160, 10), (-160, -10), (40, 0), (40, 0.01)])
async def test_shift_body_stays_put(start: int, degrees: int) -> None:
    """Zero travel leaves the movement queue alone."""
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([math.radians(start)] + [0] * 6, [0, 0])
    manager = MagicMock(pending_turn=None)
    result = await ShiftBody()(ToolDependencies(robot, manager), degrees=degrees)
    assert result["shift_degrees"] == 0
    manager.queue_turn.assert_not_called()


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
    manager = MagicMock(pending_turn=None)
    result = await ShiftBody()(ToolDependencies(robot, manager), degrees=45)
    assert "error" in result
    manager.queue_turn.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("sign", [-1, 1])
async def test_queued_turns_hold_heading_through_idle_and_listening(sign: int) -> None:
    """Two turns share a target even before the first tick, then hold it through head motion and rest."""
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    robot.get_current_head_pose.return_value = create_head_pose()
    robot.get_tracked_face.return_value.detected = True
    manager = MovementManager(robot)
    deps = ToolDependencies(robot, manager)
    start = manager._now()
    manager.set_head_tracking(True)
    manager.set_speaking(True)
    await ShiftBody()(deps, degrees=90 * sign)
    result = await ShiftBody()(deps, degrees=90 * sign)
    assert result["shift_degrees"] == pytest.approx(70 * sign)
    assert result["target_degrees"] == pytest.approx(160 * sign)

    previous = 0.0
    for tick in range(1000):
        now = start + tick / 100
        if tick == 450:
            assert isinstance(manager.state.current_move, BreathingMove)
            await MoveHead()(deps, direction="up")
            manager.set_listening(True)
        manager._poll_signals(now)
        manager._update_primary_motion(now)
        head, antennas, yaw = manager._get_primary_pose(now)
        manager._issue_control_command(head, manager._calculate_blended_antennas(antennas), yaw)
        robot.get_current_joint_positions.return_value = ([yaw] + [0.0] * 6, antennas)
        robot.get_current_head_pose.return_value = head
        assert abs(math.degrees(yaw - previous)) < 2
        previous = yaw
        if tick >= 270:
            assert math.degrees(yaw) == pytest.approx(sign * 160, abs=0.01)
            assert math.degrees(math.atan2(head[1, 0], head[0, 0])) == pytest.approx(sign * 160, abs=0.01)
        if tick == 560:
            assert isinstance(manager.state.current_move, SettleMove)
    robot.stop_head_tracking.assert_called_once()
    assert manager.state.current_move is None
    assert manager.pending_turn is None
    np.testing.assert_allclose(head, create_head_pose(yaw=sign * 160), atol=1e-5)


@pytest.mark.asyncio
async def test_cancelled_turn_does_not_count_toward_next_shift() -> None:
    """Clearing the queue discards the planned heading immediately."""
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    robot.get_current_head_pose.return_value = create_head_pose()
    manager = MovementManager(robot)
    deps = ToolDependencies(robot, manager)
    await ShiftBody()(deps, degrees=90)
    manager.clear_move_queue()
    result = await ShiftBody()(deps, degrees=-45)
    assert result["target_degrees"] == pytest.approx(-45)


@pytest.mark.asyncio
@pytest.mark.parametrize("heading", [90, -160, 160])
async def test_speech_gesture_and_sweep_after_turn(heading: int) -> None:
    """A speech gesture stays relative to the turn and a bounded sweep returns there."""
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    robot.get_current_head_pose.return_value = create_head_pose()
    manager = MovementManager(robot)
    deps = ToolDependencies(robot, manager)
    manager.idle_inactivity_delay = float("inf")
    await ShiftBody()(deps, degrees=heading)
    start = manager._now()
    manager._poll_signals(start)
    for tick in range(301):
        now = start + tick / 100
        manager._update_primary_motion(now)
        manager._get_primary_pose(now)
    assert manager.pending_turn is None

    recording = MagicMock()
    recording.get.return_value.duration = 2.0
    recording.get.return_value.evaluate.return_value = (create_head_pose(yaw=5), np.zeros(2), 0.0)
    manager.play_gesture(GestureMove("nod", recording))
    manager._poll_signals(start + 3)
    manager._update_primary_motion(start + 3)
    head, _, yaw = manager._get_primary_pose(start + 4)
    assert math.degrees(yaw) == pytest.approx(heading)
    np.testing.assert_allclose(head, create_head_pose(yaw=heading + 5), atol=1e-7)

    robot.get_tracked_face.return_value.detected = True
    manager.set_head_tracking(True)
    manager.set_speaking(True)
    manager._poll_signals(start + 5)
    manager._update_primary_motion(start + 5)
    anchored, _, body = manager._get_primary_pose(start + 5)
    assert abs(math.atan2(anchored[1, 0], anchored[0, 0]) - body) <= math.radians(65) + 1e-7
    manager.set_speaking(False)
    robot.get_current_joint_positions.return_value = ([yaw] + [0.0] * 6, [0.0, 0.0])
    robot.get_current_head_pose.return_value = head
    await SweepLook()(deps)
    manager._poll_signals(start + 5)
    robot.stop_head_tracking.assert_not_called()
    assert manager.pending_turn is None
    for tick in range(141):
        now = start + 5 + tick / 10
        manager._update_primary_motion(now)
        head, _, yaw = manager._get_primary_pose(now)
        assert abs(math.degrees(yaw)) <= 160.0001
        assert abs(math.atan2(head[1, 0], head[0, 0]) - yaw) <= math.radians(6)
        assert math.degrees(manager.rest_yaw) == pytest.approx(heading)
    assert math.degrees(yaw) == pytest.approx(heading, abs=0.1)
