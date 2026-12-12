"""Movement system driving sequential primary moves.

Design overview
- Primary moves (emotions, dances, goto, breathing) are mutually exclusive and run
  sequentially.
- There is a single control point to the robot: `ReachyMini.set_target`.
- The control loop runs near 100 Hz and is phase-aligned via a monotonic clock.
- Idle behaviour starts an infinite `BreathingMove` after a short inactivity delay
  unless listening is active.

Threading model
- A dedicated worker thread owns all real-time state and issues `set_target`
  commands.
- Other threads communicate via a command queue (enqueue moves, mark activity,
  toggle listening).

Units and frames
- Antennas and `body_yaw` are in radians.

Safety
- Listening freezes antennas, then blends them back on unfreeze.
- While listening, a pose left behind by a cut-off move glides slowly back to rest (`SettleMove`).
- Interpolations and blends are used to avoid jumps at all times.
- `set_target` errors are rate-limited in logs.
"""

from __future__ import annotations
import math
import time
import logging
import threading
from queue import Empty, Queue
from typing import Any, Dict, Tuple
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from reachy_mini.motion.goto import GotoMove
from reachy_mini.motion.move import Move
from reachy_mini.utils.interpolation import compose_world_offset, linear_pose_interpolation
from reachy_mini_conversation_app.dance_emotion_moves import DanceQueueMove, EmotionQueueMove


logger = logging.getLogger(__name__)

# Configuration constants
CONTROL_LOOP_FREQUENCY_HZ = 60.0  # Hz - Target frequency for the movement control loop

# Type definitions
FullBodyPose = Tuple[NDArray[np.float32], Tuple[float, float], float]  # (head_pose_4x4, antennas, body_yaw)

# The SDK's analytical IK and simulator use a tighter stop than the FAQ.
BODY_YAW_LIMIT = math.radians(160)
RELATIVE_YAW_LIMIT = math.radians(65)
REST_ANTENNAS = (-0.1745, 0.1745)  # ~10° offset to reduce shaking
# While the robot listens, a held pose returns to rest at these average speeds: slow, so the motors stay quiet
# near the microphones. The minimum-jerk profile peaks at about twice the average.
SETTLE_HEAD_DEG_PER_S = 8.0
SETTLE_HEAD_MM_PER_S = 10.0
SETTLE_ANTENNA_DEG_PER_S = 45.0
SETTLE_BODY_DEG_PER_S = 10.0
SETTLE_MIN_SECONDS = 1.0
SETTLE_MAX_SECONDS = 4.0
MOVE_BLEND_SECONDS = 0.6


class BreathingMove(Move):  # type: ignore
    """Breathing move with interpolation to neutral and then continuous breathing patterns."""

    def __init__(
        self,
        interpolation_start_pose: NDArray[np.float32],
        interpolation_start_antennas: Tuple[float, float],
        interpolation_duration: float = 1.0,
        rest_yaw: float = 0.0,
        start_yaw: float = 0.0,
    ):
        """Ease into breathing at the held body heading."""
        self.interpolation_start_pose = interpolation_start_pose
        self.interpolation_start_antennas = np.array(interpolation_start_antennas)
        self.interpolation_duration = interpolation_duration

        self.start_yaw = start_yaw
        self.rest_yaw = rest_yaw
        self.neutral_head_pose = create_head_pose(yaw=rest_yaw, degrees=False)
        self.neutral_antennas = np.array([-0.1745, 0.1745])  # ~10° offset to reduce shaking

        # Breathing parameters
        self.breathing_z_amplitude = 0.005  # 5mm gentle breathing
        self.breathing_frequency = 0.1  # Hz (6 breaths per minute)
        self.antenna_sway_amplitude = np.deg2rad(15)  # 15 degrees
        self.antenna_frequency = 0.5  # Hz (faster antenna sway)

    @property
    def duration(self) -> float:
        """Duration property required by official Move interface."""
        return float("inf")  # Continuous breathing (never ends naturally)

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate breathing move at time t."""
        if t < self.interpolation_duration:
            # Phase 1: Interpolate to neutral base position
            interpolation_t = t / self.interpolation_duration

            # Interpolate head pose
            head_pose = linear_pose_interpolation(
                self.interpolation_start_pose,
                self.neutral_head_pose,
                interpolation_t,
                yaw_as_scalar=True,
            )

            yaw = self.start_yaw + interpolation_t * (self.rest_yaw - self.start_yaw)

            # Interpolate antennas
            antennas_interp = (
                1 - interpolation_t
            ) * self.interpolation_start_antennas + interpolation_t * self.neutral_antennas
            antennas = antennas_interp.astype(np.float64)

        else:
            # Phase 2: Breathing patterns from neutral base
            breathing_time = t - self.interpolation_duration

            # Gentle z-axis breathing
            z_offset = self.breathing_z_amplitude * np.sin(2 * np.pi * self.breathing_frequency * breathing_time)
            yaw = self.rest_yaw
            head_pose = create_head_pose(z=z_offset, yaw=yaw, degrees=False)

            # Antenna sway (opposite directions)
            antenna_sway = self.antenna_sway_amplitude * np.sin(2 * np.pi * self.antenna_frequency * breathing_time)
            antennas = np.array([antenna_sway, -antenna_sway], dtype=np.float64)

        # Return in official Move interface format: (head_pose, antennas_array, body_yaw)
        return (head_pose, antennas, yaw)


def _orient_head(head: NDArray[np.float64], body_yaw: float, offset: float) -> NDArray[np.float64]:
    yaw = math.atan2(head[1, 0], head[0, 0])
    lower = max(-math.pi, body_yaw - RELATIVE_YAW_LIMIT)
    upper = min(math.pi, body_yaw + RELATIVE_YAW_LIMIT)
    target = max(lower, min(upper, yaw + offset))
    return np.asarray(create_head_pose(yaw=target - yaw, degrees=False) @ head, dtype=np.float64)


def _minimum_jerk(progress: float) -> float:
    """Minimum-jerk easing of 0..1."""
    p = min(1.0, max(0.0, progress))
    return p**3 * (10.0 - 15.0 * p + 6.0 * p**2)


def blend_full_body_pose(start: FullBodyPose, target: FullBodyPose, progress: float) -> FullBodyPose:
    """Interpolate from ``start`` to ``target``."""
    eased = _minimum_jerk(progress)
    head = linear_pose_interpolation(np.asarray(start[0]), np.asarray(target[0]), eased)
    antennas = (
        (1.0 - eased) * start[1][0] + eased * target[1][0],
        (1.0 - eased) * start[1][1] + eased * target[1][1],
    )
    return head, antennas, (1.0 - eased) * start[2] + eased * target[2]


def _settle_seconds(pose: FullBodyPose) -> float:
    """Return how long a slow glide from ``pose`` back to rest takes, or 0.0 when it is already there."""
    head, antennas, body_yaw = pose
    head_degrees = float(np.degrees(np.arccos(np.clip((np.trace(head[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
    head_mm = float(np.linalg.norm(head[:3, 3])) * 1000.0
    antenna_degrees = float(np.degrees(np.max(np.abs(np.asarray(antennas) - np.asarray(REST_ANTENNAS)))))
    body_degrees = abs(float(np.degrees(body_yaw)))
    if head_degrees < 1.0 and head_mm < 1.0 and antenna_degrees < 2.0 and body_degrees < 1.0:
        return 0.0
    seconds = max(
        head_degrees / SETTLE_HEAD_DEG_PER_S,
        head_mm / SETTLE_HEAD_MM_PER_S,
        antenna_degrees / SETTLE_ANTENNA_DEG_PER_S,
        body_degrees / SETTLE_BODY_DEG_PER_S,
    )
    return float(np.clip(seconds, SETTLE_MIN_SECONDS, SETTLE_MAX_SECONDS))


class SettleMove(Move):  # type: ignore
    """Glide from a held pose back to rest, starting and stopping gently, while the robot listens."""

    def __init__(self, start: FullBodyPose, rest_yaw: float = 0.0) -> None:
        """Glide from ``start`` to the rest pose; the duration grows with the distance (see ``_settle_seconds``)."""
        self._start_head = np.asarray(start[0], dtype=np.float64).copy()
        self._start_antennas = np.asarray(start[1], dtype=np.float64)
        self._start_body_yaw = float(start[2])
        self._rest_yaw = rest_yaw
        self._rest_head = create_head_pose(yaw=rest_yaw, degrees=False)
        relative_head = self._rest_head.T @ self._start_head
        self._duration = _settle_seconds((relative_head, start[1], start[2] - rest_yaw))

    @property
    def duration(self) -> float:
        """Length of the glide in seconds."""
        return self._duration

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate the glide at time t."""
        eased = _minimum_jerk(t / self._duration) if self._duration > 0 else 1.0
        head = linear_pose_interpolation(self._start_head, self._rest_head, eased, yaw_as_scalar=True)
        antennas = (1.0 - eased) * self._start_antennas + eased * np.asarray(REST_ANTENNAS)
        return head, antennas, (1.0 - eased) * self._start_body_yaw + eased * self._rest_yaw


def clone_full_body_pose(pose: FullBodyPose) -> FullBodyPose:
    """Create a deep copy of a full body pose tuple."""
    head, antennas, body_yaw = pose
    return (head.copy(), (float(antennas[0]), float(antennas[1])), float(body_yaw))


@dataclass
class MovementState:
    """State tracking for the movement system."""

    # Primary move state
    current_move: Move | None = None
    move_start_time: float | None = None
    last_activity_time: float = 0.0

    # Status flags
    last_primary_pose: FullBodyPose | None = None

    def update_activity(self) -> None:
        """Update the last activity time."""
        self.last_activity_time = time.monotonic()


@dataclass
class LoopFrequencyStats:
    """Track rolling loop frequency statistics."""

    mean: float = 0.0
    m2: float = 0.0
    min_freq: float = float("inf")
    count: int = 0
    last_freq: float = 0.0
    potential_freq: float = 0.0

    def reset(self) -> None:
        """Reset accumulators while keeping the last potential frequency."""
        self.mean = 0.0
        self.m2 = 0.0
        self.min_freq = float("inf")
        self.count = 0


class MovementManager:
    """Coordinate sequential moves and robot output at 100 Hz.

    Responsibilities:
    - Own a real-time loop that samples the current primary move (if any) and calls
      `set_target` exactly once per tick.
    - Start an idle `BreathingMove` after `idle_inactivity_delay` when not
      listening and no moves are queued.
    - Expose thread-safe APIs so other threads can enqueue moves or mark activity
      without touching internal state.

    Timing:
    - All elapsed-time calculations rely on `time.monotonic()` through `self._now`
      to avoid wall-clock jumps.
    - The loop attempts 100 Hz

    Concurrency:
    - External threads communicate via `_command_queue` messages.
    """

    def __init__(
        self,
        current_robot: ReachyMini,
    ):
        """Initialize movement manager."""
        self.current_robot = current_robot
        self._head_tracking = False

        # Single timing source for durations
        self._now = time.monotonic

        # Movement state
        self.state = MovementState()
        self.state.last_activity_time = self._now()
        neutral_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self.state.last_primary_pose = (neutral_pose, (0.0, 0.0), 0.0)

        # Move queue (primary moves)
        self.move_queue: deque[Move] = deque()
        self._gesture: Move | None = None
        self._pending_turn: GotoMove | None = None
        self._turns: deque[GotoMove] = deque()
        self._rest_yaw = 0.0
        self._blend: tuple[Move, FullBodyPose] | None = None

        # Configuration
        self.idle_inactivity_delay = 0.3  # seconds
        self.target_frequency = CONTROL_LOOP_FREQUENCY_HZ
        self.target_period = 1.0 / self.target_frequency

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_listening = False
        # Speaking pauses tracking; the captured look-at pose anchors queued moves.
        self._is_speaking = False
        self._track_anchor: NDArray[np.float64] | None = None
        self._last_commanded_pose: FullBodyPose = clone_full_body_pose(self.state.last_primary_pose)
        self._listening_antennas: Tuple[float, float] = self._last_commanded_pose[1]
        self._antenna_unfreeze_blend = 1.0
        self._antenna_blend_duration = 0.4  # seconds to blend back after listening
        self._last_listening_blend_time = self._now()
        self._breathing_active = False  # true when breathing move is running or queued
        self._last_set_target_err = 0.0
        self._set_target_err_interval = 1.0  # seconds between error logs
        self._set_target_err_suppressed = 0

        # Cross-thread signalling
        self._command_queue: "Queue[Tuple[str, Any]]" = Queue()

        self._shared_state_lock = threading.Lock()
        self._shared_last_activity_time = self.state.last_activity_time
        self._shared_is_listening = self._is_listening
        self._status_lock = threading.Lock()
        self._freq_stats = LoopFrequencyStats()
        self._freq_snapshot = LoopFrequencyStats()

    @property
    def pending_turn(self) -> GotoMove | None:
        """Return the last unfinished body turn, including commands awaiting the next tick."""
        with self._shared_state_lock:
            return self._pending_turn

    @property
    def rest_yaw(self) -> float:
        """Return the heading held between moves, in radians."""
        return self._rest_yaw

    def queue_turn(self, move: GotoMove) -> None:
        """Stop tracking and reserve the new heading for subsequent turns."""
        with self._shared_state_lock:
            self._pending_turn = move
            self.set_head_tracking(False)
            self._command_queue.put(("queue_turn", move))

    def queue_move(self, move: Move) -> None:
        """Queue a primary move to run after the currently executing one.

        Thread-safe: the move is enqueued via the worker command queue so the
        control loop remains the sole mutator of movement state.
        """
        self._command_queue.put(("queue_move", move))

    def play_gesture(self, move: Move) -> None:
        """Play a speech gesture now, unless a move other than breathing is already playing or queued."""
        self._command_queue.put(("play_gesture", move))

    def cancel_gesture(self) -> None:
        """Stop the speech gesture, playing or queued, and leave every other move alone."""
        self._command_queue.put(("cancel_gesture", None))

    def clear_move_queue(self) -> None:
        """Stop the active move and discard any queued primary moves.

        Thread-safe: executed by the worker thread via the command queue.
        """
        with self._shared_state_lock:
            self._pending_turn = None
            self._command_queue.put(("clear_queue", None))

    def set_moving_state(self, duration: float) -> None:
        """Mark the robot as actively moving for the provided duration.

        Legacy hook used by goto helpers to keep inactivity and breathing logic
        aware of manual motions. Thread-safe via the command queue.
        """
        self._command_queue.put(("set_moving_state", duration))

    def is_idle(self) -> bool:
        """Return True when the robot has been inactive longer than the idle delay."""
        with self._shared_state_lock:
            last_activity = self._shared_last_activity_time
            listening = self._shared_is_listening

        if listening:
            return False

        return self._now() - last_activity >= self.idle_inactivity_delay

    def set_listening(self, listening: bool) -> None:
        """Enable or disable listening mode without touching shared state directly.

        While listening:
        - Antenna positions are frozen at the last commanded values.
        - Blending is reset so that upon unfreezing the antennas return smoothly.
        - Idle breathing is suppressed.

        Thread-safe: the change is posted to the worker command queue.
        """
        self._command_queue.put(("set_listening", listening))

    def set_head_tracking(self, enabled: bool) -> None:
        """Start or stop following the user's face; thread-safe via the command queue."""
        self._command_queue.put(("set_head_tracking", enabled))

    def set_speaking(self, speaking: bool) -> None:
        """Pause head tracking while the assistant speaks, resume it afterwards.

        On speaking, the current look-at pose is captured as an anchor so queued
        moves stay on the user; when speaking stops the head is handed back to
        daemon tracking. Thread-safe: posted to the worker command queue.
        """
        self._command_queue.put(("set_speaking", speaking))

    def _poll_signals(self, current_time: float) -> None:
        """Apply queued commands."""
        while True:
            try:
                command, payload = self._command_queue.get_nowait()
            except Empty:
                break
            self._handle_command(command, payload, current_time)

    def _handle_command(self, command: str, payload: Any, current_time: float) -> None:
        """Handle a single cross-thread command."""
        if command in ("queue_move", "queue_turn"):
            if isinstance(payload, Move):
                if command == "queue_turn":
                    self._turns.append(payload)
                self.move_queue.append(payload)
                self.state.update_activity()
                duration = getattr(payload, "duration", None)
                if duration is not None:
                    try:
                        duration_str = f"{float(duration):.2f}"
                    except (TypeError, ValueError):
                        duration_str = str(duration)
                else:
                    duration_str = "?"
                logger.debug(
                    "Queued move with duration %ss, queue size: %s",
                    duration_str,
                    len(self.move_queue),
                )
            else:
                logger.warning("Ignored queue_move command with invalid payload: %s", payload)
        elif command == "play_gesture":
            if any(
                move is not None and not isinstance(move, (BreathingMove, SettleMove))
                for move in (self.state.current_move, *self.move_queue)
            ):
                return
            self._gesture = payload
            self.move_queue.append(payload)
            self.state.update_activity()
        elif command == "cancel_gesture":
            if self._gesture in self.move_queue:
                self.move_queue.remove(self._gesture)
            elif self._gesture is not None and self.state.current_move is self._gesture:
                self.state.current_move = None
                self.state.move_start_time = None
                self.state.update_activity()
            self._gesture = None
        elif command == "clear_queue":
            if self._turns and self.state.current_move is self._turns[0]:
                self._rest_yaw = self._last_commanded_pose[2]
            self._turns.clear()
            self.move_queue.clear()
            self.state.current_move = None
            self.state.move_start_time = None
            self._breathing_active = False
            logger.info("Cleared move queue and stopped current move")
        elif command == "set_moving_state":
            try:
                duration = float(payload)
            except (TypeError, ValueError):
                logger.warning("Invalid moving state duration: %s", payload)
                return
            self.state.update_activity()
        elif command == "mark_activity":
            self.state.update_activity()
        elif command == "set_listening":
            desired_state = bool(payload)
            now = self._now()
            if self._is_listening == desired_state:
                return

            self._is_listening = desired_state
            self._last_listening_blend_time = now
            if desired_state:
                # Freeze: snapshot current commanded antennas and reset blend
                self._listening_antennas = (
                    float(self._last_commanded_pose[1][0]),
                    float(self._last_commanded_pose[1][1]),
                )
                self._antenna_unfreeze_blend = 0.0
            else:
                # Unfreeze: restart blending from frozen pose
                self._antenna_unfreeze_blend = 0.0
            self.state.update_activity()
        elif command == "set_head_tracking":
            enabled = bool(payload)
            if self._head_tracking == enabled:
                return
            self._head_tracking = enabled
            self._track_anchor = None
            # set_speaking is gated off while disabled, so its state would go stale across a toggle.
            self._is_speaking = False
            try:
                if enabled:
                    self.current_robot.start_head_tracking(weight=1.0)
                else:
                    self.current_robot.stop_head_tracking()
            except Exception as e:
                logger.warning("Head-tracking toggle failed: %s", e)
        elif command == "set_speaking":
            if not self._head_tracking:
                return
            speaking = bool(payload)
            if self._is_speaking == speaking:
                return
            self._is_speaking = speaking
            try:
                if speaking and self.current_robot.get_tracked_face(wait=False).detected:
                    # Pause only once a face is locked, else speech blocks acquisition.
                    self._track_anchor = self.current_robot.get_current_head_pose()
                    self.current_robot.start_head_tracking(weight=0.0)
                elif not speaking:
                    self._track_anchor = None
                    self.current_robot.start_head_tracking(weight=1.0)
            except Exception as e:
                logger.warning("Head-tracking speaking handoff failed: %s", e)
        else:
            logger.warning("Unknown command received by MovementManager: %s", command)

    def _publish_shared_state(self) -> None:
        """Expose idle-related state for external threads."""
        with self._shared_state_lock:
            self._shared_last_activity_time = self.state.last_activity_time
            self._shared_is_listening = self._is_listening

    def _manage_move_queue(self, current_time: float) -> None:
        """Manage the primary move queue (sequential execution)."""
        if (
            self.state.current_move is None
            or (isinstance(self.state.current_move, SettleMove) and self.move_queue)
            or (
                self.state.move_start_time is not None
                and current_time - self.state.move_start_time >= self.state.current_move.duration
            )
        ):
            finished = self.state.current_move
            if self._turns and finished is self._turns[0]:
                self._rest_yaw = self._turns.popleft().target_body_yaw
                with self._shared_state_lock:
                    if self._pending_turn is finished:
                        self._pending_turn = None
            self.state.current_move = None
            self.state.move_start_time = None

            if self.move_queue:
                move = self.move_queue.popleft()
                self.state.current_move = move
                self.state.move_start_time = current_time
                if isinstance(move, (BreathingMove, SettleMove)) or self.state.last_primary_pose is None:
                    self._blend = None
                else:
                    self._blend = (move, clone_full_body_pose(self.state.last_primary_pose))
                # Any real move cancels breathing mode flag
                self._breathing_active = isinstance(self.state.current_move, BreathingMove)
                logger.debug(f"Starting new move, duration: {self.state.current_move.duration}s")

    def _manage_breathing(self, current_time: float) -> None:
        """Manage automatic breathing when idle."""
        if (
            self.state.current_move is None
            and not self.move_queue
            and not self._is_listening
            and not self._breathing_active
        ):
            idle_for = current_time - self.state.last_activity_time
            if idle_for >= self.idle_inactivity_delay:
                try:
                    current_head_pose, current_antennas, current_yaw = self._last_commanded_pose

                    self._breathing_active = True
                    self.state.update_activity()

                    breathing_move = BreathingMove(
                        interpolation_start_pose=current_head_pose,
                        interpolation_start_antennas=current_antennas,
                        interpolation_duration=1.0,
                        start_yaw=current_yaw,
                        rest_yaw=self._rest_yaw,
                    )
                    self.move_queue.append(breathing_move)
                    logger.debug("Started breathing after %.1fs of inactivity", idle_for)
                except Exception as e:
                    self._breathing_active = False
                    logger.error("Failed to start breathing: %s", e)

        if isinstance(self.state.current_move, BreathingMove) and (self.move_queue or self._is_listening):
            self.state.current_move = None
            self.state.move_start_time = None
            self._breathing_active = False
            logger.debug("Stopping breathing for listening or a queued move")

        if self.state.current_move is not None and not isinstance(self.state.current_move, BreathingMove):
            self._breathing_active = False

    def _get_primary_pose(self, current_time: float) -> FullBodyPose:
        """Get the primary full body pose from current move or neutral."""
        # When a primary move is playing, sample it and cache the resulting pose
        if self.state.current_move is not None and self.state.move_start_time is not None:
            move_time = current_time - self.state.move_start_time
            head, antennas, body_yaw = self.state.current_move.evaluate(move_time)

            if head is None:
                head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            if antennas is None:
                antennas = np.array([-0.1745, 0.1745])  # ~10° offset
            if body_yaw is None:
                body_yaw = 0.0

            # Recordings are offsets from front. Apply them before blending with the last world pose.
            if self._rest_yaw and isinstance(self.state.current_move, (EmotionQueueMove, DanceQueueMove)):
                body_yaw = max(-BODY_YAW_LIMIT, min(BODY_YAW_LIMIT, self._rest_yaw + body_yaw))
                if self._track_anchor is None or isinstance(self.state.current_move, DanceQueueMove):
                    head = _orient_head(head, body_yaw, self._rest_yaw)

            antennas_tuple = (float(antennas[0]), float(antennas[1]))
            head_copy = head.copy()
            primary_full_body_pose = (
                head_copy,
                antennas_tuple,
                float(body_yaw),
            )
            if self._blend is not None and self._blend[0] is self.state.current_move:
                if move_time < MOVE_BLEND_SECONDS:
                    primary_full_body_pose = blend_full_body_pose(
                        self._blend[1], primary_full_body_pose, move_time / MOVE_BLEND_SECONDS
                    )
                else:
                    self._blend = None

            self.state.last_primary_pose = clone_full_body_pose(primary_full_body_pose)
        # Otherwise reuse the last primary pose so we avoid jumps between moves
        elif self.state.last_primary_pose is not None:
            primary_full_body_pose = clone_full_body_pose(self.state.last_primary_pose)
        else:
            neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            primary_full_body_pose = (neutral_head_pose, (0.0, 0.0), 0.0)
            self.state.last_primary_pose = clone_full_body_pose(primary_full_body_pose)

        # Speaking pauses tracking: hold the look-at anchor, overlay emotions on it, dance from neutral.
        if self._track_anchor is not None:
            head_pose, antennas, body_yaw = primary_full_body_pose
            move = self.state.current_move
            if move is None:
                head_pose = self._track_anchor.copy()
            elif isinstance(move, EmotionQueueMove):
                head_pose = compose_world_offset(self._track_anchor, head_pose)
            if self._rest_yaw and (move is None or isinstance(move, EmotionQueueMove)):
                head_pose = _orient_head(head_pose, body_yaw, 0.0)
            primary_full_body_pose = (head_pose, antennas, body_yaw)

        return primary_full_body_pose

    def _manage_listening_settle(self, current_time: float) -> None:
        """While listening with nothing playing, glide a pose left away from rest back to it, slowly."""
        if not self._is_listening or self.state.current_move is not None or self.move_queue:
            return
        settle = SettleMove(self._last_commanded_pose, self._rest_yaw)
        if settle.duration > 0:
            self.state.current_move = settle
            self.state.move_start_time = current_time
            logger.debug("Settling back to rest over %.1f s while listening", settle.duration)

    def _update_primary_motion(self, current_time: float) -> None:
        """Advance queue state and idle behaviours for this tick."""
        self._manage_move_queue(current_time)
        self._manage_breathing(current_time)
        self._manage_listening_settle(current_time)

    def _calculate_blended_antennas(self, target_antennas: Tuple[float, float]) -> Tuple[float, float]:
        """Blend target antennas with listening freeze state and update blending."""
        now = self._now()
        listening = self._is_listening
        listening_antennas = self._listening_antennas
        blend = self._antenna_unfreeze_blend
        blend_duration = self._antenna_blend_duration
        last_update = self._last_listening_blend_time
        self._last_listening_blend_time = now

        if listening:
            if isinstance(self.state.current_move, SettleMove):
                listening_antennas = self._listening_antennas = (float(target_antennas[0]), float(target_antennas[1]))
            antennas_cmd = listening_antennas
            new_blend = 0.0
        else:
            dt = max(0.0, now - last_update)
            if blend_duration <= 0:
                new_blend = 1.0
            else:
                new_blend = min(1.0, blend + dt / blend_duration)
            antennas_cmd = (
                listening_antennas[0] * (1.0 - new_blend) + target_antennas[0] * new_blend,
                listening_antennas[1] * (1.0 - new_blend) + target_antennas[1] * new_blend,
            )

        if listening:
            self._antenna_unfreeze_blend = 0.0
        else:
            self._antenna_unfreeze_blend = new_blend
            if new_blend >= 1.0:
                self._listening_antennas = (
                    float(target_antennas[0]),
                    float(target_antennas[1]),
                )

        return antennas_cmd

    def _issue_control_command(
        self, head: NDArray[np.float32], antennas: Tuple[float, float], body_yaw: float
    ) -> None:
        """Send the pose to the robot with throttled error logging."""
        try:
            self.current_robot.set_target(head=head, antennas=antennas, body_yaw=body_yaw)
        except Exception as e:
            now = self._now()
            if now - self._last_set_target_err >= self._set_target_err_interval:
                msg = f"Failed to set robot target: {e}"
                if self._set_target_err_suppressed:
                    msg += f" (suppressed {self._set_target_err_suppressed} repeats)"
                    self._set_target_err_suppressed = 0
                logger.error(msg)
                self._last_set_target_err = now
            else:
                self._set_target_err_suppressed += 1
        else:
            with self._status_lock:
                self._last_commanded_pose = clone_full_body_pose((head, antennas, body_yaw))

    def _update_frequency_stats(
        self,
        loop_start: float,
        prev_loop_start: float,
        stats: LoopFrequencyStats,
    ) -> LoopFrequencyStats:
        """Update frequency statistics based on the current loop start time."""
        period = loop_start - prev_loop_start
        if period > 0:
            stats.last_freq = 1.0 / period
            stats.count += 1
            delta = stats.last_freq - stats.mean
            stats.mean += delta / stats.count
            stats.m2 += delta * (stats.last_freq - stats.mean)
            stats.min_freq = min(stats.min_freq, stats.last_freq)
        return stats

    def _schedule_next_tick(self, loop_start: float, stats: LoopFrequencyStats) -> Tuple[float, LoopFrequencyStats]:
        """Compute sleep time to maintain target frequency and update potential freq."""
        computation_time = self._now() - loop_start
        stats.potential_freq = 1.0 / computation_time if computation_time > 0 else float("inf")
        sleep_time = max(0.0, self.target_period - computation_time)
        return sleep_time, stats

    def _record_frequency_snapshot(self, stats: LoopFrequencyStats) -> None:
        """Store a thread-safe snapshot of current frequency statistics."""
        with self._status_lock:
            self._freq_snapshot = LoopFrequencyStats(
                mean=stats.mean,
                m2=stats.m2,
                min_freq=stats.min_freq,
                count=stats.count,
                last_freq=stats.last_freq,
                potential_freq=stats.potential_freq,
            )

    def _maybe_log_frequency(self, loop_count: int, print_interval_loops: int, stats: LoopFrequencyStats) -> None:
        """Emit frequency telemetry when enough loops have elapsed."""
        if loop_count % print_interval_loops != 0 or stats.count == 0:
            return

        variance = stats.m2 / stats.count if stats.count > 0 else 0.0
        lowest = stats.min_freq if stats.min_freq != float("inf") else 0.0
        logger.debug(
            "Loop freq - avg: %.2fHz, variance: %.4f, min: %.2fHz, last: %.2fHz, potential: %.2fHz, target: %.1fHz",
            stats.mean,
            variance,
            lowest,
            stats.last_freq,
            stats.potential_freq,
            self.target_frequency,
        )
        stats.reset()

    def start(self) -> None:
        """Start the worker thread that drives the 100 Hz control loop."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Move worker already running; start() ignored")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.working_loop, daemon=True)
        self._thread.start()
        logger.debug("Move worker started")

    def stop(self, reset_to_neutral: bool = True) -> None:
        """Request the worker thread to stop and wait for it to exit.

        Optionally resets the robot to a neutral position after stopping.
        """
        if self._thread is None or not self._thread.is_alive():
            logger.debug("Move worker not running; stop() ignored")
            return

        if reset_to_neutral:
            logger.info("Stopping movement manager and resetting to neutral position...")
        else:
            logger.info("Stopping movement manager...")

        # Clear any queued moves and stop current move
        self.clear_move_queue()

        # Stop the worker thread first so it doesn't interfere
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._rest_yaw = 0.0
        self._turns.clear()
        self.state.last_primary_pose = (create_head_pose(), REST_ANTENNAS, 0.0)
        self._last_commanded_pose = clone_full_body_pose(self.state.last_primary_pose)
        logger.debug("Move worker stopped")

        if self._head_tracking:
            self._head_tracking = False
            self._track_anchor = None
            self._is_speaking = False
            try:
                self.current_robot.stop_head_tracking()
            except Exception as e:
                logger.warning("Failed to stop head tracking: %s", e)

        if not reset_to_neutral:
            return

        # Reset to neutral position using goto_target (same approach as wake_up)
        try:
            neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            neutral_antennas = [-0.1745, 0.1745]  # ~10° offset to reduce shaking
            neutral_body_yaw = 0.0

            # Use goto_target directly on the robot
            self.current_robot.goto_target(
                head=neutral_head_pose,
                antennas=neutral_antennas,
                duration=2.0,
                body_yaw=neutral_body_yaw,
            )

            logger.info("Reset to neutral position completed")

        except Exception as e:
            logger.error(f"Failed to reset to neutral position: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Return a lightweight status snapshot for observability."""
        with self._status_lock:
            pose_snapshot = clone_full_body_pose(self._last_commanded_pose)
            freq_snapshot = LoopFrequencyStats(
                mean=self._freq_snapshot.mean,
                m2=self._freq_snapshot.m2,
                min_freq=self._freq_snapshot.min_freq,
                count=self._freq_snapshot.count,
                last_freq=self._freq_snapshot.last_freq,
                potential_freq=self._freq_snapshot.potential_freq,
            )

        head_matrix = pose_snapshot[0].tolist() if pose_snapshot else None
        antennas = pose_snapshot[1] if pose_snapshot else None
        body_yaw = pose_snapshot[2] if pose_snapshot else None

        return {
            "queue_size": len(self.move_queue),
            "is_listening": self._is_listening,
            "breathing_active": self._breathing_active,
            "last_commanded_pose": {
                "head": head_matrix,
                "antennas": antennas,
                "body_yaw": body_yaw,
            },
            "loop_frequency": {
                "last": freq_snapshot.last_freq,
                "mean": freq_snapshot.mean,
                "min": freq_snapshot.min_freq,
                "potential": freq_snapshot.potential_freq,
                "samples": freq_snapshot.count,
            },
        }

    def working_loop(self) -> None:
        """Run the primary-move control loop with a single set_target() call per tick."""
        logger.debug("Starting enhanced movement control loop (100Hz)")

        loop_count = 0
        prev_loop_start = self._now()
        print_interval_loops = max(1, int(self.target_frequency * 2))
        freq_stats = self._freq_stats

        while not self._stop_event.is_set():
            loop_start = self._now()
            loop_count += 1

            if loop_count > 1:
                freq_stats = self._update_frequency_stats(loop_start, prev_loop_start, freq_stats)
            prev_loop_start = loop_start

            # 1) Poll external commands
            self._poll_signals(loop_start)

            # 2) Manage the primary move queue (start new move, end finished move, breathing)
            self._update_primary_motion(loop_start)

            # 3) Build the primary full-body pose for this tick
            head, antennas, body_yaw = self._get_primary_pose(loop_start)

            # 4) Apply listening antenna freeze or blend-back
            antennas_cmd = self._calculate_blended_antennas(antennas)

            # 5) Single set_target call - the only control point
            self._issue_control_command(head, antennas_cmd, body_yaw)

            # 6) Adaptive sleep to align to next tick, then publish shared state
            sleep_time, freq_stats = self._schedule_next_tick(loop_start, freq_stats)
            self._publish_shared_state()
            self._record_frequency_snapshot(freq_stats)

            # 7) Periodic telemetry on loop frequency
            self._maybe_log_frequency(loop_count, print_interval_loops, freq_stats)

            if sleep_time > 0:
                time.sleep(sleep_time)

        logger.debug("Movement control loop stopped")
