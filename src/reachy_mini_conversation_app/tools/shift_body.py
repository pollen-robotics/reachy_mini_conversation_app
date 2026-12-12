import math
import logging

import numpy as np

from reachy_mini.utils import create_head_pose
from reachy_mini.motion.goto import GotoMove
from reachy_mini.utils.interpolation import InterpolationTechnique
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

# The SDK's analytical IK and MuJoCo joint use a tighter stop than the FAQ.
BODY_YAW_LIMIT = math.radians(160)
TURN_DEGREES_PER_SECOND = 60


class ShiftBody(Tool):
    """Turn the body relative to its measured yaw."""

    name = "shift_body"
    description = (
        "Turn relative to the current or last queued heading. Stops face tracking and holds the new heading. "
        "Returns the queued shift and resulting body yaw in degrees, limited to ±160°."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "degrees": {
                "type": "number",
                "description": "Relative turn in degrees. Positive is left, negative is right.",
            },
        },
        "required": ["degrees"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: object) -> dict[str, str | float]:
        """Queue a turn and report the requested motion after clipping."""
        degrees = kwargs.get("degrees")
        if (
            isinstance(degrees, bool)
            or not isinstance(degrees, (float, int))
            or (isinstance(degrees, float) and not math.isfinite(degrees))
        ):
            return {"error": "degrees must be a finite number"}

        try:
            pending = deps.movement_manager.pending_turn
            if pending is None:
                joints, antennas = deps.reachy_mini.get_current_joint_positions()
                start = joints[0]
            else:
                start = pending.target_body_yaw
                antennas = pending.target_antennas
            if not math.isfinite(start):
                raise ValueError("Invalid body yaw")
            target = max(-BODY_YAW_LIMIT, min(BODY_YAW_LIMIT, start + math.radians(degrees)))
            shift = math.degrees(target - start)
            if abs(degrees) < 1 or shift * degrees <= 0:
                return {"status": "unchanged", "shift_degrees": 0.0, "target_degrees": math.degrees(start)}

            # SDK GotoMove interpolates signed yaw through the front even for turns over 180°.
            duration = max(deps.motion_duration_s, abs(shift) / TURN_DEGREES_PER_SECOND)
            move = GotoMove(
                start_head_pose=pending.target_head_pose
                if pending is not None
                else deps.reachy_mini.get_current_head_pose(),
                target_head_pose=create_head_pose(yaw=target, degrees=False),
                start_antennas=np.asarray(antennas),
                target_antennas=None,
                start_body_yaw=start,
                target_body_yaw=target,
                duration=duration,
                method=InterpolationTechnique.MIN_JERK,
            )
            deps.movement_manager.queue_move(move)
            deps.movement_manager.set_moving_state(duration)
            return {"status": "queued", "shift_degrees": shift, "target_degrees": math.degrees(target)}
        except Exception as exc:
            logger.error("shift_body failed: %s", exc)
            return {"error": f"shift_body failed: {exc}"}
