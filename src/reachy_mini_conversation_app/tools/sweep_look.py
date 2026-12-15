import logging
from typing import Any

import numpy as np

from reachy_mini.utils import create_head_pose
from reachy_mini.motion.goto import GotoMove
from reachy_mini.utils.interpolation import InterpolationTechnique
from reachy_mini_conversation_app.moves import BODY_YAW_LIMIT
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class SweepLook(Tool):
    """Sweep the head left and right, then return it to center."""

    name = "sweep_look"
    description = "Sweep left and right, pause at each extreme, then return to the held heading."
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Queue one complete left-to-right sweep."""
        logger.info("Tool call: sweep_look")
        deps.movement_manager.clear_move_queue()

        head = deps.reachy_mini.get_current_head_pose()
        joints, antennas = deps.reachy_mini.get_current_joint_positions()
        yaw = joints[0]
        center = deps.movement_manager.rest_yaw
        left = min(BODY_YAW_LIMIT, center + BODY_YAW_LIMIT)
        right = max(-BODY_YAW_LIMIT, center - BODY_YAW_LIMIT)
        total_duration = 0.0
        for target, duration in ((left, 3.0), (left, 1.0), (center, 3.0), (right, 3.0), (right, 1.0), (center, 3.0)):
            target_head = create_head_pose(yaw=target, degrees=False)
            move = GotoMove(
                start_head_pose=head,
                target_head_pose=target_head,
                start_antennas=np.asarray(antennas),
                target_antennas=None,
                start_body_yaw=yaw,
                target_body_yaw=target,
                duration=duration,
                method=InterpolationTechnique.MIN_JERK,
            )
            deps.movement_manager.queue_move(move)
            head, yaw = target_head, target
            total_duration += duration

        deps.movement_manager.set_moving_state(total_duration)
        return {"status": f"sweeping look left-right-center, total {total_duration:.1f}s"}
