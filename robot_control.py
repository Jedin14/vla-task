from __future__ import annotations
import logging
import time
from dataclasses import dataclass
import numpy as np
from starter_code.sim_env import GRASP_CLEARANCE
log = logging.getLogger(__name__)
HOVER_OFFSET_DEFAULT = 0.18
PLACE_OFFSET_DEFAULT = 0.08
SETTLE_PAUSE = 0.3
GRASP_X_OFFSET = 0.012

@dataclass
class ExecutionResult:
    success: bool
    steps_completed: int
    total_steps: int = 6
    error: str = ''

class PickPlaceController:

    def __init__(self, env, hover_offset: float=HOVER_OFFSET_DEFAULT, place_offset: float=PLACE_OFFSET_DEFAULT, gui: bool=True):
        self.env = env
        self.hover_offset = hover_offset
        self.place_offset = place_offset
        self.gui = gui

    def execute(self, target_xyz: np.ndarray, dest_xyz: np.ndarray, target_label: str | None=None) -> ExecutionResult:
        (tx, ty, tz) = target_xyz
        (dx, dy, dz) = dest_xyz
        ho = self.hover_offset
        grasp_x = tx + GRASP_X_OFFSET
        grasp_y = ty
        grasp_z = tz + GRASP_CLEARANCE
        transit_z = max(tz, dz) + ho
        step = 0
        try:
            log.info('── Step 1/6  Hover above pick target (%.3f, %.3f, %.3f)', grasp_x, grasp_y, transit_z)
            self.env.move_to_pose(grasp_x, grasp_y, transit_z, 0.0, 0.0, 0.0)
            self._pause()
            step = 1
            log.info('── Step 2/6  Descend to grasp height  (%.3f, %.3f, %.3f)', grasp_x, grasp_y, grasp_z)
            self.env.move_to_pose(grasp_x, grasp_y, grasp_z, 0.0, 0.0, 0.0)
            self._pause()
            step = 2
            log.info('── Step 3/6  Close gripper (grasp)')
            grasped = self.env.set_gripper(open=False, target_object_label=target_label)
            if not grasped:
                return ExecutionResult(success=False, steps_completed=2, error='Failed to grasp target object')
            place_x = dx
            place_y = dy
            place_z = dz + self.place_offset
            self._pause()
            step = 3
            log.info('── Step 4/6  Lift object             (%.3f, %.3f, %.3f)', grasp_x, grasp_y, transit_z)
            self.env.move_to_pose(grasp_x, grasp_y, transit_z, 0.0, 0.0, 0.0)
            self._pause()
            step = 4
            log.info('── Step 5/6  Transit to destination  (%.3f, %.3f, %.3f)', place_x, place_y, transit_z)
            self.env.move_to_pose(place_x, place_y, transit_z, 0.0, 0.0, 0.0)
            self.env.move_to_pose(place_x, place_y, place_z, 0.0, 0.0, 0.0)
            self._pause()
            step = 5
            log.info('── Step 6/6  Open gripper (release)')
            self.env.set_gripper(open=True)
            self._pause()
            step = 6
            log.info('✓ Pick-and-place complete.')
            return ExecutionResult(success=True, steps_completed=6)
        except Exception as exc:
            log.error('Pick-and-place failed at step %d/6: %s', step + 1, exc)
            return ExecutionResult(success=False, steps_completed=step, error=str(exc))

    def execute_pick(self, target_xyz: np.ndarray, target_label: str | None=None) -> ExecutionResult:
        (tx, ty, tz) = target_xyz
        ho = self.hover_offset
        grasp_x = tx + GRASP_X_OFFSET
        grasp_y = ty
        grasp_z = tz + GRASP_CLEARANCE
        lift_z = tz + ho
        step = 0
        try:
            log.info('── Step 1/4  Hover above pick target (%.3f, %.3f, %.3f)', grasp_x, grasp_y, lift_z)
            self.env.move_to_pose(grasp_x, grasp_y, lift_z, 0.0, 0.0, 0.0)
            self._pause()
            step = 1
            log.info('── Step 2/4  Descend to grasp height  (%.3f, %.3f, %.3f)', grasp_x, grasp_y, grasp_z)
            self.env.move_to_pose(grasp_x, grasp_y, grasp_z, 0.0, 0.0, 0.0)
            self._pause()
            step = 2
            log.info('── Step 3/4  Close gripper (grasp)')
            grasped = self.env.set_gripper(open=False, target_object_label=target_label)
            if not grasped:
                return ExecutionResult(success=False, steps_completed=2, total_steps=4, error='Failed to grasp target object')
            self._pause()
            step = 3
            log.info('── Step 4/4  Lift object             (%.3f, %.3f, %.3f)', grasp_x, grasp_y, lift_z)
            self.env.move_to_pose(grasp_x, grasp_y, lift_z, 0.0, 0.0, 0.0)
            self._pause()
            step = 4
            log.info('✓ Pick complete.')
            return ExecutionResult(success=True, steps_completed=4, total_steps=4)
        except Exception as exc:
            log.error('Pick failed at step %d/4: %s', step + 1, exc)
            return ExecutionResult(success=False, steps_completed=step, total_steps=4, error=str(exc))

    def _pause(self):
        if self.gui:
            time.sleep(SETTLE_PAUSE)
