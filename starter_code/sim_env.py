import math
import time
import numpy as np
import pybullet as p
import pybullet_data
import cv2


# ---------------------------------------------------------------------------
# Dataclasses / constants
# ---------------------------------------------------------------------------

CAMERA_HEIGHT = 1.20          # metres above table surface
TABLE_Z       = 0.625          # top of the table (plane offset)
OBJECT_Z      = TABLE_Z + 0.03 # spawn height for objects
IMG_W, IMG_H  = 640, 480
CUBE_HALF     = 0.025
CONTAINER_INNER_HALF = 0.085
CONTAINER_WALL = 0.012
CONTAINER_BASE = 0.010
CONTAINER_HEIGHT = 0.055
GRASP_CLEARANCE = 0.02

# Colour palette: name → (rgba URDF, hsv-lower, hsv-upper) for fallback
COLOUR_DEFS = {
    "red":    ([0.85, 0.10, 0.10, 1.0], (0,   100, 80),  (10,  255, 255)),
    "blue":   ([0.10, 0.25, 0.90, 1.0], (100, 100, 80),  (130, 255, 255)),
    "green":  ([0.10, 0.75, 0.20, 1.0], (40,  60,  60),  (80,  255, 255)),
    "yellow": ([0.95, 0.85, 0.05, 1.0], (20,  100, 100), (35,  255, 255)),
    "orange": ([0.95, 0.45, 0.05, 1.0], (11,  100, 100), (19,  255, 255)),
    "purple": ([0.55, 0.10, 0.80, 1.0], (130, 50,  50),  (160, 255, 255)),
    "white":  ([0.95, 0.95, 0.95, 1.0], (0,   0,   200), (180, 30,  255)),
}

SPAWN_LAYOUT = [
    (0.50,  0.20, "red",    "cube"),
    (0.30, -0.24, "blue",   "bowl"),
    (0.62,  0.20, "yellow", "cube"),
    (0.70, -0.24, "green",  "bowl"),
    (0.74,  0.20, "orange", "cube"),
    (0.50, -0.24, "purple", "bowl"),
]

TABLE_X_MIN = 0.22
TABLE_X_MAX = 0.74
TABLE_Y_MIN = -0.28
TABLE_Y_MAX = 0.24
TABLE_Z_MIN = TABLE_Z + 0.02
TABLE_Z_MAX = TABLE_Z + 0.45


class SimEnv:
    """
    Simulated workcell: Kuka IIWA arm on a table, top-down RGB-D camera,
    and a set of coloured primitive objects.

    Public API
    ----------
    get_camera_data()             → rgb (H×W×3 uint8), depth (H×W float32 m), K (3×3), view_matrix (16-tuple)
    move_to_pose(x,y,z,r,p,y)    → None   (blocks until settled)
    set_gripper(open: bool)       → None
    get_object_ground_truth()     → dict[label → world_xyz]
    reset()                       → re-spawn all objects in their default layout
    close()                       → disconnect PyBullet
    """

    def __init__(self, gui: bool = True, settle_steps: int = 120):
        self.gui           = gui
        self.settle_steps  = settle_steps
        self._objects: dict[str, int] = {}   # colour+shape label → bodyId
        self._object_positions: dict[str, list] = {}
        self._held_object_label = None
        self._held_object_id = None
        self._held_object_orn = None
        self._grasp_offset = None

        mode = p.GUI if gui else p.DIRECT
        self.client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / 240.0)

        self._load_scene()
        self._home_joints = self._get_arm_home_joints()
        self._reset_arm()
        self._open_gripper()

    # ------------------------------------------------------------------
    # Scene setup
    # ------------------------------------------------------------------

    def _load_scene(self):
        p.resetDebugVisualizerCamera(
            cameraDistance=1.4,
            cameraYaw=45,
            cameraPitch=-40,
            cameraTargetPosition=[0.5, 0, TABLE_Z],
        )

        self.plane_id = p.loadURDF("plane.urdf")
        self.table_id = p.loadURDF(
            "table/table.urdf",
            basePosition=[0.5, 0.0, 0.0],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
        )

        self.arm_id = p.loadURDF(
            "kuka_iiwa/model.urdf",
            basePosition=[0.0, 0.0, TABLE_Z],
            useFixedBase=True,
        )
        self.num_joints   = p.getNumJoints(self.arm_id)
        self.arm_joints   = [j for j in range(self.num_joints)
                             if p.getJointInfo(self.arm_id, j)[2] != p.JOINT_FIXED]
        self.ee_link      = self.num_joints - 1
        self.lower_limits = []
        self.upper_limits = []
        self.joint_ranges = []
        for jid in self.arm_joints:
            info = p.getJointInfo(self.arm_id, jid)
            lower = float(info[8]) if info[8] < info[9] else -math.pi
            upper = float(info[9]) if info[8] < info[9] else math.pi
            self.lower_limits.append(lower)
            self.upper_limits.append(upper)
            self.joint_ranges.append(upper - lower)

        self._spawn_objects()

    def _spawn_objects(self):
        self._objects.clear()
        self._object_positions.clear()
        for (ox, oy, colour, shape) in SPAWN_LAYOUT:
            label = f"{colour}_{shape}"
            rgba  = COLOUR_DEFS[colour][0]
            bid   = self._create_object(ox, oy, shape, rgba)
            self._objects[label]           = bid
            self._disable_arm_collision_for_object(bid)
            z = OBJECT_Z if shape == "cube" else TABLE_Z + CONTAINER_BASE * 0.5
            self._object_positions[label]  = [ox, oy, z]

    def _create_object(self, x: float, y: float, shape: str, rgba: list) -> int:
        if shape == "cube":
            pos = [x, y, OBJECT_Z]
            orn = p.getQuaternionFromEuler([0, 0, 0])
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3, rgbaColor=rgba)
            bid = p.createMultiBody(
                baseMass=0.05,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=pos,
                baseOrientation=orn,
            )
        else:
            pos = [x, y, TABLE_Z + CONTAINER_BASE * 0.5]
            outer = CONTAINER_INNER_HALF + CONTAINER_WALL
            wall_z = CONTAINER_BASE * 0.5 + CONTAINER_HEIGHT * 0.5
            geom_types = [p.GEOM_BOX] * 5
            half_extents = [
                [outer, outer, CONTAINER_BASE * 0.5],
                [CONTAINER_WALL * 0.5, outer, CONTAINER_HEIGHT * 0.5],
                [CONTAINER_WALL * 0.5, outer, CONTAINER_HEIGHT * 0.5],
                [CONTAINER_INNER_HALF, CONTAINER_WALL * 0.5, CONTAINER_HEIGHT * 0.5],
                [CONTAINER_INNER_HALF, CONTAINER_WALL * 0.5, CONTAINER_HEIGHT * 0.5],
            ]
            positions = [
                [0.0, 0.0, 0.0],
                [CONTAINER_INNER_HALF + CONTAINER_WALL * 0.5, 0.0, wall_z],
                [-(CONTAINER_INNER_HALF + CONTAINER_WALL * 0.5), 0.0, wall_z],
                [0.0, CONTAINER_INNER_HALF + CONTAINER_WALL * 0.5, wall_z],
                [0.0, -(CONTAINER_INNER_HALF + CONTAINER_WALL * 0.5), wall_z],
            ]
            orientations = [[0.0, 0.0, 0.0, 1.0]] * 5
            colors = [rgba] * 5
            col = p.createCollisionShapeArray(
                shapeTypes=geom_types,
                halfExtents=half_extents,
                collisionFramePositions=positions,
                collisionFrameOrientations=orientations,
            )
            vis = p.createVisualShapeArray(
                shapeTypes=geom_types,
                halfExtents=half_extents,
                visualFramePositions=positions,
                visualFrameOrientations=orientations,
                rgbaColors=colors,
            )
            bid = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=pos,
                baseOrientation=[0.0, 0.0, 0.0, 1.0],
            )
        p.changeDynamics(bid, -1, lateralFriction=1.2)
        return bid

    # ------------------------------------------------------------------
    # Arm helpers
    # ------------------------------------------------------------------

    def _get_arm_home_joints(self) -> list[float]:
        return [0.0, -math.pi/4, 0.0, -math.pi/2, 0.0, math.pi/4, 0.0]

    def _reset_arm(self):
        for idx, jid in enumerate(self.arm_joints):
            p.resetJointState(self.arm_id, jid, self._home_joints[idx])
        self._step(self.settle_steps)

    def _open_gripper(self):
        pass   # Kuka IIWA model has no gripper joints; grasping handled via constraint

    def _step(self, n: int = 1):
        for _ in range(n):
            if self._held_object_id is not None:
                ee_pos, _ = p.getLinkState(self.arm_id, self.ee_link)[:2]
                target_pos = [
                    ee_pos[0] + self._grasp_offset[0],
                    ee_pos[1] + self._grasp_offset[1],
                    ee_pos[2] + self._grasp_offset[2],
                ]
                p.resetBasePositionAndOrientation(self._held_object_id, target_pos, self._held_object_orn)
                p.resetBaseVelocity(self._held_object_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
            p.stepSimulation()
            if self.gui:
                time.sleep(1.0 / 240.0)

    def _ik(self, x: float, y: float, z: float, rest_poses: list[float] | None = None) -> list[float]:
        if rest_poses is None:
            rest_poses = [p.getJointState(self.arm_id, jid)[0] for jid in self.arm_joints]
        joints = p.calculateInverseKinematics(
            self.arm_id, self.ee_link,
            targetPosition=[x, y, z],
            lowerLimits=self.lower_limits,
            upperLimits=self.upper_limits,
            jointRanges=self.joint_ranges,
            restPoses=rest_poses,
            maxNumIterations=200,
            residualThreshold=1e-5,
        )
        return list(joints[:len(self.arm_joints)])

    def _move_joints(self, target_joints: list[float]):
        current = np.array([p.getJointState(self.arm_id, jid)[0] for jid in self.arm_joints], dtype=np.float64)
        target = np.array(target_joints, dtype=np.float64)
        steps = max(self.settle_steps, 90)
        for i in range(1, steps + 1):
            alpha = i / steps
            joints = current + alpha * (target - current)
            for idx, jid in enumerate(self.arm_joints):
                p.resetJointState(self.arm_id, jid, float(joints[idx]))
            self._step(1)

    def _disable_arm_collision_for_object(self, obj_id: int):
        for joint in range(-1, self.num_joints):
            p.setCollisionFilterPair(self.arm_id, obj_id, joint, -1, 0)

    def _attach(self, obj_id: int, label: str | None = None):
        self._detach()
        ee_pos, _ = p.getLinkState(self.arm_id, self.ee_link)[:2]
        obj_pos, obj_orn = p.getBasePositionAndOrientation(obj_id)
        offset = [obj_pos[0] - ee_pos[0], obj_pos[1] - ee_pos[1], obj_pos[2] - ee_pos[2]]
        self._held_object_label = label
        self._held_object_id = obj_id
        self._held_object_orn = obj_orn
        self._grasp_offset = np.array(offset, dtype=np.float64)
        p.resetBaseVelocity(obj_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    def _detach(self):
        if self._held_object_id is not None:
            p.resetBaseVelocity(self._held_object_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self._held_object_label = None
        self._held_object_id = None
        self._held_object_orn = None
        self._grasp_offset = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_camera_data(self):
        """Return rgb (H×W×3 uint8), depth (H×W float32 metres), K (3×3), view_matrix (16-tuple)."""
        fov  = 60.0   # vertical FOV degrees
        near = 0.01
        far  = 3.0

        cam_target = [0.50, 0.00, TABLE_Z]
        cam_eye    = [0.50, 0.00, TABLE_Z + CAMERA_HEIGHT]
        cam_up     = [0.00, 1.00, 0.00]

        view_matrix = p.computeViewMatrix(cam_eye, cam_target, cam_up)
        proj_matrix = p.computeProjectionMatrixFOV(fov, IMG_W / IMG_H, near, far)

        _, _, rgba_px, depth_px, _ = p.getCameraImage(
            IMG_W, IMG_H,
            viewMatrix      = view_matrix,
            projectionMatrix= proj_matrix,
            renderer        = p.ER_TINY_RENDERER,
        )

        rgb = np.array(rgba_px, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3]

        depth_buf = np.array(depth_px, dtype=np.float32).reshape(IMG_H, IMG_W)
        depth_m   = far * near / (far - (far - near) * depth_buf)

        fy = (IMG_H / 2.0) / math.tan(math.radians(fov / 2.0))
        fx = fy
        cx = IMG_W / 2.0
        cy = IMG_H / 2.0
        K  = np.array([[fx,  0, cx],
                        [ 0, fy, cy],
                        [ 0,  0,  1]], dtype=np.float64)

        return rgb, depth_m, K, view_matrix

    def move_to_pose(self,
                     x: float, y: float, z: float,
                     roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0):
        target = np.array([
            min(max(x, TABLE_X_MIN), TABLE_X_MAX),
            min(max(y, TABLE_Y_MIN), TABLE_Y_MAX),
            min(max(z, TABLE_Z_MIN), TABLE_Z_MAX),
        ], dtype=np.float64)
        start = np.array(p.getLinkState(self.arm_id, self.ee_link)[0], dtype=np.float64)
        distance = float(np.linalg.norm(target - start))
        steps = max(30, int(distance / 0.005))
        rest = [p.getJointState(self.arm_id, jid)[0] for jid in self.arm_joints]
        for alpha in np.linspace(0.0, 1.0, steps):
            xyz = start + alpha * (target - start)
            joints = self._ik(float(xyz[0]), float(xyz[1]), float(xyz[2]), rest_poses=rest)
            for idx, jid in enumerate(self.arm_joints):
                p.resetJointState(self.arm_id, jid, float(joints[idx]))
            rest = joints
            self._step(1)

    def set_gripper(self, open: bool, target_object_label: str = None):
        """
        Simulated gripper via rigid constraint.
        open=False → attach nearest object.
        open=True  → release.
        """
        if not open:
            ee_pos, _ = p.getLinkState(self.arm_id, self.ee_link)[:2]
            ee_pos     = np.array(ee_pos)
            candidates = []
            if target_object_label and target_object_label in self._objects:
                candidates.append((target_object_label, self._objects[target_object_label]))
            else:
                candidates.extend(self._objects.items())
            best_label = None
            best_id = None
            best_dist = 1e9
            best_xy = 1e9
            best_z = 1e9
            for label, bid in candidates:
                obj_pos, _ = p.getBasePositionAndOrientation(bid)
                obj_pos = np.array(obj_pos)
                diff = obj_pos - ee_pos
                dist = np.linalg.norm(diff)
                xy_dist = np.linalg.norm(diff[:2])
                z_dist = abs(diff[2])
                if dist < best_dist:
                    best_dist = dist
                    best_xy = xy_dist
                    best_z = z_dist
                    best_id = bid
                    best_label = label
            attached = False
            if best_id is not None and best_xy < 0.035 and best_z < 0.05:
                self._attach(best_id, best_label)
                attached = True
            self._step(30)
            return attached
        else:
            self._detach()
            self._step(30)
            return True

    def is_holding(self, label: str | None = None) -> bool:
        if self._held_object_label is None:
            return False
        if label is None:
            return True
        return self._held_object_label == label

    def get_grasp_offset(self):
        if self._grasp_offset is None:
            return None
        return np.array(self._grasp_offset, dtype=np.float64)

    def get_object_ground_truth(self) -> dict:
        """Return dict[label → [x, y, z]] in world frame."""
        result = {}
        for label, bid in self._objects.items():
            pos, _ = p.getBasePositionAndOrientation(bid)
            result[label] = list(pos)
        return result

    def get_object_labels(self) -> list[str]:
        return list(self._objects.keys())

    def reset(self):
        """Re-spawn objects in their original positions."""
        self._detach()
        for bid in self._objects.values():
            p.removeBody(bid)
        self._objects.clear()
        self._spawn_objects()
        self._reset_arm()
        self._open_gripper()

    def close(self):
        p.disconnect(self.client)
