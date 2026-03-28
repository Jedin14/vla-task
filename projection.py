from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def pixel_to_camera(u: float, v: float, depth_map: np.ndarray, K: np.ndarray) -> np.ndarray | None:
    ui = int(round(u))
    vi = int(round(v))
    height, width = depth_map.shape
    ui = max(0, min(ui, width - 1))
    vi = max(0, min(vi, height - 1))
    z = float(depth_map[vi, ui])
    if z <= 0.0 or not np.isfinite(z):
        radius = 5
        patch = depth_map[max(0, vi - radius):vi + radius + 1, max(0, ui - radius):ui + radius + 1]
        valid = patch[(patch > 0.0) & np.isfinite(patch)]
        if valid.size == 0:
            log.warning('No valid depth near pixel (%d, %d)', ui, vi)
            return None
        z = float(np.median(valid))
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=np.float64)


def camera_to_world(point_cam: np.ndarray, view_matrix) -> np.ndarray:
    view = np.array(view_matrix, dtype=np.float64).reshape(4, 4, order='F')
    point_cam_gl = np.array([point_cam[0], -point_cam[1], -point_cam[2], 1.0], dtype=np.float64)
    point_world = np.linalg.inv(view) @ point_cam_gl
    return point_world[:3]


def project_detections(detections, depth_map: np.ndarray, K: np.ndarray, view_matrix) -> dict[str, np.ndarray]:
    world_points: dict[str, np.ndarray] = {}
    for detection in detections:
        u, v = detection.centroid
        point_cam = pixel_to_camera(u, v, depth_map, K)
        if point_cam is None:
            continue
        world_points[detection.label] = camera_to_world(point_cam, view_matrix)
    return world_points


def projection_error(predicted_xyz: np.ndarray, ground_truth_xyz: np.ndarray) -> float:
    return float(np.linalg.norm(predicted_xyz - np.array(ground_truth_xyz)))
