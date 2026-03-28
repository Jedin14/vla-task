import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import unittest
from projection import pixel_to_camera, camera_to_world, projection_error

class TestPinholeBackprojection(unittest.TestCase):

    def _make_K(self, fx=500.0, fy=500.0, cx=320.0, cy=240.0):
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    def _make_depth(self, H=480, W=640, value=1.0):
        return np.full((H, W), value, dtype=np.float32)

    def test_principal_ray(self):
        K = self._make_K()
        depth = self._make_depth(value=0.5)
        p = pixel_to_camera(320, 240, depth, K)
        self.assertIsNotNone(p)
        self.assertAlmostEqual(p[0], 0.0, places=6, msg='X should be 0 at principal point')
        self.assertAlmostEqual(p[1], 0.0, places=6, msg='Y should be 0 at principal point')
        self.assertAlmostEqual(p[2], 0.5, places=6, msg='Z should equal depth')

    def test_off_axis_pixel(self):
        (fx, fy, cx, cy) = (600.0, 600.0, 320.0, 240.0)
        K = self._make_K(fx=fx, fy=fy, cx=cx, cy=cy)
        depth = self._make_depth(value=2.0)
        (u, v) = (380, 180)
        p = pixel_to_camera(u, v, depth, K)
        expected_X = (u - cx) * 2.0 / fx
        expected_Y = (v - cy) * 2.0 / fy
        self.assertAlmostEqual(p[0], expected_X, places=5)
        self.assertAlmostEqual(p[1], expected_Y, places=5)
        self.assertAlmostEqual(p[2], 2.0, places=5)

    def test_zero_depth_neighbourhood_fallback(self):
        K = self._make_K()
        depth = self._make_depth(value=1.0)
        depth[240, 320] = 0.0
        p = pixel_to_camera(320, 240, depth, K)
        self.assertIsNotNone(p, 'Should recover from zero depth via neighbourhood')
        self.assertAlmostEqual(p[2], 1.0, places=3)

    def test_projection_error(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.0, 4.0])
        self.assertAlmostEqual(projection_error(a, b), 1.0, places=6)

    def test_camera_to_world_roundtrip(self):
        import pybullet as p
        cid = p.connect(p.DIRECT)
        eye = [0.0, 0.0, 1.0]
        target = [0.5, 0.0, 0.0]
        up = [0.0, 1.0, 0.0]
        vm = p.computeViewMatrix(eye, target, up)
        p.disconnect(cid)
        V = np.array(vm, dtype=np.float64).reshape(4, 4, order='F')
        p_world_orig = np.array([0.4, 0.1, 0.6])
        p_cam_gl = (V @ np.append(p_world_orig, 1.0))[:3]
        p_cam_pinhole = p_cam_gl.copy()
        p_cam_pinhole[1] = -p_cam_gl[1]
        p_cam_pinhole[2] = -p_cam_gl[2]
        p_world_recovered = camera_to_world(p_cam_pinhole, vm)
        self.assertTrue(np.allclose(p_world_recovered, p_world_orig, atol=0.0001), f'Round-trip failed: expected {p_world_orig}, got {p_world_recovered}')
if __name__ == '__main__':
    unittest.main(verbosity=2)
