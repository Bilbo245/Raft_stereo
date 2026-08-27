"""Small correctness tests for the standalone reconstruction package."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

from reconstruction import (
    depth_to_point_cloud,
    disparity_to_depth,
    load_calibration,
    write_binary_ply,
)
from fusion import integrate_cloud, numpy_to_cloud, register_current_to_previous
from stereo_runtime import DEFAULT_MODEL_INFO, DEFAULT_WEIGHTS, sha256_file


ROOT = Path(__file__).resolve().parent


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calibration = load_calibration(ROOT / "calibration.json")

    def test_known_disparity_depth(self):
        disparity = np.full((2, 3), 10.0, dtype=np.float32)
        depth, valid = disparity_to_depth(
            disparity, self.calibration, min_depth_m=0.0, max_depth_m=10.0
        )
        expected = 374.2121887207031 * 0.09544219970703124 / 10.0
        np.testing.assert_allclose(depth, expected, rtol=1e-6)
        self.assertTrue(valid.all())

    def test_depth_limits_remove_points(self):
        disparity = np.array([[1.0, 10.0, 1000.0]], dtype=np.float32)
        depth, valid = disparity_to_depth(
            disparity, self.calibration, min_depth_m=0.15, max_depth_m=5.0
        )
        np.testing.assert_array_equal(valid, [[False, True, False]])
        self.assertEqual(float(depth[0, 0]), 0.0)
        self.assertEqual(float(depth[0, 2]), 0.0)

    def test_principal_point_projects_to_optical_axis(self):
        calibration = {
            "left": {"K": [[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]}
        }
        depth = np.ones((3, 3), dtype=np.float32)
        intensity = np.full((3, 3), 128, dtype=np.uint8)
        valid = np.zeros((3, 3), dtype=bool)
        valid[1, 1] = True
        points, colors = depth_to_point_cloud(
            depth, intensity, calibration, valid=valid, stride=1
        )
        np.testing.assert_allclose(points, [[0.0, 0.0, 1.0]])
        np.testing.assert_array_equal(colors, [[128, 128, 128]])

    def test_binary_ply_header_count(self):
        points = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0]], dtype=np.float32)
        colors = np.array([[0, 1, 2], [253, 254, 255]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            write_binary_ply(path, points, colors)
            header = path.read_bytes().split(b"end_header\n", maxsplit=1)[0]
            self.assertIn(b"element vertex 2", header)

    def test_weight_hash(self):
        import json

        model_info = json.loads(DEFAULT_MODEL_INFO.read_text(encoding="utf-8"))
        self.assertEqual(sha256_file(DEFAULT_WEIGHTS), model_info["weights_sha256"])

    def test_identical_cloud_registration_and_voxel_fusion(self):
        generator = np.random.default_rng(7)
        points = generator.uniform([-0.3, -0.2, 0.5], [0.3, 0.2, 1.2], (1000, 3))
        colors = np.full((1000, 3), 128, dtype=np.uint8)
        previous = numpy_to_cloud(points, colors)
        current = numpy_to_cloud(points + np.array([0.01, 0.0, 0.0]), colors)
        registration = register_current_to_previous(
            current,
            previous,
            registration_voxel_m=0.02,
            max_correspondence_m=0.05,
            min_fitness=0.8,
            max_translation_m=0.05,
            max_rotation_deg=2.0,
        )
        self.assertTrue(registration.accepted)
        self.assertGreater(registration.fitness, 0.95)
        self.assertAlmostEqual(registration.translation_m, 0.01, delta=0.005)

        fused = integrate_cloud(
            o3d.geometry.PointCloud(),
            previous,
            np.eye(4),
            map_voxel_m=0.01,
            max_map_points=2000,
        )
        self.assertGreater(len(fused.points), 500)
        self.assertLessEqual(len(fused.points), 2000)


if __name__ == "__main__":
    unittest.main()
