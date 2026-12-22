import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pcm3d.benchmark import module, run
from pcm3d.report import render


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.phase = module("PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py")
        cls.pilot = module("PCM_PHASE2E4B_ATLAS_MRI_CONCORDANCE_v1_1.py")

    def test_angular_grid(self):
        variants = self.phase.approach_variants()
        counts = variants.groupby(["approach_family", "side"]).canonical_ray.agg(
            ["size", "sum"]
        )
        self.assertEqual(len(counts), 7)
        self.assertTrue((counts["size"] == 9).all())
        self.assertTrue((counts["sum"] == 1).all())

    def test_mirrored_sources(self):
        for angle in (45, 90, 135):
            left = self.phase.direction_vector(angle, 20, "LEFT")
            right = self.phase.direction_vector(angle, 20, "RIGHT")
            self.assertAlmostEqual(np.linalg.norm(left), 1)
            np.testing.assert_allclose(left * [-1, 1, 1], right)

    def test_step_and_endpoint(self):
        points, step = self.phase.sample_segment_world([0, 0, 0], [2.3, 0, 0])
        self.assertLessEqual(step, 0.5)
        self.assertAlmostEqual(step * (len(points) - 1), 2.3)
        np.testing.assert_allclose(points[-1], [2.3, 0, 0])

    def test_identity_and_translation(self):
        a = np.zeros((12, 12, 12), bool)
        a[1:4, 1:4, 1:4] = True
        b = np.roll(a, 4, axis=0)
        self.assertEqual(self.pilot.concord(a, a, np.eye(4))["dice"], 1)
        self.assertEqual(self.pilot.proximity(a, b, np.eye(4)), (2, 0))
        self.assertEqual(self.pilot.proximity(a, a, np.eye(4)), (0, 27))

    def test_nonbinary_mask(self):
        with self.assertRaises(RuntimeError):
            self.pilot.binary(np.array([0, 1, 2]))

    def test_original_functions_on_phantom(self):
        with TemporaryDirectory() as td:
            r = run(td)
            self.assertEqual(r["canonical"], 7)
            self.assertEqual(r["phase2a_directions"], 63)
            self.assertEqual(r["target_voxels"], 983)
            self.assertEqual(r["translation_mm"], 2)
            # Regression values for this particular 1-mm grid.
            self.assertAlmostEqual(r["max_depth_error_mm"], 1.395997113896, places=5)
            self.assertAlmostEqual(r["max_insert_error_mm"], 0.57717745248, places=5)
            with (Path(td) / "analytic_comparison.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 36)

    def test_render(self):
        with TemporaryDirectory() as td:
            png, pdf = render(td)
            self.assertTrue(Path(png).read_bytes().startswith(b"\x89PNG"))
            self.assertTrue(Path(pdf).read_bytes().startswith(b"%PDF"))
