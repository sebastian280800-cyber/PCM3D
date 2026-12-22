import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import phantom as p
from figure import figure


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.origin = (0, 0, 0)
        self.x = (1, 0, 0)
        self.ball = p.Ellipsoid(self.origin, (5, 5, 5))

    def test_translated_origin_and_scaled_direction(self):
        self.assertEqual(self.ball.interval((-8, 0, 0), (2, 0, 0)), (3, 13))

    def test_tangent_and_miss(self):
        self.assertEqual(self.ball.interval((0, 5, 0), self.x), (0, 0))
        self.assertIsNone(self.ball.interval((0, 6, 0), self.x))

    def test_clips_partial_insert_at_shell(self):
        target = p.Ellipsoid(self.origin, (1, 1, 1))
        insert = p.Ellipsoid((5, 0, 0), (2, 2, 2))
        lo, hi, overlap = p.measure(self.x, self.ball, target, insert)
        self.assertAlmostEqual(hi-lo, 4)
        self.assertAlmostEqual(overlap, 2)

    def test_behind_target(self):
        target = p.Ellipsoid(self.origin, (1, 1, 1))
        insert = p.Ellipsoid((-3, 0, 0), (1, 1, 1))
        self.assertEqual(p.measure(self.x, self.ball, target, insert)[2], 0)

    def test_invalid_geometry(self):
        for v in [(0, 0, 0), (math.inf, 1, 1), (math.nan, 0, 0)]:
            with self.assertRaises(ValueError):
                p.unit(v)
            with self.assertRaises(ValueError):
                p.Ellipsoid(self.origin, v)
        with self.assertRaises(ValueError):
            p.measure(self.x, self.ball, p.TARGET)

    def test_steps(self):
        for step in (-1, 0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                p.sampled_overlap(self.x, step)

    def test_off_axis_reference(self):
        rows = list(p.sweep())
        self.assertEqual(len(rows), 36)
        self.assertEqual(sum(row["insert_mm"] > 0 for row in rows), 3)
        self.assertAlmostEqual(rows[19]["insert_mm"], 16.42282254752)
        self.assertAlmostEqual(rows[19]["depth_mm"], 55.07135528969)

    def test_error_bound_across_resolutions(self):
        for step in (2, 1, 0.5, 0.25, 0.125):
            for row in p.sweep(step):
                self.assertLessEqual(row["error_mm"], step + 1e-10)
                self.assertTrue(0 <= row["insert_mm"] <= row["depth_mm"])

    def test_output_roundtrip(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            result = p.run(out)
            self.assertEqual(json.loads((out/"summary.json").read_text()), result)
            with (out/"rays.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), result["rays"])

    def test_figure_matches_source(self):
        ElementTree.fromstring(figure())
        self.assertEqual(figure(), Path(__file__).with_name("geometry.svg").read_text())


if __name__ == "__main__":
    unittest.main()
