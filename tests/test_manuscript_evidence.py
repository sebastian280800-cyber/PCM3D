"""Regression checks for byte-preserved manuscript evidence extensions."""
import csv
import hashlib
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "extensions/phase2f_final/PCM_PHASE2F_LATERALITY.py": "78ef344367c99122f746a7e7f2eba0f0ea9e4f4cfe8bfadd7565490198984558",
    "extensions/phase2d1/phase2d1_monsalves_proximity_agreement.csv": "32e71edb9313259714f9636a718c2a51aeabf8b528765e6f6acddd81a7dc9d1c",
    "extensions/phase2d1/phase2d1_monsalves_summary.json": "7175444f90051cb852349a776eb4cd695900c0187ff34de67f66320d881a3902",
}


class ManuscriptEvidenceTests(unittest.TestCase):
    def test_original_digests_and_syntax(self):
        for path, digest in FILES.items():
            raw = (ROOT / path).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest, path)
            if path.endswith(".py"):
                compile(raw, path, "exec")

    def test_vascular_aggregate_consistency(self):
        folder = ROOT / "extensions/phase2d1"
        summary = json.loads((folder / "phase2d1_monsalves_summary.json").read_text())
        with (folder / "phase2d1_monsalves_proximity_agreement.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(summary["locked_lesions"], 156)
        self.assertEqual(summary["paired_finite_distance_lesions"], 150)
        self.assertEqual(len(rows), 4)
        self.assertEqual([float(row["threshold_mm"]) for row in rows], [0, 2, 5, 10])
        for row, original in zip(rows, summary["proximity_agreement"]):
            for key in row:
                self.assertAlmostEqual(float(row[key]), float(original[key]))
            n = int(row["n"])
            b = int(row["atlas_negative_xuvessel_positive"])
            c = int(row["atlas_positive_xuvessel_negative"])
            self.assertAlmostEqual(float(row["agreement_rate"]), (n-b-c)/n)
            self.assertAlmostEqual(float(row["atlas_positive_rate"]) - float(row["xuvessel_positive_rate"]), (c-b)/n)
            exact = min(1.0, 2*sum(math.comb(b+c,k) for k in range(min(b,c)+1))/(2**(b+c)))
            self.assertTrue(math.isclose(float(row["exact_mcnemar_p"]), exact, rel_tol=1e-10, abs_tol=0.0))


if __name__ == "__main__":
    unittest.main()
