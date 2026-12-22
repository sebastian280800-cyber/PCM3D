import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pcm3d import ROOT
from pcm3d.audit import audit, check_holm, check_symmetry, restore, rows, verify_files


class AuditTests(unittest.TestCase):
    def test_snapshot(self):
        v = audit()
        self.assertEqual(v["rows"], 2682)
        self.assertEqual(v["successful_rays"], 9789)
        self.assertEqual(v["holm_values"], 2206)
        self.assertEqual(v["families"], 16)
        self.assertEqual(v["zero_shift_comparisons"], 12)
        self.assertEqual(v["guarded_copies"], 12)

    def test_tampered_table(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            for folder in ["provenance", "scripts", "notebooks", "results"]:
                shutil.copytree(ROOT / folder, root / folder)
            with (root / "results/arterial_symmetry.csv").open("ab") as f:
                f.write(b"extra")
            with self.assertRaisesRegex(ValueError, "Changed file"):
                verify_files(root)

    def test_missing_table(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(ROOT / "provenance", root / "provenance")
            with self.assertRaisesRegex(ValueError, "inventory"):
                verify_files(root)

    def test_holm_running_max_and_cap(self):
        sample = [
            {"group": "a", "p": p, "p_holm": q}
            for p, q in [(0.8, 1), (0.012, 0.04), (0.01, 0.04), (0.7, 1)]
        ]
        self.assertEqual(check_holm(sample, ["group"]), 1)
        sample[1]["p_holm"] = 0.036
        with self.assertRaisesRegex(ValueError, "Holm"):
            check_holm(sample, ["group"])

    def test_tiny_p_not_rounded_to_zero(self):
        with self.assertRaises(ValueError):
            check_holm([{"g": "a", "p": 1e-25, "p_holm": 1e-24}], ["g"])

    def test_direction_of_symmetry_contrast(self):
        effects = rows("registration_symmetry_effect")
        effects[0]["dice_change"] = -float(effects[0]["dice_change"])
        with self.assertRaisesRegex(ValueError, "Dice change"):
            check_symmetry(rows("arterial_symmetry"), effects)

    def test_no_target_in_project(self):
        with self.assertRaisesRegex(ValueError, "version control"):
            restore("invalid", ROOT / "private" / "restore")

    def test_wrong_archive(self):
        with TemporaryDirectory() as td:
            path = Path(td)
            wrong = path / "unrelated.zip"
            wrong.write_bytes(b"incorrect")
            with self.assertRaisesRegex(ValueError, "Wrong input"):
                restore(wrong, path / "restore")
            self.assertFalse((path / "restore").exists())

    def test_no_outputs_in_notebooks(self):
        for nb in [
            ROOT / "PCM3D.ipynb",
            *ROOT.glob("notebooks/*.ipynb"),
            *ROOT.glob("demo/*.ipynb"),
        ]:
            if nb.is_file():
                for c in json.loads(nb.read_text())["cells"]:
                    self.assertFalse(c.get("outputs"))
