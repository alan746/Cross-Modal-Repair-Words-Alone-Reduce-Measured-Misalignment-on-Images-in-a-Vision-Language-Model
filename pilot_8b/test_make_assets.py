"""The paper's table script must have a label for every category the control analysis can return."""
import importlib.util
from pathlib import Path
import unittest

from stats import analyze_controls

spec = importlib.util.spec_from_file_location(
    "make_assets", Path(__file__).resolve().parents[1] / "paper" / "make_assets.py")
make_assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_assets)


class CategoryLabelsTest(unittest.TestCase):
    def test_every_control_category_has_a_table_label(self):
        self.assertEqual(set(make_assets.CATEGORY), set(analyze_controls.READINGS))


if __name__ == "__main__":
    unittest.main()
