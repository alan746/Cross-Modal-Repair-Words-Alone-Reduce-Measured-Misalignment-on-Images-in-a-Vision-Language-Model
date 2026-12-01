"""The fingerprint that guards the one full input check must change whenever an input file changes.

    cd pilot_8b && python -m unittest generalization.cloud.tests.test_inputs
"""
import os
from pathlib import Path
import tempfile
import unittest

from generalization.cloud import common


class InputsFingerprintTest(unittest.TestCase):
    def test_changes_when_a_file_is_replaced_added_or_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            data, adapter = Path(temp) / "data", Path(temp) / "adapter.bin"
            (data / "images").mkdir(parents=True)
            (data / "images" / "a.jpg").write_bytes(b"first image")
            (data / "rows.jsonl").write_text("{}\n")
            adapter.write_bytes(b"weights")
            inputs = [data, adapter]
            before = common.inputs_fingerprint(inputs)
            self.assertEqual(before, common.inputs_fingerprint(list(reversed(inputs))))

            # A replacement of the same size, written later, is still a change.
            image = data / "images" / "a.jpg"
            later = image.stat().st_mtime + 60
            image.write_bytes(b"other image")
            os.utime(image, (later, later))
            replaced = common.inputs_fingerprint(inputs)
            self.assertNotEqual(before, replaced)

            (data / "images" / "b.jpg").write_bytes(b"new")
            added = common.inputs_fingerprint(inputs)
            self.assertNotEqual(replaced, added)

            (data / "rows.jsonl").unlink()
            self.assertNotEqual(added, common.inputs_fingerprint(inputs))


if __name__ == "__main__":
    unittest.main()
