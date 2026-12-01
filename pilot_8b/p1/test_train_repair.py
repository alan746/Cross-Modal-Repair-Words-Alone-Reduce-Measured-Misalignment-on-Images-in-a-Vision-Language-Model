import json
from pathlib import Path
import tempfile
import unittest

from unittest.mock import patch

import run_pilot_repair
from train_repair import materialize, registered_adapter, verify_m1, verify_pilot_dataset


class AdapterRegistry(unittest.TestCase):
    def test_e0_keeps_the_frozen_release_digests(self):
        self.assertEqual(registered_adapter("E0"), {
            "adapter_config.json": "3de30860dd78ed3d87990179258330c8bd48b3325069a861a3b516b3212d9059",
            "adapter_model.safetensors": "8e033ba77125a6f2c6c54bd7b38ac9ef3596c54b8565db10c9c5eefcdabbaa14",
        })

    def test_unregistered_or_wrong_adapter_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            adapter = Path(folder)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (adapter / name).write_text("not the release")
            with self.assertRaisesRegex(ValueError, "not registered"):
                verify_m1(adapter, "A9")
            with self.assertRaisesRegex(ValueError, "registered E0 adapter"):
                verify_m1(adapter)
            with self.assertRaisesRegex(ValueError, "registered A1 adapter"):
                verify_m1(adapter, "A1")


class M0Stamp(unittest.TestCase):
    def test_hashes_once_then_only_when_a_file_changes(self):
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "w.safetensors").write_text("weights")
            files = [("w.safetensors", "7", hashlib.sha256(b"weights").hexdigest())]
            with patch.object(run_pilot_repair.trainer, "sha256_file", wraps=run_pilot_repair.trainer.sha256_file) as h:
                run_pilot_repair.verify_m0_files(base, files)
                run_pilot_repair.verify_m0_files(base, files)
                self.assertEqual(h.call_count, 1)  # second launch trusts the stamp
                (base / "w.safetensors").write_text("weightz")  # same size, new content and mtime
                with self.assertRaisesRegex(ValueError, "differs"):
                    run_pilot_repair.verify_m0_files(base, files)


class ExportFile(unittest.TestCase):
    def test_copies_where_hard_links_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "source", Path(folder) / "target"
            source.write_text("weights")
            with patch.object(run_pilot_repair.os, "link", side_effect=PermissionError("no links here")):
                run_pilot_repair.export_file(source, target)
            self.assertEqual(target.read_text(), "weights")
            self.assertFalse(target.samefile(source))
            run_pilot_repair.export_file(source, target)  # a verified copy is accepted again
            target.write_text("changed")
            with self.assertRaisesRegex(ValueError, "differs"):
                run_pilot_repair.export_file(source, target)


class InputChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.row = {"messages": [{"role": "user", "content": "Question"},
                                 {"role": "assistant", "content": "Answer"}]}

    def prepare(self, rows, limit=0):
        source = self.root / "source.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return materialize(source, self.root, limit, self.root)

    def test_late_missing_image(self):
        image = dict(self.row, images=["__DATA_ROOT__/absent.png"],
                     messages=[{"role":"user","content":"<image>Question"}, self.row["messages"][1]])
        with self.assertRaises(FileNotFoundError):
            self.prepare([self.row] * 50 + [image])
        self.assertFalse((self.root / "dataset.jsonl").exists())

    def test_short_or_unpaired(self):
        with self.assertRaises(ValueError):
            self.prepare([self.row], 2)
        with self.assertRaises(ValueError):
            self.prepare([dict(self.row, images=["extra.png"])])

    def test_changed_pilot_source(self):
        path = self.root / "train/D-mix/r_mix.jsonl"
        path.parent.mkdir(parents=True)
        (self.root / "build").mkdir()
        (self.root / "build/pilot_materials_sha256.json").write_text(
            json.dumps({"train/D-mix/r_mix.jsonl": "0"*64}))
        path.write_text(json.dumps(self.row))
        with self.assertRaises(ValueError):
            verify_pilot_dataset(path)
