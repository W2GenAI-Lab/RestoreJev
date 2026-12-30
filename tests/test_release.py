"""Offline checks for package metadata, tool mappings and file verification."""
from pathlib import Path
import re
import tempfile
import unittest

from restorejev.actions import ACTION_SPACE_24, POOL_23, TOOL_DESC, TOOL_GROUP
from restorejev.harness import CPU
from scripts.verify_release import CONFIGS, manifest, sha256, verify


class ReleaseTests(unittest.TestCase):
    def test_toolbox(self):
        # Parse only the quoted fields in the shipped manifest, without PyYAML on CPU.
        text = (CONFIGS / "toolbox_23.yaml").read_text()
        ids = re.findall(r"^    - id: (\w+)$", text, re.M)
        labels = re.findall(r'^      option_text: "(.+)"$', text, re.M)
        self.assertCountEqual(ids, POOL_23)
        self.assertEqual(len(set(ACTION_SPACE_24)), 24)
        self.assertEqual(len(set(TOOL_GROUP.values()) - {"stop"}), 8)
        for tool, label in zip(ids, labels, strict=True):
            self.assertEqual(label, TOOL_DESC[tool])
        paths = re.findall(r'^      (?:checkpoint|auxiliary): "(?!classical)(.+)"$', text, re.M)
        self.assertEqual(len(paths), len(POOL_23) - len(CPU) + 2)
        self.assertCountEqual(paths, manifest(CONFIGS / "toolbox.sha256").keys())
        self.assertCountEqual(manifest(CONFIGS / "adapter.sha256").keys(),
                              ["adapter_config.json", "adapter_model.safetensors", "scoring_head.json"])

    def test_missing_or_changed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            asset = folder / "fixture"
            asset.write_bytes(b"abc")
            checksums = {"fixture": sha256(asset)}
            self.assertEqual(verify(folder, checksums), [])
            asset.write_bytes(b"abd")
            self.assertEqual(verify(folder, checksums), ["SHA-256 mismatch: fixture"])
            asset.unlink()
            self.assertEqual(verify(folder, checksums), ["Missing file: fixture"])

    def test_invalid_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.sha256"
            for name in ["../unrelated", "/absolute", ""]:
                path.write_text("a" * 64 + "  " + name + "\n")
                self.assertRaises(ValueError, manifest, path)
