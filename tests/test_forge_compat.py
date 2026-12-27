"""Forge Neo before and after its Qwen-Image 2.1 update: the Qwen3-VL vision settings and the set_shift call; and the
installed comfy-kitchen's version, with the folders an interrupted pip upgrade leaves (#19)."""

import contextlib
import importlib
import io
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import forge_stubs

from forge_h3.native import compat

try:
    import torch
except ImportError:
    torch = None


@dataclass
class _Config:
    hidden_size: int = 8


@unittest.skipIf(torch is None, "needs torch")
@unittest.skipUnless(forge_stubs.KITCHEN, "needs comfy-kitchen")
class VisionSettingsTests(unittest.TestCase):
    def setUp(self):
        llama = forge_stubs.module("backend.nn.llm.llama", Llama2_=object, Qwen3VL=torch.nn.Module,
                                   Qwen3VL_4BConfig=_Config, attention_function=None)
        self.qwen35 = forge_stubs.module("backend.nn.llm.qwen35", QWEN3VL_VISION={}, Qwen3VLVisionModel=object)
        llm = forge_stubs.module("backend.nn.llm", llama=llama, qwen35=self.qwen35)
        modules = {"backend": forge_stubs.module("backend"), "backend.nn": forge_stubs.module("backend.nn", llm=llm),
                   "backend.nn.llm": llm, "backend.nn.llm.llama": llama, "backend.nn.llm.qwen35": self.qwen35}
        self.enterContext(patch.dict(sys.modules, modules))
        sys.modules.pop("forge_h3.native.text_encoder", None)
        self.addCleanup(sys.modules.pop, "forge_h3.native.text_encoder", None)
        # import_module: the package may keep an earlier test's module as an attribute
        self.module = importlib.import_module("forge_h3.native.text_encoder")

    def test_vision_settings_read_both_forge_layouts(self):
        # up to d70373e: one dict
        self.qwen35.QWEN3VL_VISION = dict(num_heads=16, patch_size=16, hidden_size=1024, depth=24)
        self.assertEqual(self.module.vision_defaults(), self.qwen35.QWEN3VL_VISION)
        # since the Qwen-Image 2.1 update: a shared part plus one dict per model, the 8B closest to the 32B tower
        self.qwen35.QWEN3VL_VISION_COMMON = dict(num_heads=16, patch_size=16)
        self.qwen35.QWEN3VL_VISION = {"qwen3vl_4b": dict(hidden_size=1024, depth=24), "qwen3vl_8b": dict(hidden_size=1152, depth=27)}
        self.assertEqual(self.module.vision_defaults(), dict(num_heads=16, patch_size=16, hidden_size=1152, depth=27))


class KitchenVersionTests(unittest.TestCase):
    def check(self, *versions):
        """compat.check with these dist-info folders in this order on the path, None for one without METADATA: what it
        reports about comfy-kitchen and what it prints."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folders = []
        for i, version in enumerate(versions):
            info = root / str(i) / f"comfy_kitchen-{version or '0.2.43'}.dist-info"
            info.mkdir(parents=True)
            if version:
                (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: comfy-kitchen\nVersion: {version}\n")
            folders.append(str(info.parent))
        # without the site-packages, where a real comfy-kitchen may be installed
        path = folders + [p for p in sys.path if Path(p).name not in ("site-packages", "dist-packages")]
        output = io.StringIO()
        with patch.object(sys, "path", path), contextlib.redirect_stdout(output):
            problems = compat.check()
        return [p for p in problems if p.startswith("comfy-kitchen")], output.getvalue()

    def test_version_against_the_minimum(self):
        self.assertEqual(self.check("0.2.45"), ([], ""))
        self.assertEqual(self.check("0.2.36"), (["comfy-kitchen 0.2.36 is older than 0.2.37"], ""))
        self.assertEqual(self.check(), (["comfy-kitchen is not installed"], ""))

    def test_a_leftover_without_metadata_does_not_hide_the_installed_version(self):
        self.assertEqual(self.check(None, "0.2.45"), ([], ""))
        self.assertEqual(self.check(None, "0.2.36"), (["comfy-kitchen 0.2.36 is older than 0.2.37"], ""))

    def test_an_unreadable_version_is_said_and_does_not_stop_the_extension(self):
        problems, output = self.check(None)
        self.assertEqual(problems, [])
        self.assertIn("version could not be read", output)


if __name__ == "__main__":
    unittest.main()
