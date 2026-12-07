"""Where the H3 video goes and what it is called: Forge Neo's own video folder and image naming rules (#14)."""

import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_stubs

from forge_h3 import integration


class FilenameGenerator:
    """modules.images.FilenameGenerator, for the few patterns these tests use."""

    def __init__(self, p, seed, prompt, image, zip=False, basename=""):
        self.seed, self.prompt = seed, prompt

    def apply(self, text):
        values = {"seed": self.seed, "date": "2026-12-06", "prompt_spaces": self.prompt,
                  "prompt_words": " ".join(self.prompt.split()[:3])}
        return re.sub(r"\[(\w+)\]", lambda m: str(values.get(m.group(1), m.group(0))), text)


def get_next_sequence_number(path, basename):
    # modules.images: the highest leading number among the folder's files, plus one
    result = -1
    for name in os.listdir(path):
        try:
            result = max(int(os.path.splitext(name)[0].split("-")[0]), result)
        except ValueError:
            pass
    return result + 1


class P:
    prompt = "a bird takes off"
    prompts = ["a bird takes off"]

    def __init__(self, **override):
        self.override_settings = override


class VideoTargetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.opts = types.SimpleNamespace(outdir_samples="", outdir_videos=str(self.root / "videos"), save_to_dirs=False,
                                          directories_filename_pattern="[date]", samples_filename_pattern="",
                                          save_images_add_number=True)
        images = forge_stubs.module("modules.images", FilenameGenerator=FilenameGenerator,
                                    get_next_sequence_number=get_next_sequence_number)
        shared = forge_stubs.module("modules.shared", opts=self.opts)
        modules = forge_stubs.module("modules", images=images, shared=shared)
        self.enterContext(patch.dict(sys.modules, {"modules": modules, "modules.images": images,
                                                   "modules.shared": shared}))

    def test_videos_folder_with_a_counter_that_keeps_counting(self):
        first = integration.video_target(P(), 123)
        self.assertEqual(first, (self.root / "videos" / "00000-123-a bird takes off.mp4").resolve())
        first.write_bytes(b"")
        first.with_suffix(".json").write_text("{}")
        Path(str(first).replace(".mp4", "-upscaled.mp4")).write_bytes(b"")
        self.assertEqual(integration.video_target(P(), 7).name, "00001-7-a bird takes off.mp4")

    def test_image_subfolders_and_pattern(self):
        self.opts.save_to_dirs = True
        target = integration.video_target(P(), 42)
        self.assertEqual(target, (self.root / "videos" / "2026-12-06" / "00000-42.mp4").resolve())
        self.opts.samples_filename_pattern = "[seed]-[prompt_words]"
        self.assertEqual(integration.video_target(P(), 42).name, "00000-42-a bird takes.mp4")
        # a pattern given with the request wins, as for images
        self.assertEqual(integration.video_target(P(samples_filename_pattern="h3-[seed]"), 42).name, "00000-h3-42.mp4")

    def test_single_output_directory_wins(self):
        self.opts.outdir_samples = str(self.root / "all")
        self.assertEqual(integration.video_target(P(), 1).parent, (self.root / "all").resolve())

    def test_without_the_counter_a_repeated_name_gets_a_suffix(self):
        self.opts.save_images_add_number = False
        self.opts.samples_filename_pattern = "[seed]"
        first = integration.video_target(P(), 5)
        self.assertEqual(first.name, "5.mp4")
        first.write_bytes(b"")
        self.assertEqual(integration.video_target(P(), 5).name, "5-1.mp4")


class RefinerTests(unittest.TestCase):
    def test_h3_drops_a_refiner_left_on(self):
        p = types.SimpleNamespace(refiner_checkpoint="wan2.2_low_noise.safetensors", refiner_switch_at=0.875)
        with patch("builtins.print") as printed:
            integration._drop_refiner(p)
        self.assertIsNone(p.refiner_checkpoint)
        self.assertIsNone(p.refiner_switch_at)
        printed.assert_called_once()

    def test_no_refiner_stays_quiet(self):
        p = types.SimpleNamespace(refiner_checkpoint="None", refiner_switch_at=None)
        with patch("builtins.print") as printed:
            integration._drop_refiner(p)
        printed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
