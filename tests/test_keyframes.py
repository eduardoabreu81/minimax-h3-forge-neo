"""First/last keyframes: the ImageStitch gallery, the last-frame crop and the H3 prompt tokens with images.

The text engine imports Forge Neo's text processing, absent here: the stand-in in forge_stubs records what the engine
hands to the tokenizer, so the token order is checked against ComfyUI's MiniMaxH3Tokenizer without Forge.
"""

import base64
import io
import sys
import types
import unittest
from unittest.mock import patch

import forge_stubs
from PIL import Image

from forge_h3 import keyframes
from forge_h3.contracts import GenerationRequest, H3Error


class Script:
    def __init__(self, title, args_from, args_to):
        self._title, self.args_from, self.args_to = title, args_from, args_to

    def title(self):
        return self._title


def processing(script_args, scripts=None):
    runner = types.SimpleNamespace(alwayson_scripts=scripts if scripts is not None else
                                   [Script("MiniMax H3", 0, 2), Script(keyframes.IMAGE_STITCH, 2, 5)])
    return types.SimpleNamespace(scripts=runner, script_args=script_args)


def png_base64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class GalleryTests(unittest.TestCase):
    def test_reads_the_gallery_only_when_its_accordion_is_on(self):
        red = Image.new("RGB", (40, 20), "red")
        self.assertEqual(keyframes.stitch_gallery(processing(["Video", True, True, [(red, None)], 1024])), [red])
        self.assertEqual(keyframes.stitch_gallery(processing(["Video", True, False, [(red, None)], 1024])), [])
        self.assertEqual(keyframes.stitch_gallery(processing(["Video", True, True, None, 1024])), [])
        self.assertEqual(keyframes.stitch_gallery(processing([], scripts=[])), [])

    def test_api_gallery_arrives_as_base64(self):
        blue = Image.new("RGB", (8, 8), "blue")
        images = keyframes.stitch_gallery(processing(["Video", True, True, [png_base64(blue)], 1024]))
        self.assertEqual(images[0].size, (8, 8))
        self.assertEqual(images[0].convert("RGB").getpixel((0, 0)), (0, 0, 255))

    def test_txt2img_last_frame_is_cover_cropped_to_the_output(self):
        wide = Image.new("RGBA", (400, 100), (0, 255, 0, 128))
        with patch("builtins.print") as printed:
            frame = keyframes.last_frame(processing(["Video", True, True, [(wide, None), (wide, None)], 1024]), 64, 96)
        self.assertEqual((frame.size, frame.mode), ((64, 96), "RGB"))
        self.assertIn("first one", printed.call_args[0][0])
        self.assertIsNone(keyframes.last_frame(processing(["Video", True, False, [], 1024]), 64, 96))

    def test_img2img_last_frame_follows_the_resize_mode(self):
        calls = []

        def resize_image(mode, image, width, height):
            calls.append((mode, image.mode, width, height))
            return image.resize((width, height))

        images = forge_stubs.module("modules.images", resize_image=resize_image)
        wide = Image.new("RGBA", (400, 100), (0, 255, 0, 128))
        with patch.dict(sys.modules, {"modules": forge_stubs.module("modules", images=images), "modules.images": images}):
            for mode in (0, 1, 2):
                p = processing(["Video", True, True, [(wide, None)], 1024])
                p.resize_mode = mode
                self.assertEqual(keyframes.last_frame(p, 64, 96).size, (64, 96))
        self.assertEqual(calls, [(mode, "RGB", 64, 96) for mode in (0, 1, 2)])

    def test_preserve_aspect_ratio_settles_the_size_on_the_grid(self):
        def settle(first_size, width, height, resize_mode=keyframes.PRESERVE_ASPECT):
            p = types.SimpleNamespace(init_images=[Image.new("RGB", first_size)], width=width, height=height,
                                      resize_mode=resize_mode)
            keyframes.settle_preserved_aspect(p)
            return p.width, p.height, p.resize_mode

        fill = keyframes.RESIZE_AND_FILL
        # a 4:3 picture in a 16:9 box: the height stays, the width rounds to 32
        self.assertEqual(settle((1024, 768), 1344, 768), (1024, 768, fill))
        self.assertEqual(settle((1000, 750), 1344, 768), (1024, 768, fill))
        # portrait, a smaller picture grows to the box as Forge does, and a side never ends below H3's minimum
        self.assertEqual(settle((720, 1280), 1344, 768), (448, 768, fill))
        self.assertEqual(settle((100, 50), 640, 640), (640, 320, fill))
        self.assertEqual(settle((1000, 10), 640, 640), (640, 64, fill))
        # the other modes keep the size and the mode they came with
        self.assertEqual(settle((1024, 768), 1344, 768, resize_mode=2), (1344, 768, 2))

    def test_still_image_refuses_keyframes(self):
        with self.assertRaisesRegex(H3Error, "Still image"):
            GenerationRequest(width=64, height=64, output="Still image", first_frame=True)
        request = GenerationRequest(width=64, height=64, frames=22, first_frame=True, last_frame=True)
        self.assertTrue(request.keyframes)
        self.assertFalse(GenerationRequest(width=64, height=64, frames=22).keyframes)


@unittest.skipUnless(forge_stubs.KITCHEN, "needs comfy-kitchen")
class TextEngineTests(unittest.TestCase):
    def setUp(self):
        modules = forge_stubs.text_processing()
        modules["backend"] = forge_stubs.module("backend", args=modules["backend.args"],
                                                text_processing=modules["backend.text_processing"])
        self.enterContext(patch.dict(sys.modules, modules))
        sys.modules.pop("forge_h3.native.text_engine", None)
        self.addCleanup(sys.modules.pop, "forge_h3.native.text_engine", None)
        from forge_h3.native import text_engine
        self.module = text_engine
        self.engine = text_engine.MiniMaxH3TextEngine(text_encoder=None, tokenizer=None)

    def text(self, entries):
        special = (self.module.PAD, self.module.VISION_START, self.module.VISION_END)
        return "".join(chr(t - 1000) for t, _ in entries if isinstance(t, int) and t not in special)

    def test_text_only_is_the_raw_prompt(self):
        (entries,) = self.engine.tokens("a bird")
        self.assertEqual(self.text(entries), "a bird")
        self.assertEqual(self.engine.tokens(""), [[(self.module.PAD, 1.0)]])

    def test_keyframes_come_first_as_numbered_pictures(self):
        first, last = object(), object()
        (entries,) = self.engine.tokens("the bird flies", images=[first, last])
        self.assertEqual(self.text(entries), "<Picture 1>: <Picture 2>: the bird flies")
        images = [e[0] for e in entries if isinstance(e[0], dict)]
        self.assertEqual([i["data"] for i in images], [first, last])
        self.assertEqual({i["type"] for i in images}, {"image"})
        # each image sits between <|vision_start|> and <|vision_end|>
        for i, (token, _) in enumerate(entries):
            if isinstance(token, dict):
                self.assertEqual((entries[i - 1][0], entries[i + 1][0]), (self.module.VISION_START, self.module.VISION_END))
        # with an empty prompt the pictures still stand alone
        (entries,) = self.engine.tokens("", images=[first])
        self.assertEqual(self.text(entries), "<Picture 1>: ")

    def test_reference_audio_labels_follow_the_pictures(self):
        picture = object()
        (entries,) = self.engine.tokens("<Audio 1> sings", images=[picture], audios=2)
        self.assertEqual(self.text(entries), "<Picture 1>: <Audio 1>: <Audio 2>: <Audio 1> sings")
        # audio never enters the vision path: only the picture is a vision block
        self.assertEqual(len([e for e, _ in entries if isinstance(e, dict)]), 1)
        (entries,) = self.engine.tokens("rain", audios=1)
        self.assertEqual(self.text(entries), "<Audio 1>: rain")

    def test_reference_videos_come_in_two_frame_blocks_after_the_pictures(self):
        import torch
        picture = object()
        frames = torch.rand(3, 32, 32, 3)  # 1.5 s sampled at 2 FPS
        videos = [{"frames": frames, "timestamps": [0.0, 0.5, 1.0], "soundtrack": True},
                  {"frames": frames[:2], "timestamps": [0.0, 0.5], "soundtrack": False}]
        (entries,) = self.engine.tokens("go", images=[picture], audios=1, videos=videos)
        self.assertEqual(self.text(entries), "<Picture 1>: <Audio 1>: <Video 1>: <0.2 seconds><1.0 seconds>"
                                             "<Video 2>: <0.2 seconds><Audio 2>: go")
        blocks = [e for e, _ in entries if isinstance(e, dict)]
        self.assertEqual([b.get("minimax_video_block", False) for b in blocks], [False, True, True, True])
        # an odd frame count repeats the last frame to fill the temporal patch of 2
        self.assertTrue(torch.equal(blocks[2]["data"][1], frames[2]))
        self.assertEqual([tuple(b["data"].shape) for b in blocks[1:]], [(2, 32, 32, 3)] * 3)

    def test_vision_spans_cover_the_flanking_tokens(self):
        self.assertEqual(self.module.vision_spans([(14, 6), (35, 6)]), [(13, 21), (34, 42)])
        self.assertEqual(self.module.vision_spans([(0, 4)]), [(0, 5)])


if __name__ == "__main__":
    unittest.main()
