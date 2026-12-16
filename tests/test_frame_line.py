"""MiniMax's instruction line for a first and last frame, the mode at the top of the panel, and the panel's Last frame
through the generation flow."""

import unittest
from unittest.mock import patch

import test_flow
from PIL import Image
from test_flow import FRAMES, HEIGHT, WIDTH, Img2Img, Txt2Img, torch
from test_keyframes import png_base64

from forge_h3 import frame_line, integration, keyframes
from forge_h3.contracts import H3Error
from forge_h3.ui_state import mode_text


class LineTests(unittest.TestCase):
    def test_the_guides_own_examples(self):
        # VIDEO_PROMPT_WRITING_GUIDE_base_en.md: 8.00 and 6.00 seconds, one shot
        self.assertEqual(frame_line.line("[Shot 1] a street", True, True, 192),
                         "How the reference pictures align with the target video \u2014 Picture 1 (from Shot 1) aligns with "
                         "the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the 8.00-second "
                         "mark of the target video.")
        self.assertEqual(frame_line.line("a street", False, True, 144),
                         "How the reference pictures align with the target video \u2014 <Picture 1> (from [Shot 1]) aligns "
                         "with the 6.00-second mark of the target video.")
        self.assertEqual(frame_line.line("a street", True, False, 124),
                         "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is "
                         "fully referenced.")

    def test_the_last_shot_and_the_length(self):
        prompt = "[Shot 1] a door. [Shot 2] At 00:02.000, a hall. [Shot 3] At 00:04.000, the garden."
        self.assertIn("(from [Shot 3]) aligns with the 5.17-second mark", frame_line.line(prompt, False, True, 124))
        self.assertIn("Picture 2 (from Shot 3) aligns with the 5.17-second", frame_line.line(prompt, True, True, 124))

    def test_it_comes_first_then_a_blank_line(self):
        self.assertEqual(frame_line.add(" a bird", True, False, 22), f"{frame_line.FIRST}\n\na bird")
        self.assertEqual(frame_line.add(" a bird", False, False, 22), " a bird")

    def test_a_line_already_written_is_not_repeated(self):
        for first, last in ((True, False), (True, True), (False, True)):
            prompt = frame_line.add("a bird", first, last, 124)
            self.assertNotEqual(prompt, "a bird")
            self.assertEqual(frame_line.add(prompt, first, last, 124), prompt)
            # nor one written by hand for another length, or in other cases and line breaks
            self.assertEqual(frame_line.line(prompt.upper().replace(" TARGET", "\nTARGET"), True, True, 22), "")
        self.assertTrue(frame_line.line("the target video shows a bird", True, False, 22))

    def test_pasting_an_infotext(self):
        self.assertTrue(frame_line.pasted({frame_line.INFOTEXT: "on", "H3 First frame": "True"}))
        self.assertIs(frame_line.pasted({frame_line.INFOTEXT: "off", "H3 First frame": "True"}), False)
        # made before the box existed: the same seed must give the same clip
        self.assertIs(frame_line.pasted({"H3 Last frame": "True"}), False)
        self.assertIsNone(frame_line.pasted({"H3 Frames": "124"}))


class ModeTests(unittest.TestCase):
    def test_frames(self):
        self.assertEqual(mode_text("Video", 124, True, last_frame=True), "First and last frame, 5.17 s")
        self.assertEqual(mode_text("Video", 124, True, pictures=1), "First and last frame, 5.17 s")
        self.assertEqual(mode_text("Video", 192, True), "First frame, 8.00 s")
        self.assertEqual(mode_text("Video", 192, False, last_frame=True), "Last frame, 8.00 s")
        self.assertEqual(mode_text("Video", 192, False), "Text to video, 8.00 s")

    def test_references_guides_and_controls(self):
        self.assertEqual(mode_text("Video", 124, False, "ref2va", pictures=3, media=1),
                         "References (3 pictures, 1 video or audio file), 5.17 s")
        self.assertEqual(mode_text("Video", 124, True, "ref2va"), "References (1 picture), 5.17 s")
        # a Ref2VA checkpoint takes no last frame
        self.assertEqual(mode_text("Video", 124, False, "ref2va", last_frame=True), "Text to video, no references, 5.17 s")
        self.assertEqual(mode_text("Video", 124, False, guide=True, control=True), "Text to video + guide + motion control, 5.17 s")
        self.assertEqual(mode_text("Video", 124, False, control=True, inpaint=True), "Text to video + inpainting, 5.17 s")

    def test_stills_have_no_length(self):
        self.assertEqual(mode_text("Still image", 124, False), "Still image from text")
        self.assertEqual(mode_text("Still image", 124, True, pictures=1), "Still image edited from 2 pictures")


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class LastFrameFlowTests(unittest.TestCase):
    setUp, make_engine = test_flow.FlowTests.setUp, test_flow.FlowTests.make_engine
    use_ref2va = test_flow.FlowTests.use_ref2va

    def generate(self, p, last_frame=None, instruction=True, output="Video"):
        """The script's arguments as the panel sends them, up to the first sampling; returns the prompt the text
        encoder got."""
        args = [output, True, 3.0] + [None] * 22 + [False, 33.0, 100.0, last_frame, instruction]
        with patch("builtins.print") as printed:
            integration.before_process(p, *args[:3], **integration.panel_media(args[3:]), **integration.panel_frames(args))
            p.sd_model = self.engine
            integration.process(p, *args[integration.PANEL_BLANK])
            if isinstance(p, Img2Img):
                p.init_latent = self.engine.encode_first_stage(torch.zeros(1, 3, p.height, p.width))
            seen = []
            engine = self.engine.text_processing_engine_h3
            with patch.object(type(engine), "__call__", lambda this, texts, *a, **k: seen.extend(texts) or
                              [torch.randn(7, 48) for _ in texts]):
                self.engine.get_learned_conditioning([p.prompt])
                negative = type("Conditioning", (list,), {"is_negative_prompt": True})(["blurry"])
                self.engine.get_learned_conditioning(negative)
            integration.before_sampling(p, torch.zeros(1, 4, HEIGHT // 8, WIDTH // 8))
        self.printed = "\n".join(str(call.args[0]) for call in printed.call_args_list)
        self.assertEqual(seen[1], "blurry")
        return seen[0]

    def color(self, p):
        return p.h3_last_frame.getpixel((0, 0))

    def test_the_panels_last_frame_alone(self):
        p = Txt2Img()
        text = self.generate(p, Image.new("RGB", (300, 100), "blue"))
        self.assertEqual(p.h3_last_frame.size, (WIDTH, HEIGHT))
        self.assertEqual([kf["resolved_frame_index"] for kf in self.engine.generation.keyframes], [FRAMES - 1])
        self.assertEqual(text, frame_line.LAST.format(shot=1, seconds=FRAMES / 24) + "\n\na bird takes off")
        # the prompt itself, and so the infotext, stay as written
        self.assertEqual(p.prompt, "a bird takes off")
        self.assertEqual(p.extra_generation_params[frame_line.INFOTEXT], "on")

    def test_it_wins_over_the_gallery_and_the_gallery_still_works(self):
        p = Img2Img(gallery=Image.new("RGB", (64, 64), "green"))
        text = self.generate(p, Image.new("RGB", (64, 64), "blue"))
        self.assertEqual(self.color(p), (0, 0, 255))
        self.assertIn("the panel's Last frame is used", self.printed)
        self.assertEqual(len(self.engine.generation.keyframes), 2)
        self.assertTrue(text.startswith("How the reference pictures align with the target video \u2014 Picture 1 (from"))
        p = Img2Img(gallery=Image.new("RGB", (64, 64), "green"))
        self.generate(p)
        self.assertEqual(self.color(p), (0, 128, 0))

    def test_the_box_off_and_an_api_request_send_the_prompt_as_written(self):
        p = Img2Img()
        self.assertEqual(self.generate(p, instruction=False), "a bird takes off")
        self.assertEqual(p.extra_generation_params[frame_line.INFOTEXT], "off")
        p = Img2Img()
        p.is_api = True
        self.assertEqual(self.generate(p), "a bird takes off")
        # the next request without pictures says nothing about it
        p = Txt2Img()
        self.assertEqual(self.generate(p), "a bird takes off")
        self.assertNotIn(frame_line.INFOTEXT, p.extra_generation_params)

    def test_an_api_call_with_the_old_arguments(self):
        self.assertEqual(integration.panel_frames(("Video", True, 3.0)), {"last_frame": None, "frame_instruction": False})
        p = Txt2Img(gallery=Image.new("RGB", (64, 64), "green"))
        integration.script_before_process(p, "Video", True, 3.0)
        self.assertTrue(p.h3_request.last_frame)
        self.assertFalse(p.h3_frame_instruction)

    def test_the_last_frame_of_an_api_call(self):
        picture = Image.new("RGB", (8, 8), "blue")
        path = self.root / "last.png"
        picture.save(path)
        for value in (png_base64(picture), str(path)):
            self.assertEqual(keyframes.panel_picture(value).convert("RGB").getpixel((0, 0)), (0, 0, 255))
        with self.assertRaisesRegex(H3Error, "Last frame is not a picture"):
            keyframes.panel_picture("bm90IGEgcGljdHVyZQ==")

    def test_a_picture_left_in_the_hidden_field_does_not_stop_other_modes(self):
        picture = Image.new("RGB", (64, 64), "blue")
        p = Txt2Img()
        self.assertEqual(self.generate(p, picture, output="Still image"), "a bird takes off")
        self.assertIn("runs without it", self.printed)
        self.use_ref2va()
        p = Txt2Img(references=[Image.new("RGB", (64, 64), "green")])
        self.assertEqual(self.generate(p, picture), "a bird takes off")
        self.assertIsNone(p.h3_last_frame)
        self.assertEqual(p.h3_request.references, 1)


if __name__ == "__main__":
    unittest.main()
