"""Better sound: the small size and the schedule of the_frizzy1's sound pass, the Euler steps on the audio's own sigma,
when the panel's box applies, and the pass on Forge Neo with the DiT before the LoRAs, the clip held still and the prompt
of the generation."""

import sys
import types
import unittest
from unittest.mock import patch

try:
    import comfy_kitchen  # noqa: F401
    import torch
except ImportError:
    torch = None

# the workflow's own sound pass: BasicScheduler simple, 12 steps, denoise 0.9 on shift 12, and the audio at shift 3
VIDEO = (0.9932, 0.9852, 0.9757, 0.9644, 0.9506, 0.9335, 0.9115, 0.8825, 0.8423, 0.7828, 0.686, 0.5003, 0.0)
AUDIO = (0.9733, 0.9432, 0.9094, 0.8713, 0.828, 0.7782, 0.7204, 0.6525, 0.5718, 0.474, 0.3532, 0.2002, 0.0)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class PassTests(unittest.TestCase):
    def test_the_clip_is_shrunk_to_about_57600_pixels(self):
        from forge_h3.native import better_sound
        self.assertEqual(better_sound.small_size(1280, 736), (320, 192))
        self.assertEqual(better_sound.small_size(864, 480), (320, 192))
        self.assertEqual(better_sound.small_size(736, 1280), (192, 320))
        self.assertEqual(better_sound.small_size(192, 192), (192, 192))  # 256 would be above the clip

    def test_the_schedule_is_the_workflows(self):
        from forge_h3.native import better_sound
        video = better_sound.video_sigmas()
        self.assertEqual(len(video), better_sound.STEPS + 1)
        for got, want in zip(video, VIDEO):
            self.assertAlmostEqual(got, want, places=3)
        for got, want in zip(better_sound.audio_sigmas(video), AUDIO):
            self.assertAlmostEqual(got, want, places=3)

    def test_euler_on_the_audio_sigma_lands_on_what_the_model_points_at(self):
        from forge_h3.native import better_sound
        from forge_h3.native.layout import time_shift_sigma
        target, first, noise = torch.randn(1, 32, 2, 10), torch.randn(1, 32, 2, 10), torch.randn(1, 32, 2, 10)
        video = torch.zeros(1)

        def model(held, x, sigma):
            self.assertIs(held, video)
            return (x - target) / float(time_shift_sigma(sigma, 12.0, 3.0))  # the flow velocity towards target
        out = better_sound.redo(model, video, first, noise, better_sound.video_sigmas())
        self.assertTrue(torch.allclose(out, target, atol=1e-5))
        stopped = better_sound.redo(model, video, first, noise, better_sound.video_sigmas(), stop=lambda: True)
        self.assertIs(stopped, first)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class SetupTests(unittest.TestCase):
    def run_setup(self, box=True, loras=True, **changes):
        from forge_h3 import integration
        request = types.SimpleNamespace(variant="h3", frames=121, include_audio=True)
        for key in ("variant", "frames", "include_audio"):
            if key in changes:
                setattr(request, key, changes.pop(key))
        unet = types.SimpleNamespace(patches={"w": [1]} if loras else {}, weight_wrapper_patches={})
        engine = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet), better_sound=None)
        p = types.SimpleNamespace(sd_model=engine, h3_better_sound=box, h3_soundtrack=None, h3_fast=False,
                                  extra_generation_params={})
        for key, value in changes.items():
            setattr(p, key, value)
        with patch("builtins.print") as printed:
            integration._use_better_sound(p, request)
        return engine.better_sound, p.extra_generation_params, printed

    def test_it_runs_with_a_lora_on_a_video_with_its_own_audio(self):
        on, params, _ = self.run_setup()
        self.assertTrue(on)
        self.assertEqual(params, {"H3 Better sound": "on"})

    def test_it_stays_off_where_there_is_nothing_to_redo(self):
        cases = ({"box": False}, {"frames": 1}, {"variant": "h3-image"}, {"include_audio": False},
                 {"h3_soundtrack": object()}, {"h3_fast": True}, {"loras": False})
        for case in cases:
            with self.subTest(case):
                on, params, printed = self.run_setup(**dict(case))
                self.assertFalse(on)
                self.assertEqual(params, {})
                if case != {"box": False}:
                    self.assertIn("Better sound is not used", printed.call_args[0][0])

    def test_the_box_is_the_scripts_last_argument(self):
        from forge_h3 import integration
        values = [None] * integration.PANEL_BETTER_SOUND
        self.assertFalse(integration.panel_better_sound(values))
        self.assertTrue(integration.panel_better_sound(values + [True]))


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class EngineTests(unittest.TestCase):
    def test_the_pass_holds_the_shrunk_clip_and_uses_the_dit_before_the_loras(self):
        from forge_h3.native import better_sound
        calls, loaded, encoded = [], [], []

        class DiT:
            def condition_payload(self, text_len, shapes, keyframes, refs, spans, seed, audio_scale):
                calls.append(("payload", text_len, shapes, keyframes, refs, spans, audio_scale))
                return {"audio_scale": audio_scale}

            def forward_streams(self, x, timestep, context, options, minimax_payload=None, denoise_mask=None):
                calls.append(("step", float(timestep[0]), options, denoise_mask, context.shape))
                return [torch.zeros_like(x[0]), torch.zeros_like(x[1])]

        original = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=DiT(), computation_dtype=torch.float32,
                                                                     memory_required=lambda shape: 7))
        guide = {"resolved_frame_index": 10, "latent": torch.zeros(1), "audio_latent": torch.ones(1, 32, 2, 3)}
        generation = types.SimpleNamespace(seed=5, refs=["a reference"], vision_spans=[(1, 3)],
                                           keyframes=[{"resolved_frame_index": 0, "latent": torch.zeros(1)}, guide])

        def encode_video(frames):
            encoded.append(tuple(frames.shape))
            return torch.zeros(1, 24, 2, frames.shape[1] // 16, frames.shape[2] // 16)

        engine = types.SimpleNamespace(
            generation=generation, positive_states=torch.ones(9, 16), forge_objects_original=types.SimpleNamespace(unet=original),
            first_frame=torch.rand(1, 736, 1280, 3), last_frame=None, _encode_video=encode_video,
            _encode_images=lambda images: [torch.full((1, 24, 1, 12, 20), float(len(images)))])
        memory = types.SimpleNamespace(load_models_gpu=lambda models, memory_required=0: loaded.append((models, memory_required)),
                                       get_torch_device=lambda: torch.device("cpu"))
        audio = torch.randn(1, 32, 2, 8)
        with patch.dict(sys.modules, {"backend": types.SimpleNamespace(memory_management=memory),
                                      "backend.memory_management": memory}), patch("builtins.print"):
            out = better_sound.redo_with_engine(engine, torch.rand(3, 5, 736, 1280), audio)
        self.assertEqual(encoded, [(5, 192, 320, 3)])                 # the clip at 320x192, frames last
        self.assertEqual(loaded, [([original], 7)])                    # the patcher from before the LoRAs
        _, text_len, shapes, keyframes, refs, spans, scale = calls[0]
        self.assertEqual((text_len, refs, spans, scale), (9, ["a reference"], [(1, 3)], 1.0))
        self.assertEqual(shapes.video, (1, 24, 2, 12, 20))
        self.assertEqual([sorted(k) for k in keyframes], [["latent", "resolved_frame_index"],
                                                          ["audio_latent", "resolved_frame_index"]])
        steps = [c for c in calls if c[0] == "step"]
        self.assertEqual(len(steps), better_sound.STEPS)
        self.assertAlmostEqual(steps[0][1], better_sound.video_sigmas()[0] * 1000.0, places=2)
        _, _, options, mask, context_shape = steps[0]
        self.assertEqual((options["minimax_h3_sigma_shift_video"], options["minimax_h3_sigma_shift_audio"]), (12.0, 3.0))
        self.assertEqual(float(mask.abs().sum()), 0.0)
        self.assertEqual(tuple(mask.shape), (1, 1, 2, 12, 20))
        self.assertEqual(context_shape, (1, 9, 16))
        self.assertEqual(out.shape, audio.shape)
        # the model points nowhere: the audio ends where the first pass's was noised to, scaled back by the steps
        self.assertTrue(torch.isfinite(out).all())

    def test_on_the_real_dit_the_held_clip_stays_put_and_steers_the_audio(self):
        from test_native import tiny_dit

        from forge_h3.native import better_sound
        from forge_h3.native.streams import StreamShapes
        model = tiny_dit(17)
        shapes = StreamShapes(video=(1, 24, 2, 6, 10), audio=(1, 32, 2, 9))
        keyframes = [{"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 6, 10)},
                     {"resolved_frame_index": 5, "audio_latent": torch.randn(1, 32, 2, 4)}]  # a guide's audio alone
        refs = [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": torch.randn(1, 24, 1, 4, 4)}]
        context = torch.randn(1, 7, 48)
        payload = model.condition_payload(7, shapes, keyframes, refs, [], 3, 1.0)
        options = {"minimax_h3_sigma_shift_video": 12.0, "minimax_h3_sigma_shift_audio": 3.0}
        mask = torch.zeros(1, 1, 2, 6, 10)
        seen = []

        def step(held, x, sigma):
            out = model.forward_streams([held, x], torch.tensor([sigma * 1000.0]), context, dict(options),
                                        minimax_payload=payload, denoise_mask=mask)
            seen.append(float(out[0].abs().max()))
            return out[1]

        audio, noise = torch.randn(shapes.audio), torch.randn(shapes.audio)
        with torch.inference_mode():
            one = better_sound.redo(step, torch.randn(shapes.video), audio, noise, better_sound.video_sigmas())
            other = better_sound.redo(step, torch.randn(shapes.video), audio, noise, better_sound.video_sigmas())
        self.assertEqual(max(seen), 0.0)  # the held clip has no velocity
        self.assertTrue(torch.isfinite(one).all() and one.shape == audio.shape)
        self.assertFalse(torch.allclose(one, other))  # another clip, another sound

    def test_without_the_prompts_encoding_the_audio_stays(self):
        from forge_h3.native import better_sound
        audio = torch.randn(1, 32, 2, 8)
        engine = types.SimpleNamespace(generation=None, positive_states=None)
        memory = types.SimpleNamespace()
        with patch.dict(sys.modules, {"backend": types.SimpleNamespace(memory_management=memory),
                                      "backend.memory_management": memory}), patch("builtins.print"):
            self.assertIs(better_sound.redo_with_engine(engine, torch.rand(3, 5, 64, 64), audio), audio)


if __name__ == "__main__":
    unittest.main()
