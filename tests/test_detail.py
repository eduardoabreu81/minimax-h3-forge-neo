"""Regenerate 2K Detail through Forge's Hires. fix (detail.py), the 3D latent upscaler (native/latent_upscaler.py), the
Regenerate 2K LoRA on the fused qkv_proj, and MiniMax-H3-Image below 4 MP (Settings > MiniMax H3).

The fixture detail_headers.json.gz holds only tensor names, dtypes, shapes and metadata of LBH-123-AI's 3D latent
upscaler and of DeepBeepMeep's two Open-H3 Regenerate 2K LoRAs (no weights).
"""

import contextlib
import gzip
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_stubs
from test_contracts import checkpoint

try:
    import comfy_kitchen  # noqa: F401
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

from forge_h3 import detail, integration
from forge_h3.contracts import H3, H3_IMAGE, PH3_IMAGE, H3Error, set_pending_error

FIXTURES = Path(__file__).with_name("fixtures")
UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_bf16"
LORA = "open_h3_regenerate_2k_lora"
IC_LORA = "open_h3_regenerate_2k_ic_lora_bf16"


def headers():
    with gzip.open(FIXTURES / "detail_headers.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def header_tensors(compact):
    return {k: tuple(v) for k, v in compact.items() if k != "__metadata__"}


def hires(width=96, height=64, **settings):
    """A txt2img request's Hires. fix fields, as Forge's UI sends them for Regenerate 2K Detail."""
    values = dict(width=width, height=height, enable_hr=True, hr_scale=2.0, hr_resize_x=0, hr_resize_y=0,
                  hr_upscaler="Latent", denoising_strength=0.7, hr_second_pass_steps=0, hr_sampler_name=None,
                  hr_checkpoint_name=None, hr_additional_modules=["Use same choices"], hr_cfg=1.0, sampler_name="Euler")
    values.update(settings)
    return types.SimpleNamespace(**values)


LATENT_MODES = ("Latent", "Latent (nearest)")


class PlanTests(unittest.TestCase):
    def test_the_recipe(self):
        plan = detail.plan(hires(), PH3_IMAGE, LATENT_MODES)
        self.assertEqual((plan.width, plan.height, plan.steps, plan.start), (192, 128, 3, 0.7))
        # Wan2GP's P-H3-Image presets: "; 0.700000, 0.659794, 0.513173"
        self.assertEqual(plan.sigmas, (0.7, 0.659794, 0.513173))
        self.assertIsNone(detail.plan(hires(enable_hr=False), PH3_IMAGE, LATENT_MODES))
        # Resize width and height to exactly twice is the same as Upscale by 2; an API call may leave the upscaler out
        self.assertEqual(detail.plan(hires(hr_resize_x=192, hr_resize_y=128, hr_upscaler=None), H3_IMAGE,
                                     LATENT_MODES).width, 192)
        self.assertEqual(detail.plan(hires(hr_resize_x=192), H3_IMAGE, LATENT_MODES).height, 128)

    def test_hires_fields_that_do_not_fit_are_refused(self):
        cases = ((hires(hr_scale=1.5), PH3_IMAGE, "Upscale by 2"),
                 (hires(hr_resize_x=256, hr_resize_y=256), PH3_IMAGE, "Upscale by 2"),
                 (hires(hr_upscaler="R-ESRGAN 4x+"), PH3_IMAGE, "Upscaler to Latent"),
                 (hires(hr_checkpoint_name="other.safetensors"), H3_IMAGE, "Use same checkpoint"),
                 (hires(hr_additional_modules=[]), H3_IMAGE, "Use same choices"),
                 (hires(denoising_strength=0), PH3_IMAGE, "Denoising strength"),
                 (hires(), H3, "Disable Hires. fix"),
                 (hires(enable_hr=False, txt2img_upscale=True), PH3_IMAGE, "upscale of a finished picture"))
        for p, variant, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(H3Error, message):
                detail.plan(p, variant, LATENT_MODES)
        with self.assertRaisesRegex(H3Error, "old hires fix"):
            detail.plan(hires(), PH3_IMAGE, LATENT_MODES, old_hires=True)

    def test_steps_and_denoising_strength_shape_the_detail_sigmas(self):
        # a lower start keeps faces closer: Wan2GP scales all three by start / 0.7
        self.assertEqual(detail.sigmas(0.5), tuple(s * 0.5 / 0.7 for s in detail.PHASE_2_SIGMAS))
        five = detail.sigmas(0.7, 5)
        self.assertEqual((len(five), five[0], five[-1]), (5, 0.7, 0.513173))
        self.assertTrue(all(a > b for a, b in zip(five, five[1:])))
        self.assertEqual(detail.sigmas(0.7, 1), (0.7,))
        self.assertEqual(detail.plan(hires(hr_second_pass_steps=5), PH3_IMAGE, LATENT_MODES).steps, 5)

    @unittest.skipIf(torch is None, "needs torch")
    def test_forge_keeps_the_detail_sigmas_at_the_end_of_its_list(self):
        plan = detail.plan(hires(), PH3_IMAGE, LATENT_MODES)
        override = detail.schedule(plan)
        tail = [0.7, 0.659794, 0.513173, 0.0]
        # Forge's img2img asks for int(steps / denoising strength) sigmas and samples from the last steps + 1
        for n in (3, 4, 6, 10):
            sigmas = override(n)
            self.assertEqual(len(sigmas), n + 1)
            self.assertEqual(sigmas[-4:].tolist(), list(torch.tensor(tail)))
            self.assertTrue(bool((sigmas[1:] < sigmas[:-1]).all()), n)
            self.assertAlmostEqual(float(sigmas[0]), 0.7 if n == 3 else 1.0, places=6)

    def test_the_notes_say_what_differs_from_the_recipe(self):
        plan = detail.plan(hires(), H3_IMAGE, LATENT_MODES)
        text = " ".join(detail.notes(hires(hr_sampler_name="DPM++ 2M", hr_cfg=3.0), plan, H3_IMAGE))
        for part in ("experimental", "Euler sampler", "CFG 1", "Faces"):
            self.assertIn(part, text)
        self.assertEqual(len(detail.notes(hires(hr_sampler_name="Euler"), detail.plan(hires(), PH3_IMAGE, LATENT_MODES),
                                          PH3_IMAGE)), 1)


class LoRAFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sources = headers()

    def write(self, folder, name, source):
        folder = self.root / folder
        folder.mkdir(parents=True, exist_ok=True)
        compact = self.sources[source]
        return checkpoint(folder / f"{name}.safetensors", header_tensors(compact), compact.get("__metadata__"))

    def test_found_by_name_or_by_its_tensors_and_not_the_ic_lora(self):
        self.write("Lora", IC_LORA, IC_LORA)
        self.write("Lora", "zz_other", UPSCALER)
        self.assertIsNone(detail.find_lora([str(self.root / "Lora")]))
        renamed = self.write("Lora/h3", "my_detail_lora", LORA)
        self.assertEqual(detail.find_lora([str(self.root / "Lora"), str(self.root / "missing")]), str(renamed))
        named = self.write("extra", LORA, LORA)
        # a file with its own name comes first, from any of Forge's LoRA folders
        self.assertEqual(detail.find_lora([str(self.root / "Lora"), str(self.root / "extra")]), str(named))
        self.assertIn("huggingface.co/DeepBeepMeep/MiniMax-H3", str(detail.missing_lora()))

    @unittest.skipIf(torch is None, "needs torch")
    def test_every_lora_module_lands_on_the_extensions_dit(self):
        from test_h3_image import compact_headers
        dit = compact_headers("h3image_headers.json.gz")["minimax_h3_image_pruned_bf16"]
        lora = {k: torch.empty(v[1], dtype=torch.bfloat16, device="meta")
                for k, v in self.sources[LORA].items() if k != "__metadata__"}
        converted, key_map = detail.convert_lora(lora)
        # 6 modules in each of 50 blocks and 2 token refiner blocks; ff.net.0.proj becomes two row ranges of fc1
        self.assertEqual(len(key_map), 52 * 7)
        rows = {}
        for name, target in key_map.items():
            key, offset = target if isinstance(target, tuple) else (target, None)
            self.assertTrue(key.startswith("diffusion_model."), key)
            shape = dit[key[len("diffusion_model."):]][1]
            up, down = converted[f"{name}.lora_B.weight"], converted[f"{name}.lora_A.weight"]
            self.assertEqual(down.shape[1], shape[1], name)
            if offset is None:
                self.assertEqual(up.shape[0], shape[0], name)
            else:
                self.assertEqual((offset[0], offset[2]), (0, up.shape[0]), name)
                rows.setdefault(key, []).append((offset[1], offset[1] + offset[2]))
        # q, k and v (and the two halves of fc1) cover their fused weight exactly once
        for key, ranges in rows.items():
            ranges.sort()
            self.assertEqual(ranges[0][0], 0, key)
            self.assertEqual(ranges[-1][1], dit[key[len("diffusion_model."):]][1][0], key)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])), key)
        self.assertNotIn("transformer.transformer_blocks.0.ff.net.0.proj.lora_B.weight", converted)

    @unittest.skipIf(torch is None, "needs torch")
    def test_the_fused_layers_get_the_same_change_as_diffusers_separate_ones(self):
        torch.manual_seed(0)
        rank, hidden, inner, ffn = 3, 16, 8, 6
        lora = {}
        for module, (n_out, n_in) in {"attn.to_q": (inner, hidden), "attn.to_k": (inner, hidden),
                                      "attn.to_v": (inner, hidden), "attn.to_out.0": (hidden, inner),
                                      "ff.net.0.proj": (2 * ffn, hidden), "ff.net.2": (hidden, ffn)}.items():
            lora[f"transformer.transformer_blocks.0.{module}.lora_A.weight"] = torch.randn(rank, n_in)
            lora[f"transformer.transformer_blocks.0.{module}.lora_B.weight"] = torch.randn(n_out, rank)

        def delta(module):
            prefix = f"transformer.transformer_blocks.0.{module}"
            return lora[f"{prefix}.lora_B.weight"] @ lora[f"{prefix}.lora_A.weight"]

        converted, key_map = detail.convert_lora(lora)
        merged = {}
        for name, target in key_map.items():
            key, offset = target if isinstance(target, tuple) else (target, None)
            size = {"qkv_proj": 3 * inner, "fc1": 2 * ffn}.get(key.split(".")[-2])
            weight = merged.setdefault(key, torch.zeros(size or 1, hidden) if size else None)
            change = converted[f"{name}.lora_B.weight"] @ converted[f"{name}.lora_A.weight"]
            if offset is None:
                merged[key] = change
            else:
                weight.narrow(0, offset[1], offset[2]).add_(change)
        prefix = "diffusion_model.blocks.0."
        torch.testing.assert_close(merged[prefix + "attn.qkv_proj.weight"],
                                   torch.cat([delta("attn.to_q"), delta("attn.to_k"), delta("attn.to_v")]))
        # diffusers' ff.net.0.proj is (up, gate); the extension's fc1 is (gate, up)
        torch.testing.assert_close(merged[prefix + "mlp.fc1.weight"], torch.cat(delta("ff.net.0.proj").chunk(2)[::-1]))
        torch.testing.assert_close(merged[prefix + "attn.out_proj.weight"], delta("attn.to_out.0"))
        torch.testing.assert_close(merged[prefix + "mlp.fc2.weight"], delta("ff.net.2"))


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class LowRankRangeTests(unittest.TestCase):
    def test_a_lora_on_a_range_of_rows_keeps_the_quantized_matmul(self):
        from test_lora import Adapter, QuantLinear

        from forge_h3.native import lora

        class OnlineLoRAPatch:
            """Forge's OnlineLoRAPatch with an offset: the LoRA merged into a narrowed part of the weight."""

            def __init__(self, adapter, offset):
                self.adapter, self.offset = adapter, offset
                self.patch = [[1.0, adapter, 1.0, offset, None]]

            def __call__(self, weight):
                up, down = self.adapter.weights[:2]
                weight = weight.clone()
                weight.narrow(0, self.offset[1], self.offset[2]).add_(up @ down)
                return weight

        torch.manual_seed(0)
        layer = QuantLinear(16, 24)
        layer.weight_function = [OnlineLoRAPatch(Adapter(torch.randn(8, 4), torch.randn(4, 16)), (0, 8, 8)),
                                 OnlineLoRAPatch(Adapter(torch.randn(8, 4), torch.randn(4, 16)), (0, 16, 8))]
        x = torch.randn(5, 16)
        expected = layer(x)
        model = torch.nn.Sequential(layer)
        with lora.low_rank(model) as swapped:
            out = layer(x)
        self.assertEqual((swapped, layer.int8_calls), (1, 1))
        torch.testing.assert_close(out, expected)
        # an offset on another dimension stays on Forge's own path
        layer.weight_function[0].patch[0][3] = (1, 0, 8)
        with lora.low_rank(model) as swapped:
            self.assertEqual(swapped, 0)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class LatentUpscalerTests(unittest.TestCase):
    def test_layout_matches_the_published_file(self):
        from forge_h3.native import latent_upscaler
        published = header_tensors(headers()[UPSCALER])
        with torch.device("meta"):
            model = latent_upscaler.LatentUpscaler3D()
        state = {k: (str(v.dtype), list(v.shape)) for k, v in model.state_dict().items()}
        self.assertEqual(set(state), set(published))
        self.assertTrue(all(state[k][1] == published[k][1] for k in state))
        self.assertTrue(latent_upscaler.is_upscaler({k: {"shape": v[1]} for k, v in published.items()}))
        self.assertFalse(latent_upscaler.is_upscaler({k: {"shape": v[1]} for k, v in header_tensors(headers()[LORA]).items()}))

    def test_doubles_the_latent_in_the_vaes_normalized_space(self):
        from forge_h3.native import latent_upscaler
        from forge_h3.native.video_vae import LATENTS_MEAN, LATENTS_STD
        torch.manual_seed(0)
        model = latent_upscaler.LatentUpscaler3D(channels=32, blocks=2).eval()
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.02)
        latent = torch.randn(1, 24, 1, 4, 6)
        out = latent_upscaler.upscale(model, latent, 8, 12)
        self.assertEqual(tuple(out.shape), (1, 24, 1, 8, 12))
        mean = torch.tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
        std = torch.tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
        with torch.inference_mode():
            raw = model((latent - mean) / std, 8, 12)
        torch.testing.assert_close(out, raw * std + mean)
        # the scale the blocks are told: (8 / 4 + 12 / 6) / 2 - 1
        seen = []
        model.embed.register_forward_hook(lambda module, args, output: seen.append(float(args[0][0, 0])))
        latent_upscaler.upscale(model, latent, 8, 12)
        self.assertEqual(seen, [1.0])
        built = latent_upscaler.build(model.state_dict(), torch.float32)
        self.assertFalse(built.training)


class FakeSampler:
    """Forge's KDiffusionSampler as far as the passes call it."""

    def __init__(self):
        self.img2img = None

    def sample(self, p, x, *args, **kwargs):
        return x * 0.5

    def sample_img2img(self, p, x, noise, *args, **kwargs):
        self.img2img = (x, noise, kwargs.get("steps"))
        return x


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class DetailFlowTests(unittest.TestCase):
    """A MiniMax-H3-Image still with Hires. fix through Forge's order (test_flow, test_h3_image), at toy sizes."""

    def setUp(self):
        import test_h3_image as h3i
        from test_flow import forge_modules
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        sources = {**h3i.compact_headers("h3_headers.json.gz"), **h3i.compact_headers("h3image_headers.json.gz")}
        files = [checkpoint(root / "minimax_h3_image_pruned_int8_convrot.safetensors",
                            h3i.tensors(sources["minimax_h3_image_pruned_int8_convrot"]))]
        files += [checkpoint(root / f"{name}.safetensors", h3i.tensors(sources[name]))
                  for name in (h3i.H3_TE, "minimax_h3_image_vae_fp16")]
        stubs = {**forge_stubs.engine_modules(), **forge_modules(root, files)}
        shared = stubs["modules.shared"]
        shared.opts.h3_image_small_size = integration.SMALL_SIZE_AS_ASKED
        shared.latent_upscale_modes = {name: {} for name in LATENT_MODES}
        shared.cmd_opts = types.SimpleNamespace(lora_dir=str(root / "Lora"), lora_dirs=[])
        (root / "Lora").mkdir()
        compact = headers()[LORA]
        self.lora = str(checkpoint(root / "Lora" / f"{LORA}.safetensors", header_tensors(compact), compact["__metadata__"]))
        self.upscaled, self.applied = [], []

        def upscale_latent(latent, height, width, path):
            self.upscaled.append((tuple(latent.shape), height, width, path))
            return F.interpolate(latent[:, :, 0], size=(height, width), mode="nearest").unsqueeze(2)

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, stubs))
        for name in ("forge_h3.native.engine", "forge_h3.native.model", "forge_h3.native.text_engine",
                     "forge_h3.native.presets", "forge_h3.native.sampling"):
            sys.modules.pop(name, None)
        self.addCleanup(sys.modules.pop, "forge_h3.native.sampling", None)
        stack.enter_context(patch.object(integration, "find_ffmpeg"))
        stack.enter_context(patch.object(detail, "upscaler_path", return_value="upscaler.safetensors"))
        stack.enter_context(patch.object(detail, "upscale_latent", side_effect=upscale_latent))
        stack.enter_context(patch.object(detail, "apply_lora", side_effect=lambda engine, path: self.applied.append(path)))
        self.addCleanup(set_pending_error, None)
        self.engine = h3i.H3ImageFlowTests.make_engine(self)
        self.opts = shared.opts

    def request(self, **settings):
        from test_flow import Txt2Img
        p = Txt2Img()
        p.steps, p.sampler_name, p.cfg_scale, p.scheduler = 6, "Euler", 1.0, "Simple"
        for key, value in vars(hires(**settings)).items():
            if key not in ("width", "height", "sampler_name"):
                setattr(p, key, value)
        p.width, p.height = settings.get("width", 96), settings.get("height", 64)
        p.is_hr_pass = False
        return p

    def first_pass(self, p):
        integration.before_process(p, "Still image", True)
        p.sd_model = self.engine
        integration.process(p)
        self.engine.set_shift(p.distilled_cfg_scale)
        self.engine.get_learned_conditioning([p.prompt])
        p.sampler = FakeSampler()
        integration.before_sampling(p, torch.zeros(1, 4, 8, 12))
        return p.sampler.sample(p, p.modified_noise)

    def test_regenerate_2k_detail_runs_on_forges_hires_pass(self):
        p = self.request()
        draft = self.first_pass(p)
        self.assertEqual((p.h3_detail.width, p.h3_detail.height), (192, 128))
        self.assertEqual(p.h3_detail_files, (self.lora, "upscaler.safetensors"))
        # Hires steps 0 and "Use same sampler" become Wan2GP's 3 Euler steps
        self.assertEqual((p.hr_second_pass_steps, p.hr_sampler_name), (3, "Euler"))
        self.assertEqual(p.extra_generation_params[detail.INFOTEXT], "Regenerate 2K, 3 steps from 0.7")
        self.assertEqual(p.extra_generation_params[integration.GENERATION_SIZE_INFOTEXT], "96x64, 192x128")
        # the first pass composes at Forge's Width and Height, without the LoRA
        self.assertEqual(self.engine.generation.shapes.video, (1, 24, 1, 4, 6))
        self.assertEqual(self.applied, [])
        torch.testing.assert_close(p.h3_draft, draft)
        first = self.engine.generation.shapes.unpack(draft)[0]

        # Forge's hires pass: a new sampler, the packed latent "upscaled" by a Latent mode into nonsense
        p.is_hr_pass = True
        p.sampler = FakeSampler()
        nonsense = torch.zeros(1, 1, 16, 24)
        integration.before_sampling(p, nonsense)
        self.assertEqual(self.engine.generation.shapes.video, (1, 24, 1, 8, 12))
        self.assertEqual(self.upscaled, [((1, 24, 1, 4, 6), 8, 12, "upscaler.safetensors")])
        self.assertEqual(self.applied, [self.lora])
        sigmas = p.sampler_noise_scheduler_override(4)
        self.assertEqual(sigmas[-4:].tolist(), list(torch.tensor([0.7, 0.659794, 0.513173, 0.0])))
        p.sampler.sample_img2img(p, nonsense, p.modified_noise, None, None, steps=3)
        x, _noise, steps = p.sampler.img2img
        self.assertEqual((x.shape, steps), (p.modified_noise.shape, 3))
        video = self.engine.generation.shapes.unpack(x)[0]
        torch.testing.assert_close(video, F.interpolate(first[:, :, 0], size=(8, 12), mode="nearest").unsqueeze(2))
        image = self.engine.decode_first_stage(x)
        self.assertEqual(tuple(image.shape), (1, 3, 128, 192))

    def test_without_the_lora_or_with_mismatched_settings_it_says_what_to_do(self):
        Path(self.lora).unlink()
        with self.assertRaisesRegex(H3Error, "open_h3_regenerate_2k_lora.safetensors"):
            integration.before_process(self.request(), "Still image", True)
        with self.assertRaisesRegex(H3Error, "Upscale by 2"):
            integration.before_process(self.request(hr_scale=4.0), "Still image", True)

    def test_a_lost_first_pass_is_reported(self):
        p = self.request()
        self.first_pass(p)
        p.h3_draft = None
        p.is_hr_pass = True
        with self.assertRaisesRegex(H3Error, "first pass's latent"):
            integration.before_sampling(p, torch.zeros(1, 1, 16, 24))

    def test_below_4_mp_on_a_4_mp_canvas_shrunk_to_the_size_asked(self):
        from test_flow import Txt2Img

        from forge_h3.native import h3_image
        self.opts.h3_image_small_size = integration.SMALL_SIZE_CANVAS
        # the toy 96x64 stands for a 1 MP request: "4 MP" is four times its area here
        with patch.object(h3_image, "MIN_RECOMMENDED_PIXELS", 4 * 96 * 64):
            p = Txt2Img()
            p.steps, p.sampler_name, p.cfg_scale, p.scheduler = 6, "Euler", 1.0, "Simple"
            integration.before_process(p, "Still image", True)
            p.sd_model = self.engine
            integration.process(p)
            self.engine.get_learned_conditioning([p.prompt])
            integration.before_sampling(p, torch.zeros(1, 4, 8, 12))
            self.assertEqual(self.engine.generation.shapes.video, (1, 24, 1, 8, 12))
            self.assertEqual(p.extra_generation_params[integration.GENERATION_SIZE_INFOTEXT], "192x128")
            full = self.engine.decode_first_stage(p.modified_noise)
            self.assertEqual(tuple(full.shape), (1, 3, 64, 96))
            # the exact area filter: each output pixel is the mean of a 2x2 block of the canvas
            self.engine.set_output_size(None)
            canvas = self.engine.decode_first_stage(p.modified_noise)
            torch.testing.assert_close(full, F.avg_pool2d(canvas, 2), rtol=0, atol=1e-5)
            # the other choice generates as asked
            self.opts.h3_image_small_size = integration.SMALL_SIZE_AS_ASKED
            p = Txt2Img()
            p.steps, p.sampler_name, p.cfg_scale, p.scheduler = 6, "Euler", 1.0, "Simple"
            integration.before_process(p, "Still image", True)
            p.sd_model = self.engine
            integration.process(p)
            integration.before_sampling(p, torch.zeros(1, 4, 8, 12))
            self.assertEqual(self.engine.generation.shapes.video, (1, 24, 1, 4, 6))
            self.assertEqual(p.extra_generation_params[integration.GENERATION_SIZE_INFOTEXT], "96x64")

    def test_the_canvas_of_regenerate_2k_detail_keeps_both_passes_on_the_grid(self):
        from forge_h3.native import h3_image
        self.opts.h3_image_small_size = integration.SMALL_SIZE_CANVAS
        with patch.object(h3_image, "MIN_RECOMMENDED_PIXELS", 3 * 192 * 128):
            p = self.request()
            self.first_pass(p)
            output, canvas, first = integration.generation_sizes(p, p.h3_request)
            self.assertEqual((output, canvas, first), ((192, 128), (320, 192), (160, 96)))
            self.assertEqual(self.engine.generation.shapes.video[3:], (6, 10))
            self.assertEqual(tuple(self.engine.decode_first_stage(p.h3_draft).shape), (1, 3, 64, 96))
            p.is_hr_pass = True
            p.sampler = FakeSampler()
            integration.before_sampling(p, torch.zeros(1, 1, 16, 24))
            self.assertEqual(self.engine.generation.shapes.video[3:], (12, 20))
            p.sampler.sample_img2img(p, None, p.modified_noise)
            self.assertEqual(tuple(self.engine.decode_first_stage(p.sampler.img2img[0]).shape), (1, 3, 128, 192))


class HiresAccordionTests(unittest.TestCase):
    def test_hires_fix_stays_with_the_image_models_and_the_refiner_does_not(self):
        try:
            from forge_h3 import ui
        except ImportError:
            self.skipTest("needs gradio")
        hr, hr_box, refiner, refiner_box = ui.hidden_updates(["hr", "enable"], True, False, ui.DETAIL_ACCORDIONS)
        self.assertTrue(hr["visible"])
        self.assertNotIn("value", hr_box)
        self.assertEqual((refiner["visible"], refiner_box["value"]), (False, False))
        # MiniMax H3 video hides both and turns them off, as before
        hr, hr_box = ui.hidden_updates(["hr"], True, False)
        self.assertEqual((hr["visible"], hr_box["value"]), (False, False))


class SizeTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
    def test_the_4_mp_canvas(self):
        from forge_h3.native import h3_image
        self.assertEqual(h3_image.canvas_size(1024, 1024), (2048, 2048))
        self.assertEqual(h3_image.canvas_size(1344, 768), (2720, 1536))
        # at or above 4 MP the size stays
        self.assertEqual(h3_image.canvas_size(2048, 2048), (2048, 2048))
        self.assertEqual(h3_image.canvas_size(4096, 2048), (4096, 2048))
        self.assertEqual(h3_image.canvas_size(1024, 1024, multiple=64), (2048, 2048))
        width, height = h3_image.canvas_size(1344, 768, multiple=64)
        self.assertEqual((width % 64, height % 64), (0, 0))


if __name__ == "__main__":
    unittest.main()
