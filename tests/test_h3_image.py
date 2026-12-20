"""MiniMax-H3-Image next to MiniMax H3 and P-H3-Image: component recognition on the published file headers, the request
rules, the DiT without the audio stream and its PDD heads on the checkpoint's own grid, the image VAE, the prompt
labels, the preset, the panel and a still through Forge's order on CPU.

The fixture holds only tensor names, dtypes, shapes and metadata of Comfy-Org/MiniMax-H3-Image's files, of Wan2GP's
repacks (DeepBeepMeep/MiniMax-H3) and of the original MiniMaxAI VAE (no weights); H3's text encoder comes from
h3_headers.json.gz.
"""

import contextlib
import gzip
import importlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_stubs
from PIL import Image
from test_contracts import checkpoint

try:
    import comfy_kitchen  # noqa: F401
    import torch
except ImportError:
    torch = None

from forge_h3 import integration
from forge_h3.contracts import (
    H3,
    H3_IMAGE,
    PH3_IMAGE,
    GenerationRequest,
    H3Error,
    set_pending_error,
)
from forge_h3.models import (
    grid_from_metadata,
    image_grid,
    inspect_model,
    resolve_components,
)

FIXTURES = Path(__file__).with_name("fixtures")
H3I_DIT = ("minimax_h3_image_pruned_bf16", "minimax_h3_image_pruned_int8_convrot", "minimax_h3_image_pruned_w4a8")
# Wan2GP's repacks: the PDD heads whole, on their own axis (native/detect.official_heads)
WAN2GP_DIT = ("MiniMax-H3-Image-pruned_rank8_int8_convrot", "MiniMax-H3-Image_int8_convrot")
H3I_VAE = ("minimax_h3_image_vae_fp16", "minimax_h3_image_original_vae")
# Wan2GP's repack of the image VAE: a 1x1x1 3D post-quant kernel and no decoder mask token (h3_image.convert_vae)
WAN2GP_VAE = "wan2gp_minimax_h3_image_vae_fp16"
H3_TE = "qwen3vl_32b_minimax_h3_int8_convrot"
GRID = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)
# what test_native.layout_problems does not already set aside: the w4a8 codebook and ComfyUI's attention choice
EXTRA_AUX = (".weight_codebook", ".comfy_attention.config")


def compact_headers(name):
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def tensors(compact):
    return {k: tuple(v) for k, v in compact.items() if k != "__metadata__"}


def full_headers(name):
    return {n: {k: v if k == "__metadata__" else {"dtype": v[0], "shape": v[1]} for k, v in h.items()}
            for n, h in compact_headers(name).items()}


class Files:
    """Header-only safetensors files of the published H3, P-H3-Image and MiniMax-H3-Image builds."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sources = [compact_headers(n) for n in ("h3image_headers.json.gz", "h3_headers.json.gz",
                                                     "ph3_headers.json.gz")]

    def file(self, name):
        source = next(s for s in self.sources if name in s)
        return checkpoint(self.root / f"{name}.safetensors", tensors(source[name]), source[name].get("__metadata__"))


class ComponentTests(Files, unittest.TestCase):
    def test_published_files_get_their_roles(self):
        for name in H3I_DIT + WAN2GP_DIT:
            item = inspect_model(self.file(name))
            self.assertEqual((item.role, item.variant), ("dit", "image"), name)
        for name in H3I_VAE + (WAN2GP_VAE,):
            self.assertEqual(inspect_model(self.file(name)).role, "h3i_vae", name)
        # the neighbours keep theirs: P-H3-Image's VAE has the same single-frame decoder, twice as wide
        self.assertEqual(inspect_model(self.file("p-h3-image_vae_bf16")).role, "ph3_vae")
        h3 = inspect_model(self.file("minimax_h3_fl2va_pruned_int8_convrot"))
        self.assertEqual((h3.role, h3.variant), ("dit", "standard"))

    def test_components_take_h3s_text_encoder_and_no_audio_vae(self):
        for dit in H3I_DIT + WAN2GP_DIT:
            components = resolve_components(self.file(dit), [self.file(H3_TE), self.file("minimax_h3_image_vae_fp16")])
            self.assertEqual((components.variant, components.mode, components.audio_vae), (H3_IMAGE, "fl2va", None))
            self.assertEqual([m.role for m in components.models], ["dit", "text_encoder", "h3i_vae"])

    def test_mixed_or_missing_components_are_refused(self):
        dit, te, vae = self.file("minimax_h3_image_pruned_int8_convrot"), self.file(H3_TE), self.file("minimax_h3_image_vae_fp16")
        video, audio = self.file("minimax_h3_video_vae_fp16"), self.file("minimax_h3_audio_vae_fp32")
        ph3_te, ph3_vae = self.file("p-h3-image_text_encoder_bf16"), self.file("p-h3-image_vae_bf16")
        h3_dit = self.file("minimax_h3_fl2va_pruned_int8_convrot")
        cases = (
            (dit, [te, video, audio], "own image VAE"),
            (dit, [te, vae, audio], "audio VAE"),
            (dit, [te, ph3_te, vae], "Two text encoders"),
            (dit, [te, ph3_vae, vae], "Two image VAEs"),
            (dit, [vae], "H3 text encoder"),
            (dit, [te], "MiniMax-H3-Image VAE"),
            (h3_dit, [te, vae], "MiniMax-H3-Image diffusion model"),
            (h3_dit, [te, vae, audio], "MiniMax-H3-Image diffusion model"),
        )
        for checkpoint_path, parts, message in cases:
            with self.subTest(message=message, parts=[p.name for p in parts]):
                with self.assertRaisesRegex(H3Error, message):
                    resolve_components(checkpoint_path, parts)

    def test_wan2gp_quanto_text_encoder_is_h3s(self):
        # #15: Wan2GP's int8 Qwen3-VL-32B in optimum-quanto's format (native/quanto.py converts it on load)
        quanto = {"language_model.embed_tokens.weight": ("BF16", (151936, 5120)),
                  "language_model.layers.49.mlp.down_proj.weight._data": ("I8", (5120, 25600)),
                  "language_model.layers.49.mlp.down_proj.weight._scale": ("BF16", (5120, 1)),
                  "language_model.layers.49.mlp.down_proj.input_scale": ("BF16", ()),
                  "visual.blocks.0.attn.qkv.weight._data": ("I8", (3456, 1152))}
        path = checkpoint(self.root / "Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors", quanto,
                          {"quantization_format": "quanto"})
        item = inspect_model(path)
        self.assertEqual((item.role, item.quantization), ("text_encoder", "int8"))
        components = resolve_components(self.file("MiniMax-H3-Image_int8_convrot"), [path, self.file(WAN2GP_VAE)])
        self.assertEqual([m.role for m in components.models], ["dit", "text_encoder", "h3i_vae"])

    def test_p_h3_images_text_encoder_is_an_experiment(self):
        # aoleg's fork (0.9.1, #8): Pruna's 4B encoder stands in for H3's 32B one in front of this checkpoint too
        dit, vae = self.file("minimax_h3_image_pruned_int8_convrot"), self.file("minimax_h3_image_vae_fp16")
        components = resolve_components(dit, [self.file("p-h3-image_text_encoder_bf16"), vae])
        self.assertEqual((components.variant, components.text_encoder.role, components.experimental),
                         (H3_IMAGE, "ph3_text_encoder", "P-H3-Image text encoder"))
        self.assertEqual(resolve_components(dit, [self.file(H3_TE), vae]).experimental, "")

    def test_p_h3_images_vae_is_an_experiment(self):
        # aoleg's fork (0.11.1, #8): the same H3 encoder and latents with another single-frame decoder, alone or with
        # P-H3-Image's text encoder
        dit, ph3_vae = self.file("minimax_h3_image_pruned_int8_convrot"), self.file("p-h3-image_vae_bf16")
        components = resolve_components(dit, [self.file(H3_TE), ph3_vae])
        self.assertEqual((components.variant, components.video_vae.role, components.experimental),
                         (H3_IMAGE, "ph3_vae", "P-H3-Image VAE"))
        both = resolve_components(dit, [self.file("p-h3-image_text_encoder_bf16"), ph3_vae])
        self.assertEqual((both.variant, both.experimental), (H3_IMAGE, "P-H3-Image text encoder + P-H3-Image VAE"))
        self.assertEqual([m.role for m in both.models], ["dit", "ph3_text_encoder", "ph3_vae"])

    def test_the_prompt_expander_is_named_as_such(self):
        # Comfy-Org's Qwen3.5 9B for ComfyUI's Generate Text node, taken for the text encoder in issue #8
        dit, vae = self.file("minimax_h3_image_pruned_int8_convrot"), self.file("minimax_h3_image_vae_fp16")
        expander = self.file("qwen3.5_9b_w4a8_gptq")
        # a Qwen 3.5, which a Plato's Key turns into a text encoder (test_platos_key.py), and alone the expander it is
        self.assertEqual(inspect_model(expander).role, "pk_text_encoder")
        with self.assertRaisesRegex(H3Error, "qwen3.5_9b_w4a8_gptq.safetensors is a prompt expander.*qwen3vl_32b_minimax_h3"):
            resolve_components(dit, [expander, vae])
        # another unknown file gets the list the variant needs
        other = checkpoint(self.root / "other.safetensors", {"x.weight": ("F16", [4, 4])})
        with self.assertRaisesRegex(H3Error, "Select only H3's text encoder and the MiniMax-H3-Image VAE"):
            resolve_components(dit, [other])
        with self.assertRaisesRegex(H3Error, "or the P-H3-Image text encoder and VAE"):
            resolve_components(self.file("minimax_h3_fl2va_pruned_int8_convrot"), [other])

    def test_h3_and_ph3_resolve_as_before(self):
        h3 = resolve_components(self.file("minimax_h3_fl2va_pruned_int8_convrot"),
                                [self.file(H3_TE), self.file("minimax_h3_video_vae_fp16"), self.file("minimax_h3_audio_vae_fp32")])
        self.assertEqual(h3.variant, H3)
        ph3 = resolve_components(self.file("p-h3-image_w4a8"),
                                 [self.file("p-h3-image_text_encoder_int8_convrot"), self.file("p-h3-image_vae_bf16")])
        self.assertEqual(ph3.variant, PH3_IMAGE)

    def test_the_grid_comes_from_the_file(self):
        for name in H3I_DIT:
            self.assertEqual(image_grid(self.file(name)), GRID, name)
        self.assertIsNone(image_grid(self.file("minimax_h3_fl2va_pruned_int8_convrot")))
        for bad in (None, {}, {"config": "{"}, {"config": json.dumps({"transformer": {"pdd_sigmas": [1.0, 0.5, 0.7, 0.0]}})},
                    {"config": json.dumps({"transformer": {"pdd_sigmas": [0.9, 0.0]}})}):
            self.assertIsNone(grid_from_metadata(bad), bad)


class RequestTests(unittest.TestCase):
    def test_stills_with_both_shifts_at_one_and_up_to_16_pictures(self):
        request = GenerationRequest(width=2048, height=2048, output="Still image", variant=H3_IMAGE)
        self.assertEqual((request.frames, request.include_audio, request.audio_shift), (1, False, 1.0))
        self.assertEqual(GenerationRequest(output="Still image", variant=H3_IMAGE, mode="ref2va", references=16).references, 16)
        with self.assertRaisesRegex(H3Error, "MiniMax-H3-Image takes up to 16"):
            GenerationRequest(output="Still image", variant=H3_IMAGE, mode="ref2va", references=17)
        # H3 and P-H3-Image keep 9
        with self.assertRaisesRegex(H3Error, "up to 9"):
            GenerationRequest(output="Still image", variant=PH3_IMAGE, mode="ref2va", references=10)

    def test_what_it_cannot_take_is_refused(self):
        cases = ((dict(output="Video"), "MiniMax-H3-Image makes still images only"),
                 (dict(output="Still image", mode="ref2va", reference_videos=1), "pictures only"),
                 (dict(output="Still image", guide_frame=0), "Guide"),
                 (dict(output="Still image", control=True), "ControlNet"))
        for kwargs, message in cases:
            with self.assertRaisesRegex(H3Error, message):
                GenerationRequest(variant=H3_IMAGE, **kwargs)


def tiny_image_dit():
    from forge_h3.native.transformer import MiniMaxH3Model
    torch.manual_seed(0)
    model = MiniMaxH3Model(hidden_size=256, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2,
                           attention_head_dim=128, ffn_hidden_size=96, text_dim=48, time_embed_hidden_size=256,
                           time_embed_dim=16, adaln_curve_grid=17, audio_latents_dim=None, pdd_steps=6,
                           pdd_sigmas=GRID, sigma_shift_video=1.0, sigma_shift_audio=1.0)
    with torch.no_grad():
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.02)
        model.rope.inv_freq.copy_(1.0 / (10000 ** (torch.arange(16) / 16)))
        torch.nn.init.normal_(model.adaln_t_table)
    return model.requires_grad_(False)


def toy_vae():
    from forge_h3.native.h3_image import H3ImageVAE
    torch.manual_seed(0)
    vae = H3ImageVAE(num_layers=1, ch=32)
    with torch.no_grad():
        for p in vae.parameters():
            torch.nn.init.normal_(p, std=0.02)
    return vae.requires_grad_(False)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.headers = full_headers("h3image_headers.json.gz")

    def problems(self, module, header):
        header = {k: v for k, v in header.items() if not k.endswith(EXTRA_AUX)}
        from test_native import layout_problems
        return layout_problems(module, header)

    def test_dit_matches_the_published_files(self):
        from forge_h3.native.detect import detect, is_image_model
        from forge_h3.native.transformer import MiniMaxH3Model
        for name in H3I_DIT:
            with self.subTest(name):
                header = self.headers[name]
                # Forge's loader passes no metadata: the published grid stands in for it
                for metadata in (None, header["__metadata__"]):
                    config = detect(header, metadata=metadata)
                    self.assertTrue(is_image_model(config))
                    self.assertEqual((config["audio_latents_dim"], config["latents_dim"], config["pdd_steps"]), (None, 24, 6))
                    self.assertEqual(tuple(config["pdd_sigmas"]), GRID)
                with torch.device("meta"):
                    model = MiniMaxH3Model(**config)
                self.assertIsNone(model.audio_patch_proj)
                self.assertIsNone(model.final_layer.audio_out)
                self.assertEqual(self.problems(model, header), [])

    def test_wan2gp_files_load_in_the_official_layout(self):
        from forge_h3.native.detect import detect
        from forge_h3.native.transformer import MiniMaxH3Model
        for name in WAN2GP_DIT:
            with self.subTest(name):
                header = dict(self.headers[name])
                config = detect(header)
                self.assertEqual((config["audio_latents_dim"], config["latents_dim"], config["pdd_steps"]), (None, 24, 6))
                self.assertEqual(tuple(config["pdd_sigmas"]), GRID)
                self.assertNotIn("pdd_heads.video_out.weight", header)
                self.assertEqual(header["final_layer.video_out.weight"]["shape"], [576, 5376])
                self.assertEqual(header["final_layer.video_out.bias"]["shape"], [576])
                with torch.device("meta"):
                    model = MiniMaxH3Model(**config)
                self.assertEqual(self.problems(model, header), [])

    def test_wan2gp_heads_become_head_zero_and_offsets(self):
        # Wan2GP keeps every head whole; the official bank is head 0 and the later heads' offsets from it
        from forge_h3.native.detect import official_heads
        torch.manual_seed(0)
        whole, bias = torch.randn(6, 96, 32), torch.randn(6, 96)
        state = {"model.diffusion_model.pdd_heads.video_out.weight": whole,
                 "model.diffusion_model.pdd_heads.video_out.bias": bias}
        self.assertTrue(official_heads(state, "model.diffusion_model."))
        self.assertEqual(sorted(state), ["model.diffusion_model.final_layer.video_out.bias",
                                         "model.diffusion_model.final_layer.video_out.weight"])
        weight = state["model.diffusion_model.final_layer.video_out.weight"].reshape(6, 96, 32)
        offsets = state["model.diffusion_model.final_layer.video_out.bias"].reshape(6, 96)
        torch.testing.assert_close(weight[0], whole[0])
        torch.testing.assert_close(offsets[0], bias[0])
        for k in range(1, 6):
            torch.testing.assert_close(weight[0] + weight[k], whole[k])
            torch.testing.assert_close(offsets[0] + offsets[k], bias[k])
        # an official file is left as it is
        self.assertFalse(official_heads(state, "model.diffusion_model."))

    def test_h3_detection_is_unchanged(self):
        from test_native import headers

        from forge_h3.native.detect import detect, is_image_model
        h3 = headers()
        config = detect(h3["minimax_h3_fl2va_pruned_int8_convrot"])
        self.assertFalse(is_image_model(config))
        self.assertEqual((config["audio_latents_dim"], config["pdd_steps"]), (32, 1))
        self.assertNotIn("pdd_sigmas", config)
        self.assertIsNone(detect(self.headers["minimax_h3_image_vae_fp16"]))

    def test_vae_matches_the_published_files(self):
        from forge_h3.native.h3_image import H3ImageVAE, is_vae
        with torch.device("meta"):
            vae = H3ImageVAE()
        for name in H3I_VAE:
            header = self.headers[name]
            # the files carry no latent statistics: the loader adds them (vae.convert_video_vae)
            problems = [p for p in self.problems(vae, header) if p not in ("missing latents_mean", "missing latents_std")]
            self.assertEqual(problems, [], name)
            self.assertTrue(is_vae({k: torch.empty(v["shape"], device="meta") for k, v in header.items() if k != "__metadata__"}))
        self.assertEqual(vae.decoder.pos_embed.n_dim, 2)
        self.assertEqual(len(vae.decoder.transformer_blocks), 24)

    def test_wan2gp_vae_loads_as_the_published_one(self):
        # #15: "size mismatch for video.post_quant_conv.weight ... [24, 24, 1, 1, 1] ... [24, 24, 1, 1]"
        from forge_h3.native.h3_image import H3ImageVAE, convert_vae
        with torch.device("meta"):
            vae = H3ImageVAE()
        header = self.headers[WAN2GP_VAE]
        sd = {f"video.{k}": torch.empty(v["shape"], device="meta") for k, v in header.items() if k != "__metadata__"}
        converted = {k.removeprefix("video."): v for k, v in convert_vae(sd, "video.").items()}
        self.assertEqual(tuple(converted["post_quant_conv.weight"].shape), (24, 24, 1, 1))
        problems = self.problems(vae, {k: {"dtype": "F16", "shape": list(v.shape)} for k, v in converted.items()})
        # the loader adds the latent statistics; the mask token, never read at inference, comes as zeros
        self.assertEqual(problems, ["missing latents_mean", "missing latents_std"])
        self.assertEqual(converted["decoder.mask_token"].shape, (1, 1, 1024))
        # the published file is left as it is
        published = {k: torch.empty(v["shape"], device="meta") for k, v in self.headers["minimax_h3_image_vae_fp16"].items()
                     if k != "__metadata__"}
        self.assertIs(convert_vae(published), published)

    def test_wan2gp_vae_decodes_as_the_2d_convolution(self):
        from forge_h3.native.h3_image import convert_vae
        vae = toy_vae()
        latent = torch.randn(1, 24, 1, 4, 6)
        expected = vae.decode(latent)
        state = {k: v.clone() for k, v in vae.state_dict().items()}
        state["post_quant_conv.weight"] = state["post_quant_conv.weight"].unsqueeze(2)
        other = toy_vae()
        other.load_state_dict(convert_vae(state))
        torch.testing.assert_close(other.decode(latent), expected)

    def test_ph3_vae_is_not_taken_for_the_image_vae(self):
        from forge_h3.native import h3_image, ph3
        p = full_headers("ph3_headers.json.gz")["p-h3-image_vae_bf16"]
        sd = {k: torch.empty(v["shape"], device="meta") for k, v in p.items() if k != "__metadata__"}
        self.assertFalse(h3_image.is_vae(sd))
        self.assertTrue(ph3.is_vae(sd))

    def test_image_vae_round_trip(self):
        vae = toy_vae()
        ids = vae.decoder._token_ids(1, 2, 3, "cpu", torch.float32)
        self.assertEqual(tuple(ids.shape), (1, 6, 2))
        pixels = torch.rand(1, 3, 1, 64, 96) * 2 - 1
        latent = vae.encode(pixels)
        self.assertEqual(tuple(latent.shape), (1, 24, 1, 4, 6))
        self.assertTrue(torch.equal(latent, vae.encode(pixels)))
        image = vae.decode(latent)
        self.assertEqual(tuple(image.shape), (1, 3, 1, 64, 96))
        self.assertTrue(0.0 <= float(image.min()) and float(image.max()) <= 1.0)
        with self.assertRaisesRegex(ValueError, "MiniMax-H3-Image VAE decodes single-frame"):
            vae.decode(latent.repeat(1, 1, 2, 1, 1))

    def test_sigma_grid(self):
        # Forge's own schedules on the checkpoint's grid, as ComfyUI's MiniMaxH3ImageModelSampling (aoleg's fork, #8)
        from forge_h3.native.h3_image import PDD_SIGMAS, STEPS
        self.assertEqual((STEPS, PDD_SIGMAS), (6, GRID))
        prediction = forge_stubs.k_prediction()
        with patch.dict(sys.modules, {"backend.modules.k_prediction": prediction,
                                      "backend.modules": forge_stubs.module("backend.modules", k_prediction=prediction)}):
            sys.modules.pop("forge_h3.native.sampling", None)
            from forge_h3.native.sampling import PredictionH3Image
            predictor = PredictionH3Image(types.SimpleNamespace(sampling_settings={}), GRID)
        sys.modules.pop("forge_h3.native.sampling", None)
        # Simple at the grid's step count gives the grid exactly (snapped), and other counts the same curve
        self.assertEqual(forge_stubs.simple_schedule(predictor, 6).tolist(), list(torch.tensor(GRID)))
        for steps in (3, 8, 12):
            sigmas = forge_stubs.simple_schedule(predictor, steps)
            self.assertEqual(len(sigmas), steps + 1)
            self.assertAlmostEqual(float(sigmas[0]), 1.0, places=6)
            self.assertTrue(bool((sigmas[1:] < sigmas[:-1]).all()))
            self.assertGreater(float(sigmas[-2]), 0.0)
        # the table never snaps onto sigma 0 (Normal would reach it before its last step)
        self.assertGreater(float(predictor.sigmas[0]), 0.0)
        self.assertEqual((predictor.percent_to_sigma(0.0), predictor.percent_to_sigma(1.0)), (1.0, 0.0))
        self.assertAlmostEqual(predictor.percent_to_sigma(0.5), 0.75, places=6)
        # a point just inside an end stays inside: ER SDE moves a first sigma of 1 to percent_to_sigma(1e-4), and a
        # snapped 1.0 there has an infinite log-SNR (NaN; aoleg's fork, 0.12.1)
        near_top = predictor.percent_to_sigma(1e-4)
        self.assertTrue(GRID[1] < near_top < 1.0)
        self.assertTrue(bool(torch.isfinite(torch.tensor(near_top).logit())))
        self.assertGreater(predictor.percent_to_sigma(1.0 - 1e-4), 0.0)
        # a file's own grid is followed
        other = (1.0, 0.6, 0.0)
        predictor.set_grid(other)
        self.assertEqual(forge_stubs.simple_schedule(predictor, 2).tolist(), list(torch.tensor(other)))

    def test_reference_and_vision_sizes(self):
        from forge_h3.native.h3_image import (
            reference_picture,
            reference_size,
            vision_picture,
        )
        self.assertEqual(reference_size(50, 50), (1024, 1024))         # scaled up to a 1024 short edge
        self.assertEqual(reference_size(4000, 3000), (2720, 2048))     # down to a 2048 short edge
        self.assertEqual(reference_size(1500, 1200), (1504, 1216))     # inside the range: only rounded to 32
        picture = reference_picture(Image.new("RGB", (300, 100), "blue"))
        self.assertEqual(tuple(picture.shape), (1, 1024, 3072, 3))
        self.assertEqual(tuple(vision_picture(torch.rand(1, 2048, 1536, 3)).shape), (1, 1376, 1024, 3))
        same = torch.rand(1, 1024, 1024, 3)
        self.assertTrue(torch.equal(vision_picture(same), same))

    def test_pdd_heads_on_the_checkpoint_grid_follow_comfyui(self):
        from forge_h3.native.dit import FinalLayer
        torch.manual_seed(0)
        layer = FinalLayer(32, 8, 96, None, 1e-5, apply_silu=False, adaln_dtype=torch.float32, pdd_steps=6)
        with torch.no_grad():
            for p in layer.parameters():
                torch.nn.init.normal_(p, std=0.1)
        x, t_emb = torch.randn(10, 32), torch.randn(1, 8)
        schedule = torch.tensor(GRID)
        heads = layer.video_out.weight.reshape(6, 96, 32)
        biases = layer.video_out.bias.reshape(6, 96)
        shift, scale = layer.adaln_proj(t_emb)
        h = (layer.norm(x[2:10]) * (1.0 + scale[0]) + shift[0]).float()
        for step in range(6):
            got = layer(x, t_emb, (2, 10, 0), None, schedule[step], schedule, (1.0, 1.0), grid=GRID)
            # ComfyUI _pdd_head: one grid interval per step, head 0 plus the offset of this interval
            weight = heads[0] + (heads[step] if step else 0)
            bias = biases[0] + (biases[step] if step else 0)
            torch.testing.assert_close(got, torch.nn.functional.linear(h, weight, bias))
        # a 3-step schedule spans two intervals a step: the dt-weighted mean of their offsets
        coarse = torch.tensor([GRID[0], GRID[2], GRID[4], GRID[6]])
        got = layer(x, t_emb, (2, 10, 0), None, coarse[1], coarse, (1.0, 1.0), grid=GRID)
        dt = torch.tensor([GRID[2] - GRID[3], GRID[3] - GRID[4]])
        w = dt / dt.sum()
        weight = heads[0] + w[0] * heads[2] + w[1] * heads[3]
        bias = biases[0] + w[0] * biases[2] + w[1] * biases[3]
        torch.testing.assert_close(got, torch.nn.functional.linear(h, weight, bias))

    def test_a_midpoint_call_takes_the_heads_of_its_own_step(self):
        # DPM2, DPM++ 2S a and DPM++ SDE call the model between two scheduled sigmas; nearer the step's end than its
        # start, the nearest-sigma lookup gave it the following step's heads
        from forge_h3.native.dit import FinalLayer
        torch.manual_seed(0)
        layer = FinalLayer(32, 8, 96, None, 1e-5, apply_silu=False, adaln_dtype=torch.float32, pdd_steps=6)
        with torch.no_grad():
            for p in layer.parameters():
                torch.nn.init.normal_(p, std=0.1)
        x, t_emb = torch.randn(10, 32), torch.randn(1, 8)

        def call(sigma, schedule):
            return layer(x, t_emb, (2, 10, 0), None, torch.tensor(sigma), schedule, (1.0, 1.0), grid=GRID)

        schedule = torch.tensor(GRID)
        for step in range(6):
            own = call(GRID[step], schedule)
            for at in (0.1, 0.5, 0.9):  # fraction of the way from the step's end back to its start
                midpoint = GRID[step + 1] + at * (GRID[step] - GRID[step + 1])
                torch.testing.assert_close(call(midpoint, schedule), own)
        # a 3-step schedule: a midpoint of the second step, just above its end, still spans grid intervals 2 and 3
        coarse = torch.tensor([GRID[0], GRID[2], GRID[4], GRID[6]])
        midpoint = GRID[4] + 0.05 * (GRID[2] - GRID[4])
        torch.testing.assert_close(call(midpoint, coarse), call(GRID[2], coarse))
        with self.assertRaisesRegex(ValueError, "grid of 7"):
            layer(x, t_emb, (2, 10, 0), None, schedule[0], schedule, (1.0, 1.0), grid=GRID[:-1])

    def test_layout_has_no_audio_segment(self):
        from forge_h3.native.layout import PackedLayout
        refs = [{"kind": "image", "latent_h": 4, "latent_w": 6}]
        layout = PackedLayout(7, 1, 4, 6, 0, refs=refs)
        self.assertEqual([kind for _, _, kind in layout.segments], ["text", "ref_img", "video"])
        self.assertEqual((layout.seq_len, layout.audio_pos.numel(), layout.img_update.tolist().count(True)), (7 + 6 + 6, 0, 6))

    def test_forward_without_audio(self):
        from forge_h3.native.streams import stream_shapes
        dit = tiny_image_dit()
        shapes = stream_shapes(1, 96, 64, audio=False)
        self.assertEqual((shapes.video, shapes.audio), ((1, 24, 1, 4, 6), (1, 32, 2, 0)))
        video, audio = torch.randn(shapes.video), torch.randn(shapes.audio)
        ref = torch.randn(1, 24, 1, 4, 4)
        payload = {"refs": [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": ref}],
                   "cond_video_latents": [ref], "text_token_tags": None}
        schedule = torch.tensor(GRID)
        v, a = dit.forward_streams([video, audio], torch.tensor([schedule[1] * 1000]), torch.randn(1, 7, 48),
                                   {"sample_sigmas": schedule}, minimax_payload=payload)
        self.assertEqual((tuple(v.shape), tuple(a.shape)), (shapes.video, shapes.audio))
        self.assertTrue(torch.isfinite(v).all())


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class FileDtypeTests(unittest.TestCase):
    def test_the_file_dtype_is_the_bulk_of_its_floating_weights(self):
        from forge_h3.native.islands import floating_dtype
        bf16 = {"model.layers.0.mlp.up_proj.weight": torch.ones(64, 8, dtype=torch.bfloat16),
                "text_connector.proj.weight": torch.ones(4, 4, dtype=torch.float32),
                "model.layers.0.input_layernorm.weight": torch.ones(8, dtype=torch.float32)}
        self.assertEqual(floating_dtype(bf16), torch.bfloat16)
        self.assertEqual(floating_dtype({"w": torch.ones(2, dtype=torch.float16), "i": torch.ones(2, dtype=torch.int8)}),
                         torch.float16)
        # quantized and GGUF files keep Forge's own choice
        self.assertIsNone(floating_dtype(dict(bf16, **{"model.layers.0.mlp.up_proj.comfy_quant": torch.zeros(4, dtype=torch.uint8)})))
        gguf = torch.nn.Parameter(torch.ones(2, dtype=torch.float16), requires_grad=False)
        gguf.gguf_cls = object()
        self.assertIsNone(floating_dtype({"w": gguf}))
        self.assertIsNone(floating_dtype({}))


@unittest.skipIf(torch is None, "needs torch")
class TextEngineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(sys.modules, forge_stubs.text_processing()))
        sys.modules.pop("forge_h3.native.text_engine", None)
        self.addCleanup(sys.modules.pop, "forge_h3.native.text_engine", None)
        self.module = importlib.import_module("forge_h3.native.text_engine")

    def text(self, tokens):
        ids = [t for t, _ in tokens[0] if isinstance(t, int) and t not in (self.module.VISION_START, self.module.VISION_END)]
        return "".join(chr(t - 1000) for t in ids)

    def test_pictures_are_labelled_without_angle_brackets_and_the_prompt_stays(self):
        engine = self.module.H3ImageTextEngine(text_encoder=None, tokenizer=None)
        self.assertEqual(self.text(engine.tokens("hat on <Picture 1>", images=[object(), object()])),
                         "Picture 1: Picture 2: hat on <Picture 1>")
        self.assertEqual(self.text(engine.tokens("a cat")), "a cat")
        h3 = self.module.MiniMaxH3TextEngine(text_encoder=None, tokenizer=None)
        self.assertEqual(self.text(h3.tokens("hat", images=[object()])), "<Picture 1>: hat")


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class EngineTests(unittest.TestCase):
    """component_variant tells the three variants apart from the loaded components."""

    def setUp(self):
        self.enterContext(patch.dict(sys.modules, forge_stubs.engine_modules()))
        for name in ("forge_h3.native.engine", "forge_h3.native.model", "forge_h3.native.text_engine"):
            sys.modules.pop(name, None)
        self.module = importlib.import_module("forge_h3.native.engine")
        with torch.device("meta"):
            self.image_vae = self.module.h3_image.H3ImageVAE(num_layers=1)

    def variant(self, dit, encoder, video, audio):
        return self.module.component_variant({"transformer": dit, "text_encoder": encoder,
                                              "vae": types.SimpleNamespace(video=video, audio=audio)})

    def test_platos_key_follows_the_vae(self):
        # a Qwen 3.5 with a Plato's Key (test_platos_key.py) stands in for H3's encoder or P-H3-Image's
        image_dit = types.SimpleNamespace(audio_patch_proj=None)
        h3_dit = types.SimpleNamespace(audio_patch_proj=object())
        pk = torch.nn.Module()
        pk.pk_key = torch.nn.Module()
        with torch.device("meta"):
            ph3_vae = self.module.ph3.PH3ImageVAE(num_layers=1)
        self.assertEqual(self.variant(h3_dit, pk, object(), object()), H3)
        self.assertEqual(self.variant(h3_dit, pk, ph3_vae, None), PH3_IMAGE)
        self.assertEqual(self.variant(image_dit, pk, self.image_vae, None), H3_IMAGE)

    def test_variants(self):
        image_dit = types.SimpleNamespace(audio_patch_proj=None)
        h3_dit = types.SimpleNamespace(audio_patch_proj=object())
        te = torch.nn.Module()
        connector = torch.nn.Module()
        connector.text_connector = torch.nn.Module()
        self.assertEqual(self.variant(image_dit, te, self.image_vae, None), H3_IMAGE)
        self.assertEqual(self.variant(h3_dit, te, object(), object()), H3)
        self.assertEqual(self.variant(h3_dit, connector, object(), None), PH3_IMAGE)
        # and in front of H3 video with H3's VAEs (experimental, Wan2GP's Distilled Qwen3-VL-4B)
        self.assertEqual(self.variant(h3_dit, connector, object(), object()), H3)
        # P-H3-Image's text encoder in front of MiniMax-H3-Image, the experiment from aoleg's fork
        self.assertEqual(self.variant(image_dit, connector, self.image_vae, None), H3_IMAGE)
        # and P-H3-Image's VAE (aoleg's fork, 0.11.1)
        with torch.device("meta"):
            ph3_vae = self.module.ph3.PH3ImageVAE(num_layers=1)
        self.assertEqual(self.variant(image_dit, te, ph3_vae, None), H3_IMAGE)
        self.assertEqual(self.variant(image_dit, connector, ph3_vae, None), H3_IMAGE)
        self.assertEqual(self.variant(h3_dit, connector, ph3_vae, None), PH3_IMAGE)
        for args in ((image_dit, te, object(), None), (h3_dit, te, self.image_vae, None),
                     (image_dit, te, self.image_vae, object())):
            with self.assertRaisesRegex(H3Error, "MiniMax-H3-Image components are mixed"):
                self.variant(*args)
        self.assertIs(self.module.TEXT_ENGINES[H3_IMAGE], self.module.H3ImageTextEngine)

    def test_the_prompt_reserve_takes_the_sizes_of_the_encoder_in_use(self):
        from forge_h3.native.layout import prompt_memory
        pictures = [(1024, 1024)] * 2

        def encoder(hidden, intermediate, **extra):
            config = types.SimpleNamespace(hidden_size=hidden, intermediate_size=intermediate)
            return types.SimpleNamespace(model=types.SimpleNamespace(config=config), **extra)

        def reserve(kind, transformer):
            engine = object.__new__(kind)
            engine.text_encoder = types.SimpleNamespace(transformer=transformer)
            return engine.working_memory(pictures, [])

        self.assertEqual(reserve(self.module.MiniMaxH3TextEngine, encoder(5120, 25600)), prompt_memory(pictures, []))
        # P-H3-Image's 4B keeps five hidden states for its connector
        self.assertEqual(reserve(self.module.H3ImageTextEngine, encoder(2560, 9728, text_connector=True)),
                         prompt_memory(pictures, [], 2560, 9728, 5))
        # a Plato's Key encoder reads the text only
        self.assertEqual(reserve(self.module.PlatosKeyTextEngine, encoder(5120, 25600)), prompt_memory([], []))


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class H3ImageFlowTests(unittest.TestCase):
    """A MiniMax-H3-Image still through Forge's order (see test_flow), with the real engine, VAE and DiT at toy sizes."""

    def setUp(self):
        from test_flow import forge_modules
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        sources = {**compact_headers("h3_headers.json.gz"), **compact_headers("h3image_headers.json.gz")}
        # the DiT declares another grid in its metadata, which the sampling has to follow
        self.grid = (1.0, 0.9, 0.8, 0.7, 0.5, 0.25, 0.0)
        metadata = {"config": json.dumps({"transformer": {"pdd_steps": 6, "pdd_sigmas": list(self.grid)}})}
        files = [checkpoint(root / "minimax_h3_image_pruned_int8_convrot.safetensors",
                            tensors(sources["minimax_h3_image_pruned_int8_convrot"]), metadata)]
        files += [checkpoint(root / f"{name}.safetensors", tensors(sources[name])) for name in (H3_TE, "minimax_h3_image_vae_fp16")]
        stubs = {**forge_stubs.engine_modules(), **forge_modules(root, files)}
        # the toy sizes here are far below 4 MP: generate them as asked, not on the 4 MP canvas (SizeTests cover that)
        stubs["modules.shared"].opts.h3_image_small_size = integration.SMALL_SIZE_AS_ASKED
        self.enterContext(patch.dict(sys.modules, stubs))
        for name in ("forge_h3.native.engine", "forge_h3.native.model", "forge_h3.native.text_engine",
                     "forge_h3.native.presets", "forge_h3.native.sampling"):
            sys.modules.pop(name, None)
        self.addCleanup(sys.modules.pop, "forge_h3.native.sampling", None)
        self.enterContext(patch.object(integration, "find_ffmpeg"))
        self.addCleanup(set_pending_error, None)
        self.engine = self.make_engine()

    def make_engine(self):
        from test_flow import FakeTextEngine, FakeUnetPatcher, forge_memory_estimate

        from forge_h3.native.engine import MiniMaxH3Engine
        engine = object.__new__(MiniMaxH3Engine)
        engine.variant = H3_IMAGE
        predictor = engine._h3_predictor(types.SimpleNamespace(sampling_settings={}, unet_config={}))
        engine.forge_objects = types.SimpleNamespace(
            vae=types.SimpleNamespace(patcher=None, device="cpu", vae_dtype=torch.float32, first_stage_model=toy_vae()),
            unet=FakeUnetPatcher(types.SimpleNamespace(
                diffusion_model=tiny_image_dit(), predictor=predictor, memory_required=forge_memory_estimate)),
            clip=types.SimpleNamespace(patcher=None))
        engine.variant, engine.audio_vae = H3_IMAGE, None
        engine.text_processing_engine_h3 = FakeTextEngine()
        engine.is_h3, engine.video_shift, engine.audio_shift, engine.generation = True, 1.0, 1.0, None
        engine.first_frame = engine.last_frame = None
        engine.mode, engine.references, engine.reference_audios, engine.reference_videos = "fl2va", [], [], []
        return engine

    def run_still(self, p, *blank):
        """blank: the panel's Blank reference box, from and to (integration.PANEL_BLANK)."""
        integration.before_process(p, "Still image", True)
        p.sd_model = self.engine
        integration.process(p, *blank)
        self.engine.set_shift(p.distilled_cfg_scale)
        cond = self.engine.get_learned_conditioning([p.prompt])
        integration.before_sampling(p, torch.zeros(1, 4, 8, 12))
        return cond

    def test_text_to_image(self):
        from test_flow import Txt2Img
        p = Txt2Img()
        p.distilled_cfg_scale, p.steps, p.sampler_name, p.cfg_scale, p.scheduler = 12.0, 6, "Euler", 1.0, "Simple"
        cond = self.run_still(p)
        request = p.h3_request
        self.assertEqual((request.variant, request.mode, request.frames, request.audio_shift), (H3_IMAGE, "fl2va", 1, 1.0))
        self.assertEqual(p.distilled_cfg_scale, 1.0)
        # MiniMax's reference recipe: Simple at 6 steps lands on the grid the file declares
        self.assertIsNone(getattr(p, "sampler_noise_scheduler_override", None))
        schedule = forge_stubs.simple_schedule(self.engine.forge_objects.unet.model.predictor, 6)
        self.assertEqual(schedule.tolist(), list(torch.tensor(self.grid)))
        self.assertEqual(p.extra_generation_params["H3 Variant"], "MiniMax-H3-Image")
        self.assertNotIn("H3 Sigmas", p.extra_generation_params)
        self.assertNotIn("H3 Audio shift", p.extra_generation_params)
        dit = self.engine.forge_objects.unet.model.diffusion_model
        self.assertEqual(dit.pdd_sigmas, self.grid)
        generation = self.engine.generation
        self.assertEqual((generation.shapes.video[2], generation.shapes.audio[-1], generation.audio_scale), (1, 0, 1.0))
        out = dit(p.modified_noise, torch.tensor([schedule[2] * 1000]), cond[0].unsqueeze(0),
                  {"sampling_sigmas": schedule})
        self.assertEqual(out.shape, p.modified_noise.shape)
        self.assertTrue(torch.isfinite(out).all())
        image = self.engine.decode_first_stage(p.modified_noise)
        self.assertEqual(tuple(image.shape), (1, 3, p.height, p.width))
        self.assertIsNone(generation.waveform)

    def test_forge_schedules_follow_the_grid_at_any_step_count(self):
        # every Schedule type is the user's to pick (#8); Forge's own read the table, which follows the grid
        from test_flow import Txt2Img
        p = Txt2Img()
        p.steps, p.sampler_name, p.cfg_scale, p.scheduler = 8, "Euler", 1.0, "Simple"
        cond = self.run_still(p)
        self.assertIsNone(getattr(p, "sampler_noise_scheduler_override", None))
        schedule = forge_stubs.simple_schedule(self.engine.forge_objects.unet.model.predictor, 8)
        self.assertAlmostEqual(float(schedule[0]), 1.0, places=6)
        self.assertTrue(bool((schedule[1:] < schedule[:-1]).all()))
        dit = self.engine.forge_objects.unet.model.diffusion_model
        self.assertEqual(dit.pdd_sigmas, self.grid)
        for step in (0, 7):
            out = dit(p.modified_noise, torch.tensor([schedule[step] * 1000]), cond[0].unsqueeze(0),
                      {"sampling_sigmas": schedule})
            self.assertTrue(torch.isfinite(out).all())

    def test_an_h3_image_schedule_runs_as_forge_runs_any_schedule(self):
        # aoleg's schedules (#8, his fork's 0.11.0): Forge calls them and writes the Schedule type, the heads stay on
        # the grid
        from test_flow import Txt2Img
        for label in ("H3-Image 8-step", "h3_image_8_softer", "H3-Image 6-step", "P-H3-Image"):
            p = Txt2Img()
            p.steps, p.sampler_name, p.cfg_scale, p.scheduler = 8, "Heun", 1.0, label
            self.run_still(p)
            self.assertIsNone(getattr(p, "sampler_noise_scheduler_override", None), label)
            self.assertNotIn("H3 Sigmas", p.extra_generation_params)
            self.assertEqual(p.extra_generation_params["H3 Variant"], "MiniMax-H3-Image")
            self.assertEqual(self.engine.forge_objects.unet.model.diffusion_model.pdd_sigmas, self.grid)

    def test_a_still_reserves_its_whole_sequence(self):
        # Forge's estimate from a single frame is too small next to a resident text encoder (#8, aoleg's fork)
        from test_flow import Txt2Img

        from forge_h3.native.engine import (
            STILL_BYTES_PER_TOKEN,
            STILL_FIXED_BYTES,
            STILL_TEXT_TOKENS,
            still_decode_memory,
            still_sampling_tokens,
        )
        self.run_still(Txt2Img())
        generation = self.engine.generation
        # 96x64: a 4x6 latent, 2x3 patch rows, no audio
        self.assertEqual(still_sampling_tokens(generation), 6 + STILL_TEXT_TOKENS)
        self.assertEqual(self.engine.forge_objects.unet.extra_preserved_memory_during_sampling,
                         (6 + STILL_TEXT_TOKENS) * STILL_BYTES_PER_TOKEN + STILL_FIXED_BYTES)
        self.assertGreater(still_decode_memory(generation.shapes), 3 * 96 * 64 * 4)

    def test_editing_takes_the_pictures_at_their_reference_sizes(self):
        from test_flow import Img2Img
        p = Img2Img(gallery=Image.new("RGB", (100, 50), "blue"))
        # every copy the engine and integration.py may hold: other tests' sys.modules patches can leave several
        copies = {id(m): m for m in (sys.modules["forge_h3.native.engine"].h3_image, sys.modules["forge_h3.native"].h3_image,
                                     importlib.import_module("forge_h3.native.h3_image"))}
        with contextlib.ExitStack() as stack:
            for module in copies.values():
                stack.enter_context(patch.object(module, "REF_SHORT_EDGE", 64))
                stack.enter_context(patch.object(module, "REF_VAE_MAX_SHORT_EDGE", 128))
            self.run_still(p)
            self.assertEqual((p.h3_request.mode, p.h3_request.references), ("ref2va", 2))
            # the img2img input (50x50) and the gallery picture (100x50), each to a 64 short edge for the VAE
            self.assertEqual([tuple(image.shape[1:3]) for image in p.h3_references], [(64, 64), (64, 128)])
            self.assertEqual([tuple(image.shape[1:3]) for image in self.engine.text_processing_engine_h3.images],
                             [(64, 64), (64, 128)])
            self.assertEqual(self.engine.text_processing_engine_h3.reserved_for, ([(64, 64), (64, 128)], []))
        refs = self.engine.generation.refs
        self.assertEqual([tuple(r["latent"].shape) for r in refs], [(1, 24, 1, 4, 4), (1, 24, 1, 4, 8)])
        # the references join the reserved sequence: 2x2 and 2x4 patch rows, and the prompt's vision blocks (the fake
        # text encoder places one of 3 tokens) - aoleg's fork, 0.14.3
        from forge_h3.native.engine import (
            STILL_BYTES_PER_TOKEN,
            STILL_TEXT_TOKENS,
            still_sampling_tokens,
        )
        self.assertEqual(self.engine.generation.vision_spans, [(0, 3)])
        self.assertEqual(still_sampling_tokens(self.engine.generation), 6 + 4 + 8 + 3 + STILL_TEXT_TOKENS)
        # the measured figure of aoleg's fork (0.14.2), not the former guess of 768 KiB
        self.assertEqual(STILL_BYTES_PER_TOKEN, 192 * 1024)

    def small_pictures(self, stack):
        # every copy of h3_image the engine and integration.py may hold, at toy reference sizes
        copies = {id(m): m for m in (sys.modules["forge_h3.native.engine"].h3_image, sys.modules["forge_h3.native"].h3_image,
                                     importlib.import_module("forge_h3.native.h3_image"))}
        for module in copies.values():
            stack.enter_context(patch.object(module, "REF_SHORT_EDGE", 64))
            stack.enter_context(patch.object(module, "REF_VAE_MAX_SHORT_EDGE", 128))

    def test_a_blank_reference_is_a_black_picture_for_its_window(self):
        # aoleg's fork (0.17.0 to 0.18.3): a black <Picture 1> in text to image, from 33% of the denoising by default
        from test_flow import Txt2Img
        text = self.engine.text_processing_engine_h3
        dit = self.engine.forge_objects.unet.model.diffusion_model
        with contextlib.ExitStack() as stack:
            self.small_pictures(stack)
            p = Txt2Img()
            p.steps, p.sampler_name, p.cfg_scale, p.scheduler = 6, "H3-Image LCM", 1.0, "Simple"
            cond = self.run_still(p, True, 33, 100)
            # one black picture: the text encoder sees it and the DiT gets its latent as a reference; not an edit
            self.assertEqual(len(text.images), 1)
            self.assertEqual(float(text.images[0].max()), 0.0)
            self.assertEqual(len(self.engine.generation.refs), 1)
            self.assertEqual(p.h3_request.mode, "fl2va")
            self.assertEqual(p.extra_generation_params["H3 Blank reference"], "33-100%")
            self.assertNotIn("H3 References", p.extra_generation_params)
            p.clear_prompt_cache.assert_called()
            # part of the denoising: both prompts in one conditioning, and the window as the grid's noise levels
            self.assertTrue(text.plain_too)
            self.assertEqual(cond[0].shape[0], 11)
            sigma_from, sigma_to = self.engine.generation.blank
            self.assertEqual(sigma_to, 0.0)
            self.assertTrue(self.grid[2] < sigma_from < self.grid[1])
            # either side of the window: the plain prompt alone, then the picture and its reference rows
            schedule = torch.tensor(self.grid)
            dit._layouts.clear()
            for step in (0, 3):
                out = dit(p.modified_noise, torch.tensor([self.grid[step] * 1000]), cond[0].unsqueeze(0),
                          {"sampling_sigmas": schedule})
                self.assertTrue(torch.isfinite(out).all())
            kinds = sorted(tuple(segment[0] for segment in layout.segments) for layout in dit._layouts.values())
            self.assertEqual(len(kinds), 2)
            self.assertNotEqual(kinds[0], kinds[1])
            # the whole denoising: an edit of the black picture at every step, one prompt and no window
            p = Txt2Img()
            cond = self.run_still(p, True, 0, 100)
            self.assertFalse(text.plain_too)
            self.assertEqual(cond[0].shape[0], 7)
            self.assertIsNone(self.engine.generation.blank)
            self.assertEqual(len(self.engine.generation.refs), 1)
            self.assertEqual(p.extra_generation_params["H3 Blank reference"], "0-100%")
        # off: no picture, and the infotext says so for the paste
        p = Txt2Img()
        self.run_still(p, False, 33, 100)
        self.assertEqual((text.images, self.engine.generation.refs), ([], []))
        self.assertIsNone(self.engine.blank_window)
        self.assertEqual(p.extra_generation_params["H3 Blank reference"], "off")
        # an API call without the panel's arguments: off as well
        p = Txt2Img()
        self.run_still(p)
        self.assertEqual(self.engine.generation.refs, [])

    def test_lcm_noise_settings_reach_the_infotext_only_off_their_defaults(self):
        # aoleg's fork, 0.15.0: under the settings' infotext names, so pasting the infotext sets them back
        from test_flow import Txt2Img
        opts = sys.modules["modules.shared"].opts
        p = Txt2Img()
        p.sampler_name = "H3-Image LCM"
        self.run_still(p)
        self.assertNotIn("H3 LCM noise first", p.extra_generation_params)
        opts.h3_lcm_noise_first, opts.h3_lcm_noise_last = 1.2, 0.9
        self.addCleanup(lambda: [delattr(opts, name) for name in ("h3_lcm_noise_first", "h3_lcm_noise_last")])
        p = Txt2Img()
        p.sampler_name = "H3-Image LCM"
        self.run_still(p)
        self.assertEqual((p.extra_generation_params["H3 LCM noise first"], p.extra_generation_params["H3 LCM noise last"]),
                         ("1.2", "0.9"))
        # another sampler does not use them
        p = Txt2Img()
        p.sampler_name = "Euler a"
        self.run_still(p)
        self.assertNotIn("H3 LCM noise first", p.extra_generation_params)

    def test_only_an_edit_has_its_noise_shuffled(self):
        from test_flow import Img2Img, Txt2Img

        from forge_h3.native import edit_noise
        with contextlib.ExitStack() as stack:
            self.small_pictures(stack)
            runs = {}
            for name, p, blank in (("text", Txt2Img(), ()), ("blank", Txt2Img(), (True, 0, 100)), ("edit", Img2Img(), ())):
                torch.manual_seed(5)  # the stub RNG draws from torch
                self.run_still(p, *blank)
                runs[name] = p
        self.assertEqual([type(runs[name].rng).__name__ for name in runs], ["ImageRNG", "ImageRNG", "ShuffledRNG"])
        torch.testing.assert_close(runs["blank"].modified_noise, runs["text"].modified_noise, rtol=0, atol=0)
        key, shape = edit_noise.pictures_key(runs["edit"].h3_references), self.engine.generation.shapes.video
        self.assertGreater(key, 0)
        torch.testing.assert_close(runs["edit"].modified_noise, edit_noise.shuffle(runs["text"].modified_noise, key, shape),
                                   rtol=0, atol=0)

    def test_an_edit_keeps_its_own_pictures_with_the_blank_reference_on(self):
        from test_flow import Img2Img
        with contextlib.ExitStack() as stack:
            self.small_pictures(stack)
            p = Img2Img()
            self.run_still(p, True, 33, 100)
        self.assertEqual((p.h3_request.mode, p.h3_request.references), ("ref2va", 1))
        self.assertIsNone(self.engine.generation.blank)
        self.assertFalse(self.engine.text_processing_engine_h3.plain_too)
        self.assertNotIn("H3 Blank reference", p.extra_generation_params)

    def test_snapback_is_told_about_an_edit_of_picture_one_only(self):
        # the stand-alone Snapback extension (aoleg's fork, 0.21.0 and 0.21.1) asks the engine for every finished
        # picture; it reads version, reference (RGB, the picture's size), seen_size, preset and align
        from test_flow import Img2Img, Txt2Img
        with contextlib.ExitStack() as stack:
            self.small_pictures(stack)
            p = Img2Img()
            p.init_images = [Image.new("RGBA", (p.width * 2, p.height * 2), (255, 0, 0, 255))]
            self.run_still(p)
            result = Image.new("RGB", (p.width, p.height), "blue")
            info = self.engine.snapback_info(p, result)
            self.assertEqual({k: v for k, v in info.items() if k != "reference"},
                             {"version": 1, "seen_size": (int(p.h3_references[0].shape[2]), int(p.h3_references[0].shape[1])),
                              "preset": "h3image", "align": "affine"})
            self.assertEqual((info["reference"].mode, info["reference"].size), ("RGB", result.size))
            self.assertEqual(info["reference"].getpixel((0, 0)), (255, 0, 0))
            # inpainting, and an input image of other proportions (the result is laid out anew): left alone
            p.image_mask = Image.new("L", result.size)
            self.assertIsNone(self.engine.snapback_info(p, result))
            p = Img2Img()  # a 50x50 input for a 3:2 result
            self.run_still(p)
            self.assertIsNone(self.engine.snapback_info(p, Image.new("RGB", (p.width, p.height))))
            # text to image, with or without a blank reference: no picture was edited
            for blank in ((), (True, 0, 100)):
                p = Txt2Img()
                self.run_still(p, *blank)
                self.assertIsNone(self.engine.snapback_info(p, Image.new("RGB", (p.width, p.height))))

    def test_up_to_16_pictures(self):
        from test_flow import Img2Img
        p = Img2Img(references=[Image.new("RGB", (40, 40), "blue")] * 16)
        with self.assertRaisesRegex(H3Error, "MiniMax-H3-Image takes up to 16 reference pictures; 17 were given"):
            integration.before_process(p, "Still image", True)

    def test_video_is_rendered_as_a_still_and_audio_refused(self):
        from test_flow import Txt2Img
        p = Txt2Img()
        integration.before_process(p, "Video", True)
        self.assertEqual((p.h3_request.output, p.h3_request.variant), ("Still image", H3_IMAGE))
        with self.assertRaisesRegex(H3Error, "pictures only"):
            integration.before_process(Txt2Img(), "Still image", True, ref_audios=("voice.wav",))


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class ScheduleTests(unittest.TestCase):
    """The H3-Image schedules (aoleg's same-seed tests, #8): each ends its last model evaluation at sigma 0.42."""

    def test_the_8_step_curve(self):
        from forge_h3.native import schedules
        sigmas = schedules.eight_step(8, device="cpu")
        self.assertEqual(len(sigmas), 9)
        self.assertAlmostEqual(sigmas[0].item(), 1.0, places=6)
        self.assertAlmostEqual(sigmas[-2].item(), schedules.TAIL, places=6)
        self.assertEqual(sigmas[-1].item(), 0.0)
        self.assertTrue(bool((sigmas[1:] < sigmas[:-1]).all()))
        self.assertAlmostEqual(schedules.CURVE_SHIFT, 5.0690, places=3)
        # more steps sample the same curve, between the same ends
        finer = schedules.eight_step(16)
        self.assertEqual(len(finer), 17)
        self.assertAlmostEqual(finer[-2].item(), schedules.TAIL, places=6)

    def test_the_lists(self):
        from forge_h3.native import ph3, schedules
        self.assertEqual(schedules.eight_step_softer(8).tolist(),
                         list(torch.tensor(schedules.SOFTER_SIGMAS + (0.0,))))
        six = schedules.six_step(6)
        self.assertEqual(six.tolist(), list(torch.tensor(GRID[:5] + (schedules.TAIL, 0.0))))
        self.assertEqual(schedules.ph3_image(8).tolist(), list(torch.tensor(ph3.SIGMAS)))
        # another step count keeps both ends of the list
        for n in (3, 12):
            sigmas = schedules.eight_step_softer(n)
            self.assertEqual(len(sigmas), n + 1)
            self.assertAlmostEqual(sigmas[0].item(), 1.0, places=6)
            self.assertAlmostEqual(sigmas[-2].item(), schedules.TAIL, places=6)

    def test_found_by_name_or_label(self):
        from forge_h3.native import schedules
        self.assertEqual(schedules.find("h3_image_8")[1], "H3-Image 8-step")
        self.assertEqual(schedules.find("H3-Image 8-step softer")[0], "h3_image_8_softer")
        self.assertIsNone(schedules.find("Simple"))
        self.assertIsNone(schedules.find(None))

    def test_registered_with_forge(self):
        import dataclasses

        @dataclasses.dataclass
        class Scheduler:
            name: str
            label: str
            function: object

        simple = Scheduler("simple", "Simple", None)
        opts = types.SimpleNamespace(hide_schedulers=["H3-Image 6-step"])
        sd_schedulers = forge_stubs.module("modules.sd_schedulers", Scheduler=Scheduler, all_schedulers=[simple],
                                           schedulers=[simple], schedulers_map={"simple": simple, "Simple": simple},
                                           shared=types.SimpleNamespace(opts=opts))
        modules = forge_stubs.module("modules", sd_schedulers=sd_schedulers)
        with patch.dict(sys.modules, {"modules": modules, "modules.sd_schedulers": sd_schedulers}):
            from forge_h3.native import schedules
            schedules.register()
            schedules.register()
        self.assertEqual([s.label for s in sd_schedulers.all_schedulers],
                         ["Simple", "H3-Image 8-step", "H3-Image 8-step softer", "H3-Image 6-step", "P-H3-Image"])
        self.assertEqual([s.label for s in sd_schedulers.schedulers],
                         ["Simple", "H3-Image 8-step", "H3-Image 8-step softer", "P-H3-Image"])
        self.assertIs(sd_schedulers.schedulers_map["h3_image_8"], sd_schedulers.schedulers_map["H3-Image 8-step"])
        self.assertNotIn("H3-Image 6-step", sd_schedulers.schedulers_map)
        self.assertEqual(len(sd_schedulers.schedulers_map["P-H3-Image"].function(8, sigma_min=0.0, sigma_max=1.0,
                                                                                 device="cpu")), 9)


class FlowPredictor:
    """Forge's flow noise scaling: sigma * noise + (1 - sigma) * latent."""

    @staticmethod
    def noise_scaling(sigma, noise, latent):
        return sigma * noise + (1.0 - sigma) * latent


class FakeDenoiser:
    """Always predicts the same clean latent and records what it was given."""

    def __init__(self, clean):
        self.clean = clean
        self.calls = []
        self.inner_model = types.SimpleNamespace(predictor=FlowPredictor())

    def __call__(self, x, sigma, **kwargs):
        self.calls.append((x.clone(), float(sigma[0])))
        return self.clean.clone()


@unittest.skipIf(torch is None, "needs torch")
class LCMTests(unittest.TestCase):
    """The H3-Image LCM sampler (aoleg's fork, 0.12.0 and 0.15.0): LCM with a noise scale falling from 1.10 to 0.90,
    or from the two Settings values."""

    def test_the_noise_scale_runs_over_the_steps_that_add_noise(self):
        from forge_h3.native import lcm
        # Simple at 6 steps adds noise after the first five; the step to 0 adds none
        self.assertEqual([round(lcm.noise_scale(i, 5), 4) for i in range(5)], [1.10, 1.05, 1.00, 0.95, 0.90])
        self.assertEqual(lcm.noise_scale(0, 1), lcm.S_NOISE_START)
        self.assertEqual([lcm.noise_scale(i, 3, 1.5, 1.5) for i in range(3)], [1.5, 1.5, 1.5])

    def test_the_settings_are_read_and_clamped_to_the_slider_range(self):
        from forge_h3.native import lcm
        shared = types.SimpleNamespace(opts=types.SimpleNamespace())
        with patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=shared), "modules.shared": shared}):
            self.assertEqual(lcm.noise_settings(), (1.10, 0.90))
            shared.opts.h3_lcm_noise_first, shared.opts.h3_lcm_noise_last = 1.6, 0.7
            self.assertEqual(lcm.noise_settings(), (1.6, 0.7))
            shared.opts.h3_lcm_noise_first, shared.opts.h3_lcm_noise_last = 9.0, "x"
            self.assertEqual(lcm.noise_settings(), (2.0, 0.90))

    def test_explicit_scales_override_the_settings(self):
        from forge_h3.native.lcm import sample_h3_image_lcm
        clean = torch.zeros(1, 1, 2, 2)
        noise = torch.ones_like(clean)
        model = FakeDenoiser(clean)
        sample_h3_image_lcm(model, clean, torch.tensor([1.0, 0.5, 0.25, 0.0]), noise_sampler=lambda *_: noise,
                            s_noise=2.0, s_noise_end=0.5)
        torch.testing.assert_close(model.calls[1][0], 0.5 * 2.0 * noise)
        torch.testing.assert_close(model.calls[2][0], 0.25 * 0.5 * noise)

    def test_each_step_noises_the_clean_estimate_afresh(self):
        from forge_h3.native.lcm import sample_h3_image_lcm
        clean = torch.full((1, 2, 3, 3), 0.5)
        noise = torch.ones_like(clean)
        model = FakeDenoiser(clean)
        drawn, seen = [], []
        out = sample_h3_image_lcm(model, torch.randn_like(clean), torch.tensor([1.0, 0.75, 0.25, 0.0]),
                                  callback=lambda d: seen.append(d["i"]),
                                  noise_sampler=lambda s, s_next: drawn.append((float(s), float(s_next))) or noise)
        self.assertEqual([round(s, 4) for _, s in model.calls], [1.0, 0.75, 0.25])
        self.assertEqual((drawn, seen), ([(1.0, 0.75), (0.75, 0.25)], [0, 1, 2]))
        # three steps, two of them add noise: the scale runs 1.10 then 0.90 (the step to 0 adds none)
        torch.testing.assert_close(model.calls[1][0], 0.75 * 1.10 * noise + 0.25 * clean)
        torch.testing.assert_close(model.calls[2][0], 0.25 * 0.90 * noise + 0.75 * clean)
        torch.testing.assert_close(out, clean)

    def test_registered_with_forge(self):
        added = []
        sampler_data = lambda name, constructor, aliases, options: types.SimpleNamespace(  # noqa: E731
            name=name, constructor=constructor, aliases=aliases, options=options)
        made = []

        class KDiffusionSampler:
            def __init__(self, funcname, model):
                made.append((funcname, model))

        stubs = {
            "modules.sd_samplers": forge_stubs.module("modules.sd_samplers", add_sampler=added.append),
            "modules.sd_samplers_common": forge_stubs.module("modules.sd_samplers_common", SamplerData=sampler_data),
            "modules.sd_samplers_kdiffusion": forge_stubs.module("modules.sd_samplers_kdiffusion",
                                                                 KDiffusionSampler=KDiffusionSampler),
        }
        stubs["modules"] = forge_stubs.module("modules", **{k.split(".")[1]: v for k, v in stubs.items()})
        with patch.dict(sys.modules, stubs):
            from forge_h3.native import lcm
            lcm.register()
        self.assertEqual([(d.name, d.aliases) for d in added], [("H3-Image LCM", ["h3_image_lcm"])])
        added[0].constructor("model")
        self.assertEqual(made, [(lcm.sample_h3_image_lcm, "model")])


class PresetTests(unittest.TestCase):
    def test_the_h3i_preset(self):
        from enum import Enum

        class PresetArch(Enum):
            sd = 1

        shifts = {}

        def register(templates):
            for arch in PresetArch:
                for key in ("t2i_sampler", "t2i_step", "t2i_width", "i2i_width", "t2i_height", "i2i_height"):
                    templates[f"{arch.name}_{key}"] = types.SimpleNamespace(default=0)
                if arch in shifts:
                    templates[f"{arch.name}_t2i_dcfg"] = types.SimpleNamespace(default=shifts[arch])

        forge = forge_stubs.module("modules_forge.presets", PresetArch=PresetArch, SAMPLERS={}, SCHEDULERS={},
                                   STEPS={}, CFG={}, SHIFT=shifts, register=register)
        added = {}
        opts = types.SimpleNamespace(data_labels=added, add_option=lambda key, info: added.__setitem__(key, info))
        modules = forge_stubs.module("modules", shared=forge_stubs.module("modules.shared", opts=opts))
        patcher = patch.dict(sys.modules, {"modules_forge": forge_stubs.module("modules_forge", presets=forge),
                                           "modules_forge.presets": forge, "modules": modules,
                                           "modules.shared": modules.shared})
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("forge_h3.native.presets", None)
        self.addCleanup(sys.modules.pop, "forge_h3.native.presets", None)
        importlib.import_module("forge_h3.native.presets").register()
        h3i = PresetArch["h3i"]
        self.assertEqual((forge.SAMPLERS[h3i], forge.SCHEDULERS[h3i], forge.STEPS[h3i], forge.CFG[h3i]),
                         ("H3-Image LCM", "Simple", 6, 1.0))
        self.assertNotIn(h3i, forge.SHIFT)
        self.assertEqual({added[f"h3i_{k}"].default for k in ("t2i_width", "i2i_width", "t2i_height", "i2i_height")},
                         {2048})


@unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio is optional for CPU tests")
class PanelTests(unittest.TestCase):
    """The H3 panel when the selected files switch from H3 to MiniMax-H3-Image (real Gradio blocks, as in test_ph3)."""

    def test_image_files_lock_still_image_and_bring_the_h3i_settings(self):
        import gradio as gr

        from forge_h3 import ui
        h3, h3i = compact_headers("h3_headers.json.gz"), compact_headers("h3image_headers.json.gz")
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)

            def file(name, source):
                return checkpoint(root / f"{name}.safetensors", tensors(source[name]), source[name].get("__metadata__"))

            h3_dit, image_dit = file("minimax_h3_fl2va_pruned_int8_convrot", h3), file("minimax_h3_image_pruned_w4a8", h3i)
            h3_files = [file(n, h3) for n in (H3_TE, "minimax_h3_video_vae_fp16", "minimax_h3_audio_vae_fp32")]
            image_vae = file("minimax_h3_image_vae_fp16", h3i)
            infos = {name: types.SimpleNamespace(filename=str(path), title=name, name=name)
                     for name, path in (("H3", h3_dit), ("H3I", image_dit))}
            modules = types.ModuleType("modules")
            modules.shared = types.SimpleNamespace(opts=types.SimpleNamespace(h3i_t2i_cfg=1.0))
            modules.sd_models = types.SimpleNamespace(get_closet_checkpoint_match=infos.get)
            forge = types.ModuleType("modules_forge")
            forge.main_entry = types.SimpleNamespace(module_list={p.name: str(p) for p in h3_files + [image_vae]})
            presets = types.ModuleType("modules_forge.presets")
            presets.is_video = lambda preset: 1
            with patch.dict(sys.modules, {"modules": modules, "modules_forge": forge, "modules_forge.presets": presets}):
                ui.reset()
                self.addCleanup(ui.reset)
                with gr.Blocks() as demo:
                    for component in (gr.Dropdown(["Other", "H3", "H3I"], value="Other", elem_id="setting_sd_model_checkpoint"),
                                      gr.Dropdown([p.name for p in h3_files + [image_vae]], multiselect=True,
                                                  elem_id="setting_sd_modules"),
                                      gr.Dropdown(["h3", "h3i"], value="h3i", elem_id="forge_ui_preset"),
                                      gr.Slider(1, 8, value=1, elem_id="txt2img_batch_size"),
                                      gr.Slider(1, 128, value=1, elem_id="txt2img_batch_count"),
                                      gr.Dropdown(["Euler", "Res Multistep"], value="Euler", elem_id="txt2img_sampling"),
                                      gr.Dropdown(["Simple"], value="Simple", elem_id="txt2img_scheduler"),
                                      gr.Slider(1, 24, value=1, elem_id="txt2img_cfg_scale")):
                        ui.capture(component)
                    ui.Panel(False)
                    ui.bind_all()
                fn = next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "update")
                native = (1, 1, "Euler", "Simple", 1)
                enter = fn("H3I", "Video", [H3_TE + ".safetensors", image_vae.name], {"active": False}, *native, "h3i")
                self.assertIn("MiniMax-H3-Image", enter[6])
                # the last three outputs: Output, the Blank reference accordion (MiniMax-H3-Image only), Better sound
                self.assertEqual((enter[-3]["value"], enter[-3]["interactive"]), ("Still image", False))
                self.assertTrue(enter[-2]["visible"])
                self.assertFalse(enter[-1]["visible"])
                self.assertEqual([enter[i]["value"] for i in (11, 12, 13)], ["H3-Image LCM", "Simple", 1.0])
                self.assertIn("MiniMax-H3-Image makes still images", enter[5])
                self.assertFalse(enter[1]["visible"] or enter[2]["visible"] or enter[4]["visible"])
                # back to H3 with its files: the h3 preset's settings and Output free again, no Blank reference
                back = fn("H3", "Still image", [p.name for p in h3_files], enter[7], *native, "h3i")
                self.assertEqual([back[i]["value"] for i in (11, 12, 13)], ["Res Multistep", "Simple", 1.0])
                self.assertEqual(back[-3], {"__type__": "update", "interactive": True})
                self.assertFalse(back[-2]["visible"])


if __name__ == "__main__":
    unittest.main()
