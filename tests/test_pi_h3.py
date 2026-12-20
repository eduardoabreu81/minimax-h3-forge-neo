"""Lakonik's pi-H3 adapter (Lakonik/pi-H3 pi_h3_1_5_4step_adapter): against the file's real header (tests/fixtures/
pi_h3_adapter_header.json.gz: names, dtypes, shapes and metadata, no weights), every LoRA pair and every whole tensor lands
on a weight of the pruned FL2VA DiT at its shape; the loader takes the whole tensors as set weights and refuses DWD files;
the set weights are checked against the checkpoint (shape, quantization, the adaLN basis signs); the schedule, the
detection among a generation's patches and the sampling setup."""

import gzip
import json
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import comfy_kitchen  # noqa: F401
    import torch
    import torch.nn as nn
except ImportError:
    torch = None

FIXTURES = Path(__file__).with_name("fixtures")


def adapter_header():
    with gzip.open(FIXTURES / "pi_h3_adapter_header.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)["pi_h3_1_5_4step_adapter"]


def pruned_dit():
    from test_h3_image import compact_headers

    from forge_h3.native.detect import detect
    from forge_h3.native.transformer import MiniMaxH3Model
    header = {k: v if k == "__metadata__" else {"dtype": v[0], "shape": v[1]}
              for k, v in compact_headers("h3_headers.json.gz")["minimax_h3_fl2va_pruned_int8_convrot"].items()}
    config = detect(header, metadata=header.get("__metadata__"))
    with torch.device("meta"):
        return MiniMaxH3Model(**config)


class FakePatcher:
    def __init__(self, patches=None, wrappers=None):
        self.patches = patches or {}
        self.weight_wrapper_patches = wrappers or {}


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class KeyMapTests(unittest.TestCase):
    def test_every_tensor_of_the_published_file_lands_on_a_pruned_fl2va_weight(self):
        from forge_h3.native import pi_h3
        from forge_h3.native.lora_keys import diffusers_key_map
        header = adapter_header()
        self.assertIn("policy_config", header["__metadata__"])
        model = pruned_dit()
        shapes = {f"diffusion_model.{k}": tuple(v.shape) for k, v in model.state_dict().items()}
        key_map = diffusers_key_map(model)
        names = [k for k in header if k != "__metadata__"]
        bases = sorted({k[: -len(".lora_A.weight")] for k in names if k.endswith(".lora_A.weight")})
        self.assertEqual(len(bases), 150)  # to_out.0, ff.net.0.proj and ff.net.2 of the 50 blocks
        for base in bases:
            with self.subTest(base):
                target = key_map[base]
                weight = target if isinstance(target, str) else target[0]
                self.assertEqual(header[f"{base}.lora_A.weight"][1][1], shapes[weight][1])
        whole = [k for k in names if ".lora_" not in k]
        self.assertEqual(len(whole), 57)  # 50 adaLN projections and 7 tensors of the final layer
        for name in whole:
            with self.subTest(name):
                self.assertTrue(pi_h3.is_whole(name))
                self.assertEqual(tuple(header[name][1]), shapes[key_map[name]])
                self.assertEqual(key_map["transformer." + name], key_map[name])

    def test_the_file_is_told_by_its_tensors_and_converted_to_set_weights(self):
        from forge_h3.native import pi_h3
        names = [k for k in adapter_header() if k != "__metadata__"]
        lora = dict.fromkeys(names, 0)
        self.assertTrue(pi_h3.is_adapter(lora))
        self.assertFalse(pi_h3.has_dwd(lora))
        self.assertFalse(pi_h3.is_adapter({k: 0 for k in names if ".lora_" in k}))
        converted = pi_h3.convert(lora)
        self.assertEqual(len(converted), len(lora))
        self.assertIn("norm_out.linear.weight.set_weight", converted)
        self.assertIn("transformer_blocks.49.adaln_proj.linear.weight.set_weight", converted)
        self.assertIn("transformer_blocks.3.attn.to_out.0.lora_A.weight", converted)
        self.assertEqual(sum(k.endswith(pi_h3.SET) for k in converted), 57)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.seen = []

    def original(self, lora, to_load, *args, **kwargs):
        # Forge Neo's load_lora: (patches, unmatched), with "<key>.set_weight" as a set patch
        self.seen.append(lora)
        patches = {to_load[x]: ("set", (lora[f"{x}.set_weight"],)) for x in to_load if f"{x}.set_weight" in lora}
        return patches, {}

    def test_the_whole_tensors_reach_forge_as_set_patches(self):
        from forge_h3.native import pi_h3
        weight = torch.ones(2, 2)
        lora = {"norm_out.linear.weight": weight, "transformer_blocks.0.adaln_proj.linear.weight": weight,
                "transformer_blocks.0.attn.to_out.0.lora_A.weight": weight}
        to_load = {"norm_out.linear.weight": "diffusion_model.final_layer.adaln_proj.linear.weight"}
        with patch("builtins.print"):
            patches, _ = pi_h3.wrap_load_lora(self.original)(lora, to_load)
        self.assertIs(patches["diffusion_model.final_layer.adaln_proj.linear.weight"][1][0], weight)

    def test_a_dwd_adapter_loads_nothing_and_other_loras_pass_unchanged(self):
        from forge_h3.native import pi_h3
        lora = {"norm_out.linear.weight": 0, "transformer_blocks.0.adaln_proj.linear.weight": 0,
                "transformer_blocks.0.attn.to_out.0.lora_A.weight": 0, "dwd_pixel_refiner.proj_out.weight": 0}
        with patch("builtins.print") as printed:
            pi_h3.wrap_load_lora(self.original)(lora, {})
        self.assertEqual(self.seen[-1], {})
        self.assertIn("DWD", printed.call_args[0][0])
        other = {"transformer_blocks.0.attn.to_q.lora_A.weight": 0}
        pi_h3.wrap_load_lora(self.original)(other, {})
        self.assertIs(self.seen[-1], other)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class CheckTests(unittest.TestCase):
    def model(self, rank=8):
        root = nn.Module()
        block = nn.Module()
        block.adaln_proj = nn.Module()
        block.adaln_proj.linear = nn.Linear(rank, 12)
        root.blocks = nn.ModuleList([block])
        root.final_layer = nn.Module()
        root.final_layer.adaln_proj = nn.Module()
        root.final_layer.adaln_proj.linear = nn.Linear(rank, 6)
        root.final_layer.video_out = nn.Linear(3, 4)
        return root

    def test_fitting_set_weights_pass_and_the_adaln_columns_take_the_checkpoints_signs(self):
        from forge_h3.native import pi_h3
        root = self.model()
        base = root.blocks[0].adaln_proj.linear.weight.detach()
        signs = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
        tuned = base * signs + 0.01 * torch.randn_like(base)
        head = torch.randn(4, 3)
        patches = {"diffusion_model.blocks.0.adaln_proj.linear.weight": ("set", (tuned,)),
                   "diffusion_model.final_layer.video_out.weight": ("set", (head,)),
                   "diffusion_model.blocks.0.attn.out_proj.weight": "a LoRA"}
        with patch("builtins.print"):
            out = pi_h3.check_patches(root, patches)
        aligned = out["diffusion_model.blocks.0.adaln_proj.linear.weight"][1][0]
        self.assertTrue(torch.allclose(aligned, tuned * signs))
        self.assertIs(out["diffusion_model.final_layer.video_out.weight"][1][0], head)
        self.assertEqual(out["diffusion_model.blocks.0.attn.out_proj.weight"], "a LoRA")

    def test_a_full_build_or_a_quantized_layer_refuses_the_whole_adapter(self):
        from forge_h3.native import pi_h3
        patches = {"diffusion_model.blocks.0.adaln_proj.linear.weight": ("set", (torch.zeros(12, 8),))}
        with patch("builtins.print") as printed:
            self.assertIsNone(pi_h3.check_patches(self.model(rank=16), patches))
        self.assertIn("pruned", printed.call_args[0][0])
        root = self.model()
        root.blocks[0].adaln_proj.linear.layout_type = "int8"
        with patch("builtins.print"):
            self.assertIsNone(pi_h3.check_patches(root, patches))
        self.assertIs(pi_h3.check_patches(root, {"w": "a LoRA"})["w"], "a LoRA")

    def test_forges_add_patches_gets_nothing_from_a_misfit_adapter(self):
        from forge_h3.native import pi_h3
        added = []
        add = pi_h3.wrap_add_patches(lambda self, patches, *a, **k: added.append(patches), lambda m: True)
        patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=self.model(rank=16)))
        with patch("builtins.print"):
            add(patcher, {"diffusion_model.blocks.0.adaln_proj.linear.weight": ("set", (torch.zeros(12, 8),))})
        self.assertEqual(added, [{}])


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class ScheduleAndDetectionTests(unittest.TestCase):
    def test_the_pi_flow_schedule_on_shift_12(self):
        from forge_h3.native import pi_h3
        self.assertTrue(torch.allclose(pi_h3.sigmas(2), torch.tensor([1.0, 6.0 / 7.0, 0.0])))
        self.assertTrue(torch.allclose(pi_h3.sigmas(4), torch.tensor([1.0, 0.967742, 0.9, 2.0 / 3.0, 0.0]), atol=1e-6))

    def test_the_adapter_is_found_by_its_set_patch_merged_or_on_the_fly(self):
        from forge_h3.native import pi_h3
        entry = (0.8, ("set", (torch.zeros(1),)), 1.0, None, None)
        self.assertEqual(pi_h3.strength(FakePatcher({pi_h3.MARK_KEY: [entry]})), 0.8)
        online = types.SimpleNamespace(patch=[entry])
        self.assertEqual(pi_h3.strength(FakePatcher(wrappers={pi_h3.MARK_KEY: [online]})), 0.8)
        self.assertEqual(pi_h3.strength(FakePatcher({pi_h3.MARK_KEY: [(1.0, "a LoRA", 1.0, None, None)]})), 0.0)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class SamplingSetupTests(unittest.TestCase):
    def run_setup(self, variant="h3", strength=1.0, steps=4, mode="fl2va"):
        from forge_h3 import integration
        from forge_h3.native import pi_h3
        patches = {pi_h3.MARK_KEY: [(strength, ("set", (torch.zeros(1),)), 1.0, None, None)]} if strength else {}
        shifts = []
        engine = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=FakePatcher(patches)),
                                       set_flow_shifts=lambda v, a: shifts.append((v, a)))
        p = types.SimpleNamespace(sd_model=engine, steps=steps, sampler_name="Euler", cfg_scale=1.0,
                                  extra_generation_params={}, sampler_noise_scheduler_override=None)
        with patch("builtins.print") as printed:
            integration._use_pi_h3(p, types.SimpleNamespace(variant=variant, mode=mode))
        return p, shifts, printed

    def test_the_adapter_takes_its_schedule_and_shifts(self):
        from forge_h3.native import pi_h3
        p, shifts, _ = self.run_setup()
        self.assertIs(p.sampler_noise_scheduler_override, pi_h3.sigmas)
        self.assertEqual(shifts, [(12.0, 3.0)])
        self.assertEqual(p.extra_generation_params[pi_h3.INFOTEXT], "flow shift 12 / 3")
        self.assertEqual(p.extra_generation_params["H3 Sigmas"], "pi-H3")
        _, _, printed = self.run_setup(steps=8, mode="ref2va")
        self.assertIn("2 or 4 steps", printed.call_args[0][0])

    def test_without_the_adapter_or_on_the_image_models_nothing_changes(self):
        for variant, strength in (("h3", 0.0), ("h3-image", 1.0), ("p-h3-image", 1.0)):
            p, shifts, _ = self.run_setup(variant, strength)
            self.assertIsNone(p.sampler_noise_scheduler_override)
            self.assertEqual(shifts, [])
            self.assertEqual(p.extra_generation_params, {})


if __name__ == "__main__":
    unittest.main()
