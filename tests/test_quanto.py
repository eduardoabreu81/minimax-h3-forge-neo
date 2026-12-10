"""Wan2GP's quanto int8 build of H3's text encoder (native/quanto.py): renamed to the layout of Comfy-Org's int8 file,
each quantized linear marked as int8_tensorwise with per-row scales, and the same weights once dequantized.

On the published file, layers 3 and 40 of the language model and block 5 of the vision tower came within 1.1% (relative
norm) of Wan2GP's bf16 build of the same encoder, the usual int8 per-row error; its input and output scales are all 1.
"""

import json
import unittest

try:
    import torch
except ImportError:
    torch = None

# patches.TE_KEYS: what the loader recognizes H3's text encoder by
TE_KEYS = ("visual.deepstack_merger_list.0.norm.weight", "model.layers.49.self_attn.q_proj.weight")


@unittest.skipIf(torch is None, "needs torch")
class QuantoTests(unittest.TestCase):
    def quanto_file(self):
        torch.manual_seed(0)
        weight = torch.randn(8, 16)
        scale = weight.abs().amax(dim=1, keepdim=True) / 127
        data = torch.round(weight / scale).clamp(-127, 127).to(torch.int8)
        sd = {"language_model.embed_tokens.weight": torch.randn(4, 16, dtype=torch.bfloat16),
              "language_model.layers.49.input_layernorm.weight": torch.ones(16, dtype=torch.bfloat16),
              "visual.deepstack_merger_list.0.norm.weight": torch.ones(16, dtype=torch.bfloat16)}
        for layer in ("language_model.layers.49.self_attn.q_proj", "visual.blocks.0.attn.qkv"):
            sd[f"{layer}.weight._data"] = data
            sd[f"{layer}.weight._scale"] = scale.to(torch.bfloat16)
            sd[f"{layer}.input_scale"] = torch.ones((), dtype=torch.bfloat16)
            sd[f"{layer}.output_scale"] = torch.ones((), dtype=torch.bfloat16)
        return sd, weight

    def test_layout_of_comfy_orgs_int8_file(self):
        from forge_h3.native import quanto
        sd, _ = self.quanto_file()
        self.assertTrue(quanto.is_quanto(sd))
        out = quanto.convert_text_encoder(sd)
        self.assertFalse(quanto.is_quanto(out))
        self.assertTrue(all(k in out for k in TE_KEYS))
        self.assertEqual(sorted(k for k in out if "q_proj" in k),
                         ["model.layers.49.self_attn.q_proj.comfy_quant", "model.layers.49.self_attn.q_proj.weight",
                          "model.layers.49.self_attn.q_proj.weight_scale"])
        self.assertFalse([k for k in out if k.endswith((".input_scale", ".output_scale")) or k.startswith("language_model.")])
        for layer in ("model.layers.49.self_attn.q_proj", "visual.blocks.0.attn.qkv"):
            marker = json.loads(bytes(out[f"{layer}.comfy_quant"].tolist()).decode("utf-8"))
            self.assertEqual(marker, {"format": "int8_tensorwise"})
            self.assertEqual(out[f"{layer}.weight"].dtype, torch.int8)
            # Forge reads a (out, 1) float scale as per-row (operations_mixed_precision: module._per_row)
            self.assertEqual((out[f"{layer}.weight_scale"].dtype, tuple(out[f"{layer}.weight_scale"].shape)),
                             (torch.float32, (8, 1)))
        # the weight stays the file's tensor, not a copy
        self.assertIs(out["model.layers.49.self_attn.q_proj.weight"], sd["language_model.layers.49.self_attn.q_proj.weight._data"])

    def test_same_weights_once_dequantized(self):
        from forge_h3.native import quanto
        sd, weight = self.quanto_file()
        out = quanto.convert_text_encoder(sd)
        layer = "model.layers.49.self_attn.q_proj"
        # comfy_kitchen's int8 dequantization: q.float() * scale
        forge = out[f"{layer}.weight"].float() * out[f"{layer}.weight_scale"]
        torch.testing.assert_close(forge, quanto.dequantize(sd["language_model.layers.49.self_attn.q_proj.weight._data"],
                                                            sd["language_model.layers.49.self_attn.q_proj.weight._scale"],
                                                            torch.float32), rtol=0, atol=0)
        self.assertLess(float((forge - weight).norm() / weight.norm()), 0.02)

    def test_other_files_are_left_alone(self):
        from forge_h3.native import quanto
        comfy = {"model.layers.49.self_attn.q_proj.weight": torch.zeros(2, 2, dtype=torch.int8),
                 "model.layers.49.self_attn.q_proj.weight_scale": torch.ones(2, 1)}
        self.assertFalse(quanto.is_quanto(comfy))
