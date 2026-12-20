"""On-the-fly LoRAs as low-rank terms on the INT8 layers (native/lora.py), with stand-ins for Forge Neo's pieces."""

import types
import unittest

try:
    import comfy_kitchen  # noqa: F401
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None


class Adapter:
    """Forge's LoRAAdapter: weights = (up, down, alpha, mid, dora_scale, reshape)."""
    name = "lora"

    def __init__(self, up, down, alpha=None, mid=None, dora_scale=None):
        self.weights = (up, down, alpha, mid, dora_scale, None)


class OnlineLoRAPatch:
    """Forge's OnlineLoRAPatch: merges its LoRA into the dequantized weight at every call."""

    def __init__(self, adapter, strength=1.0, strength_model=1.0):
        self.patch = [[strength, adapter, strength_model, None, None]]

    def __call__(self, weight):
        strength, adapter, strength_model, _, _ = self.patch[0]
        up, down, alpha = adapter.weights[:3]
        scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
        return weight * strength_model + scale * up @ down


class LowVramPatch:
    """Forge's LowVramPatch: on an offloaded layer, merges every patch the model's table holds for its key."""

    def __init__(self, key, patches):
        self.key, self.patches = key, patches

    def __call__(self, weight):
        for strength, adapter, strength_model, _, _ in self.patches[self.key]:
            up, down, alpha = adapter.weights[:3]
            scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
            weight = weight * strength_model + scale * up @ down
        return weight


if torch is not None:
    class QuantLinear(nn.Linear):
        """Forge's mixed-precision Linear: the quantized kernel without weight_function, a merged weight with it."""
        layout_type = "TensorCoreINT8Layout"

        def __init__(self, n_in, n_out):
            super().__init__(n_in, n_out, bias=False)
            self.weight_function, self.bias_function = [], []
            self.int8_calls = self.merged_calls = 0

        def forward(self, x):
            if not self.weight_function:
                self.int8_calls += 1
                return F.linear(x, self.weight)
            self.merged_calls += 1
            weight = self.weight
            for function in self.weight_function:
                weight = function(weight)
            return F.linear(x, weight)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class LowRankTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Sequential(QuantLinear(32, 48), nn.ReLU(), QuantLinear(48, 16))
        self.x = torch.randn(5, 32)

    def lora(self, n_out, n_in, rank=4, **kwargs):
        return OnlineLoRAPatch(Adapter(torch.randn(n_out, rank), torch.randn(rank, n_in), **kwargs.pop("adapter", {})), **kwargs)

    def run_both(self):
        from forge_h3.native import lora
        merged = self.model(self.x)
        with lora.low_rank(self.model) as moved:
            low_rank = self.model(self.x)
        return merged, low_rank, moved

    def test_plain_loras_keep_the_int8_path_with_the_same_result(self):
        first, second = self.model[0], self.model[2]
        first.weight_function = [self.lora(48, 32, adapter={"alpha": 8.0}, strength=0.7), self.lora(48, 32)]
        second.weight_function = [self.lora(16, 48)]
        functions = list(first.weight_function)
        merged, low_rank, moved = self.run_both()
        self.assertEqual(moved, 2)
        self.assertTrue(torch.allclose(merged, low_rank, atol=1e-4), float((merged - low_rank).abs().max()))
        self.assertEqual((first.int8_calls, first.merged_calls), (1, 1))
        # Forge's own state is back after the forward, and the layer is plain again outside it
        self.assertEqual(first.weight_function, functions)
        self.assertFalse(first.forward.active)
        self.model(self.x)
        self.assertEqual(first.merged_calls, 2)

    def test_other_patches_stay_on_forges_path(self):
        first, second = self.model[0], self.model[2]
        first.weight_function = [self.lora(48, 32, adapter={"dora_scale": torch.ones(48, 1)})]
        second.weight_function = [self.lora(16, 48, strength_model=0.5)]
        merged, low_rank, moved = self.run_both()
        self.assertEqual(moved, 0)
        self.assertTrue(torch.equal(merged, low_rank))
        self.assertEqual((first.int8_calls, second.int8_calls), (0, 0))

    def test_a_lora_made_for_another_shape_stays_on_forges_path(self):
        # an adaLN LoRA of the other H3 build (pruned or full) reads another input width: no low-rank matmul for it
        first, second = self.model[0], self.model[2]
        first.weight_function = [self.lora(48, 8)]
        second.weight_function = [self.lora(16, 48)]
        from forge_h3.native import lora
        with lora.low_rank(self.model) as moved:
            self.assertEqual(moved, 1)
            self.assertEqual(first.weight_function[0].patch[0][1].weights[1].shape[1], 8)
        self.assertFalse(isinstance(first.__dict__.get("forward"), lora.LowRankForward))

    def test_a_new_lora_set_or_none_is_picked_up(self):
        from forge_h3.native import lora
        first = self.model[0]
        first.weight_function = [self.lora(48, 32)]
        self.run_both()
        first.weight_function = [self.lora(48, 32, strength=2.0)]
        merged, low_rank, _ = self.run_both()
        self.assertTrue(torch.allclose(merged, low_rank, atol=1e-4))
        first.weight_function = []
        plain = self.model(self.x)
        with lora.low_rank(self.model) as moved:
            self.assertEqual(moved, 0)
            self.assertTrue(torch.equal(self.model(self.x), plain))

    def test_layers_that_are_not_quantized_are_left_alone(self):
        from forge_h3.native import lora
        layer = nn.Linear(32, 8, bias=False)
        layer.weight_function, layer.bias_function = [self.lora(8, 32)], []
        with lora.low_rank(nn.Sequential(layer)) as moved:
            self.assertEqual(moved, 0)

    def low_vram(self, key, *entries):
        # entries: (adapter kwargs, strength) per LoRA, as add_patches stores them in the model's patch table
        patches = {key: []}
        for adapter, strength in entries:
            n_out, n_in = adapter.pop("shape")
            up, down = torch.randn(n_out, 4), torch.randn(4, n_in)
            patches[key].append((strength, Adapter(up, down, **adapter), 1.0, None, None))
        return LowVramPatch(key, patches)

    def test_offloaded_layers_keep_the_quantized_path_too(self):
        # Never OOM's "always offload" (or a partial load) leaves a LowVramPatch on every LoRA-patched layer
        first, second = self.model[0], self.model[2]
        first.weight_function = [self.low_vram("0.weight", ({"shape": (48, 32), "alpha": 8.0}, 0.7), ({"shape": (48, 32)}, 1.0))]
        second.weight_function = [self.low_vram("2.weight", ({"shape": (16, 48)}, 1.0))]
        merged, low_rank, moved = self.run_both()
        self.assertEqual(moved, 2)
        self.assertTrue(torch.allclose(merged, low_rank, atol=1e-4), float((merged - low_rank).abs().max()))
        self.assertEqual((first.int8_calls, second.int8_calls), (1, 1))

    def test_offloaded_layers_with_other_patches_stay_on_forges_path(self):
        first = self.model[0]
        patch = self.low_vram("0.weight", ({"shape": (48, 32)}, 1.0))
        up, down = patch.patches["0.weight"][0][1].weights[:2]
        # a PDD head bank carries a reshape
        reshaped = Adapter(up, down)
        reshaped.weights = (up, down, None, None, None, [48, 32])
        patch.patches["0.weight"].append((1.0, reshaped, 1.0, None, None))
        first.weight_function = [patch]
        _, _, moved = self.run_both()
        self.assertEqual(moved, 0)
        self.assertEqual(first.int8_calls, 0)

    def test_a_changed_patch_table_is_picked_up(self):
        first = self.model[0]
        patch = self.low_vram("0.weight", ({"shape": (48, 32)}, 1.0))
        first.weight_function = [patch]
        self.run_both()
        # same LowVramPatch object, new LoRA strength in the model's table
        _, adapter, *rest = patch.patches["0.weight"][0]
        patch.patches["0.weight"] = [(2.0, adapter, *rest)]
        merged, low_rank, _ = self.run_both()
        self.assertTrue(torch.allclose(merged, low_rank, atol=1e-4), float((merged - low_rank).abs().max()))

    def test_an_offloaded_layer_does_not_keep_its_lora_on_the_gpu(self):
        from forge_h3.native import lora
        terms = [(torch.randn(4, 32), torch.randn(8, 4), 1.0, None)]
        offloaded = types.SimpleNamespace(forward=lambda x: torch.zeros(x.shape[0], 8),
                                          weight=types.SimpleNamespace(device=torch.device("meta")))
        hook = lora.LowRankForward(offloaded)
        hook.set_terms(("k",), terms)
        hook.active = True
        hook(self.x)
        self.assertEqual(hook._cache, {})
        resident = types.SimpleNamespace(forward=offloaded.forward, weight=torch.zeros(8, 32))
        hook = lora.LowRankForward(resident)
        hook.set_terms(("k",), terms)
        hook.active = True
        hook(self.x)
        self.assertEqual(len(hook._cache), 1)

    def test_the_dit_forward_runs_its_loras_as_low_rank_terms(self):
        from test_native import tiny_dit

        from forge_h3.native.streams import Generation, stream_shapes
        model = tiny_dit(17)
        attn = model.blocks[0].attn
        layer = QuantLinear(256, 3 * 256)
        layer.weight.data.copy_(attn.qkv_proj.weight)
        layer.weight_function = [self.lora(3 * 256, 256)]
        shapes = stream_shapes(frames=22, width=96, height=64)
        model.generation = Generation(shapes=shapes, seed=1, audio_scale=4.0)
        packed = shapes.pack(torch.randn(shapes.video), torch.randn(shapes.audio))
        context = torch.randn(1, 7, 48)
        with torch.inference_mode():
            attn.qkv_proj = nn.Linear(256, 3 * 256, bias=False)
            attn.qkv_proj.weight.copy_(layer.weight_function[0](layer.weight))
            merged = model(packed, torch.tensor([700.0]), context)
            attn.qkv_proj = layer
            low_rank = model(packed, torch.tensor([700.0]), context)
        self.assertTrue(torch.allclose(merged, low_rank, atol=1e-4), float((merged - low_rank).abs().max()))
        self.assertEqual((layer.int8_calls, layer.merged_calls), (1, 0))


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class PieceTests(unittest.TestCase):
    def test_an_update_in_pieces_matches_the_whole_one_on_all_rows_and_on_a_row_range(self):
        from unittest.mock import patch

        from forge_h3.native import lora
        torch.manual_seed(1)
        low, up = torch.randn(23, 4), torch.randn(6, 4)
        for row in (None, 3):
            base = torch.randn(23, 12) if row is not None else torch.randn(23, 6)
            whole = lora._add_update(base.clone(), low, up, 0.7, row)
            with patch.object(lora, "ROWS", 5):
                pieces = lora._add_update(base.clone(), low, up, 0.7, row)
            expected = base.clone()
            target = expected if row is None else expected[:, row:row + 6]
            target += 0.7 * low @ up.T
            self.assertTrue(torch.allclose(whole, expected, atol=1e-5))
            self.assertTrue(torch.allclose(pieces, expected, atol=1e-5))
            if row is not None:
                self.assertTrue(torch.equal(pieces[:, :3], base[:, :3]) and torch.equal(pieces[:, 9:], base[:, 9:]))

    def test_the_reserve_follows_the_widest_quantized_layer_a_lora_patches(self):
        from forge_h3.native import lora
        root = nn.Module()
        root.fc1, root.fc2, root.plain = QuantLinear(8, 64), QuantLinear(64, 8), nn.Linear(8, 512)
        unet = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=root),
                                     patches={"diffusion_model.fc2.weight": [1], "diffusion_model.plain.weight": [1]},
                                     weight_wrapper_patches={"diffusion_model.fc1.weight": [1]})
        self.assertEqual(lora.reserve_bytes(unet), 2 * lora.piece_bytes(64))
        unet.weight_wrapper_patches, unet.patches = {}, {"diffusion_model.plain.weight": [1]}
        self.assertEqual(lora.reserve_bytes(unet), 0)  # merged into a layer that is not quantized: nothing on the fly

    def test_the_script_reserves_it_on_a_clone_of_the_unet(self):
        from forge_h3 import integration
        from forge_h3.native import lora

        class Patcher:
            def __init__(self, extra=0):
                self.extra = extra
                root = nn.Module()
                root.fc1 = QuantLinear(8, 64)
                self.model = types.SimpleNamespace(diffusion_model=root)
                self.patches, self.weight_wrapper_patches = {}, {"diffusion_model.fc1.weight": [1]}

            def clone(self):
                return Patcher(self.extra)

            def add_extra_preserved_memory_during_sampling(self, size):
                self.extra += size

        original = Patcher(5)
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=original)))
        integration._reserve_low_rank(p)
        self.assertIsNot(p.sd_model.forge_objects.unet, original)
        self.assertEqual((original.extra, p.sd_model.forge_objects.unet.extra), (5, 5 + 2 * lora.piece_bytes(64)))


if __name__ == "__main__":
    unittest.main()
