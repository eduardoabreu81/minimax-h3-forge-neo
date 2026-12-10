"""Wan2GP's pDMD LoRA (DeepBeepMeep/MiniMax-H3 loras/minimax_h3_pdmd_2nfe_bf16.safetensors) on MiniMax-H3-Image and
P-H3-Image: its diffusers names on H3's fused layers (against the file's real header, tests/fixtures/
pdmd_lora_header.json.gz: names, dtypes, shapes and metadata, no weights), the fused q/k/v and the swapped SwiGLU
halves checked numerically against the layers applied separately, merged by Forge or on the fly, the schedule it is
trained on, the output heads weighed by overlap, and the detection of the file among a generation's LoRAs."""

import gzip
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import comfy_kitchen  # noqa: F401
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None

FIXTURES = Path(__file__).with_name("fixtures")
GRID = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)


def pdmd_header():
    with gzip.open(FIXTURES / "pdmd_lora_header.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)["minimax_h3_pdmd_2nfe_bf16"]


class Adapter:
    """Forge's LoRAAdapter: weights = (up, down, alpha, mid, dora_scale, reshape)."""
    name = "lora"

    def __init__(self, up, down, alpha=None):
        self.weights = (up, down, alpha, None, None, None)

    def calculate_weight(self, weight, strength, function):
        # weight_adapter/lora.py: the update, through the patch's transform, added in place to the (narrowed) weight
        up, down, alpha = self.weights[:3]
        scale = alpha / down.shape[0] if alpha is not None else 1.0
        weight += function(strength * scale * (up @ down))
        return weight


def forge_merge(patches, weight):
    """Forge's merge_lora_to_weight for LoRA patches: (strength, adapter, strength_model, offset, transform)."""
    weight = weight.clone()
    for strength, adapter, _, offset, transform in patches:
        target = weight.narrow(offset[0], offset[1], offset[2]) if offset is not None else weight
        adapter.calculate_weight(target, strength, transform or (lambda a: a))
    return weight


class OnlineLoRAPatch:
    """Forge's OnlineLoRAPatch: one patch, merged into the dequantized weight at every call."""

    def __init__(self, entry):
        self.patch = [entry]

    def __call__(self, weight):
        return forge_merge(self.patch, weight)


if torch is not None:
    class QuantLinear(nn.Linear):
        """Forge's mixed-precision Linear: the quantized kernel without weight_function, a merged weight with it."""
        layout_type = "TensorCoreINT8Layout"

        def __init__(self, n_in, n_out):
            super().__init__(n_in, n_out, bias=False)
            self.weight_function, self.bias_function = [], []

        def forward(self, x):
            weight = self.weight
            for function in self.weight_function:
                weight = function(weight)
            return F.linear(x, weight)


def patches_for(key_map, lora, strength=1.0):
    """Forge's load_lora + add_patches for a diffusers LoRA dict: [(target, entry)] with the key map's targets."""
    out = []
    for key, target in key_map.items():
        if f"{key}.lora_A.weight" not in lora:
            continue
        adapter = Adapter(lora[f"{key}.lora_B.weight"], lora[f"{key}.lora_A.weight"])
        weight_key, offset, transform = (target, None, None) if isinstance(target, str) else (tuple(target) + (None,))[:3]
        out.append((weight_key, (strength, adapter, 1.0, offset, transform)))
    return out


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class KeyMapTests(unittest.TestCase):
    def test_every_tensor_of_the_published_file_lands_on_an_h3_image_layer(self):
        from test_h3_image import compact_headers

        from forge_h3.native.detect import detect
        from forge_h3.native.lora import SWAP_HALVES
        from forge_h3.native.lora_keys import diffusers_key_map
        from forge_h3.native.transformer import MiniMaxH3Model
        header = pdmd_header()
        self.assertEqual(header["__metadata__"]["lora_alpha"], header["__metadata__"]["lora_rank"])  # scale 1
        self.assertFalse(any(k.endswith(".alpha") for k in header))  # Forge then applies it at scale 1 too
        dit_header = {k: v if k == "__metadata__" else {"dtype": v[0], "shape": v[1]}
                      for k, v in compact_headers("h3image_headers.json.gz")["minimax_h3_image_pruned_int8_convrot"].items()}
        config = detect(dit_header, metadata=dit_header.get("__metadata__"))
        with torch.device("meta"):
            model = MiniMaxH3Model(**config)
        shapes = {f"diffusion_model.{k}": tuple(v.shape) for k, v in model.state_dict().items()}
        key_map = diffusers_key_map(model)
        bases = sorted({k[: -len(".lora_A.weight")] for k in header if k.endswith(".lora_A.weight")})
        self.assertEqual(len(bases), 312)
        self.assertEqual(sorted(k[: -len(".lora_B.weight")] for k in header if k.endswith(".lora_B.weight")), bases)
        targets = set()
        for base in bases:
            with self.subTest(base):
                self.assertIn(base, key_map)
                target = key_map[base]
                weight, offset, transform = (target, None, None) if isinstance(target, str) else (tuple(target) + (None,))[:3]
                out_rows, in_features = shapes[weight]
                down, up = header[f"{base}.lora_A.weight"][1], header[f"{base}.lora_B.weight"][1]
                self.assertEqual(down, [128, in_features])
                self.assertEqual(up[0], offset[2] if offset is not None else out_rows)
                self.assertEqual(up[1], 128)
                self.assertIs(transform, SWAP_HALVES if base.endswith(".ff.net.0.proj") else None)
                targets.add((weight, offset))
        # q, k and v each take their own third of the fused rows: no two tensors on the same rows
        self.assertEqual(len(targets), len(bases))
        qkv = [offset for weight, offset in targets if weight == "diffusion_model.blocks.7.attn.qkv_proj.weight"]
        self.assertEqual(sorted(qkv), [(0, 0, 7168), (0, 7168, 7168), (0, 14336, 7168)])
        # both refiner blocks and all 50 blocks
        self.assertEqual(key_map["transformer.token_refiner.refiner_blocks.1.ff.net.2"],
                         "diffusion_model.token_refiner.blocks.1.mlp.fc2.weight")
        self.assertEqual(key_map["transformer_blocks.49.attn.to_out.0"], "diffusion_model.blocks.49.attn.out_proj.weight")

    def test_the_hooked_key_map_adds_h3_names_only_for_an_h3_dit(self):
        from test_native import tiny_dit

        from forge_h3.native import lora_keys
        shared = {}

        def original(model, key_map=shared):
            key_map["diffusion_model.x"] = "diffusion_model.x.weight"
            return key_map

        hooked = lora_keys._hook_key_map(original)
        h3 = hooked(types.SimpleNamespace(diffusion_model=tiny_dit(17)))
        self.assertEqual(h3["transformer.transformer_blocks.0.attn.to_k"],
                         ("diffusion_model.blocks.0.attn.qkv_proj.weight", (0, 256, 256)))
        self.assertIn("diffusion_model.x", h3)
        # Forge's shared default dict keeps none of H3's names, and another model gets Forge's map as it is
        self.assertEqual(shared, {"diffusion_model.x": "diffusion_model.x.weight"})
        self.assertIs(hooked(types.SimpleNamespace(diffusion_model=nn.Linear(2, 2))), shared)

    def test_install_hooks_forges_functions_once(self):
        from forge_h3.native import lora_keys

        def keys(model, key_map={}):  # noqa: B006 (Forge's own signature)
            return key_map

        def load(model, clip, lora, strength_model, strength_clip, filename="default", online_mode=False):
            return model, clip

        forge_lora = types.ModuleType("backend.patcher.lora")
        forge_lora.model_lora_keys_unet = keys
        networks = types.ModuleType("networks")
        networks.model_lora_keys_unet, networks.load_lora_for_models = keys, load
        backend = types.ModuleType("backend")
        patcher = types.ModuleType("backend.patcher")
        patcher.lora, backend.patcher = forge_lora, patcher
        modules = {"backend": backend, "backend.patcher": patcher, "backend.patcher.lora": forge_lora, "networks": networks}
        with patch.dict(sys.modules, modules):
            lora_keys.install()
            hooked = (forge_lora.model_lora_keys_unet, networks.model_lora_keys_unet, networks.load_lora_for_models)
            lora_keys.install()
        self.assertEqual((forge_lora.model_lora_keys_unet, networks.model_lora_keys_unet, networks.load_lora_for_models), hooked)
        self.assertTrue(all(getattr(f, lora_keys.HOOKED) for f in hooked))
        self.assertIs(hooked[2].__wrapped__, load)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class FusedLayerTests(unittest.TestCase):
    HIDDEN, HEADS, HEAD_DIM, FFN, RANK = 32, 2, 8, 24, 4

    def setUp(self):
        from forge_h3.native.dit import MLP, Attention
        torch.manual_seed(0)
        self.attn = Attention(self.HIDDEN, self.HEADS, self.HEAD_DIM, 1e-6).double()
        self.mlp = MLP(self.HIDDEN, self.FFN).double()
        for p in (*self.attn.parameters(), *self.mlp.parameters()):
            nn.init.normal_(p, std=0.2)
        self.inner = self.HEADS * self.HEAD_DIM
        self.x = torch.randn(5, self.HIDDEN, dtype=torch.float64)

    def lora(self, n_out, n_in):
        return torch.randn(n_out, self.RANK, dtype=torch.float64), torch.randn(self.RANK, n_in, dtype=torch.float64)

    def key_map(self):
        from forge_h3.native.lora_keys import diffusers_key_map
        root = nn.Module()
        root.blocks = nn.ModuleList([nn.Module()])
        root.blocks[0].attn, root.blocks[0].mlp = self.attn, self.mlp
        return diffusers_key_map(root)

    def test_q_k_and_v_on_the_fused_projection_match_three_separate_projections(self):
        inner, weight = self.inner, self.attn.qkv_proj.weight.detach()
        parts = {p: self.lora(inner, self.HIDDEN) for p in "qkv"}
        lora = {}
        for p, (up, down) in parts.items():
            lora[f"transformer.transformer_blocks.0.attn.to_{p}.lora_B.weight"] = up
            lora[f"transformer.transformer_blocks.0.attn.to_{p}.lora_A.weight"] = down
        patches = patches_for(self.key_map(), lora, strength=0.7)
        self.assertEqual({target for target, _ in patches}, {"diffusion_model.blocks.0.attn.qkv_proj.weight"})
        entries = [entry for _, entry in patches]
        # the three LoRAs applied separately, each to its own projection (the trainer's to_q / to_k / to_v)
        separate = torch.cat([F.linear(self.x, weight[i * inner:(i + 1) * inner] + 0.7 * up @ down)
                              for i, (up, down) in enumerate(parts[p] for p in "qkv")], dim=-1)
        # merged by Forge with its row offsets
        merged = F.linear(self.x, forge_merge(entries, weight))
        torch.testing.assert_close(merged, separate)
        # the same update as one LoRA: the downs stacked, the ups block-diagonal (Wan2GP's own conversion)
        down = torch.cat([parts[p][1] for p in "qkv"])
        up = torch.block_diag(*(parts[p][0] for p in "qkv"))
        torch.testing.assert_close(F.linear(self.x, weight + 0.7 * up @ down), separate)
        # on the fly: the quantized matmul and three low-rank terms on their rows
        from forge_h3.native import lora as low_rank_lora
        layer = QuantLinear(self.HIDDEN, 3 * inner).double()
        layer.weight.data.copy_(weight)
        layer.weight_function = [OnlineLoRAPatch(entry) for entry in entries]
        holder = nn.Module()
        holder.layer = layer
        with low_rank_lora.low_rank(holder) as swapped:
            on_the_fly = layer(self.x)
        self.assertEqual(swapped, 1)
        torch.testing.assert_close(on_the_fly, separate)
        self.assertEqual(len(layer.weight_function), 3)  # Forge's own patches are back

    def test_the_diffusers_swiglu_projection_swaps_its_halves_onto_fc1(self):
        from forge_h3.native import lora as low_rank_lora
        fc1, fc2 = self.mlp.fc1.weight.detach(), self.mlp.fc2.weight.detach()
        (up1, down1), (up2, down2) = self.lora(2 * self.FFN, self.HIDDEN), self.lora(self.HIDDEN, self.FFN)
        lora = {"transformer_blocks.0.ff.net.0.proj.lora_B.weight": up1, "transformer_blocks.0.ff.net.0.proj.lora_A.weight": down1,
                "transformer_blocks.0.ff.net.2.lora_B.weight": up2, "transformer_blocks.0.ff.net.2.lora_A.weight": down2}
        # the trainer's diffusers FeedForward: proj rows (hidden, gate), hidden * silu(gate); H3's fc1 is (gate, up)
        gate, hidden = fc1.chunk(2)
        proj = torch.cat([hidden, gate]) + up1 @ down1
        h, g = F.linear(self.x, proj).chunk(2, dim=-1)
        expected = F.linear(h * F.silu(g), fc2 + up2 @ down2)
        patches = dict(patches_for(self.key_map(), lora))
        merged = nn.Module()
        merged.fc1 = nn.Linear(self.HIDDEN, 2 * self.FFN, bias=False).double()
        merged.fc2 = nn.Linear(self.FFN, self.HIDDEN, bias=False).double()
        with torch.no_grad():
            merged.fc1.weight.copy_(forge_merge([patches["diffusion_model.blocks.0.mlp.fc1.weight"]], fc1))
            merged.fc2.weight.copy_(forge_merge([patches["diffusion_model.blocks.0.mlp.fc2.weight"]], fc2))
        mlp_forward = type(self.mlp).forward
        torch.testing.assert_close(mlp_forward(merged, self.x), expected)
        # on the fly: each half of up goes to the other half of fc1's rows
        quant = nn.Module()
        quant.fc1, quant.fc2 = QuantLinear(self.HIDDEN, 2 * self.FFN).double(), QuantLinear(self.FFN, self.HIDDEN).double()
        quant.fc1.weight.data.copy_(fc1)
        quant.fc2.weight.data.copy_(fc2)
        quant.fc1.weight_function = [OnlineLoRAPatch(patches["diffusion_model.blocks.0.mlp.fc1.weight"])]
        quant.fc2.weight_function = [OnlineLoRAPatch(patches["diffusion_model.blocks.0.mlp.fc2.weight"])]
        with low_rank_lora.low_rank(quant) as swapped:
            on_the_fly = mlp_forward(quant, self.x)
        self.assertEqual(swapped, 2)
        torch.testing.assert_close(on_the_fly, expected)

    def test_other_offsets_and_transforms_stay_on_forges_path(self):
        from forge_h3.native import lora as low_rank_lora
        up, down = self.lora(6, self.HIDDEN)
        adapter = Adapter(up, down)
        self.assertIsNone(low_rank_lora._plain_lora((1.0, adapter, 1.0, (1, 0, 6), None)))  # columns
        self.assertIsNone(low_rank_lora._plain_lora((1.0, adapter, 1.0, (0, 0, 5), None)))  # not up's rows
        self.assertIsNone(low_rank_lora._plain_lora((1.0, adapter, 1.0, None, lambda a: a)))
        terms = low_rank_lora._plain_lora((2.0, adapter, 1.0, (0, 4, 6), low_rank_lora.SWAP_HALVES))
        self.assertEqual([(t[2], t[3]) for t in terms], [(2.0, 4), (2.0, 7)])
        self.assertTrue(torch.equal(terms[0][1], up[3:]) and torch.equal(terms[1][1], up[:3]))


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class ScheduleTests(unittest.TestCase):
    def test_the_lora_samples_on_h3s_shift_12_schedule(self):
        from forge_h3.native import pdmd
        torch.testing.assert_close(pdmd.sigmas(2), torch.tensor([1.0, 12 / 13, 0.0]))
        torch.testing.assert_close(pdmd.sigmas(4), torch.tensor([1.0, 36 / 37, 12 / 13, 0.8, 0.0]))
        t = torch.linspace(1.0, 0.0, 4, dtype=torch.float32)
        self.assertTrue(torch.equal(pdmd.sigmas(3), 12.0 * t / (1.0 + 11.0 * t)))
        self.assertEqual(pdmd.sigmas(2, 0.002, 1.0, device="cpu", extra=1).dtype, torch.float32)  # Forge's arguments
        self.assertEqual(pdmd.NATIVE_STEPS, {"h3-image": 6, "p-h3-image": 8})


def wan2gp_plan(grid, high, low):
    """The overlap of the step [low, high] with each grid interval, normalized (as h3_image_head_plans reads)."""
    return [max(0.0, min(grid[k], high) - max(grid[k + 1], low)) for k in range(len(grid) - 1)]


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class HeadPlanTests(unittest.TestCase):
    def full(self, plan, n=6):
        start, stop, w = plan
        out = [0.0] * n
        out[start:stop] = w.tolist()
        return out

    def test_steps_weigh_the_heads_by_overlap(self):
        from forge_h3.native import pdmd
        from forge_h3.native.dit import overlap_plan
        for n in (2, 3, 4):
            sigmas = pdmd.sigmas(n).tolist()
            covered = [0.0] * 6
            for high, low in zip(sigmas[:-1], sigmas[1:]):
                got = self.full(overlap_plan(GRID, high, low))
                expected = wan2gp_plan(GRID, high, low)
                self.assertAlmostEqual(sum(got), 1.0)
                for k in range(6):
                    self.assertAlmostEqual(got[k], expected[k] / sum(expected), places=12)
                    covered[k] += got[k] * (high - low)
            # every grid interval is covered exactly once over the schedule
            for k in range(6):
                self.assertAlmostEqual(covered[k], GRID[k] - GRID[k + 1], places=6)
        # 2 steps: the first takes the first interval whole and 0.044 of the second, the second step the rest
        first = self.full(overlap_plan(GRID, 1.0, 12 / 13))
        self.assertAlmostEqual(first[0], (1.0 - GRID[1]) / (1.0 - 12 / 13), places=6)
        self.assertAlmostEqual(first[1], (GRID[1] - 12 / 13) / (1.0 - 12 / 13), places=6)
        self.assertEqual(first[2:], [0.0] * 4)
        # on the grid itself one head a step, as the nearest-grid lookup gives
        for k in range(6):
            self.assertEqual(self.full(overlap_plan(GRID, GRID[k], GRID[k + 1])), [1.0 if i == k else 0.0 for i in range(6)])
        self.assertIsNone(overlap_plan(GRID, 0.0, 0.0))

    def test_the_final_layer_blends_the_overlapping_heads(self):
        from forge_h3.native import pdmd
        from forge_h3.native.dit import FinalLayer
        torch.manual_seed(0)
        layer = FinalLayer(32, 8, 96, None, 1e-5, apply_silu=False, adaln_dtype=torch.float32, pdd_steps=6)
        with torch.no_grad():
            for p in layer.parameters():
                nn.init.normal_(p, std=0.1)
        x, t_emb = torch.randn(10, 32), torch.randn(1, 8)
        heads = layer.video_out.weight.reshape(6, 96, 32)
        biases = layer.video_out.bias.reshape(6, 96)
        shift, scale = layer.adaln_proj(t_emb)
        h = (layer.norm(x[2:10]) * (1.0 + scale[0]) + shift[0]).float()
        schedule = pdmd.sigmas(2)
        for step in range(2):
            high, low = float(schedule[step]), float(schedule[step + 1])
            w = torch.tensor(wan2gp_plan(GRID, high, low))
            w = w / w.sum()
            # head k is head 0 plus its offset; the weights sum to 1
            weight = heads[0] + torch.einsum("n,noi->oi", w[1:], heads[1:])
            bias = biases[0] + torch.einsum("n,no->o", w[1:], biases[1:])
            got = layer(x, t_emb, (2, 10, 0), None, schedule[step], schedule, (1.0, 1.0), grid=GRID, overlap=True)
            torch.testing.assert_close(got, F.linear(h, weight, bias))
        # the nearest-grid lookup, for comparison, leaves the second interval's overlap to the second step
        nearest = layer(x, t_emb, (2, 10, 0), None, schedule[1], schedule, (1.0, 1.0), grid=GRID)
        overlapped = layer(x, t_emb, (2, 10, 0), None, schedule[1], schedule, (1.0, 1.0), grid=GRID, overlap=True)
        self.assertFalse(torch.allclose(nearest, overlapped))

    def test_the_image_dit_takes_the_overlap_from_its_generation(self):
        from test_h3_image import tiny_image_dit

        from forge_h3.native import pdmd
        from forge_h3.native.streams import Generation, stream_shapes
        model = tiny_image_dit()
        shapes = stream_shapes(1, 96, 64, audio=False)
        packed = shapes.pack(torch.randn(shapes.video), torch.randn(shapes.audio))
        context = torch.randn(1, 7, 48)

        def run(schedule, step, overlap):
            model.generation = Generation(shapes=shapes, seed=1, audio_scale=1.0, head_overlap=overlap)
            with torch.inference_mode():
                return model(packed, schedule[step:step + 1] * 1000, context, {"sampling_sigmas": schedule})

        schedule = pdmd.sigmas(2)
        self.assertFalse(torch.allclose(run(schedule, 1, True), run(schedule, 1, False)))
        grid = torch.tensor(GRID)
        torch.testing.assert_close(run(grid, 3, True), run(grid, 3, False))


class FakePatcher:
    """Forge's UnetPatcher as far as its patches go: merged ones, and the on-the-fly ones of Automatic (fp16 LoRA)."""

    def __init__(self, patches=None, wrappers=None):
        self.patches, self.weight_wrapper_patches = patches or {}, wrappers or {}


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class DetectionTests(unittest.TestCase):
    def test_the_file_is_told_by_its_tag_or_its_name(self):
        from safetensors.torch import save_file

        from forge_h3.native import pdmd
        with tempfile.TemporaryDirectory() as tmp:
            tagged = str(Path(tmp) / "fast.safetensors")
            save_file({"a": torch.zeros(1)}, tagged, metadata={"tag": "PDMD 2-NFE @4000, student role model_0"})
            other = str(Path(tmp) / "style.safetensors")
            save_file({"a": torch.zeros(1)}, other, metadata={"tag": "style"})
            self.assertTrue(pdmd.is_pdmd_file(tagged))
            self.assertFalse(pdmd.is_pdmd_file(other))
            self.assertTrue(pdmd.is_pdmd_file(str(Path(tmp) / "minimax_h3_pdmd_2nfe_bf16.safetensors")))
            self.assertFalse(pdmd.is_pdmd_file(str(Path(tmp) / "missing.safetensors")))
            self.assertFalse(pdmd.is_pdmd_file(None))

    def test_the_loader_marks_the_adapters_it_made_from_the_file(self):
        from test_native import tiny_dit

        from forge_h3.native import lora_keys, pdmd
        lora = {"x.lora_A.weight": torch.zeros(2, 3), "x.lora_B.weight": torch.zeros(3, 2)}
        style = Adapter(torch.zeros(3, 2), torch.zeros(2, 3))
        before = FakePatcher({"w": [(0.5, style, 1.0, None, None)]})

        def original(model, clip, lora, strength_model, strength_clip, filename="default", online_mode=False):
            made = Adapter(lora["x.lora_B.weight"], lora["x.lora_A.weight"])
            patched = FakePatcher({**model.patches}, {"q": [OnlineLoRAPatch((strength_model, made, 1.0, (0, 0, 3), None))]})
            patched.model = model.model
            return patched, clip

        before.model = types.SimpleNamespace(diffusion_model=tiny_dit(17))
        load = lora_keys._hook_loader(original)
        with patch.object(pdmd, "is_pdmd_file", lambda filename: "pdmd" in filename):
            unet, _ = load(before, None, lora, 0.8, 1.0, filename="loras/minimax_h3_pdmd_2nfe_bf16.safetensors")
            self.assertEqual(pdmd.strength(unet), 0.8)
            self.assertEqual(pdmd.strength(before), 0.0)
            self.assertFalse(hasattr(style, pdmd.MARK))
            # another file is left alone, and so is a model that is not H3
            other, _ = load(before, None, dict(lora), 1.0, 1.0, filename="loras/style.safetensors")
            self.assertEqual(pdmd.strength(other), 0.0)
            not_h3 = FakePatcher()
            not_h3.model = types.SimpleNamespace(diffusion_model=nn.Linear(2, 2))
            plain, _ = load(not_h3, None, dict(lora), 1.0, 1.0, filename="loras/minimax_h3_pdmd_2nfe_bf16.safetensors")
            self.assertEqual(pdmd.strength(plain), 0.0)
        # merged patches carry the mark the same way, and a zero weight is off
        made = Adapter(torch.zeros(1), torch.zeros(1))
        setattr(made, pdmd.MARK, True)
        self.assertEqual(pdmd.strength(FakePatcher({"w": [(1.0, made, 1.0, None, None)]})), 1.0)
        self.assertEqual(pdmd.strength(FakePatcher({"w": [(0.0, made, 1.0, None, None)]})), 0.0)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class SamplingSetupTests(unittest.TestCase):
    def run_setup(self, variant, steps, strength=1.0, sampler="Euler"):
        from forge_h3 import integration
        generation = types.SimpleNamespace(head_overlap=False)
        engine = types.SimpleNamespace(pdmd_strength=lambda: strength, generation=generation)
        p = types.SimpleNamespace(sd_model=engine, steps=steps, sampler_name=sampler, cfg_scale=1.0,
                                  extra_generation_params={}, sampler_noise_scheduler_override=None)
        with patch("builtins.print"):
            integration._use_pdmd(p, types.SimpleNamespace(variant=variant))
        return p, generation

    def test_h3_image_at_two_or_four_steps_takes_the_loras_schedule_and_overlap(self):
        from forge_h3.native import pdmd
        for steps in (2, 4):
            p, generation = self.run_setup("h3-image", steps)
            self.assertIs(p.sampler_noise_scheduler_override, pdmd.sigmas)
            self.assertTrue(generation.head_overlap)
            self.assertEqual(p.extra_generation_params[pdmd.INFOTEXT], "flow shift 12")
        # at its native 6 steps the model keeps its schedule (Wan2GP), the heads still by overlap
        p, generation = self.run_setup("h3-image", 6)
        self.assertIsNone(p.sampler_noise_scheduler_override)
        self.assertTrue(generation.head_overlap)

    def test_p_h3_image_takes_the_loras_schedule_with_its_single_head(self):
        from forge_h3.native import pdmd
        p, generation = self.run_setup("p-h3-image", 2)
        self.assertIs(p.sampler_noise_scheduler_override, pdmd.sigmas)
        self.assertEqual(p.extra_generation_params["H3 Sigmas"], "pDMD")
        self.assertFalse(generation.head_overlap)
        self.assertIsNone(self.run_setup("p-h3-image", 8)[0].sampler_noise_scheduler_override)

    def test_without_the_lora_or_on_the_video_model_nothing_changes(self):
        for variant, strength in (("h3-image", 0.0), ("p-h3-image", 0.0), ("h3", 1.0)):
            p, generation = self.run_setup(variant, 2, strength)
            self.assertIsNone(p.sampler_noise_scheduler_override)
            self.assertFalse(generation.head_overlap)
            self.assertEqual(p.extra_generation_params, {})


if __name__ == "__main__":
    unittest.main()
