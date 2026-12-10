"""adaLN LoRAs across H3's full and pruned builds (native/adaln_lora.py), on small synthetic models.

A small full DiT is pruned as the published pruned files are made (the principal components of its time-embedding
curve on a grid, folded into the adaLN projections); a LoRA made for one build, converted, must change the other
build's adaLN projections as the original changes its own, over the grid.
"""

import contextlib
import io
import os
import tempfile
import types
import unittest
import unittest.mock

try:
    import comfy_kitchen  # noqa: F401
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

GRID, RANK, WIDTH, LORA_RANK = 65, 8, 288, 4
BLOCK = "diffusion_model.blocks.0.adaln_proj.linear"
FINAL = "diffusion_model.final_layer.adaln_proj.linear"


class Adapter:
    """Forge's LoRAAdapter: weights = (up, down, alpha, mid, dora_scale, reshape)."""
    name = "lora"

    def __init__(self, up, down, alpha=None, dora_scale=None):
        self.weights = (up, down, alpha, None, dora_scale, None)


def tiny(grid=None, width=WIDTH, seed=0):
    from forge_h3.native.transformer import MiniMaxH3Model
    torch.manual_seed(seed)
    model = MiniMaxH3Model(hidden_size=256, num_layers=1, token_refiner_num_layers=1, num_attention_heads=2,
                           attention_head_dim=128, ffn_hidden_size=96, text_dim=48, timestep_input_dim=32,
                           time_embed_hidden_size=64, time_embed_dim=width, adaln_curve_grid=grid)
    with torch.no_grad():
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.02)
        if grid is None:
            torch.nn.init.normal_(model.time_embedder.proj_in.weight, std=0.5)
            torch.nn.init.normal_(model.time_embedder.proj_out.weight, std=0.2)
    return model.requires_grad_(False)


def grid_t(grid=GRID):
    return torch.linspace(0.0, 1.0, grid)


def full_curve(full, grid=GRID):
    # the full build's adaLN input, through the model's own time embedder
    with torch.no_grad():
        return F.silu(full.time_embedder(grid_t(grid))).double()


def prune(full, grid=GRID, rank=RANK, signs=None):
    """The pruned build of a full model: its curve's principal components as the table, basis and mean folded in."""
    curve = full_curve(full, grid)
    mean = curve.mean(0)
    u, s, vh = torch.linalg.svd(curve - mean, full_matrices=False)
    signs = torch.ones(rank, dtype=torch.float64) if signs is None else signs.double()
    table, basis = u[:, :rank] * s[:rank] * signs, vh[:rank] * signs[:, None]
    pruned = tiny(grid=grid, width=rank)
    own = pruned.state_dict()
    with torch.no_grad():
        for name, value in full.state_dict().items():
            if name.endswith("adaln_proj.linear.weight"):
                own[name].copy_(value.double() @ basis.T)
            elif name.endswith("adaln_proj.linear.bias"):
                own[name].copy_(value.double() + full.get_submodule(name[:-5]).weight.double() @ mean)
            elif name in own:
                own[name].copy_(value)
        pruned.adaln_t_table.copy_(table)
    return pruned


def adaln_input(model, grid=GRID):
    # what every adaLN projection of the model reads at the grid's t
    with torch.no_grad():
        emb = model._time_embedding(grid_t(grid), torch.float32).double()
    return emb if model.use_adaln_curves else F.silu(emb)


def lora_delta(model, key, patches, strength=1.0, grid=GRID):
    """The change a LoRA's patches (Forge's) make to one adaLN projection's output over the grid, float64."""
    x = adaln_input(model, grid)
    up, down, alpha = patches[key + ".weight"].weights[:3]
    scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
    delta = scale * (x @ down.double().T @ up.double().T)
    bias = patches.get(key + ".bias")
    if bias is not None:
        delta = delta + strength * bias[1][0].double()
    return delta


def relative(a, b):
    return float((a - b).norm() / b.norm())


def lora_patches(in_width, rows, seed=1, alpha=8.0):
    torch.manual_seed(seed)
    return {f"{key}.weight": Adapter(torch.randn(n, LORA_RANK), torch.randn(LORA_RANK, in_width), alpha=alpha)
            for key, n in ((BLOCK, rows[0]), (FINAL, rows[1]))}


def rows(model):
    return (model.blocks[0].adaln_proj.linear.out_features, model.final_layer.adaln_proj.linear.out_features)


def counterpart(name, full=None, table=None, wan2gp=False):
    tensors = None
    if full is not None:
        embedder = full.time_embedder
        tensors = {"proj_in.weight": embedder.proj_in.weight, "proj_in.bias": embedder.proj_in.bias,
                   "proj_out.weight": embedder.proj_out.weight, "proj_out.bias": embedder.proj_out.bias}
    return types.SimpleNamespace(name=name, stamp=name, wan2gp=wan2gp, time_embedder=lambda: tensors,
                                 table=lambda: table)


def finder(*items):
    def find(build):
        return [c for c in items if (c.time_embedder() is not None) == (build == "full")]
    return find


def adapt(model, patches, find, filename="lora.safetensors"):
    from forge_h3.native import adaln_lora
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = adaln_lora.adapt(model, patches, filename, counterparts=find)
    return result, out.getvalue()


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class MapTests(unittest.TestCase):
    """The conversions alone, on a curve that is exactly affine in its table."""

    def setUp(self):
        torch.manual_seed(0)
        self.table = torch.randn(GRID, RANK, dtype=torch.float64)
        self.amap = torch.randn(RANK + 1, WIDTH, dtype=torch.float64)
        self.curve = torch.cat([self.table, torch.ones(GRID, 1, dtype=torch.float64)], 1) @ self.amap

    def test_the_map_is_fitted_from_the_table_and_the_curve(self):
        from forge_h3.native import adaln_lora
        amap, residual = adaln_lora.affine_map(self.table, self.curve)
        self.assertLess(residual, 1e-12)
        self.assertLess(relative(amap, self.amap), 1e-10)

    def test_a_full_width_down_reads_the_table_and_a_constant(self):
        from forge_h3.native import adaln_lora
        down = torch.randn(LORA_RANK, WIDTH, dtype=torch.float64)
        down_c, inner = adaln_lora.to_curve(down, self.amap)
        self.assertEqual(tuple(down_c.shape), (LORA_RANK, RANK))
        self.assertLess(relative(self.table @ down_c.T + inner, self.curve @ down.T), 1e-12)

    def test_a_table_width_down_reads_the_curve_and_a_constant(self):
        from forge_h3.native import adaln_lora
        down = torch.randn(LORA_RANK, RANK, dtype=torch.float64)
        down_f, inner = adaln_lora.to_full(down, self.amap)
        self.assertEqual(tuple(down_f.shape), (LORA_RANK, WIDTH))
        self.assertLess(relative(self.curve @ down_f.T + inner, self.table @ down.T), 1e-10)

    def test_the_same_model_is_told_from_another_by_its_table(self):
        from forge_h3.native import adaln_lora
        full = tiny()
        table = prune(full, signs=torch.tensor([1, -1, 1, 1, -1, -1, 1, -1])).adaln_t_table
        self.assertLess(adaln_lora.model_distance(table, full_curve(full)), 1e-5)
        self.assertGreater(adaln_lora.model_distance(table, full_curve(tiny(seed=5))), 1e-2)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class BuildTests(unittest.TestCase):
    """Forge's LoRA patches for the other build, converted on a small DiT and its pruned build."""

    @classmethod
    def setUpClass(cls):
        cls.full = tiny()
        cls.signs = torch.tensor([1, -1, -1, 1, 1, -1, 1, -1])
        cls.pruned = prune(cls.full, signs=cls.signs)

    def test_the_pruned_build_reads_the_principal_components_of_the_full_curve(self):
        # the small model's curve is smooth, as H3's: 8 components keep it all but a sliver
        x_full, x_pruned = adaln_input(self.full), adaln_input(self.pruned)
        for name in ("blocks.0", "final_layer"):
            full, pruned = (m.get_submodule(f"{name}.adaln_proj.linear") for m in (self.full, self.pruned))
            a = F.linear(x_full, full.weight.double(), full.bias.double())
            b = F.linear(x_pruned, pruned.weight.double(), pruned.bias.double())
            self.assertLess(relative(b, a), 1e-5)

    def test_a_full_lora_on_the_pruned_build_changes_it_as_on_the_full_build(self):
        patches = lora_patches(WIDTH, rows(self.full))
        patches["diffusion_model.blocks.0.attn.qkv_proj.weight"] = other = Adapter(torch.randn(3, 2), torch.randn(2, 3))
        converted, log = adapt(self.pruned, patches, finder(counterpart("full.safetensors", full=self.full)))
        self.assertIn("converted", log)
        self.assertIn("full.safetensors", log)
        self.assertIs(converted["diffusion_model.blocks.0.attn.qkv_proj.weight"], other)
        for key in (BLOCK, FINAL):
            self.assertEqual(tuple(converted[key + ".weight"].weights[1].shape), (LORA_RANK, RANK))
            for strength in (1.0, 0.6):
                expected = lora_delta(self.full, key, patches, strength)
                got = lora_delta(self.pruned, key, converted, strength)
                self.assertLess(relative(got, expected), 1e-5, key)

    def test_a_pruned_lora_on_the_full_build_changes_it_as_on_the_pruned_build(self):
        patches = lora_patches(RANK, rows(self.full))
        table = self.pruned.adaln_t_table.clone()
        converted, log = adapt(self.full, patches, finder(counterpart("pruned.safetensors", table=table)))
        self.assertIn("converted", log)
        for key in (BLOCK, FINAL):
            self.assertEqual(tuple(converted[key + ".weight"].weights[1].shape), (LORA_RANK, WIDTH))
            expected = lora_delta(self.pruned, key, patches)
            self.assertLess(relative(lora_delta(self.full, key, converted), expected), 1e-5, key)

    def test_the_basis_is_the_one_of_the_pruned_file_found(self):
        # another pruned file of the same model with other signs: the LoRA reads its basis, not the first one's
        patches = lora_patches(RANK, rows(self.full))
        flipped = prune(self.full, signs=-self.signs)
        converted, _ = adapt(self.full, patches, finder(counterpart("other.safetensors", table=flipped.adaln_t_table)))
        expected = lora_delta(flipped, BLOCK, patches)
        self.assertLess(relative(lora_delta(self.full, BLOCK, converted), expected), 1e-5)
        self.assertGreater(relative(lora_delta(self.full, BLOCK, converted), lora_delta(self.pruned, BLOCK, patches)), 1e-1)

    def test_comfy_orgs_basis_comes_first_when_the_pruned_files_disagree(self):
        patches = lora_patches(RANK, rows(self.full))
        flipped = prune(self.full, signs=-self.signs).adaln_t_table
        find = finder(counterpart("wan2gp.safetensors", table=flipped, wan2gp=True),
                      counterpart("comfy.safetensors", table=self.pruned.adaln_t_table.clone()))
        converted, log = adapt(self.full, patches, find)
        self.assertIn("comfy.safetensors", log)
        self.assertIn("differ in their basis", log)
        expected = lora_delta(self.pruned, BLOCK, patches)
        self.assertLess(relative(lora_delta(self.full, BLOCK, converted), expected), 1e-5)

    def test_a_bias_offset_the_lora_already_has_is_kept(self):
        # Kijai's pruned Acc LoRAs carry one (diff_b): the conversion adds its own
        patches = lora_patches(RANK, rows(self.full))
        torch.manual_seed(3)
        offset = torch.randn(rows(self.full)[0])
        patches[BLOCK + ".bias"] = ("diff", (offset,))
        converted, _ = adapt(self.full, patches, finder(counterpart("pruned", table=self.pruned.adaln_t_table.clone())))
        expected = lora_delta(self.pruned, BLOCK, patches)
        self.assertLess(relative(lora_delta(self.full, BLOCK, converted), expected), 1e-5)

    def test_full_diffs_are_converted_too(self):
        torch.manual_seed(4)
        diff = torch.randn(rows(self.full)[0], WIDTH) * 0.01
        converted, _ = adapt(self.pruned, {BLOCK + ".weight": ("diff", (diff,))},
                             finder(counterpart("full", full=self.full)))
        weight = converted[BLOCK + ".weight"][1][0].double()
        self.assertEqual(tuple(weight.shape), (rows(self.full)[0], RANK))
        expected = adaln_input(self.full) @ diff.double().T
        got = adaln_input(self.pruned) @ weight.T + converted[BLOCK + ".bias"][1][0].double()
        self.assertLess(relative(got, expected), 1e-5)

    def test_without_the_other_build_the_adaln_layers_are_left_out_with_a_message(self):
        patches = lora_patches(WIDTH, rows(self.full))
        patches["diffusion_model.blocks.0.mlp.fc1.weight"] = other = Adapter(torch.randn(3, 2), torch.randn(2, 3))
        for find in (finder(), finder(counterpart("another.safetensors", full=tiny(seed=7)))):
            converted, log = adapt(self.pruned, patches, find)
            self.assertEqual(list(converted), ["diffusion_model.blocks.0.mlp.fc1.weight"])
            self.assertIs(converted["diffusion_model.blocks.0.mlp.fc1.weight"], other)
            self.assertIn("2 adaLN layers are made for the full build", log)
            self.assertIn("left out", log)
            self.assertIn("pruned version of the LoRA", log)
        converted, log = adapt(self.full, lora_patches(RANK, rows(self.full)), finder())
        self.assertEqual(converted, {})
        self.assertIn("full version of the LoRA", log)

    def test_a_lora_made_for_the_loaded_build_is_untouched(self):
        patches = lora_patches(RANK, rows(self.full))
        converted, log = adapt(self.pruned, patches, finder())
        self.assertIs(converted, patches)
        self.assertEqual(log, "")

    def test_forges_add_patches_gets_the_adapted_patches_for_h3_only(self):
        from forge_h3.native import adaln_lora
        calls = []

        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0, *, filename=None, online_mode=None):
            calls.append((patches, strength_patch, filename, online_mode))
            return list(patches)

        wrapped = adaln_lora.wrap_add_patches(add_patches, lambda m: m is self.full)
        patches = lora_patches(RANK, rows(self.full))
        h3 = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=self.full))
        other = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=object()))
        with contextlib.redirect_stdout(io.StringIO()), \
                unittest.mock.patch.object(adaln_lora, "forge_counterparts", finder()):
            # networks.py calls it with keywords only
            wrapped(h3, filename="x.safetensors", patches=patches, strength_patch=0.5, online_mode=True)
            wrapped(other, patches, 0.7)
        self.assertEqual(calls[0][1:], (0.5, "x.safetensors", True))
        self.assertEqual(calls[0][0], {})
        self.assertIs(calls[1][0], patches)

    def test_dora_layers_are_left_out_of_a_conversion(self):
        patches = lora_patches(WIDTH, rows(self.full))
        up, down, alpha = patches[BLOCK + ".weight"].weights[:3]
        patches[BLOCK + ".weight"] = Adapter(up, down, alpha, dora_scale=torch.ones(up.shape[0], 1))
        converted, log = adapt(self.pruned, patches, finder(counterpart("full", full=self.full)))
        self.assertNotIn(BLOCK + ".weight", converted)
        self.assertIn(FINAL + ".weight", converted)
        self.assertIn("1 that are not plain LoRAs are left out", log)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class CounterpartFileTests(unittest.TestCase):
    def test_only_the_time_embedder_or_the_table_is_read_from_a_checkpoint(self):
        from safetensors.torch import save_file

        from forge_h3.models import read_header
        from forge_h3.native.adaln_lora import Counterpart
        torch.manual_seed(0)
        embedder = {"proj_in.weight": torch.randn(4, 2), "proj_in.bias": torch.randn(4),
                    "proj_out.weight": torch.randn(3, 4), "proj_out.bias": torch.randn(3)}
        with tempfile.TemporaryDirectory() as folder:
            full_path, pruned_path = os.path.join(folder, "full.safetensors"), os.path.join(folder, "p.safetensors")
            save_file({**{f"time_embedder.{k}": v for k, v in embedder.items()}, "blocks.0.x.weight": torch.ones(2)},
                      full_path)
            save_file({"model.diffusion_model.adaln_t_table": torch.arange(6.0).reshape(3, 2)}, pruned_path,
                      metadata={"adaln_curve_centered": "true"})
            full, pruned = Counterpart(full_path, read_header(full_path)), Counterpart(pruned_path, read_header(pruned_path))
            self.assertEqual((full.full, full.pruned, pruned.full, pruned.pruned), (True, False, False, True))
            self.assertEqual((full.wan2gp, pruned.wan2gp), (False, True))
            got = full.time_embedder()
            self.assertEqual(sorted(got), sorted(embedder))
            self.assertTrue(all(torch.equal(got[k], embedder[k]) for k in embedder))
            self.assertTrue(torch.equal(pruned.table(), torch.arange(6.0).reshape(3, 2)))
            self.assertIsNone(full.table())


if __name__ == "__main__":
    unittest.main()
