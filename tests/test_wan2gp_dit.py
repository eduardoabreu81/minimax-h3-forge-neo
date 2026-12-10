"""WanGP's unquantized H3 DiTs (DeepBeepMeep/MiniMax-H3 *_bf16): head-interleaved qkv rows, told apart from Comfy-Org's
by their metadata only, and regrouped on load.

The fixture (tests/fixtures/wan2gp_dit_headers.json.gz) holds names, dtypes, shapes and metadata of the published files,
no weights. Read with HTTP Range requests on 2026-12-09, rows of the FL2VA bf16 files matched bit for bit: WanGP's
row (head, q/k/v, d) is Comfy-Org's row (q/k/v, head, d); WanGP's int8 files equal Comfy-Org's int8 ones as stored.
"""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from test_contracts import checkpoint

try:
    import comfy_kitchen  # noqa: F401
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

from forge_h3.contracts import H3Error
from forge_h3.models import dit_qkv_layout, inspect_model

FIXTURES = Path(__file__).with_name("fixtures")
WAN2GP_BF16 = ("MiniMax-H3-FL2VA-pruned_rank8_bf16", "MiniMax-H3-Image-pruned_rank8_bf16",
               "FastH3-Omni-8-Step-V1-pruned_rank8_bf16", "Viggle-Animate-pruned_rank8_bf16")


def compact_headers(name):
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def layout(compact):
    return dit_qkv_layout(compact.get("__metadata__"), [k for k in compact if k != "__metadata__"])


class LayoutDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wangp = compact_headers("wan2gp_dit_headers.json.gz")

    def test_wan2gp_bf16_files_are_interleaved(self):
        for name in WAN2GP_BF16:
            self.assertEqual(layout(self.wangp[name]), "interleaved", name)

    def test_every_other_dit_is_grouped(self):
        # Comfy-Org's bf16 files have the same tensors as WanGP's: the metadata decides
        self.assertEqual(layout(self.wangp["minimax_h3_fl2va_pruned_bf16"]), "grouped")
        # WanGP's quantized files are grouped, even Viggle's, whose metadata names the bf16 source's layout
        self.assertEqual(self.wangp["Viggle-Animate-pruned_rank8_int8_convrot"]["__metadata__"]["qkv_layout"],
                         "interleaved")
        self.assertEqual(layout(self.wangp["Viggle-Animate-pruned_rank8_int8_convrot"]), "grouped")
        others = {**compact_headers("h3_headers.json.gz"), **compact_headers("h3image_headers.json.gz"),
                  **compact_headers("ph3_headers.json.gz")}
        dits = [n for n in others if n.startswith(("minimax_h3_fl2va", "minimax_h3_image_pruned", "MiniMax-H3-Image",
                                                   "p-h3-image_bf16", "p-h3-image_int8", "p-h3-image_w4a8"))]
        self.assertGreaterEqual(len(dits), 10)
        for name in dits:
            self.assertEqual(layout(others[name]), "grouped", name)

    def test_files_keep_their_role_and_an_unknown_layout_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in WAN2GP_BF16:
                compact = self.wangp[name]
                tensors = {k: tuple(v) for k, v in compact.items() if k != "__metadata__"}
                path = checkpoint(Path(tmp) / f"{name}.safetensors", tensors, compact["__metadata__"])
                # FastH3 Omni in WanGP's layout keeps its video and audio PDD heads apart (pdd_heads.audio_out too),
                # which the extension does not read yet: not taken for an H3 diffusion model
                expected = None if name.startswith("FastH3") else "dit"
                self.assertEqual(getattr(inspect_model(path), "role", None), expected, name)
            compact = self.wangp["minimax_h3_fl2va_pruned_bf16"]
            tensors = {k: tuple(v) for k, v in compact.items() if k != "__metadata__"}
            path = checkpoint(Path(tmp) / "odd.safetensors", tensors, {"qkv_layout": "planar"})
            with self.assertRaisesRegex(H3Error, "qkv_layout 'planar'"):
                inspect_model(path)


def interleaved_from(grouped, heads, head_dim):
    """The (heads, q/k/v, head_dim) order of grouped rows, row by row: independent of the reshape under test."""
    out = torch.empty_like(grouped)
    inner = heads * head_dim
    for h in range(heads):
        for c in range(3):
            out[(h * 3 + c) * head_dim:(h * 3 + c + 1) * head_dim] = grouped[c * inner + h * head_dim:c * inner + (h + 1) * head_dim]
    return out


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class RegroupTests(unittest.TestCase):
    def test_rows_of_blocks_and_token_refiner_are_regrouped(self):
        from forge_h3.native.detect import grouped_qkv
        torch.manual_seed(0)
        heads, head_dim, hidden = 3, 128, 64
        grouped = {p: torch.randn(3 * heads * head_dim, hidden) for p in ("blocks.0.attn.", "token_refiner.blocks.1.attn.")}
        sd = {}
        for prefix, weight in grouped.items():
            sd[prefix + "qkv_proj.weight"] = interleaved_from(weight, heads, head_dim)
            sd[prefix + "q_norm.weight"] = torch.ones(head_dim)
            sd[prefix + "out_proj.weight"] = torch.randn(hidden, heads * head_dim)
        out_proj = sd["blocks.0.attn.out_proj.weight"]
        self.assertEqual(grouped_qkv(sd), 2)
        for prefix, weight in grouped.items():
            self.assertTrue(torch.equal(sd[prefix + "qkv_proj.weight"], weight), prefix)
        self.assertIs(sd["blocks.0.attn.out_proj.weight"], out_proj)

    def test_regrouped_rows_give_the_attention_of_the_interleaved_file(self):
        # the attention as WanGP computes it from its interleaved rows ([tokens, heads, 3, head_dim] views), against
        # the extension's Attention, which splits q | k | v, loaded with the regrouped rows
        from forge_h3.native.detect import grouped_qkv
        from forge_h3.native.dit import Attention
        torch.manual_seed(0)
        heads, head_dim, hidden, tokens = 2, 128, 96, 10
        attention = Attention(hidden, heads, head_dim, 1e-6).requires_grad_(False)
        with torch.no_grad():
            for p in attention.parameters():
                torch.nn.init.normal_(p, std=0.1)
        interleaved = attention.qkv_proj.weight.clone()
        sd = {"blocks.0.attn.qkv_proj.weight": interleaved, "blocks.0.attn.q_norm.weight": attention.q_norm.weight}
        grouped_qkv(sd)
        with torch.no_grad():
            attention.qkv_proj.weight.copy_(sd["blocks.0.attn.qkv_proj.weight"])
        x = torch.randn(tokens, hidden)

        def wangp():
            q, k, v = (x @ interleaved.T).view(tokens, heads, 3, head_dim).unbind(2)
            q, k = attention.q_norm(q), attention.k_norm(k)
            out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
            return attention.out_proj(out.transpose(0, 1).reshape(tokens, -1))

        with torch.inference_mode():
            torch.testing.assert_close(attention(x), wangp())
            # read as grouped without the regroup, the same file gives another attention
            wrong = Attention(hidden, heads, head_dim, 1e-6)
            wrong.load_state_dict(attention.state_dict())
            wrong.qkv_proj.weight.copy_(interleaved)
            self.assertGreater(float((wrong(x) - wangp()).abs().max()), 1e-2)


if __name__ == "__main__":
    unittest.main()
