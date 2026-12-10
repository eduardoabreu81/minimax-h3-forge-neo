"""WanGP's H3 VAE files (DeepBeepMeep/MiniMax-H3): LightVAE Lite, Sol-H3-VAE and the qkv_split int8 files.

Recognition and layouts on the published headers (tests/fixtures/wan2gp_vae_headers.json.gz: names, dtypes, shapes and
metadata, no weights), the grouped q / k / v rows put back in order, and Sol's windowed decoder against a dense
full-attention formulation of the same geometry on small random weights.
"""

import gzip
import json
import math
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
from forge_h3.models import inspect_model, resolve_components

FIXTURES = Path(__file__).with_name("fixtures")
LIGHT = ("minimax_h3_lightvae_lite_bf16", "minimax_h3_lightvae_lite_int8_convrot",
         "minimax_h3_lightvae_qkv_split_lite_int8_convrot")
SOL = "minimax_h3_sol_vae_int8_convrot"
VIDEO_SPLIT = "minimax_h3_video_vae_qkv_split_int8_convrot"
PH3_SPLIT = "p_h3_image_vae_qkv_split_int8_convrot"
GROUPED = (LIGHT[2], VIDEO_SPLIT, PH3_SPLIT)


def compact_headers(name):
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def tensors(compact):
    return {k: tuple(v) for k, v in compact.items() if k != "__metadata__"}


def full_header(compact):
    return {k: v if k == "__metadata__" else {"dtype": v[0], "shape": v[1]} for k, v in compact.items()}


class RecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wangp = compact_headers("wan2gp_vae_headers.json.gz")
        cls.h3 = compact_headers("h3_headers.json.gz")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def file(self, name, metadata=None):
        source = self.wangp if name in self.wangp else self.h3
        compact = source[name]
        return checkpoint(self.root / f"{name}.safetensors", tensors(compact),
                          compact.get("__metadata__") if metadata is None else metadata)

    def test_published_files_get_their_roles(self):
        for name in (*LIGHT, SOL, VIDEO_SPLIT):
            self.assertEqual(inspect_model(self.file(name)).role, "video_vae", name)
        self.assertEqual(inspect_model(self.file(PH3_SPLIT)).role, "ph3_vae")

    def test_grouped_files_declare_their_layout(self):
        for name in GROUPED:
            self.assertEqual(self.wangp[name]["__metadata__"].get("qkv_layout"), "grouped", name)
        for name in (LIGHT[0], LIGHT[1], SOL):
            self.assertNotIn("qkv_layout", self.wangp[name]["__metadata__"], name)

    def test_unknown_qkv_layout_is_refused(self):
        path = self.file(VIDEO_SPLIT, metadata={"qkv_layout": "planar"})
        with self.assertRaisesRegex(H3Error, "q / k / v rows"):
            inspect_model(path)

    def test_lightvae_and_sol_stand_in_for_the_h3_video_vae(self):
        for name in (LIGHT[1], SOL, VIDEO_SPLIT):
            with self.subTest(name):
                components = resolve_components(
                    self.file("minimax_h3_fl2va_pruned_int8_convrot"),
                    [self.file("qwen3vl_32b_minimax_h3_int8_convrot"), self.file(name),
                     self.file("minimax_h3_audio_vae_fp32")])
                self.assertEqual(components.video_vae.role, "video_vae")
                self.assertEqual(components.video_vae.quantization, "int8")


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_native import layout_problems, meta_state_dict
        cls.layout_problems, cls.meta_state_dict = staticmethod(layout_problems), staticmethod(meta_state_dict)
        cls.headers = {n: full_header(h) for n, h in compact_headers("wan2gp_vae_headers.json.gz").items()}
        cls.h3 = {n: full_header(h) for n, h in compact_headers("h3_headers.json.gz").items()}

    def converted(self, name):
        """The file as the loader hands it to the module (meta tensors), and in header form for layout_problems."""
        from forge_h3.native import vae
        header = self.headers[name]
        sd = vae.convert_video_vae(self.meta_state_dict(header), header["__metadata__"])
        return sd, {k: {"shape": list(v.shape)} for k, v in sd.items()}

    def test_lightvae_is_the_h3_video_vae_with_twelve_decoder_layers(self):
        from forge_h3.native import vae
        from forge_h3.native.video_vae import MiniMaxH3VideoVAE
        for name in LIGHT:
            with self.subTest(name):
                sd, header = self.converted(name)
                self.assertTrue(vae.is_video_vae(sd))
                self.assertFalse(vae.is_sol_vae(sd))
                self.assertEqual(vae.video_layers(sd, prefix=""), 12)
                with torch.device("meta"):
                    model = MiniMaxH3VideoVAE(num_layers=12)
                self.assertEqual(self.layout_problems(model, header), [])

    def test_sol_vae_matches_its_module(self):
        from forge_h3.native import vae
        from forge_h3.native.sol_vae import SolVideoVAE
        sd, header = self.converted(SOL)
        self.assertTrue(vae.is_sol_vae(sd))
        self.assertTrue(vae.is_sol_vae({f"video.{k}": v for k, v in sd.items()}, "video."))
        self.assertEqual(vae.video_layers(sd, prefix=""), 24)
        with torch.device("meta"):
            model = SolVideoVAE(num_layers=24)
        self.assertEqual(self.layout_problems(model, header), [])
        # H3's own video VAEs and the image VAEs are not Sol's
        for other in ("minimax_h3_video_vae_fp16", "minimax_original_video_vae"):
            self.assertFalse(vae.is_sol_vae(self.meta_state_dict(self.h3[other])), other)
        self.assertFalse(vae.is_sol_vae(self.converted(PH3_SPLIT)[0]))

    def test_qkv_split_files_keep_their_modules(self):
        from forge_h3.native.ph3 import PH3ImageVAE
        from forge_h3.native.video_vae import MiniMaxH3VideoVAE
        for name, cls in ((VIDEO_SPLIT, MiniMaxH3VideoVAE), (PH3_SPLIT, PH3ImageVAE)):
            with self.subTest(name), torch.device("meta"):
                self.assertEqual(self.layout_problems(cls(), self.converted(name)[1]), [])


def grouped(tensor, heads, head_dim=64):
    """WanGP's qkv_split order, made here from the interleaved rows: (heads, q/k/v, head_dim) -> (q/k/v, heads, ...)."""
    return tensor.reshape(heads, 3, head_dim, *tensor.shape[1:]).transpose(0, 1).reshape(tensor.shape).contiguous()


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class QkvLayoutTests(unittest.TestCase):
    def test_grouped_rows_are_interleaved_again(self):
        from forge_h3.native import vae
        torch.manual_seed(0)
        weight, bias, scale = torch.randn(3 * 4 * 64, 32), torch.randn(3 * 4 * 64), torch.rand(3 * 4 * 64, 1)
        prefix = "decoder.transformer_blocks.0.attn.to_qkv."
        sd = {prefix + "weight": grouped(weight, 4), prefix + "bias": grouped(bias, 4),
              prefix + "weight_scale": grouped(scale, 4), "decoder.transformer_blocks.0.attn.to_out.weight": weight,
              "decoder.transformer_blocks.1.attn.to_qkv.weight_scale": torch.tensor(0.5)}
        out = vae.convert_video_vae(sd, {"qkv_layout": "grouped"})
        self.assertTrue(torch.equal(out[prefix + "weight"], weight))
        self.assertTrue(torch.equal(out[prefix + "bias"], bias))
        self.assertTrue(torch.equal(out[prefix + "weight_scale"], scale))
        # other projections and a per-tensor scale stay as they are
        self.assertIs(out["decoder.transformer_blocks.0.attn.to_out.weight"], weight)
        self.assertEqual(float(out["decoder.transformer_blocks.1.attn.to_qkv.weight_scale"]), 0.5)
        # without the metadata the rows are taken as released
        self.assertIs(vae.convert_video_vae(sd)[prefix + "weight"], sd[prefix + "weight"])
        self.assertIs(vae.convert_video_vae(sd, {"qkv_layout": "interleaved"})[prefix + "weight"], sd[prefix + "weight"])
        with self.assertRaisesRegex(ValueError, "qkv_layout"):
            vae.convert_video_vae(sd, {"qkv_layout": "planar"})

    def test_converted_int8_rows_give_the_same_attention(self):
        # an int8 ConvRot weight with per-row scales, grouped by WanGP: once interleaved again, the dequantized
        # projection and the decoder attention are those of the released file
        from forge_h3.native import vae
        from forge_h3.native.ph3 import dequantize_int8
        from forge_h3.native.video_vae import (
            Attention,
            RotaryEmbeddingND,
            create_token_ids,
        )
        torch.manual_seed(0)
        heads, rows = 2, 3 * 2 * 64
        q = torch.randint(-127, 128, (rows, 128), dtype=torch.int8)
        scale = torch.rand(rows, 1) / 100
        bias = torch.randn(rows) / 10
        prefix = "decoder.transformer_blocks.0.attn.to_qkv."
        out = vae.interleave_qkv_rows({prefix + "weight": grouped(q, heads), prefix + "weight_scale": grouped(scale, heads),
                                       prefix + "bias": grouped(bias, heads)})
        self.assertTrue(torch.equal(out[prefix + "weight"], q))
        reference, converted = Attention(heads, 64), Attention(heads, 64)
        with torch.no_grad():
            for module, sd in ((reference, {"weight": q, "weight_scale": scale, "bias": bias}),
                               (converted, {k[len(prefix):]: v for k, v in out.items()})):
                module.to_qkv.weight.copy_(dequantize_int8(sd["weight"], sd["weight_scale"], 16, torch.float32))
                module.to_qkv.bias.copy_(sd["bias"])
                torch.nn.init.normal_(module.to_out.weight, std=0.05)
                torch.nn.init.zeros_(module.to_out.bias)
            converted.to_out.load_state_dict(reference.to_out.state_dict())
        norm = torch.nn.RMSNorm(128, eps=1e-5)
        x = torch.randn(1, 12, 128)
        rope = RotaryEmbeddingND(48, 100.0)(create_token_ids((1, 3, 4), x.device, x.dtype))
        with torch.inference_mode():
            torch.testing.assert_close(converted(x, rope, norm, x, torch.ones(128)),
                                       reference(x, rope, norm, x, torch.ones(128)))


def dense_sol(decoder, z):
    """Sol's decoder written as full attention over every token and global token with an explicit mask: the window,
    shift and global-token rules restated per pair of tokens, independent of the windowed code."""
    from forge_h3.native.sol_vae import BLOCK, FRAMES_TO_TRIM, TIME_SHIFT, WINDOW
    from forge_h3.native.video_vae import _rms_norm
    _, _, frames, height, width = z.shape
    count, blocks, extra = frames * height * width, -(-frames // BLOCK), decoder.num_register_tokens + 1
    t, y, x_ = (a.reshape(-1) for a in torch.meshgrid(torch.arange(frames), torch.arange(height), torch.arange(width),
                                                       indexing="ij"))
    owner = torch.arange(blocks).repeat_interleave(extra)  # the block of each global token
    x = decoder.x_embedder(z[0].permute(1, 2, 3, 0).reshape(count, -1))
    g = torch.cat([decoder.register_tokens[0], torch.zeros(1, x.shape[-1])]).repeat(blocks, 1)
    inv_freq = decoder.pos_embed.inv_freq
    for layer, block in enumerate(decoder.transformer_blocks):
        shift, time_shift = (WINDOW // 2, TIME_SHIFT) if layer % 2 else (0, 0)
        window = ((t + time_shift) // BLOCK, (y + shift) // WINDOW, (x_ + shift) // WINDOW)
        same = torch.ones(count, count, dtype=torch.bool)
        for axis in window:
            same &= axis[:, None] == axis[None, :]
        lo = (window[0] * BLOCK - time_shift).clamp(min=0)
        hi = ((window[0] + 1) * BLOCK - time_shift).clamp(max=frames) - 1
        sees_global = (owner[None, :] >= (lo // BLOCK)[:, None]) & (owner[None, :] <= (hi // BLOCK)[:, None])
        global_sees = owner[:, None] == (t // BLOCK)[None, :]
        mask = torch.cat([torch.cat([same, sees_global], 1), torch.cat([global_sees, owner[:, None] == owner[None, :]], 1)])

        h = torch.cat([x, g])
        qkv = block.attn.to_qkv(_rms_norm(h, block.norm1.weight, block.norm1.eps)).view(h.shape[0], -1, 3, 64)
        q, k, v = (_rms_norm(qkv[:, :, 0], None, 1e-5), _rms_norm(qkv[:, :, 1], None, 1e-5), qkv[:, :, 2])
        ids = torch.stack([((t + time_shift) % BLOCK + 0.5) / BLOCK, ((y + shift) % WINDOW + 0.5) / WINDOW,
                           ((x_ + shift) % WINDOW + 0.5) / WINDOW], -1) * 2 - 1
        angles = (2 * math.pi * ids[:, :, None] * inv_freq).flatten(1).tile(2)[:, None]
        cos, sin = angles.cos(), angles.sin()

        def rotate(a):
            rot = a[..., :cos.shape[-1]]
            first, second = rot.chunk(2, -1)
            return torch.cat([rot * cos + torch.cat([-second, first], -1) * sin, a[..., cos.shape[-1]:]], -1)

        q, k = torch.cat([rotate(q[:count]), q[count:]]), torch.cat([rotate(k[:count]), k[count:]])
        out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                             attn_mask=mask)[0].transpose(0, 1).reshape(h.shape[0], -1)
        h = h + block.attn.to_out(out) * block.scale1
        h = block.ff(h, pre_norm=block.norm2, residual=h, residual_scale=block.scale2)
        x, g = h[:count], h[count:]
    pixels = decoder.proj_out(decoder.norm_out(x)).view(frames, height, width, 3, 4, 16, 16)
    pixels = pixels.permute(3, 0, 4, 1, 5, 2, 6).reshape(1, 3, frames * 4, height * 16, width * 16)
    keep = torch.ones(frames * 4, dtype=torch.bool)
    for first in range(0, frames, BLOCK):
        keep[first * 4:first * 4 + FRAMES_TO_TRIM] = False
    return pixels[:, :, keep]


def tiny_sol(layers=2):
    from forge_h3.native.sol_vae import SolDecoder
    torch.manual_seed(0)
    decoder = SolDecoder(num_layers=layers, heads=2, dim_head=64)
    with torch.no_grad():
        for name, p in decoder.named_parameters():
            torch.nn.init.normal_(p, std=0.5 if ("register" in name or "scale" in name or "norm" in name) else 0.08)
    return decoder.requires_grad_(False)


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class SolDecoderTests(unittest.TestCase):
    def test_windows_match_dense_attention(self):
        # 7 latents: a full block and a partial one; 18 x 20 tokens: edge windows partly padding, more so when shifted
        decoder = tiny_sol()
        z = torch.randn(1, 24, 7, 18, 20)
        parts = []
        with torch.inference_mode():
            decoder(z, parts.append, torch.float32)
            expected = dense_sol(decoder, z)
        decoded = torch.cat(parts, dim=2)
        self.assertEqual(tuple(decoded.shape), (1, 3, 22, 288, 320))
        torch.testing.assert_close(decoded, expected, atol=2e-5, rtol=1e-4)

    def test_frames_follow_h3(self):
        from forge_h3.native.sol_vae import output_frames
        from forge_h3.native.video_vae import pixel_frames
        for latents in (2, 7, 12, 32):
            self.assertEqual(output_frames(latents), pixel_frames(latents))

    def test_vae_decodes_videos_and_stills(self):
        from forge_h3.native.sol_vae import SolVideoVAE
        model = SolVideoVAE(ch=32, num_layers=0)
        model.decoder = tiny_sol(1)
        with torch.no_grad():
            for p in model.post_quant_conv.parameters():
                torch.nn.init.normal_(p, std=0.2)
        model.requires_grad_(False)
        z = torch.randn(1, 24, 7, 3, 4)
        with torch.inference_mode():
            video = model.decode(z)
            still = model.decode(z[:, :, :1])
            block = model.decode(z[:, :, :1].repeat(1, 1, 5, 1, 1))
        self.assertEqual(tuple(video.shape), model.decode_output_shape(z.shape))
        self.assertEqual(tuple(video.shape), (1, 3, 22, 48, 64))
        self.assertEqual(video.device.type, "cpu")
        self.assertGreaterEqual(float(video.min()), 0.0)
        self.assertLessEqual(float(video.max()), 1.0)
        # a still is the first frame of a block of its copies
        self.assertEqual(tuple(still.shape), (1, 3, 1, 48, 64))
        torch.testing.assert_close(still, block[:, :, :1])

    def test_decode_memory_follows_the_whole_clip(self):
        from forge_h3.native.sol_vae import DECODE_FIXED_BYTES, SolVideoVAE
        with torch.device("meta"):
            model = SolVideoVAE()
        still = model.decode_memory((1, 24, 1, 48, 80), torch.float16)
        video = model.decode_memory((1, 24, 32, 48, 80), torch.float16)
        # a still decodes a block of 5 copies; a 121-frame 768p clip, 32 latents, needs a few GiB more
        self.assertEqual(still - DECODE_FIXED_BYTES, (video - DECODE_FIXED_BYTES) * 5 // 32)
        self.assertGreater(video, 4 * 2**30)
        self.assertLess(video, 8 * 2**30)
        self.assertEqual(model.decode_memory((1, 24, 32, 48, 80), torch.float32) - DECODE_FIXED_BYTES,
                         2 * (video - DECODE_FIXED_BYTES))


if __name__ == "__main__":
    unittest.main()
