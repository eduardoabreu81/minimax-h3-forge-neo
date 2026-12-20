"""Plato's Key text encoder (native/platos_key.py, experimental): the key against the ComfyUI node it comes from
(alisson-anjos/ComfyUI-H3-Text-Encoders nodes.py and platos_key_core.py, Apache License 2.0, transcribed below as the
node_* references), the published files' headers (tests/fixtures/pk_headers.json.gz: the Comfy-Org Qwen 3.5 / 3.8 text
encoders and the Alissonerdx/TE-PK-Minimax-H3 keys, tensor shapes and metadata only), and the text engine.

ForgeQwen35Tests runs tests/reference/pk_forge_check.py against a real Forge Neo checkout, named by the FORGE_NEO_DIR
environment variable (skipped without it).
"""

import gzip
import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_stubs
import torch
import torch.nn as nn
from test_contracts import AUDIO_VAE, DIT, TE, VIDEO_VAE, checkpoint

from forge_h3.contracts import H3, PH3_IMAGE, H3Error
from forge_h3.models import inspect_model, resolve_components
from forge_h3.native import platos_key as pk

FIXTURES = Path(__file__).parent / "fixtures"
FORGE = os.environ.get("FORGE_NEO_DIR", "")
H3_TOKENIZER = Path(__file__).resolve().parents[1] / "forge_h3" / "native" / "huggingface" / "H3" / "tokenizer"


def headers(name="pk_headers.json.gz"):
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as stream:
        return json.load(stream)


# the node, transcribed


def node_apply(hidden, R, scale, donor_mean, target_mean, donor_layers):
    # platos_key_core.apply_platos_key on a [B, layers, T, D] output, strength 1
    x = torch.cat([hidden[:, i, :, :] for i in donor_layers], dim=-1).float()
    return ((x - donor_mean.float()) @ R.float()) * scale.float() + target_mean.float()


def node_forced(target_ids, decode, encode):
    # nodes._forced_qwen_encode
    d_seq, q_last = [], []
    fallback_space = encode(" ") or [0]
    for tid in target_ids:
        d_sub = encode(decode(tid)) or fallback_space
        d_seq.extend(d_sub)
        q_last.append(len(d_seq) - 1)
    return d_seq, q_last


def node_sink(cond, sink):
    # nodes._inject_h3_token0_sink
    if cond.ndim == 3 and cond.shape[1] >= 2 and cond.shape[2] == 5120:
        if float(cond[:, 0, :].float().pow(2).mean().sqrt().item()) < 50.0:
            cond = cond.clone()
            cond[:, 0, :] = sink.to(cond.dtype)
    return cond


def key_file(layers=(0, -2, -5), width=16, lora=(("layers.0.mlp.down_proj", 4, 40, 16),)):
    generator = torch.Generator().manual_seed(0)
    sd = {"R": torch.randn(len(layers) * width, 5120, generator=generator).half() * 0.05, "scale": torch.tensor([1.1]),
          "donor_mean": torch.randn(len(layers) * width, generator=generator).half(),
          "target_mean": torch.randn(5120, generator=generator).half()}
    for name, rank, fan_in, fan_out in lora:
        sd[f"te_lora.{name}.lora_A"] = torch.randn(rank, fan_in, generator=generator).half()
        sd[f"te_lora.{name}.lora_B"] = torch.randn(fan_out, rank, generator=generator).half()
    metadata = {"donor_layers": json.dumps(list(layers)), "alignment": "forced_qwen_seg", "has_te_lora": "true",
                "lora_rank": "4", "lora_alpha": "2.0"}
    return sd, metadata


def built(sd, metadata):
    converted = {f"{pk.PREFIX}{k}": v for k, v in pk.convert_key(sd, metadata).items()}
    key = pk.PlatosKey(pk.KeySpec.from_state_dict(converted))
    key.load_state_dict({k[len(pk.PREFIX):]: v for k, v in converted.items()}, strict=True)
    return key


class KeyTests(unittest.TestCase):
    def test_projection_matches_the_node(self):
        sd, metadata = key_file()
        key = built(sd, metadata)
        hidden = torch.randn(2, 9, 7, 16, generator=torch.Generator().manual_seed(1))
        expected = node_apply(hidden, sd["R"], sd["scale"], sd["donor_mean"], sd["target_mean"], [0, -2, -5])
        torch.testing.assert_close(key.project(hidden), expected, rtol=1e-5, atol=1e-4)

    def test_selection_before_the_projection_is_the_nodes_after(self):
        sd, metadata = key_file()
        key = built(sd, metadata)
        hidden = torch.randn(1, 9, 12, 16, generator=torch.Generator().manual_seed(2))
        segment = [1, 2, 5, 9, 11]
        whole = node_apply(hidden, sd["R"], sd["scale"], sd["donor_mean"], sd["target_mean"], [0, -2, -5])
        torch.testing.assert_close(pk.encode(key, hidden, segment, None), whole[:, segment], rtol=1e-5, atol=1e-4)

    def test_metadata_becomes_tensors(self):
        sd, metadata = key_file(lora=(("layers.0.mlp.down_proj", 4, 40, 16), ("layers.3.self_attn.q_proj", 4, 16, 64)))
        key = built(sd, metadata)
        self.assertEqual(key.layers.tolist(), [0, -2, -5])
        self.assertTrue(key.is_forced)
        self.assertAlmostEqual(float(key.lora_scale), 0.5)
        self.assertEqual(set(key.lora_targets()), {"layers.0.mlp.down_proj", "layers.3.self_attn.q_proj"})
        torch.testing.assert_close(key.lora_targets()["layers.3.self_attn.q_proj"][1],
                                   sd["te_lora.layers.3.self_attn.q_proj.lora_B"])
        self.assertIsNone(key.sink)

    def test_ridge_key_reads_one_layer(self):
        # pk_ridge: no LoRA, the final normed state (ComfyUI's last layer with its norm), Qwen 3.5's own tokens
        meta = headers()["minimax_h3_32b_pk_ridge_qwen3.5_9b"]["__metadata__"]
        self.assertEqual(pk.layers_from_metadata(meta), (-1,))
        sd = {"R": torch.zeros(4096, 5120), "scale": torch.ones(1), "donor_mean": torch.zeros(4096),
              "target_mean": torch.zeros(5120)}
        converted = pk.convert_key(sd, meta)
        self.assertFalse(bool(converted["forced"]))
        self.assertEqual(float(converted["lora_scale"]), 1.0)
        self.assertFalse(any(k.startswith("lora.") for k in converted))
        # a tap layer from 0 is that layer's output, one past it in the "all" list
        self.assertEqual(pk.layers_from_metadata({"donor_layer": "20"}), (21,))

    def test_published_metadata(self):
        source = headers()
        for name in ("minimax_h3_32b_pk_lora_qwen3.5_9b", "minimax_h3_32b_pk_lora_qwen3.5_2b",
                     "minimax_h3_32b_pk_lora_qwen3.8_27b"):
            meta = source[name]["__metadata__"]
            layers = pk.layers_from_metadata(meta)
            self.assertEqual(layers[0], 0, name)
            rows, width = source[name]["R"][1]
            self.assertEqual((rows % len(layers), width), (0, 5120), name)
            pk.check_metadata(meta)

    def test_char_overlap_keys_are_refused(self):
        meta = headers()["minimax_h3_32b_pk_ridge_charov_gemma4_e4b"]["__metadata__"]
        with self.assertRaises(pk.PlatosKeyError):
            pk.convert_key({"R": torch.zeros(1, 1), "scale": torch.ones(()), "donor_mean": torch.zeros(1),
                            "target_mean": torch.zeros(1)}, meta)


class LoraTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        block = nn.Module()
        block.mlp = nn.Module()
        block.mlp.down_proj = nn.Linear(8, 6)
        tower = nn.Module()
        tower.layers = nn.ModuleList([nn.Module()])
        tower.layers[0].mlp = nn.Module()
        tower.layers[0].mlp.down_proj = nn.Linear(8, 6)
        self.root = nn.Module()
        self.root.model = nn.Module()
        self.root.model.layers = nn.ModuleList([block])
        self.root.visual = tower
        self.a, self.b = torch.randn(2, 8), torch.randn(6, 2)

    def test_hook_adds_the_scaled_product_on_language_layers_only(self):
        layer, vision = self.root.model.layers[0].mlp.down_proj, self.root.visual.layers[0].mlp.down_proj
        x = torch.randn(3, 8)
        plain, plain_vision = layer(x), vision(x)
        with pk.lora_hooks(self.root, {"layers.0.mlp.down_proj": (self.a, self.b)}, 0.5) as hooked:
            self.assertEqual(hooked, 1)
            merged = nn.functional.linear(x, layer.weight + 0.5 * self.b @ self.a, layer.bias)
            torch.testing.assert_close(layer(x), merged)
            torch.testing.assert_close(vision(x), plain_vision)
        torch.testing.assert_close(layer(x), plain)

    def test_no_targets_hooks_nothing(self):
        with pk.lora_hooks(self.root, {}, 1.0) as hooked:
            self.assertEqual(hooked, 0)


class FakeTokenizers:
    """Qwen3-VL ids are characters (1000 + code point); the donor tokenizer splits every piece into characters (5000 +
    code point), so a piece can take several donor tokens."""

    @staticmethod
    def decode(token):
        return chr(token - 1000)

    @staticmethod
    def encode(piece):
        return [5000 + ord(c) for c in piece.replace("|", "ab")]


class SegmentationTests(unittest.TestCase):
    def test_matches_the_node(self):
        target = [1000 + ord(c) for c in "a|b c||"]
        expected = node_forced(target, FakeTokenizers.decode, FakeTokenizers.encode)
        self.assertEqual(pk.forced_segmentation(target, FakeTokenizers.decode, FakeTokenizers.encode), expected)
        donor, last = expected
        self.assertEqual(len(last), len(target))
        self.assertEqual(last[-1], len(donor) - 1)

    def test_an_empty_piece_takes_the_space(self):
        donor, last = pk.forced_segmentation([1, 2], lambda t: "" if t == 1 else "x", lambda s: [ord(c) for c in s])
        self.assertEqual((donor, last), ([ord(" "), ord("x")], [0, 1]))

    @unittest.skipUnless(FORGE, "FORGE_NEO_DIR names a Forge Neo checkout with Qwen 3.5's tokenizer")
    def test_real_tokenizers(self):
        from transformers import AutoTokenizer

        target = AutoTokenizer.from_pretrained(str(H3_TOKENIZER))
        donor = AutoTokenizer.from_pretrained(os.path.join(FORGE, "backend", "huggingface", "OpenMOSS-Team",
                                                           "MOSS-Image-SFT", "tokenizer"))
        text = ('A woman in a red coat walks through a rainy street at night, neon reflections. She says: "Não '
                'acredito!" 一只猫 🐱 café')
        ids = target(text, add_special_tokens=False)["input_ids"]

        def encode(piece):
            return donor.encode(piece, add_special_tokens=False)

        got = pk.forced_segmentation(ids, lambda t: target.decode([t]), encode)
        self.assertEqual(got, node_forced(ids, lambda t: target.decode([t]), encode))
        # every Qwen3-VL piece of this prompt is one Qwen 3.5 token
        self.assertEqual(got[1], list(range(len(ids))))


class SinkTests(unittest.TestCase):
    def test_matches_the_node(self):
        sink = torch.randn(5120) * 224
        weak = torch.randn(1, 4, 5120)
        strong = weak.clone()
        strong[:, 0] *= 100
        for cond in (weak, strong, weak[:, :1]):
            torch.testing.assert_close(pk.restore_sink(cond, sink), node_sink(cond, sink))
        self.assertIs(pk.restore_sink(weak, None), weak)


class DonorTests(unittest.TestCase):
    # ComfyUI comfy/text_encoders/qwen35.py QWEN35_MODELS (Qwen 3.8 27B: its qwen35_27b sizes)
    EXPECTED = {
        "qwen3.5_2b_bf16": dict(hidden_size=2048, intermediate_size=6144, num_hidden_layers=24, num_attention_heads=8,
                                num_key_value_heads=2, linear_num_value_heads=16),
        "qwen3.5_4b_bf16": dict(hidden_size=2560, intermediate_size=9216, num_hidden_layers=32, num_attention_heads=16,
                                num_key_value_heads=4, linear_num_value_heads=32),
        "qwen3.5_9b_int8_convrot": dict(hidden_size=4096, intermediate_size=12288, num_hidden_layers=32,
                                        num_attention_heads=16, num_key_value_heads=4, linear_num_value_heads=32),
        "qwen3.8_27b_w4a8": dict(hidden_size=5120, intermediate_size=17408, num_hidden_layers=64,
                                 num_attention_heads=24, num_key_value_heads=4, linear_num_value_heads=48),
    }

    def test_sizes_from_the_published_files(self):
        source = headers()
        for name, expected in self.EXPECTED.items():
            header = {k: {"dtype": v[0], "shape": v[1]} for k, v in source[name].items() if k != "__metadata__"}
            sizes = pk.donor_config(header)
            for field, value in expected.items():
                self.assertEqual(sizes[field], value, f"{name} {field}")
            self.assertEqual((sizes["vocab_size"], sizes["head_dim"], sizes["linear_num_key_heads"],
                              sizes["linear_key_head_dim"], sizes["linear_value_head_dim"]), (248320, 256, 16, 128, 128))
            n = sizes["num_hidden_layers"]
            self.assertEqual(sizes["layer_types"],
                             ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n)], name)

    def test_only_the_language_layers_are_kept(self):
        sd = {"model.language_model.layers.0.linear_attn.A_log": 1, "model.visual.blocks.0.attn.qkv.weight": 2,
              "lm_head.weight": 3, "mtp.fc.weight": 4, "model.language_model.embed_tokens.weight": 5}
        self.assertTrue(pk.is_donor(sd))
        self.assertEqual(set(pk.donor_state_dict(sd)), {"model.language_model.layers.0.linear_attn.A_log",
                                                         "model.language_model.embed_tokens.weight"})


class SelectionTests(unittest.TestCase):
    """The Qwen 3.5 and its key, selected under VAE / Text Encoder with an H3 checkpoint."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = {**headers(), **headers("ph3_headers.json.gz")}
        self.dit = checkpoint(self.root / "minimax_h3_fl2va.safetensors", DIT)
        self.vaes = [checkpoint(self.root / "video.safetensors", VIDEO_VAE),
                     checkpoint(self.root / "audio.safetensors", AUDIO_VAE)]

    def file(self, name):
        entry = self.source[name]
        tensors = {k: tuple(v) for k, v in entry.items() if k != "__metadata__"}
        return checkpoint(self.root / f"{name}.safetensors", tensors, entry.get("__metadata__"))

    def test_roles(self):
        self.assertEqual(inspect_model(self.file("qwen3.5_9b_int8_convrot")).role, "pk_text_encoder")
        self.assertEqual(inspect_model(self.file("minimax_h3_32b_pk_lora_qwen3.5_9b")).role, "pk_key")

    def test_each_published_pair(self):
        for donor, key in (("qwen3.5_2b_bf16", "minimax_h3_32b_pk_lora_qwen3.5_2b"),
                           ("qwen3.5_4b_bf16", "minimax_h3_32b_pk_lora_qwen3.5_4b"),
                           ("qwen3.5_9b_int8_convrot", "minimax_h3_32b_pk_lora_qwen3.5_9b"),
                           ("qwen3.5_9b_int8_convrot", "minimax_h3_32b_pk_ridge_qwen3.5_9b"),
                           ("qwen3.8_27b_w4a8", "minimax_h3_32b_pk_lora_qwen3.8_27b")):
            components = resolve_components(self.dit, [self.file(donor), self.file(key)] + self.vaes)
            self.assertEqual(components.text_encoder.path.name, f"{donor}.safetensors")
            self.assertEqual(components.variant, H3)
            self.assertIn(key, components.experimental)

    def test_mismatched_keys_are_refused(self):
        cases = (
            # same width (2560), Gemma 4's LoRA names attention layers Qwen 3.5 does not have
            ("qwen3.5_4b_bf16", "minimax_h3_32b_pk_lora_gemma4_e4b"),
            ("qwen3.5_4b_bf16", "minimax_h3_32b_pk_lora_qwen3.5_9b"),
            ("qwen3.5_9b_int8_convrot", "minimax_h3_32b_pk_lora_qwen3.5_2b"),
            ("qwen3.5_4b_bf16", "minimax_h3_32b_pk_ridge_charov_gemma4_e4b"),
        )
        for donor, key in cases:
            with self.assertRaises(H3Error, msg=f"{donor} + {key}"):
                resolve_components(self.dit, [self.file(donor), self.file(key)] + self.vaes)

    def test_in_front_of_p_h3_image(self):
        # experimental: the key in place of P-H3-Image's own 4B encoder, with its DiT and VAE
        dit, vae = self.file("p-h3-image_int8_convrot"), self.file("p-h3-image_vae_bf16")
        donor, key = self.file("qwen3.5_2b_bf16"), self.file("minimax_h3_32b_pk_lora_qwen3.5_2b")
        components = resolve_components(dit, [donor, key, vae])
        self.assertEqual((components.variant, components.audio_vae), (PH3_IMAGE, None))
        self.assertEqual(components.text_encoder.path.name, "qwen3.5_2b_bf16.safetensors")
        self.assertIn("pk_lora_qwen3.5_2b", components.experimental)
        with self.assertRaisesRegex(H3Error, "Two text encoders"):
            resolve_components(dit, [donor, key, vae, self.file("p-h3-image_text_encoder_bf16")])
        with self.assertRaisesRegex(H3Error, "mixed"):
            resolve_components(dit, [donor, key, vae, self.vaes[1]])

    def test_one_small_encoder_in_front_of_h3_video(self):
        # the key and P-H3-Image's 4B both stand in for the 32B encoder (experimental): either one, never both
        donor, key = self.file("qwen3.5_2b_bf16"), self.file("minimax_h3_32b_pk_lora_qwen3.5_2b")
        ph3_te = self.file("p-h3-image_text_encoder_bf16")
        self.assertIn("pk_lora_qwen3.5_2b", resolve_components(self.dit, [donor, key] + self.vaes).experimental)
        self.assertEqual(resolve_components(self.dit, [ph3_te] + self.vaes).experimental, "P-H3-Image text encoder")
        with self.assertRaisesRegex(H3Error, "Two text encoders"):
            resolve_components(self.dit, [donor, key, ph3_te] + self.vaes)

    def test_both_files_and_one_text_encoder(self):
        donor, key = self.file("qwen3.5_9b_int8_convrot"), self.file("minimax_h3_32b_pk_lora_qwen3.5_9b")
        for modules in ([self.file("qwen3.5_2b_bf16")], [key]):
            with self.assertRaisesRegex(H3Error, "needs the Qwen 3.5 text encoder and its Plato's Key"):
                resolve_components(self.dit, modules + self.vaes)
        # the 9B alone is still named as the prompt expander it was taken for (issue #8)
        with self.assertRaisesRegex(H3Error, "is a prompt expander.*with its Plato's Key selected too"):
            resolve_components(self.dit, [donor] + self.vaes)
        big = checkpoint(self.root / "qwen3vl_32b.safetensors", TE)
        with self.assertRaisesRegex(H3Error, "Two text encoders"):
            resolve_components(self.dit, [donor, key, big] + self.vaes)


class FakeClip:
    """The VisionSpanClipModel the engine wraps the encoder in: records what each prompt is encoded with."""

    def __init__(self, encoder):
        self.encoder, self.calls = encoder, []

    def encode_token_weights(self, tokens):
        self.calls.append((tokens, self.encoder.segment))
        return [[torch.zeros(len(self.encoder.segment or tokens[0]), 4)]]


@unittest.skipUnless(forge_stubs.KITCHEN, "needs comfy-kitchen")
class TextEngineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(sys.modules, forge_stubs.text_processing()))
        sys.modules.pop("forge_h3.native.text_engine", None)
        self.addCleanup(sys.modules.pop, "forge_h3.native.text_engine", None)
        self.module = importlib.import_module("forge_h3.native.text_engine")

    def engine(self, forced, edit=False):
        encoder = types.SimpleNamespace(pk_key=types.SimpleNamespace(is_forced=forced), segment=None)
        donor = types.SimpleNamespace(encode=lambda piece, add_special_tokens=False: FakeTokenizers.encode(piece))
        engine = self.module.PlatosKeyTextEngine(text_encoder=encoder, tokenizer=None, donor_tokenizer=donor, edit=edit)
        engine.tokenizer.tokenizer = types.SimpleNamespace(decode=lambda ids: FakeTokenizers.decode(ids[0]))
        engine.text_encoder = FakeClip(encoder)
        return engine, encoder

    def test_forced_segmentation_per_prompt(self):
        engine, encoder = self.engine(forced=True)
        engine.vision_spans = [(0, 3)]
        out = engine(["a|b", "a|b", "c"], images=[object()], audios=1, videos=[object()])
        self.assertEqual(len(out), 3)
        calls = engine.text_encoder.calls
        # one encode per distinct prompt; pictures, videos and audio labels stay out of it
        self.assertEqual(len(calls), 2)
        tokens, segment = calls[0]
        self.assertEqual([t for t, _ in tokens[0]], FakeTokenizers.encode("a|b"))
        self.assertEqual(segment, [0, 2, 3])
        self.assertEqual(calls[1][1], [0])
        self.assertIsNone(encoder.segment)
        self.assertEqual(engine.vision_spans, [])

    def test_other_keys_take_qwen35s_tokens(self):
        engine, _ = self.engine(forced=False)
        engine(["a|b"])
        tokens, segment = engine.text_encoder.calls[0]
        self.assertEqual(([t for t, _ in tokens[0]], segment), (FakeTokenizers.encode("a|b"), None))

    def test_p_h3_image_edits_with_pictures(self):
        # P-H3-Image's wording (PH3ImageTextEngine): with pictures the prompt edits <Picture 1>; without, as written
        engine, _ = self.engine(forced=False, edit=True)
        engine(["hat"], images=[object()])
        engine(["sky"])
        prompts = [[t for t, _ in tokens[0]] for tokens, _ in engine.text_encoder.calls]
        self.assertEqual(prompts, [FakeTokenizers.encode("Edit <Picture 1>. hat"), FakeTokenizers.encode("sky")])

    def test_empty_prompt_is_the_pad_token(self):
        engine, _ = self.engine(forced=True)
        engine([""])
        self.assertEqual(engine.text_encoder.calls[0], ([[(self.module.PAD, 1.0)]], None))


@unittest.skipUnless(FORGE, "FORGE_NEO_DIR names a Forge Neo checkout with Qwen 3.5 (backend/nn/llm/llama.py)")
class ForgeQwen35Tests(unittest.TestCase):
    def test_forge_qwen35_and_the_encoder(self):
        script = Path(__file__).parent / "reference" / "pk_forge_check.py"
        result = subprocess.run([sys.executable, str(script), FORGE], capture_output=True, text=True, timeout=600,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])
        self.assertEqual(result.stdout.strip().splitlines()[-1], "ok")


if __name__ == "__main__":
    unittest.main()
