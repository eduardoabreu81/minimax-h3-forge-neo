"""Steppe H3 -> FLUX.2 (experimental): the translator and FLUX.2 VAE recognized from their headers and checked next to the
MiniMax-H3-Image files, and the ported network against TensorForger's ComfyUI-Steppe 1.2.0 (tests/reference/steppe,
unchanged) on a small random network, for the single step and the flow model.

The fixture holds only tensor names, dtypes, shapes and metadata of TensorForger/Steppe-H3-to-Flux.2's two files and
of a plain and an fp8 FLUX.2 VAE (no weights).
"""

import dataclasses
import unittest

from test_contracts import checkpoint
from test_h3_image import H3_TE, Files, compact_headers, tensors

try:
    import torch
except ImportError:
    torch = None

from forge_h3.contracts import H3_IMAGE, H3Error
from forge_h3.models import inspect_model, resolve_components

TRANSLATORS = ("steppe_h3_to_flux_2_200M_1step", "steppe_h3_to_flux_2_200M_base")


class SteppeFiles(Files):
    def setUp(self):
        super().setUp()
        self.sources.append(compact_headers("steppe_headers.json.gz"))


class ComponentTests(SteppeFiles, unittest.TestCase):
    def test_roles(self):
        for name in TRANSLATORS:
            self.assertEqual(inspect_model(self.file(name)).role, "steppe", name)
        self.assertEqual(inspect_model(self.file("flux2-vae")).role, "flux2_vae")
        self.assertEqual(inspect_model(self.file("flux2HDRVAEKrea2Flux2_fp8")).role, "flux2_vae")
        # the neighbours keep theirs
        self.assertEqual(inspect_model(self.file("minimax_h3_image_vae_fp16")).role, "h3i_vae")

    def test_the_decoder_rides_along_with_the_image_vae(self):
        dit, te, vae = (self.file("minimax_h3_image_pruned_w4a8"), self.file(H3_TE),
                        self.file("minimax_h3_image_vae_fp16"))
        for name in TRANSLATORS:
            components = resolve_components(dit, [te, vae, self.file(name), self.file("flux2-vae")])
            self.assertEqual(components.variant, H3_IMAGE)
            self.assertEqual(components.experimental, f"Steppe decoder {name}.safetensors with flux2-vae.safetensors")
            # the decoder is no component of its own: the image VAE stays, for edits too
            self.assertEqual([m.role for m in components.models], ["dit", "text_encoder", "h3i_vae"])

    def test_what_it_cannot_take_is_refused(self):
        dit, te, vae = (self.file("minimax_h3_image_pruned_w4a8"), self.file(H3_TE),
                        self.file("minimax_h3_image_vae_fp16"))
        translator, flux2 = self.file(TRANSLATORS[0]), self.file("flux2-vae")
        h3 = self.file("minimax_h3_fl2va_pruned_int8_convrot")
        video, audio = self.file("minimax_h3_video_vae_fp16"), self.file("minimax_h3_audio_vae_fp32")
        other_source = dict(tensors(compact_headers("steppe_headers.json.gz")[TRANSLATORS[0]]))
        other_source["linear_base.weight"] = ("F32", [128, 16, 3, 3])
        wan = checkpoint(self.root / "steppe_wan.safetensors", other_source)
        cases = (
            ([te, vae, translator], "select the FLUX.2 VAE"),
            ([te, vae, flux2], "select the Steppe translator"),
            ([te, vae, translator, self.file("flux2HDRVAEKrea2Flux2_fp8")], "quantized FLUX.2 VAE"),
            ([te, vae, wan, flux2], "does not translate MiniMax-H3-Image latents"),
            ([te, translator, flux2], "MiniMax-H3-Image VAE"),
        )
        for parts, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(H3Error, message):
                    resolve_components(dit, parts)
        with self.assertRaisesRegex(H3Error, "MiniMax-H3-Image stills only"):
            resolve_components(h3, [te, video, audio, translator, flux2])


@unittest.skipIf(torch is None, "needs torch")
class PortTests(unittest.TestCase):
    """The port against the original networks: same weights, same latents, same noise."""

    @classmethod
    def setUpClass(cls):
        from reference.steppe import (
            flux_transformer,
            latent_spaces,
            translator_transformer,
        )

        from forge_h3.native import steppe
        cls.steppe, cls.flux_transformer, cls.translator_transformer = steppe, flux_transformer, translator_transformer
        cls.latent_spaces = latent_spaces

    def reference(self, guided):
        torch.manual_seed(7)
        config = self.flux_transformer.FluxTransformerConfig(
            width=64, depth=3, head_dim=32, mlp_hidden=96, condition_dim=48, source_encoder_width=32,
            source_encoder_blocks=2, residual_std=tuple((0.5 + torch.rand(32)).tolist()))
        model = self.translator_transformer.SteppeFluxTranslator(config, 24, guided=guided)
        with torch.no_grad():
            for tensor in list(model.parameters()) + [model.residual_mean, model.linear_base.weight,
                                                      model.linear_base.bias]:
                tensor.copy_(torch.randn_like(tensor) * 0.2)
        return model.eval()

    def reference_translate(self, model, latents, steps=None, shift=None):
        """translation.translate_latents for one picture, as ComfyUI-Steppe 1.2.0 runs it (seed 0, no hff, guidance 1)."""
        from reference.steppe.translator_transformer import SCALE
        tr = self.translator_transformer
        normalized = latents[:, :, 0].float()
        height, width = normalized.shape[2:]
        multiple = self.flux_transformer.WINDOW_SIZE // SCALE
        padded = torch.nn.functional.pad(normalized, (0, -width % multiple, 0, -height % multiple), mode="replicate")
        base = model.linear_base(padded)
        noise = torch.randn((1, base.shape[1], *base.shape[2:]), generator=torch.Generator().manual_seed(0))
        hff, mask = torch.zeros(1), torch.zeros(1, dtype=torch.bool)
        if model.guided:
            velocity = model(noise, torch.ones(1), padded, base, hff, mask, torch.ones(1))
            residual = noise - velocity.float()
        else:
            sigmas = torch.linspace(1.0, 0.0, steps + 1)
            sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
            residual = noise
            for current, following in zip(sigmas[:-1], sigmas[1:]):
                residual = residual + (following - current) * model(residual, current.expand(1), padded, base, hff,
                                                                    mask).float()
        translated = model.from_residual(residual, base)[:, :, :SCALE * height, :SCALE * width]
        assert tr.LATENT_CHANNELS == 32
        return self.latent_spaces.FLUX_2.denormalize(translated[:, :, None])[:, :, 0]

    def check(self, guided):
        reference = self.reference(guided)
        ported = self.steppe.load_translator({k: v.clone() for k, v in reference.state_dict().items()})
        self.assertEqual(dataclasses.asdict(ported.config)["guided"], guided)
        self.assertEqual((ported.config.width, ported.config.depth, ported.config.head_dim, ported.config.mlp_hidden,
                          ported.config.condition_dim, ported.config.source_encoder_width,
                          ported.config.source_encoder_blocks), (64, 3, 32, 96, 48, 32, 2))
        torch.manual_seed(3)
        for shape in ((1, 24, 1, 7, 9), (1, 24, 1, 8, 4)):
            latents = torch.randn(shape)
            with torch.no_grad():
                expected = self.reference_translate(reference, latents, self.steppe.FLOW_STEPS, self.steppe.FLOW_SHIFT)
                got = self.steppe.translate(ported, latents)
            self.assertEqual(tuple(got.shape), (1, 128, shape[3], shape[4]))
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
            # four dimensions work too
            torch.testing.assert_close(self.steppe.translate(ported, latents[:, :, 0]), got)

    def test_single_step_matches_the_reference(self):
        self.check(guided=True)

    def test_flow_model_matches_the_reference(self):
        self.check(guided=False)

    def test_buffers_stay_float32(self):
        ported = self.steppe.load_translator(self.reference(True).state_dict(), torch.bfloat16)
        self.assertEqual(ported.dtype, torch.bfloat16)
        for name in self.steppe.FLOAT32_BUFFERS:
            self.assertEqual(ported.get_buffer(name).dtype, torch.float32, name)

    def test_files_are_told_apart(self):
        sd = self.reference(True).state_dict()
        self.assertTrue(self.steppe.is_translator(sd))
        self.assertFalse(self.steppe.is_flux2_vae(sd))
        flux2 = {"bn.running_mean": torch.zeros(128), "decoder.conv_in.weight": torch.zeros(512, 32, 3, 3)}
        self.assertTrue(self.steppe.is_flux2_vae(flux2))
        self.assertFalse(self.steppe.is_translator(flux2))
        self.assertFalse(self.steppe.is_flux2_vae({"bn.running_mean": torch.zeros(64), "decoder.conv_in.weight": 0}))

    def test_flux2_vae_keys_follow_forges_loader(self):
        # Comfy-Org's flux2-vae keeps the quant convs inside the encoder and decoder; Forge's model reads them at the top
        source = {"encoder.quant_conv.weight": 1, "decoder.post_quant_conv.bias": 2, "decoder.conv_in.weight": 3,
                  "bn.running_mean": 4}
        self.assertEqual(self.steppe.flux2_vae_keys(source), {"quant_conv.weight": 1, "post_quant_conv.bias": 2,
                                                              "decoder.conv_in.weight": 3, "bn.running_mean": 4})

    def test_pack_is_the_flux2_vae_layout(self):
        # Forge's AutoencoderKLFlux2.decode unpacks "(c pi pj) i j -> c (i pi) (j pj)"
        unpacked = torch.arange(2 * 32 * 6 * 8, dtype=torch.float32).reshape(2, 32, 6, 8)
        packed = self.steppe.pack(unpacked)
        undone = packed.reshape(2, 32, 2, 2, 3, 4).permute(0, 1, 4, 2, 5, 3).reshape(2, 32, 6, 8)
        torch.testing.assert_close(undone, unpacked)
        self.assertGreater(self.steppe.translate_memory((1, 24, 1, 96, 168), torch.bfloat16), 0)


if __name__ == "__main__":
    unittest.main()
