"""Steppe H3 -> FLUX.2 latent translator (experimental): decodes a MiniMax-H3-Image still through the FLUX.2 VAE.

The translator turns the H3-Image latent of a picture into the FLUX.2 VAE latent of the same picture, which Forge
Neo's own FLUX.2 VAE then decodes, in place of the H3-Image decoder. One network pass (or a 30-step flow for the base
model), no prompt and no second sampling of the diffusion model.

Ported from TensorForger's ComfyUI-Steppe 1.2.0 (steppe/flux_transformer.py, translator_transformer.py and
translation.py), trimmed to the translator: https://github.com/TensorForger/ComfyUI-Steppe

    MIT License

    Copyright (c) 2026 TensorForger

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

The translator weights (TensorForger/Steppe-H3-to-Flux.2) are distributed under the MiniMax-H3-Image Community License
Agreement, not under the MIT License; the user downloads them. Pure torch: the network sizes are read from the weights.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as functional

LATENT_CHANNELS = 32
WINDOW_SIZE = 8
FREQUENCY_DIM = 256
SIGMA_SCALE = 1000.0
HFF_SCALE = 1000.0
GUIDANCE_SCALE = 500.0
MAX_NORM_GROUPS = 32
# the source (H3-Image, 16x) grid is twice as coarse as the unpacked FLUX.2 grid (8x)
SCALE = 2
LINEAR_BASE_KERNEL = 3
SOURCE_CHANNELS = 24
FLUX_PACKED_CHANNELS = 4 * LATENT_CHANNELS
NOISE_SCALE = 1.0
STUDENT_SIGMA = 1.0
# the base (multi step) model: Euler steps and SD3 sigma shift recommended by the author
FLOW_STEPS = 30
FLOW_SHIFT = 2.0

# tensors every translator file has (models.py reads the same keys from the header)
KEYS = ("linear_base.weight", "residual_std", "input_conv.weight", "source_encoder.input_conv.weight")
FLOAT32_BUFFERS = ("linear_base.weight", "linear_base.bias", "residual_mean", "residual_std")


def is_translator(state_dict) -> bool:
    return all(k in state_dict for k in KEYS)


def flux2_vae_keys(state_dict: dict) -> dict:
    """The names Forge Neo's AutoencoderKLFlux2 reads: Comfy-Org's and Black Forest Labs' files keep the quant convs
    inside the encoder and decoder (Forge's loader.replace_state_dict renames them the same way)."""
    renames = {"decoder.post_quant_conv.": "post_quant_conv.", "encoder.quant_conv.": "quant_conv."}
    out = {}
    for key, value in state_dict.items():
        prefix = next((p for p in renames if key.startswith(p)), None)
        out[renames[prefix] + key[len(prefix):] if prefix else key] = value
    return out


def is_flux2_vae(state_dict) -> bool:
    """A FLUX.2 VAE (its batch norm runs over the 2x2 packed channels), full or small decoder."""
    running_mean = state_dict.get("bn.running_mean")
    return (running_mean is not None and tuple(running_mean.shape) == (FLUX_PACKED_CHANNELS,)
            and "decoder.conv_in.weight" in state_dict)


@dataclass(frozen=True)
class TranslatorConfig:
    width: int = 768
    depth: int = 18
    head_dim: int = 64
    mlp_hidden: int = 3072
    condition_dim: int = 512
    source_encoder_width: int = 512
    source_encoder_blocks: int = 2
    guided: bool = True

    @classmethod
    def from_state_dict(cls, sd: dict) -> "TranslatorConfig":
        """The network sizes from the tensor shapes (the file metadata says the same; a repack may drop it)."""
        def count(prefix: str, index: int) -> int:
            return 1 + max(int(k.split(".")[index]) for k in sd if k.startswith(prefix))

        return cls(width=sd["input_conv.weight"].shape[0], depth=count("blocks.", 1),
                   head_dim=sd["blocks.0.query_norm.weight"].shape[0],
                   mlp_hidden=sd["blocks.0.feed_forward_input.weight"].shape[0],
                   condition_dim=sd["conditioning.null_hff"].shape[0],
                   source_encoder_width=sd["source_encoder.input_conv.weight"].shape[0],
                   source_encoder_blocks=count("source_encoder.blocks.", 2),
                   guided=any(k.startswith("conditioning.guidance_projection.") for k in sd))


def make_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(MAX_NORM_GROUPS, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)


def sinusoidal_embedding(values: torch.Tensor, scale: float) -> torch.Tensor:
    """values [N] -> [N, FREQUENCY_DIM] float32"""
    half_dim = FREQUENCY_DIM // 2
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(half_dim, device=values.device, dtype=torch.float32)
                            / half_dim)
    angles = values.float()[:, None] * scale * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def make_projection(condition_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(FREQUENCY_DIM, condition_dim), nn.SiLU(), nn.Linear(condition_dim, condition_dim))


class ConditioningEncoder(nn.Module):
    """RMS normalized sum of the noise level, the high frequency feature (or its null embedding) and, for the single
    step model, the distilled guidance scale."""

    def __init__(self, condition_dim: int, guided: bool) -> None:
        super().__init__()
        self.sigma_projection = make_projection(condition_dim)
        self.hff_projection = make_projection(condition_dim)
        self.null_hff = nn.Parameter(torch.zeros(condition_dim))
        if guided:
            self.guidance_projection = make_projection(condition_dim)

    def forward(self, sigmas, hff, hff_mask, guidance=None):
        weight_dtype = self.sigma_projection[0].weight.dtype
        sigma_embedding = self.sigma_projection(sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype))
        hff_embedding = self.hff_projection(sinusoidal_embedding(hff, HFF_SCALE).to(weight_dtype))
        hff_embedding = torch.where(hff_mask[:, None], hff_embedding, self.null_hff.to(hff_embedding.dtype)[None])
        condition = sigma_embedding + hff_embedding
        if hasattr(self, "guidance_projection"):
            condition = condition + self.guidance_projection(
                sinusoidal_embedding(guidance - 1.0, GUIDANCE_SCALE).to(weight_dtype))
        return functional.rms_norm(condition, (condition.shape[-1],))


class PlainResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm_first = make_group_norm(channels)
        self.conv_first = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm_second = make_group_norm(channels)
        self.conv_second = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, features):
        hidden = self.conv_first(functional.silu(self.norm_first(features)))
        return features + self.conv_second(functional.silu(self.norm_second(hidden)))


class SourceEncoder(nn.Module):
    """Learned 2x upsampling of the source latents to the transformer width."""

    def __init__(self, channels: int, output_channels: int, num_blocks: int, input_channels: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(input_channels, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(channels) for _ in range(num_blocks)))
        self.upsample_norm = make_group_norm(channels)
        self.upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.output = nn.Conv2d(channels, output_channels, 1)

    def forward(self, latents_source):
        features = self.blocks(self.input_conv(latents_source))
        features = functional.pixel_shuffle(self.upsample(functional.silu(self.upsample_norm(features))), 2)
        return self.output(features)


def window_partition(tokens: torch.Tensor) -> torch.Tensor:
    """[N, H, W, D] -> [N, windows, WINDOW_SIZE ** 2, D]"""
    count, height, width, dim = tokens.shape
    rows, columns = height // WINDOW_SIZE, width // WINDOW_SIZE
    tokens = tokens.reshape(count, rows, WINDOW_SIZE, columns, WINDOW_SIZE, dim).permute(0, 1, 3, 2, 4, 5)
    return tokens.reshape(count, rows * columns, WINDOW_SIZE * WINDOW_SIZE, dim)


def window_merge(windows: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """[N, windows, WINDOW_SIZE ** 2, D] -> [N, H, W, D]"""
    count, _, _, dim = windows.shape
    rows, columns = height // WINDOW_SIZE, width // WINDOW_SIZE
    windows = windows.reshape(count, rows, columns, WINDOW_SIZE, WINDOW_SIZE, dim).permute(0, 1, 3, 2, 4, 5)
    return windows.reshape(count, height, width, dim)


def shifted_window_mask(height: int, width: int, shift: int, device) -> torch.Tensor:
    """Swin mask for cyclically shifted windows: [windows, t, t], True = attend."""
    region = torch.zeros(height, width, device=device)
    label = 0
    for row_slice in (slice(0, -WINDOW_SIZE), slice(-WINDOW_SIZE, -shift), slice(-shift, None)):
        for column_slice in (slice(0, -WINDOW_SIZE), slice(-WINDOW_SIZE, -shift), slice(-shift, None)):
            region[row_slice, column_slice] = label
            label += 1
    region_windows = window_partition(region[None, :, :, None])[0, :, :, 0]
    return region_windows[:, :, None] == region_windows[:, None, :]


class TransformerBlock(nn.Module):
    """adaLN-zero block: (shifted) window self-attention with relative position bias and QK-norm, GELU MLP with a
    depthwise 3x3 convolution."""

    def __init__(self, config: TranslatorConfig, shift: bool) -> None:
        super().__init__()
        dim = config.width
        self.head_dim = config.head_dim
        self.heads = dim // config.head_dim
        self.shift = WINDOW_SIZE // 2 if shift else 0
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 6 * dim))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        self.relative_bias = nn.Parameter(torch.zeros(self.heads, (2 * WINDOW_SIZE - 1) ** 2))
        coordinates = torch.stack(torch.meshgrid(torch.arange(WINDOW_SIZE), torch.arange(WINDOW_SIZE),
                                                 indexing="ij")).flatten(1)
        relative = coordinates[:, :, None] - coordinates[:, None, :] + WINDOW_SIZE - 1
        self.register_buffer("relative_index", relative[0] * (2 * WINDOW_SIZE - 1) + relative[1], persistent=False)
        self.feed_forward_input = nn.Linear(dim, config.mlp_hidden)
        self.feed_forward_conv = nn.Conv2d(config.mlp_hidden, config.mlp_hidden, 3, padding=1, groups=config.mlp_hidden)
        self.feed_forward_output = nn.Linear(config.mlp_hidden, dim)

    def _attention(self, tokens, shift_mask):
        count, height, width, dim = tokens.shape
        if self.shift:
            tokens = torch.roll(tokens, (-self.shift, -self.shift), dims=(1, 2))
        windows = window_partition(self.qkv(tokens))
        num_windows, window_tokens = windows.shape[1], windows.shape[2]
        qkv = windows.reshape(count * num_windows, window_tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        qkv = torch.stack([self.query_norm(qkv[0]), self.key_norm(qkv[1]), qkv[2]])
        bias = self.relative_bias[:, self.relative_index].to(qkv.dtype)[None]
        if self.shift:
            bias = bias.masked_fill(~shift_mask[:, None], float("-inf"))
            bias = bias.expand(count, -1, -1, -1, -1).reshape(count * num_windows, self.heads, window_tokens,
                                                               window_tokens)
        attended = functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias)
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        attended = window_merge(self.attention_output(attended), height, width)
        if self.shift:
            attended = torch.roll(attended, (self.shift, self.shift), dims=(1, 2))
        return attended

    def _feed_forward(self, tokens):
        hidden = self.feed_forward_input(tokens).permute(0, 3, 1, 2)
        hidden = self.feed_forward_conv(hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def forward(self, tokens, condition, shift_mask):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(condition)[:, None, None, :].chunk(6, -1)
        tokens = tokens + gate_a * self._attention(self.norm(tokens) * (1 + scale_a) + shift_a, shift_mask)
        return tokens + gate_f * self._feed_forward(self.norm(tokens) * (1 + scale_f) + shift_f)


class LinearBase(nn.Module):
    """Fixed least squares estimate of the FLUX.2 latent: a 3x3 convolution (replicate padding) to the 2x2 target
    tokens of every source token, pixel shuffle. Runs in float32."""

    def __init__(self, source_channels: int) -> None:
        super().__init__()
        self.register_buffer("weight", torch.zeros(SCALE * SCALE * LATENT_CHANNELS, source_channels,
                                                   LINEAR_BASE_KERNEL, LINEAR_BASE_KERNEL))
        self.register_buffer("bias", torch.zeros(SCALE * SCALE * LATENT_CHANNELS))

    def forward(self, latents_source):
        padded = functional.pad(latents_source.float(), [LINEAR_BASE_KERNEL // 2] * 4, mode="replicate")
        return functional.pixel_shuffle(functional.conv2d(padded, self.weight.float(), self.bias.float()), SCALE)


class SteppeTranslator(nn.Module):
    """Velocity model of the residual flow on unpacked, batch norm normalized FLUX.2 latents (32 channels),
    conditioned on the H3-Image latents on the 2x coarser grid; `guided` is the single step model."""

    def __init__(self, config: TranslatorConfig, source_channels: int = SOURCE_CHANNELS) -> None:
        super().__init__()
        dim = config.width
        self.config = config
        self.guided = config.guided
        self.conditioning = ConditioningEncoder(config.condition_dim, config.guided)
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(config.source_encoder_width, dim, config.source_encoder_blocks,
                                            input_channels=source_channels)
        self.blocks = nn.ModuleList(TransformerBlock(config, shift=index % 2 == 1) for index in range(config.depth))
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 2 * dim))
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, LATENT_CHANNELS)
        self.linear_base = LinearBase(source_channels)
        self.register_buffer("residual_mean", torch.zeros(1, LATENT_CHANNELS, 1, 1))
        self.register_buffer("residual_std", torch.ones(1, LATENT_CHANNELS, 1, 1))

    @property
    def dtype(self) -> torch.dtype:
        return self.input_conv.weight.dtype

    def from_residual(self, residual, latents_base):
        return latents_base + self.residual_mean.float() + self.residual_std.float() * residual.float()

    def forward(self, noisy_residual, sigmas, latents_source, latents_base, hff, hff_mask, guidance=None):
        height, width = noisy_residual.shape[2:]
        condition = self.conditioning(sigmas, hff, hff_mask, guidance)
        stacked = torch.cat([noisy_residual, latents_base.to(noisy_residual.dtype)], dim=1)
        features = self.input_conv(stacked) + self.source_encoder(latents_source.to(noisy_residual.dtype))
        tokens = features.permute(0, 2, 3, 1).contiguous()
        del features, stacked
        shift_mask = shifted_window_mask(height, width, WINDOW_SIZE // 2, tokens.device)
        for block in self.blocks:
            tokens = block(tokens, condition, shift_mask)
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        velocity = self.output(self.output_norm(tokens) * (1 + scale) + shift)
        return velocity.permute(0, 3, 1, 2)


def load_translator(sd: dict, dtype: torch.dtype = torch.float32) -> SteppeTranslator:
    """A translator on the CPU in `dtype`, its linear base and residual statistics in float32."""
    if sd["linear_base.weight"].shape[1] != SOURCE_CHANNELS:
        raise ValueError("this Steppe translator does not read MiniMax-H3-Image latents")
    model = SteppeTranslator(TranslatorConfig.from_state_dict(sd))
    model.load_state_dict(sd)
    model = model.to(dtype).eval().requires_grad_(False)
    for name in FLOAT32_BUFFERS:
        owner_name, _, buffer_name = name.rpartition(".")
        owner = model.get_submodule(owner_name) if owner_name else model
        setattr(owner, buffer_name, sd[name].float())
    return model


def pad_to_window_grid(latents: torch.Tensor) -> torch.Tensor:
    """Replicate padding (bottom, right) so that the FLUX.2 grid is a multiple of the window size."""
    multiple = WINDOW_SIZE // SCALE
    pad_height, pad_width = -latents.shape[2] % multiple, -latents.shape[3] % multiple
    if pad_height == 0 and pad_width == 0:
        return latents
    return functional.pad(latents, (0, pad_width, 0, pad_height), mode="replicate")


def hff_inputs(value, device):
    hff = torch.full((1,), 0.0 if value is None else float(value), device=device)
    return hff, torch.full((1,), value is not None, dtype=torch.bool, device=device)


def pack(latents: torch.Tensor) -> torch.Tensor:
    """Unpacked [N, 32, 2h, 2w] -> 2x2 packed [N, 128, h, w], channel order (C, 2, 2), as Forge's FLUX.2 VAE reads it."""
    count, channels, height, width = latents.shape
    latents = latents.reshape(count, channels, height // 2, 2, width // 2, 2).permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(count, channels * 4, height // 2, width // 2)


@torch.no_grad()
def translate(model: SteppeTranslator, latents: torch.Tensor, seed: int = 0, hff: float | None = None,
              guidance: float = 1.0) -> torch.Tensor:
    """MiniMax-H3-Image latents [1, 24, 1, h, w] or [1, 24, h, w] as the sampler leaves them (already normalized by the
    VAE's statistics) -> the FLUX.2 VAE latents of the same picture, [1, 128, h, w] packed and batch norm normalized,
    float32 on the model's device. The noise comes from a CPU generator, so the result does not depend on the device.
    The author's defaults: no hff, guidance 1."""
    device, dtype = model.input_conv.weight.device, model.dtype
    source = latents[:, :, 0] if latents.ndim == 5 else latents
    source = source.to(device, torch.float32)
    height, width = source.shape[2:]
    padded = pad_to_window_grid(source)
    base = model.linear_base(padded)
    noise = torch.randn((1, LATENT_CHANNELS, *base.shape[2:]), generator=torch.Generator().manual_seed(seed))
    samples = NOISE_SCALE * noise.to(device)
    hff_value, hff_mask = hff_inputs(hff, device)
    if model.guided:
        velocity = model(samples.to(dtype), torch.full((1,), STUDENT_SIGMA, device=device), padded.to(dtype),
                         base.to(dtype), hff_value, hff_mask, torch.full((1,), float(guidance), device=device))
        residual = samples - velocity.float()
    else:
        sigmas = torch.linspace(1.0, 0.0, FLOW_STEPS + 1, device=device)
        sigmas = FLOW_SHIFT * sigmas / (1.0 + (FLOW_SHIFT - 1.0) * sigmas)
        residual = samples
        for current, following in zip(sigmas[:-1], sigmas[1:]):
            velocity = model(residual.to(dtype), current.expand(1), padded.to(dtype), base.to(dtype), hff_value,
                             hff_mask).float()
            residual = residual + (following - current) * velocity
    translated = model.from_residual(residual, base)[:, :, :SCALE * height, :SCALE * width]
    return pack(translated)


def translate_memory(shape, dtype: torch.dtype, width: int = 768, mlp_hidden: int = 3072) -> int:
    """Bytes the activations of one pass take for an H3-Image latent of `shape` (..., h, w): the MLP's hidden features
    of the FLUX.2 grid (4 tokens per source token) dominate, twice over for the depthwise convolution."""
    tokens = SCALE * SCALE * math.prod(shape[-2:])
    size = torch.finfo(dtype).bits // 8
    return tokens * (3 * mlp_hidden + 6 * width) * size + tokens * LATENT_CHANNELS * 4 * 8
