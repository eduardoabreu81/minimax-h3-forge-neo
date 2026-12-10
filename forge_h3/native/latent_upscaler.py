"""LBH-123-AI's 3D latent upscaler for MiniMax H3 (Minimax_h3_latent_Upscaler, 3d_conv_v1, Apache-2.0), which enlarges an
H3 latent between the two phases of Regenerate 2K Detail (detail.py).

Written from the release's architecture spec (minimax_h3_latent_upscaler_3d_conv_v1/config.json) and its tensor names:
conv_in, 12 residual blocks with a temporal convolution after every other one, a trilinear resize of height and width,
12 more blocks, then GroupNorm, SiLU and conv_out. Each residual block is modulated by an embedding of (scale - 1).
It reads the latent in the H3 VAE's normalized channel space, (x - mean) / std applied once more to the latent the DiT
samples, as the release's ComfyUI node and Wan2GP feed it.

Plain torch, so the CPU tests cover it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .video_vae import LATENTS_MEAN, LATENTS_STD

# the original release (Apache-2.0); DeepBeepMeep/MiniMax-H3 carries a byte-identical copy as
# minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors
FILE_NAME = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
URL = ("https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/"
       "minimax_h3_latent_upscaler_3d_conv_v1/" + FILE_NAME)
# the names the same weights are published under; any other file is recognized by its tensors
KNOWN_NAMES = (FILE_NAME, "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
               "minimax_h3_latent_upscaler_3d_bf16.safetensors")
# ComfyUI's folder for latent upscale models, which the release's node reads (models/latent_upscale_models)
FOLDER = "latent_upscale_models"

CHANNELS = 512
LATENT_CHANNELS = 24
BLOCKS = 12
TEMPORAL_EVERY = 2
TEMPORAL_KERNEL = 5
EMBED_DIM = 64
GROUPS = 32


def block_layout(blocks: int = BLOCKS) -> list[str]:
    """The 18 entries of in_blocks and of out_blocks: a residual block, and a temporal convolution after blocks 0, 2,
    4..."""
    layout = []
    for index in range(blocks):
        layout.append("res")
        if index % TEMPORAL_EVERY == 0:
            layout.append("temporal")
    return layout


def is_upscaler(header: dict) -> bool:
    """A safetensors header (name -> {"shape": ...}) holding this upscaler's 3D layout."""
    conv_in = header.get("conv_in.weight")
    shape = tuple(conv_in.get("shape", ())) if isinstance(conv_in, dict) else ()
    return shape == (CHANNELS, LATENT_CHANNELS, 3, 3, 3) and "out_blocks.17.dwconv.weight" not in header \
        and "out_blocks.16.dwconv.weight" in header and "embed.0.weight" in header


class ResBlock(nn.Module):
    """GroupNorm, SiLU, 3x3x3 conv; the result normalized and modulated by the scale embedding; SiLU and a second conv
    added back to the input."""

    def __init__(self, channels):
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(GROUPS, channels), nn.SiLU(), nn.Conv3d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(EMBED_DIM, 2 * channels))
        self.out_norm = nn.GroupNorm(GROUPS, channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(), nn.Conv3d(channels, channels, 3, padding=1))

    def forward(self, x, embedding):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(embedding).to(h.dtype)[:, :, None, None, None].chunk(2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        return x + self.out_layers(h)


class TemporalBlock(nn.Module):
    """A depthwise convolution over time only, then a pointwise one, added back to the input."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(GROUPS, channels)
        self.dwconv = nn.Conv3d(channels, channels, (TEMPORAL_KERNEL, 1, 1), padding=(TEMPORAL_KERNEL // 2, 0, 0),
                                groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, x):
        return x + self.pwconv(self.dwconv(F.silu(self.norm(x))))


class LatentUpscaler3D(nn.Module):
    def __init__(self, channels=CHANNELS, blocks=BLOCKS):
        super().__init__()
        self.conv_in = nn.Conv3d(LATENT_CHANNELS, channels, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, EMBED_DIM), nn.SiLU(), nn.Linear(EMBED_DIM, EMBED_DIM))

        def stack():
            return nn.ModuleList(ResBlock(channels) if kind == "res" else TemporalBlock(channels)
                                 for kind in block_layout(blocks))

        self.in_blocks = stack()
        self.out_blocks = stack()
        self.norm_out = nn.GroupNorm(GROUPS, channels)
        self.conv_out = nn.Conv3d(channels, LATENT_CHANNELS, 3, padding=1)

    def _run(self, blocks, x, embedding):
        for block in blocks:
            x = block(x, embedding) if isinstance(block, ResBlock) else block(x)
        return x

    def forward(self, x, height: int, width: int):
        """x: [B, 24, T, h, w] normalized latent -> [B, 24, T, height, width]; the scale the blocks are told is the mean
        of the two sides' factors, as the release's node computes it."""
        scale = (height / x.shape[-2] + width / x.shape[-1]) / 2.0
        dtype = self.conv_in.weight.dtype
        embedding = self.embed(torch.full((x.shape[0], 1), scale - 1.0, dtype=dtype, device=x.device))
        h = self._run(self.in_blocks, self.conv_in(x.to(dtype)), embedding)
        h = F.interpolate(h, size=(x.shape[2], height, width), mode="trilinear", align_corners=False)
        h = self._run(self.out_blocks, h, embedding)
        return self.conv_out(F.silu(self.norm_out(h)))


def _channel_stats(latent):
    shape = (1, -1) + (1,) * (latent.ndim - 2)
    mean = torch.tensor(LATENTS_MEAN, dtype=torch.float32, device=latent.device).view(shape)
    std = torch.tensor(LATENTS_STD, dtype=torch.float32, device=latent.device).view(shape)
    return mean, std


@torch.inference_mode()
def upscale(model: LatentUpscaler3D, latent: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """A DiT latent [B, 24, T, h, w] enlarged to [B, 24, T, height, width] (latent cells), in float32 on its device."""
    latent = latent.float()
    mean, std = _channel_stats(latent)
    out = model((latent - mean) / std, height, width).float()
    return out * std + mean


def build(state_dict: dict, dtype=torch.bfloat16) -> LatentUpscaler3D:
    """The upscaler with the file's weights (its width and depth read from them), in eval mode."""
    channels = int(state_dict["conv_in.weight"].shape[0])
    blocks = len({key.split(".")[1] for key in state_dict if key.startswith("in_blocks.") and ".emb_layers." in key})
    with torch.device("meta"):
        model = LatentUpscaler3D(channels=channels, blocks=blocks)
    model.load_state_dict({k: v.to(dtype) for k, v in state_dict.items()}, assign=True, strict=True)
    return model.eval().requires_grad_(False)


def working_memory(latent_shape, height: int, width: int, dtype=torch.bfloat16) -> int:
    """VRAM for one run besides the weights: a few 512-channel activations at the larger size."""
    batch, _, frames = latent_shape[:3]
    element = torch.finfo(dtype).bits // 8
    return 4 * batch * CHANNELS * frames * height * width * element + 256 * 1024 * 1024
