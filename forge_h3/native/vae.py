"""The two H3 autoencoders as one Forge component, and the state-dict conversions they accept.

Both VAEs are selected under VAE / Text Encoder. The loader files them under one "vae" component, the video one
under "video." and the audio one under "audio."; the engine then gives each its own Forge VAE, since the audio VAE
only runs in fp32.

Accepted files: the Comfy-Org single files (video fp16, audio fp32), Kijai's int8 ConvRot video VAE (its decoder
transformer linears are quantized; Forge's mixed-precision operations load them) and the original MiniMax FL2VA files,
which lack the latent statistics buffers and keep the audio convolutions weight-normalized.

From WanGP (DeepBeepMeep/MiniMax-H3): LightVAE Lite (H3's encoder with a 12-layer decoder, no latent statistics: they
are H3's), the Sol-H3-VAE int8 file (H3's encoder with Sol's 24-layer windowed decoder, sol_vae.py) and the "qkv_split"
int8 files, whose decoder q / k / v rows are stored grouped (metadata qkv_layout "grouped") and are put back in H3's
head-interleaved order on load.
"""

from types import SimpleNamespace

import torch
import torch.nn as nn

from ..models import QKV_LAYOUT_KEY, QKV_LAYOUTS
from .audio_vae import AUDIO_LATENTS_MEAN, AUDIO_LATENTS_STD, MiniMaxH3AudioVAE
from .video_vae import LATENTS_MEAN, LATENTS_STD, MiniMaxH3VideoVAE

VIDEO_KEYS = ("decoder.transformer_blocks.0.scale1", "encoder.down.5.block.0.conv1.weight")
AUDIO_KEY = "pre_block.attn.zero_k_bias"
QUANT_SUFFIXES = (".comfy_quant", ".weight_scale")

MISSING_VAE = ("MiniMax H3 needs both of its autoencoders: select the H3 video VAE and the H3 audio VAE under "
               "VAE / Text Encoder")

# the row order of the decoders' fused q / k / v projections (QKV_LAYOUTS): "interleaved" (heads, q/k/v, head_dim) as
# released and as Attention reads it, or "grouped" (q/k/v, heads, head_dim) in WanGP's qkv_split files
QKV_SUFFIXES = (".attn.to_qkv.weight", ".attn.to_qkv.weight_scale", ".attn.to_qkv.bias")
DECODER_HEAD_DIM = 64

# H3's video decoder makes 4 frames of 16 x 16 pixels per token; Sol-H3-VAE's decoder has no mask token
H3_DECODER_OUT = 3 * 4 * 16 * 16
MASK_TOKEN = "decoder.mask_token"


def is_video_vae(sd) -> bool:
    return all(k in sd for k in VIDEO_KEYS)


def is_audio_vae(sd) -> bool:
    return AUDIO_KEY in sd


def is_sol_vae(sd, prefix: str = "") -> bool:
    """WanGP's Sol-H3-VAE file: H3's video VAE keys with 4-frame outputs, but no decoder mask token (the image VAEs,
    which have none either, make one frame per token)."""
    proj = sd.get(f"{prefix}decoder.proj_out.weight") if hasattr(sd, "get") else None
    return (proj is not None and tuple(proj.shape)[:1] == (H3_DECODER_OUT,) and f"{prefix}{MASK_TOKEN}" not in sd
            and f"{prefix}decoder.register_tokens" in sd)


def is_quantized(sd: dict, prefix: str = "") -> bool:
    return any(k.startswith(prefix) and k.endswith(QUANT_SUFFIXES) for k in sd)


def qkv_layout(metadata) -> str:
    """The q / k / v row order a VAE file declares in its metadata; files without the key are interleaved."""
    layout = (metadata or {}).get(QKV_LAYOUT_KEY, QKV_LAYOUTS[0])
    if layout not in QKV_LAYOUTS:
        raise ValueError(f"[MiniMax H3] Unknown {QKV_LAYOUT_KEY} {layout!r} in the VAE file: expected one of "
                         f"{', '.join(QKV_LAYOUTS)}")
    return layout


def interleave_qkv_rows(sd: dict, head_dim: int = DECODER_HEAD_DIM) -> dict:
    """Grouped (q/k/v, heads, head_dim) rows of every fused to_qkv weight, per-row scale and bias back to the
    interleaved (heads, q/k/v, head_dim) order. The ConvRot rotation mixes columns only, so rows move freely; a
    per-tensor scale stays as it is."""
    out = dict(sd)
    for key, tensor in sd.items():
        if not key.endswith(QKV_SUFFIXES) or tensor.ndim == 0 or tensor.shape[0] % (3 * head_dim):
            continue
        heads = tensor.shape[0] // (3 * head_dim)
        out[key] = tensor.reshape(3, heads, head_dim, *tensor.shape[1:]).transpose(0, 1).reshape(tensor.shape).contiguous()
    return out


def convert_video_vae(sd: dict, metadata=None) -> dict:
    """H3's video VAE (or an image VAE with H3's encoder) in the layout the modules load: H3's latent statistics where
    the file has none (LightVAE, Sol, the original files), q / k / v rows interleaved."""
    sd = dict(sd)
    if qkv_layout(metadata) == "grouped":
        sd = interleave_qkv_rows(sd)
    sd.setdefault("latents_mean", torch.tensor(LATENTS_MEAN))
    sd.setdefault("latents_std", torch.tensor(LATENTS_STD))
    return sd


def convert_audio_vae(sd: dict) -> dict:
    # fold weight norm: weight = g * v / ||v||, the norm over every axis but the first
    out = {}
    for k, v in sd.items():
        if k.endswith(".weight_v"):
            continue
        if k.endswith(".weight_g"):
            base = k[: -len("_g")]
            g, w = v.float(), sd[base + "_v"].float()
            out[base] = (g * w / torch.norm(w, dim=tuple(range(1, w.ndim)), keepdim=True)).to(v.dtype)
            continue
        out[k] = v
    out.setdefault("latents_mean", torch.tensor(AUDIO_LATENTS_MEAN))
    out.setdefault("latents_std", torch.tensor(AUDIO_LATENTS_STD))
    return out


class AutoencoderMiniMaxH3(nn.Module):
    """Holds the video and audio VAEs; the state dict uses the "video." and "audio." prefixes."""

    def __init__(self, video_layers=36, video=None):
        super().__init__()
        self.video = video if video is not None else MiniMaxH3VideoVAE(num_layers=video_layers)
        self.audio = MiniMaxH3AudioVAE()
        # read by Forge's VAE patcher: z_dim for the 3D (video) path, latent_channels for the audio one
        self.video.config = SimpleNamespace(z_dim=24)
        self.audio.config = SimpleNamespace(latent_channels=32)


def video_layers(sd: dict, prefix: str = "video.") -> int:
    return sum(k.startswith(f"{prefix}decoder.transformer_blocks.") and k.endswith(".scale1") for k in sd)
