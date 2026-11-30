"""Plato's Key: a smaller Qwen 3.5 standing in for H3's Qwen3-VL 32B text encoder (experimental).

A Plato's Key file (Alissonerdx/TE-PK-Minimax-H3, from alisson-anjos/ComfyUI-H3-Text-Encoders, Apache License 2.0)
maps the hidden states of a smaller language model onto the unnormalized layer-50 output of H3's 32B encoder, the
5120-wide conditioning the DiT reads. Its tensors:

- R [K * D, 5120], scale [1], donor_mean [K * D], target_mean [5120]: y = (x - donor_mean) @ R * scale + target_mean,
  x being the concatenation of K hidden states of the donor (metadata donor_layers, indices into the "all" output:
  0 the token embeddings, -1 the final normed state), or of the single one metadata donor_layer names (pk_ridge keys);
- te_lora.<module>.lora_A / lora_B (pk_lora keys, metadata has_te_lora, lora_rank, lora_alpha): a LoRA on the donor's
  language layers, applied with forward hooks on the activations only while the prompt is encoded, so it works on
  any storage format of the donor's weights;
- metadata alignment "forced_qwen_seg": the prompt is cut into Qwen3-VL tokens, each piece encoded on its own with the
  donor's tokenizer, and the state of the last donor token of each piece kept, one position per Qwen3-VL token.

The node also restores the first position of the conditioning: the 32B encoder puts a near-constant attention sink
there (rms about 224), which a projection leaves much weaker; the node swaps in the stored vector when the projected one
is below rms 50.

Only the text path is ported: the pk_lora_vision keys' vision projection is left out, so pictures and reference videos
reach H3 through the VAE latents only, as with the node's text-only keys. Everything here is plain torch, so the CPU
tests check it without Forge; pk_text_encoder.py builds the encoder on Forge Neo's Qwen 3.5.
"""

import json
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import PK_DONOR_KEY as DONOR_KEY
from ..models import PK_DONOR_PREFIX as DONOR_PREFIX
from ..models import PK_KEY_TENSORS as KEY_TENSORS
from ..models import PK_LORA_PREFIX as LORA_PREFIX

# the state dict names a converted key takes inside the text encoder module (pk_text_encoder.PlatosKeyQwen35.pk_key)
PREFIX = "pk_key."
SINK = "token0_sink"
SINK_RMS = 50.0
FORCED = "forced_qwen_seg"
# the modules the node never hooks: the donor's vision and audio towers
SKIPPED = ("vision_model", "audio_model", "visual", "vision_tower", "audio_tower")


class PlatosKeyError(ValueError):
    """A Plato's Key file this port cannot use."""


def is_key(sd) -> bool:
    return all(k in sd for k in KEY_TENSORS)


def is_donor(sd) -> bool:
    """A Qwen 3.5 (or 3.8) language model: Gated DeltaNet layers in transformers' Qwen3_5 layout."""
    return DONOR_KEY in sd


def _shape(value) -> tuple:
    # a tensor, or a safetensors header entry {"dtype", "shape"}
    return tuple(value["shape"]) if isinstance(value, dict) else tuple(value.shape)


# Key file


def tap_index(tap: int) -> int:
    """The "all" index of the hidden state ComfyUI reads for one tap layer: -1 is the final normed state, another
    negative tap or one from 0 is the output of that layer."""
    return tap if tap < 0 else tap + 1


def layers_from_metadata(metadata: dict) -> tuple[int, ...]:
    raw = metadata.get("donor_layers")
    if raw:
        return tuple(int(v) for v in json.loads(raw))
    tap = metadata.get("donor_layer") or metadata.get("tap_layer") or "-1"
    return (tap_index(int(tap)),)


def check_metadata(metadata: dict) -> None:
    alignment = metadata.get("alignment")
    if alignment not in (None, FORCED):
        raise PlatosKeyError(f"[MiniMax H3] this Plato's Key aligns tokens with {alignment}, which only the Gemma 4 and "
                             "Inkling keys use: select a Qwen 3.5 or Qwen 3.8 key.")


def lora_name(module: str) -> str:
    # nn.Module names cannot hold dots
    return module.replace(".", "__")


def convert_key(sd: dict, metadata: dict) -> dict:
    """A key file's tensors and metadata as the state dict of PlatosKey (without the PREFIX): the metadata becomes
    small tensors, since Forge hands only the tensors to the model it builds."""
    if not is_key(sd):
        raise PlatosKeyError("[MiniMax H3] not a Plato's Key file: R, scale, donor_mean and target_mean are missing.")
    check_metadata(metadata)
    out = {name: sd[name] for name in KEY_TENSORS}
    # one-element tensor in the Qwen keys, a scalar in the Gemma ones
    out["scale"] = out["scale"].reshape(1)
    out["layers"] = torch.tensor(layers_from_metadata(metadata), dtype=torch.long)
    out["forced"] = torch.tensor(metadata.get("alignment") == FORCED)
    if SINK in sd:
        out[SINK] = sd[SINK]
    scale = 1.0
    if metadata.get("has_te_lora", "").lower() == "true":
        rank = float(metadata.get("lora_rank", "32"))
        scale = float(metadata.get("lora_alpha", str(rank))) / max(rank, 1.0)
        for name, value in sd.items():
            module = name[len(LORA_PREFIX):-len(".lora_A")]
            if name.startswith(LORA_PREFIX) and name.endswith(".lora_A") and f"{LORA_PREFIX}{module}.lora_B" in sd:
                out[f"lora.{lora_name(module)}.a"] = value
                out[f"lora.{lora_name(module)}.b"] = sd[f"{LORA_PREFIX}{module}.lora_B"]
    out["lora_scale"] = torch.tensor(scale, dtype=torch.float32)
    return out


@dataclass(frozen=True)
class KeySpec:
    """The shapes and dtypes PlatosKey is built with, read from a converted state dict (or a header of one)."""
    donor_dim: int
    target_dim: int
    layers: int
    lora: tuple[tuple[str, tuple[int, int], tuple[int, int]], ...]
    dtype: torch.dtype
    sink: bool

    @classmethod
    def from_state_dict(cls, sd: dict, prefix: str = PREFIX) -> "KeySpec":
        width, target = _shape(sd[f"{prefix}R"])
        lora = []
        for name in sorted(sd):
            if name.startswith(f"{prefix}lora.") and name.endswith(".a"):
                module = name[len(f"{prefix}lora."):-2]
                lora.append((module, _shape(sd[name]), _shape(sd[f"{prefix}lora.{module}.b"])))
        r = sd[f"{prefix}R"]
        dtype = r.dtype if isinstance(r, torch.Tensor) else torch.float32
        return cls(donor_dim=width, target_dim=target, layers=_shape(sd[f"{prefix}layers"])[0], lora=tuple(lora),
                   dtype=dtype, sink=f"{prefix}{SINK}" in sd)


class LoraPair(nn.Module):
    def __init__(self, a_shape, b_shape, dtype):
        super().__init__()
        self.register_buffer("a", torch.empty(a_shape, dtype=dtype))
        self.register_buffer("b", torch.empty(b_shape, dtype=dtype))


class PlatosKey(nn.Module):
    """A converted key: buffers only, so Forge moves it with the text encoder and none of its layers is swapped for
    Forge's operations."""

    def __init__(self, spec: KeySpec):
        super().__init__()
        self.spec = spec
        self.register_buffer("R", torch.empty(spec.donor_dim, spec.target_dim, dtype=spec.dtype))
        self.register_buffer("scale", torch.empty(1, dtype=torch.float32))
        self.register_buffer("donor_mean", torch.empty(spec.donor_dim, dtype=spec.dtype))
        self.register_buffer("target_mean", torch.empty(spec.target_dim, dtype=spec.dtype))
        self.register_buffer("layers", torch.zeros(spec.layers, dtype=torch.long))
        self.register_buffer("forced", torch.tensor(False))
        self.register_buffer("lora_scale", torch.tensor(1.0))
        if spec.sink:
            self.register_buffer(SINK, torch.empty(spec.target_dim, dtype=torch.float32))
        self.lora = nn.ModuleDict({name: LoraPair(a, b, spec.dtype) for name, a, b in spec.lora})

    @property
    def is_forced(self) -> bool:
        return bool(self.forced.item())

    @property
    def sink(self) -> torch.Tensor | None:
        return getattr(self, SINK, None)

    def lora_targets(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {name.replace("__", "."): (pair.a, pair.b) for name, pair in self.lora.items()}

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden [B, L + 1, T, D], the donor's "all" output -> [B, T, target] in float32. The concatenation of the
        K layers times R is summed one layer block of R at a time, so no [T, K * D] copy or float32 R is made."""
        layers = self.layers.tolist()
        width = self.spec.donor_dim // len(layers)
        if hidden.shape[-1] != width:
            raise PlatosKeyError(f"[MiniMax H3] the Plato's Key expects a {width}-wide text encoder ({len(layers)} layers of "
                            f"{width}), but the selected Qwen 3.5 is {hidden.shape[-1]} wide: select the key made for it.")
        device = hidden.device
        out = None
        for k, index in enumerate(layers):
            block = slice(k * width, (k + 1) * width)
            x = hidden[:, index].float() - self.donor_mean[block].to(device, torch.float32)
            part = x @ self.R[block].to(device, torch.float32)
            out = part if out is None else out + part
        return out * self.scale.to(device, torch.float32) + self.target_mean.to(device, torch.float32)


# Prompt encoding


@contextmanager
def lora_hooks(root: nn.Module, targets: dict[str, tuple[torch.Tensor, torch.Tensor]], scale: float):
    """The node's _apply_te_lora_hooks: each matching linear layer (by its full name or a name ending in "." + the
    key's module name) outputs W x + scale * B A x while the context is open."""
    handles = []
    if targets:
        for full_name, module in root.named_modules():
            if any(part in full_name for part in SKIPPED):
                continue
            pair = targets.get(full_name)
            if pair is None:
                pair = next((p for suffix, p in targets.items() if full_name.endswith("." + suffix)), None)
            if pair is None:
                continue

            def hook(_module, inputs, output, a=pair[0], b=pair[1]):
                if not inputs or not isinstance(inputs[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                    return output
                x = inputs[0]
                delta = F.linear(F.linear(x, a.to(x.device, x.dtype)), b.to(x.device, x.dtype)) * scale
                return output + delta.to(output.dtype)

            handles.append(module.register_forward_hook(hook))
    try:
        yield len(handles)
    finally:
        for handle in handles:
            handle.remove()


def forced_segmentation(target_ids, decode, encode) -> tuple[list[int], list[int]]:
    """The node's _forced_qwen_encode: each Qwen3-VL token decoded on its own and encoded with the donor's tokenizer.
    -> (donor token ids, index of the last donor token of each Qwen3-VL token)."""
    donor, last = [], []
    space = list(encode(" ")) or [0]
    for token in target_ids:
        piece = list(encode(decode(token))) or space
        donor.extend(piece)
        last.append(len(donor) - 1)
    return donor, last


def restore_sink(cond: torch.Tensor, sink: torch.Tensor | None) -> torch.Tensor:
    """The node's _inject_h3_token0_sink: the first position takes the 32B encoder's sink when the projection left it
    weaker than rms SINK_RMS (prompts of two tokens or more)."""
    if sink is None or cond.ndim != 3 or cond.shape[1] < 2 or cond.shape[2] != sink.numel():
        return cond
    weak = cond[:, 0].float().pow(2).mean(-1).sqrt() < SINK_RMS
    if not weak.any():
        return cond
    cond = cond.clone()
    cond[weak, 0] = sink.to(cond.device, cond.dtype)
    return cond


def encode(key: PlatosKey, hidden: torch.Tensor, segment: list[int] | None, sink: torch.Tensor | None) -> torch.Tensor:
    """hidden [B, L + 1, T_donor, D] -> H3 conditioning [B, T, 5120] in float32: the forced segmentation's positions
    (selected before the projection, which acts on each position alone), the projection, the sink."""
    if segment:
        hidden = hidden[:, :, torch.tensor(segment, device=hidden.device)]
    return restore_sink(key.project(hidden), sink)


# Donor


def donor_config(sd: dict, prefix: str = DONOR_PREFIX) -> dict:
    """The Qwen 3.5 sizes of a donor file, from tensor shapes only (output sizes, which no quantized format packs):
    the overrides of Forge Neo's Qwen35_9BConfig."""
    def shape(name):
        return _shape(sd[f"{prefix}{name}"])

    layers = 1 + max(int(k[len(prefix):].split(".")[1]) for k in sd if k.startswith(f"{prefix}layers."))
    linear = [f"{prefix}layers.{i}.linear_attn.A_log" in sd for i in range(layers)]
    full = linear.index(False)
    head_dim = shape(f"layers.{full}.self_attn.q_norm.weight")[0]
    value_heads = shape("layers.0.linear_attn.A_log")[0]
    value_dim = shape("layers.0.linear_attn.in_proj_z.weight")[0] // value_heads
    key_dim = 128  # linear_key_head_dim, the same in every released size
    conv = shape("layers.0.linear_attn.in_proj_qkv.weight")[0]
    return {
        "vocab_size": shape("embed_tokens.weight")[0],
        "hidden_size": shape("layers.0.input_layernorm.weight")[0],
        "intermediate_size": shape("layers.0.mlp.gate_proj.weight")[0],
        "num_hidden_layers": layers,
        "num_attention_heads": shape(f"layers.{full}.self_attn.q_proj.weight")[0] // (2 * head_dim),
        "num_key_value_heads": shape(f"layers.{full}.self_attn.k_proj.weight")[0] // head_dim,
        "linear_num_key_heads": (conv - value_heads * value_dim) // (2 * key_dim),
        "linear_num_value_heads": value_heads,
        "linear_key_head_dim": key_dim,
        "linear_value_head_dim": value_dim,
        "layer_types": ["linear_attention" if is_linear else "full_attention" for is_linear in linear],
        "head_dim": head_dim,
    }


def donor_state_dict(sd: dict) -> dict:
    """A donor file's language layers, without its vision tower, output head and multi-token prediction layers, which
    the conditioning never reads; Forge's Qwen3-VL loader renames model.language_model. to model. itself."""
    return {k: v for k, v in sd.items() if k.startswith(DONOR_PREFIX)}
