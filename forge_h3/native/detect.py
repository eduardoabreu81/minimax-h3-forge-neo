"""Recognize a MiniMax H3 DiT and read its configuration from tensor shapes.

Ported from ComfyUI comfy/model_detection.py. Works on a loaded state dict or on a safetensors header: shapes are
read through shape_of, so no tensor has to be materialized.
"""

import json
import re

import torch

# MiniMax-H3-Image's DiT has no audio stream (no audio_patch_proj / final_layer.audio_out)
IDENTITY_KEYS = ("video_patch_proj.weight", "condition_proj.weight")
AUDIO_KEY = "audio_patch_proj.weight"

# the huggingface_guess model this extension's detection names. Not ComfyUI's "minimax_h3": Forge Neo's own MiniMax-H3
# support (Haoming02/sd-webui-forge-classic#1715) registers that name ahead of this extension's model in
# model_list.models, and the first match takes the checkpoint
IMAGE_MODEL = "forge_h3"


def shape_of(value):
    # a torch tensor, or a safetensors header entry {"dtype", "shape", "data_offsets"}
    if isinstance(value, dict):
        return tuple(value["shape"])
    return tuple(value.shape)


def count_blocks(keys, prefix):
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.")
    found = {int(m.group(1)) for k in keys if (m := pattern.match(k))}
    return max(found) + 1 if found else 0


def is_minimax_h3(state_dict, key_prefix=""):
    return all(f"{key_prefix}{k}" in state_dict for k in IDENTITY_KEYS)


# Wan2GP's MiniMax-H3-Image files (DeepBeepMeep/MiniMax-H3) keep the PDD heads on their own axis
WAN2GP_HEADS = "pdd_heads.video_out."
OFFICIAL_HEADS = "final_layer.video_out."


def official_heads(state_dict, key_prefix="") -> bool:
    """Wan2GP's H3-Image layout to the official one, in place: Wan2GP stores the six PDD heads whole, as
    pdd_heads.video_out.weight [heads, out, hidden] and .bias [heads, out]; MiniMax and Comfy-Org stack them in the rows
    of final_layer.video_out, head 0 whole and every later head as its offset from head 0 (dit._blend_heads). Exact in
    float32, the dtype both files keep the heads in. A safetensors header gets the official shapes. Returns whether
    the state dict was in Wan2GP's layout."""
    weight_key = f"{key_prefix}{WAN2GP_HEADS}weight"
    if weight_key not in state_dict:
        return False
    for name in ("weight", "bias"):
        value = state_dict.pop(f"{key_prefix}{WAN2GP_HEADS}{name}")
        if isinstance(value, dict):
            shape = value["shape"]
            value = {**value, "shape": [shape[0] * shape[1], *shape[2:]]}
        else:
            value = value.to(torch.float32)
            value = torch.cat([value[:1], value[1:] - value[:1]]).flatten(0, 1).contiguous()
        state_dict[f"{key_prefix}{OFFICIAL_HEADS}{name}"] = value
    return True


QKV_SUFFIXES = (".attn.qkv_proj.weight", ".attn.qkv_proj.bias")


def grouped_qkv(state_dict) -> int:
    """WanGP's unquantized DiTs (models.dit_qkv_layout) to the extension's row order, in place: every fused qkv
    projection, the blocks' and the token refiner's, from (heads, q/k/v, head_dim) to (q/k/v, heads, head_dim), the
    head size read from the block's q_norm. Forge hands no file metadata to the detection, so the loader hook
    (patches._hook_unet_loader) decides and calls this. Returns how many tensors were reordered."""
    count = 0
    for key in [k for k in state_dict if k.endswith(QKV_SUFFIXES)]:
        head_dim = shape_of(state_dict[key.rsplit(".qkv_proj.", 1)[0] + ".q_norm.weight"])[0]
        tensor = state_dict[key]
        heads = tensor.shape[0] // (3 * head_dim)
        state_dict[key] = tensor.reshape(heads, 3, head_dim, *tensor.shape[1:]).transpose(0, 1).reshape(tensor.shape).contiguous()
        count += 1
    return count


def detect(state_dict, key_prefix="", metadata=None):
    """The MiniMaxH3Model keyword arguments for this checkpoint, or None when it is not an H3 DiT."""
    if not is_minimax_h3(state_dict, key_prefix):
        return None
    official_heads(state_dict, key_prefix)

    def shape(key):
        return shape_of(state_dict[f"{key_prefix}{key}"])

    keys = list(state_dict.keys())
    audio = f"{key_prefix}{AUDIO_KEY}" in state_dict
    config = {"image_model": IMAGE_MODEL}
    config["num_layers"] = count_blocks(keys, f"{key_prefix}blocks.")
    config["token_refiner_num_layers"] = count_blocks(keys, f"{key_prefix}token_refiner.blocks.")
    config["hidden_size"] = shape("video_patch_proj.weight")[0]
    config["latents_dim"] = shape("video_patch_proj.weight")[1] // 4  # patch 1x2x2
    # a PDD checkpoint stacks its output heads in the rows of the output projection (MiniMax-H3-Image: 6)
    config["pdd_steps"] = max(1, shape("final_layer.video_out.weight")[0] // (config["latents_dim"] * 4))
    config["audio_latents_dim"] = shape("final_layer.audio_out.weight")[0] if audio else None
    config["attention_head_dim"] = shape("blocks.0.attn.q_norm.weight")[0]
    config["num_attention_heads"] = shape("blocks.0.attn.qkv_proj.weight")[0] // (3 * config["attention_head_dim"])
    config["ffn_hidden_size"] = shape("blocks.0.mlp.fc1.weight")[0] // 2
    config["text_dim"] = shape("condition_proj.weight")[1]
    if f"{key_prefix}adaln_t_table" in state_dict:
        # pruned build: the adaln linears span a small shared basis of the time-embedding curve, no time embedder
        grid, basis = shape("adaln_t_table")
        config["adaln_curve_grid"] = grid
        config["time_embed_dim"] = basis
    else:
        proj_in = shape("time_embedder.proj_in.weight")
        config["timestep_input_dim"] = proj_in[1]
        config["time_embed_hidden_size"] = proj_in[0]
        config["time_embed_dim"] = shape("time_embedder.proj_out.weight")[0]
    config["rope_inv_freq_len"] = shape("rope.inv_freq")[0]
    config["gate_compress"] = f"{key_prefix}blocks.0.attn.to_gate_compress.weight" in state_dict  # VSA-trained
    if not audio and config["pdd_steps"] > 1:
        # Forge does not hand the file's metadata to the detection: MiniMax's published grid, which integration.py
        # replaces by the one the selected file declares
        from .h3_image import PDD_SIGMAS
        config["pdd_sigmas"] = list(PDD_SIGMAS)
    if metadata and "config" in metadata:
        config.update(json.loads(metadata["config"]).get("transformer", {}))
    return config


def is_image_model(config) -> bool:
    """MiniMax-H3-Image: the DiT without the audio stream."""
    return config is not None and config.get("audio_latents_dim") is None
