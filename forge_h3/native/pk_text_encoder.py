"""H3's text encoder as a Qwen 3.5 (or 3.8) with a Plato's Key (experimental), on Forge Neo's own Qwen 3.5.

Forge Neo builds Qwen 3.5's language model for MOSS-Image (backend/nn/llm/llama.py Qwen35Transformer, the 9B sizes in
Qwen35_9BConfig); the other sizes are the same layers with the sizes read from the file. The encoder runs the whole
prompt once, keeps every hidden state (Forge's intermediate_output="all": the embeddings, the input of each layer, the
final normed state), and hands Forge's text processing the projected 5120-wide conditioning as its last-layer output,
as P-H3-Image's text connector does (text_encoder.PH3ImageQwen3VL). See platos_key.py for the key itself.
"""

import os
from dataclasses import fields, replace

import torch
import torch.nn as nn
from backend.nn.llm import llama, qwen_vl
from safetensors.torch import load_file

from . import platos_key

# Forge Neo's copy of Qwen 3.5's tokenizer (the one MOSS-Image's text encoder uses)
DONOR_TOKENIZER = os.path.join("OpenMOSS-Team", "MOSS-Image-SFT", "tokenizer")
# the 32B encoder's first-position sink, for keys that do not carry their own (platos_key.restore_sink)
SINK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "huggingface", "MiniMax-H3", "token0_sink.safetensors")
MISSING_FORGE = ("[MiniMax H3] this Forge Neo has no Qwen 3.5 language model (backend/nn/llm/llama.py Qwen35Transformer): "
                 "update Forge Neo to use a Plato's Key text encoder.")


def available() -> bool:
    return hasattr(llama, "Qwen35Transformer") and hasattr(llama, "Qwen35_9BConfig")


def qwen35_config(sizes: dict):
    """Forge Neo's Qwen35_9BConfig with a donor file's sizes (platos_key.donor_config)."""
    if not available():
        raise ValueError(MISSING_FORGE)
    base = llama.Qwen35_9BConfig()
    if sizes["head_dim"] != base.head_dim:
        raise ValueError(f"[MiniMax H3] a Qwen 3.5 with {sizes['head_dim']}-wide attention heads is not supported")
    names = {f.name for f in fields(base)}
    return replace(base, **{k: v for k, v in sizes.items() if k in names})


_sink_cache: dict = {}


def default_sink() -> torch.Tensor | None:
    if "sink" not in _sink_cache:
        if not os.path.isfile(SINK_FILE):
            if not _sink_cache.get("warned"):
                _sink_cache["warned"] = True
                print("[MiniMax H3] Plato's Key: no first-position sink for this key; the first words may come out "
                      "clipped")
            return None
        _sink_cache["sink"] = load_file(SINK_FILE).get(platos_key.SINK)
    return _sink_cache["sink"]


def donor_tokenizer():
    """Qwen 3.5's tokenizer from Forge Neo's own model folders."""
    from backend import loader
    from transformers import AutoTokenizer

    root = os.path.join(os.path.dirname(os.path.abspath(loader.__file__)), "huggingface")
    path = os.path.join(root, DONOR_TOKENIZER)
    if not os.path.isdir(path):
        raise ValueError(MISSING_FORGE)
    return AutoTokenizer.from_pretrained(path)


class PlatosKeyQwen35(llama.BaseLlama, nn.Module):
    """Built by Forge's Qwen3-VL loader in place of H3's 32B class (patches.py), with the sizes of the donor and the
    shapes of the key read from the state dict beforehand."""

    def __init__(self, config_dict: dict, *, sizes: dict, spec: "platos_key.KeySpec", **kwargs):
        nn.Module.__init__(self)
        config = qwen35_config(sizes)
        self.num_layers = config.num_hidden_layers
        self.model = llama.Qwen35Transformer(config)
        self.pk_key = platos_key.PlatosKey(spec)
        # forced segmentation: the donor position kept for each Qwen3-VL token of the prompt being encoded, set by the
        # text engine (text_engine.PlatosKeyTextEngine) around each prompt
        self.segment: list[int] | None = None
        self.warned = False

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                final_layer_norm_intermediate=True, dtype=None, embeds_info=[], **kwargs):
        # Forge's Qwen35_9B.forward: the M-RoPE positions of a text-only prompt are the token index on all three axes
        position_ids = None
        if embeds is not None:
            position_ids = qwen_vl.qwen2vl_mrope_position_ids(embeds_info, embeds.shape[1], embeds.device)
        key = self.pk_key
        targets = key.lora_targets()
        with platos_key.lora_hooks(self.model, targets, float(key.lora_scale)) as hooked:
            if hooked != len(targets) and not self.warned:
                self.warned = True
                print(f"[MiniMax H3] Plato's Key: {len(targets) - hooked} of its {len(targets)} LoRA layers are not in "
                      "this text encoder")
            _, hidden = self.model(x, attention_mask=attention_mask, embeds=embeds, num_tokens=num_tokens,
                                   intermediate_output="all", final_layer_norm_intermediate=False, dtype=dtype,
                                   position_ids=position_ids)
        sink = key.sink if key.sink is not None else default_sink()
        cond = platos_key.encode(key, hidden, self.segment, sink)
        return cond.to(hidden.dtype), None
