"""Run by test_platos_key.ForgeQwen35Tests in its own process, against a Forge Neo checkout (argv[1]), on the CPU.

A small Qwen 3.5 with random weights, built twice: as transformers' text decoder (qwen35_hf.py, the reference) and as
the extension's Plato's Key text encoder on Forge Neo's own Qwen35Transformer. Checks:

1. Forge's "all" hidden states match transformers' hidden_states (embeddings, each layer's input, the final normed
   state), the indices the keys were calibrated on;
2. the encoder's output matches the key applied by hand: the reference with each LoRA merged into its weight, the
   forced segmentation's positions, the projection and the first-position sink.

Prints "ok" and exits 0, or raises.
"""

import os
import sys

FORGE = os.path.abspath(sys.argv[1])
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [FORGE, os.path.join(FORGE, "modules_forge", "packages"), ROOT, os.path.dirname(__file__)]
sys.argv = [sys.argv[0], "--cpu"]

import qwen35_hf  # noqa: E402
import torch  # noqa: E402
from backend.operations import using_forge_operations  # noqa: E402

from forge_h3.native import pk_text_encoder  # noqa: E402
from forge_h3.native import platos_key as pk  # noqa: E402

torch.manual_seed(0)
# Forge's Qwen35_9BConfig keeps head_dim 256, rotary 64 in M-RoPE sections 11/11/10 and theta 1e7; the rest is small
TINY = {
    "vocab_size": 300, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 8, "num_attention_heads": 2,
    "num_key_value_heads": 1, "head_dim": 256, "partial_rotary_factor": 0.25, "rope_theta": 10000000.0,
    "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6, "mrope_section": [11, 11, 10],
    "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(8)],
}


def randomized(model):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("A_log"):
                param.copy_(torch.empty(param.shape).uniform_(0.01, 16).log())
            elif "norm" in name:
                param.copy_(torch.randn(param.shape) * 0.2)
            else:
                param.copy_(torch.randn(param.shape) * 0.15)
    return model


def all_hidden(model, ids):
    """transformers' output_hidden_states: the embeddings, each layer's input, then the final normed state."""
    h = model.embed_tokens(ids)
    position_ids = torch.arange(h.shape[1]).view(1, 1, -1).expand(3, h.shape[0], -1)
    rope = model.rotary_emb(h, position_ids)
    states = [h]
    for layer in model.layers:
        h = layer(h, rope)
        states.append(h)
    states[-1] = model.norm(h)
    return torch.stack(states, dim=1)


reference = randomized(qwen35_hf.Qwen3_5TextModel(TINY)).eval()
donor = {f"model.language_model.{k}": v for k, v in reference.state_dict().items()}

# a key in the released layout: six layers as the 9B key reads them, a LoRA on an MLP and on a full-attention layer
layers = [0, -2, -3, -5, -7, 4]
width = TINY["hidden_size"]
lora = {"layers.0.mlp.down_proj": (8, 96, 64), "layers.3.self_attn.q_proj": (8, 64, 1024),
        "layers.5.mlp.gate_proj": (8, 64, 96)}
key_file = {"R": torch.randn(len(layers) * width, 5120).half() * 0.05, "scale": torch.tensor([1.3]),
            "donor_mean": torch.randn(len(layers) * width).half() * 0.1, "target_mean": torch.randn(5120).half(),
            "token0_sink": torch.randn(5120) * 224}
for name, (rank, fan_in, fan_out) in lora.items():
    key_file[f"te_lora.{name}.lora_A"] = torch.randn(rank, fan_in).half() * 0.1
    key_file[f"te_lora.{name}.lora_B"] = torch.randn(fan_out, rank).half() * 0.1
metadata = {"donor_layers": str(layers), "alignment": "forced_qwen_seg", "has_te_lora": "true", "lora_rank": "8",
            "lora_alpha": "4.0"}
converted = {f"{pk.PREFIX}{k}": v for k, v in pk.convert_key(key_file, metadata).items()}

state_dict = {**pk.donor_state_dict(donor), **converted}
sizes = pk.donor_config(state_dict)
spec = pk.KeySpec.from_state_dict(state_dict)
with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
    encoder = pk_text_encoder.PlatosKeyQwen35({}, sizes=sizes, spec=spec, model_type="qwen3vl_4b").eval()
# Forge's Qwen3-VL loader renames model.language_model. to model.
loaded = {("model." + k[len(pk.DONOR_PREFIX):] if k.startswith(pk.DONOR_PREFIX) else k): v for k, v in state_dict.items()}
missing, unexpected = encoder.load_state_dict(loaded, strict=False)
assert not missing and not unexpected, (missing, unexpected)

ids = torch.randint(0, TINY["vocab_size"], (1, 90))
embeds = encoder.get_input_embeddings()(ids).float()

# 1. Forge's hidden states against transformers'
with torch.no_grad():
    expected_hidden = all_hidden(reference, ids)
    _, forge_hidden = encoder.model(None, embeds=embeds, intermediate_output="all", final_layer_norm_intermediate=False,
                                    dtype=torch.float32)
torch.testing.assert_close(forge_hidden, expected_hidden, rtol=1e-3, atol=1e-3)

# 2. the encoder against the key applied by hand
merged = randomized(qwen35_hf.Qwen3_5TextModel(TINY)).eval()
merged.load_state_dict(reference.state_dict())
scale = 4.0 / 8.0
with torch.no_grad():
    for name, (rank, fan_in, fan_out) in lora.items():
        module = merged.get_submodule(name)
        a, b = key_file[f"te_lora.{name}.lora_A"].float(), key_file[f"te_lora.{name}.lora_B"].float()
        module.weight += scale * (b @ a)
    hidden = all_hidden(merged, ids)
segment = sorted(torch.randperm(90)[:40].tolist())
x = torch.cat([hidden[:, i] for i in layers], dim=-1)[:, segment]
projected = (x - key_file["donor_mean"].float()) @ key_file["R"].float() * 1.3 + key_file["target_mean"].float()
if projected[:, 0].pow(2).mean().sqrt() < pk.SINK_RMS:
    projected[:, 0] = key_file["token0_sink"]

encoder.segment = segment
with torch.no_grad():
    cond, intermediate = encoder(None, embeds=embeds, dtype=torch.float32, embeds_info=[])
assert intermediate is None
assert cond.shape == (1, 40, 5120), cond.shape
torch.testing.assert_close(cond, projected, rtol=1e-3, atol=2e-3)
# the hooks are gone after the call: a plain pass is the reference again
with torch.no_grad():
    _, again = encoder.model(None, embeds=embeds, intermediate_output="all", final_layer_norm_intermediate=False,
                             dtype=torch.float32)
torch.testing.assert_close(again, expected_hidden, rtol=1e-3, atol=1e-3)
print("ok")
