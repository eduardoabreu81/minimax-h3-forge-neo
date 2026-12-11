"""Read only safetensors headers; never deserialize a checkpoint to discover it."""

import json
import os
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .contracts import H3, H3_IMAGE, PH3_IMAGE, H3Error

MAX_HEADER_BYTES = 32 * 1024 * 1024
ROLE_LABELS = {"dit": "diffusion model", "text_encoder": "text encoder",
               "video_vae": "video VAE", "audio_vae": "audio VAE",
               "ph3_text_encoder": "P-H3-Image text encoder", "ph3_vae": "P-H3-Image VAE",
               "h3i_vae": "MiniMax-H3-Image VAE", "pk_text_encoder": "Qwen 3.5 text encoder", "pk_key": "Plato's Key",
               "steppe": "Steppe translator", "flux2_vae": "FLUX.2 VAE"}

# Steppe H3 -> FLUX.2 (native/steppe.py, experimental): a latent translator and the FLUX.2 VAE that decodes its output,
# selected next to the MiniMax-H3-Image VAE to decode its stills
STEPPE_KEYS = ("linear_base.weight", "residual_std", "input_conv.weight", "source_encoder.input_conv.weight")
STEPPE_SOURCE_CHANNELS = 24
FLUX2_PACKED_CHANNELS = 128

# A Plato's Key (native/platos_key.py, experimental): a smaller Qwen 3.5 (or 3.8) language model and a key file that
# projects its hidden states onto H3's 32B conditioning, selected together in place of H3's text encoder
PK_KEY_TENSORS = ("R", "scale", "donor_mean", "target_mean")
PK_DONOR_PREFIX = "model.language_model."
PK_DONOR_KEY = f"{PK_DONOR_PREFIX}layers.0.linear_attn.A_log"
PK_ALIGNMENTS = (None, "forced_qwen_seg")
PK_TARGET_DIM = 5120
PK_LORA_PREFIX = "te_lora."

# MiniMax H3 itself, and PrunaAI's P-H3-Image (contracts.VARIANTS): the DiT files cannot tell them apart, so the selected
# text encoder and VAE decide. The P-H3-Image VAE decodes one frame per latent: 3 channels x 1 x 16 x 16 outputs per token, where H3's has 4 frames
PH3_DECODER_OUT = 3 * 16 * 16
# MiniMaxAI's MiniMax-H3-Image: H3's DiT without the audio stream (ModelInfo.variant "image"), H3's text encoder, and an
# image VAE with a single-frame decoder half as wide as P-H3-Image's (16 heads of 64)
H3I_DECODER_WIDTH = 1024
# the decoder q / k / v row orders a VAE file may declare in its metadata (native/vae.py QKV_LAYOUTS; this module stays
# free of torch)
QKV_LAYOUT_KEY = "qkv_layout"
QKV_LAYOUTS = ("interleaved", "grouped")

# The DiT's fused attention projections (blocks and token refiner, attn.qkv_proj): the extension reads their rows
# grouped (q/k/v, heads, head_dim), as Comfy-Org's and Kijai's files store them. WanGP's unquantized DiTs
# (DeepBeepMeep/MiniMax-H3 *_bf16) keep MiniMax's head-interleaved rows (heads, q/k/v, head_dim), with the same keys,
# shapes and dtypes: only their metadata tells them apart. Every WanGP DiT names its source checkpoint (repo_id) or
# declares qkv_layout; Comfy-Org's carry no metadata or a "config". A quantized DiT is grouped whatever it declares
# (WanGP's _qkv_layout; its Viggle int8 file declares "interleaved" for the bf16 source and is grouped).
WAN2GP_DIT_METADATA = "repo_id"
DIT_QUANT_METADATA = ("quantization_format", "_quantization_metadata")
DIT_QUANT_SUFFIXES = (".comfy_quant", ".weight_scale", ".weight_s_rel", ".scale_weight", ".weight_scale_2")


def dit_qkv_layout(metadata, keys) -> str:
    """The row order of a DiT file's fused qkv projections, from its safetensors metadata and tensor names alone:
    "interleaved" for WanGP's unquantized repacks, "grouped" for everything else. ValueError on a declared layout
    that is neither."""
    metadata = metadata or {}
    if any(metadata.get(k) for k in DIT_QUANT_METADATA) or any(k.endswith(DIT_QUANT_SUFFIXES) for k in keys):
        return "grouped"
    declared = metadata.get(QKV_LAYOUT_KEY)
    if declared is not None:
        if declared not in QKV_LAYOUTS:
            raise ValueError(f"the diffusion model declares qkv_layout {declared!r}, which Forge Neo cannot read "
                             f"(expected one of {', '.join(QKV_LAYOUTS)}).")
        return declared
    return "interleaved" if metadata.get(WAN2GP_DIT_METADATA) else "grouped"


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise H3Error(f"Duplicate key in safetensors header: {key}")
        result[key] = value
    return result


@lru_cache(maxsize=32)
def _read_header(path, size, mtime):
    try:
        with open(path, "rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise H3Error("Invalid safetensors header: missing length.")
            name = os.path.basename(path)
            if prefix.lstrip().startswith((b"<", b"{")):
                raise H3Error(f"{name} is a web page, not a model: the download saved the page instead of the file. "
                              "Download it again with the README link (a /resolve/ link) and check that its size "
                              "matches the one on Hugging Face.")
            length = struct.unpack("<Q", prefix)[0]
            if not 2 <= length <= MAX_HEADER_BYTES or length > size - 8:
                raise H3Error(f"Invalid or oversized safetensors header in {name}: the file is damaged or not a "
                              "safetensors model. Download it again.")
            header = json.loads(stream.read(length), object_pairs_hook=_unique_pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise H3Error(f"Cannot read safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise H3Error("Invalid safetensors header object.")
    for name, tensor in header.items():
        if name == "__metadata__":
            if not isinstance(tensor, dict):
                raise H3Error("Invalid safetensors metadata.")
            continue
        if not isinstance(tensor, dict) or not isinstance(tensor.get("shape"), list):
            raise H3Error(f"Invalid tensor in safetensors header: {name}")
        if not all(isinstance(n, int) and n >= 0 for n in tensor["shape"]):
            raise H3Error(f"Invalid tensor shape in safetensors header: {name}")
    return header


GGUF_MAGIC = b"GGUF"
MAX_GGUF_ITEMS = 1_000_000
MAX_GGUF_STRING = 1024 * 1024
# ggml tensor types (ggml.h); Forge Neo dequantizes F32/F16/BF16, Q4_0..Q8_0 and the K-quants, not the IQ family
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
              19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
              27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
GGUF_PLAIN = {"F32", "F16", "BF16"}
GGUF_FORGE = GGUF_PLAIN | {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"}
# GGUF metadata value types: fixed-size scalars by struct format, 8 = string, 9 = array
GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class _GGUFStream:
    def __init__(self, stream):
        self.stream = stream

    def unpack(self, fmt):
        size = struct.calcsize("<" + fmt)
        data = self.stream.read(size)
        if len(data) != size:
            raise H3Error("Invalid GGUF header: truncated.")
        return struct.unpack("<" + fmt, data)[0]

    def count(self):
        value = self.unpack("Q")
        if value > MAX_GGUF_ITEMS:
            raise H3Error("Invalid or oversized GGUF header.")
        return value

    def string(self):
        length = self.unpack("Q")
        if length > MAX_GGUF_STRING:
            raise H3Error("Invalid GGUF header: oversized string.")
        data = self.stream.read(length)
        if len(data) != length:
            raise H3Error("Invalid GGUF header: truncated.")
        return data.decode("utf-8")

    def value(self, kind):
        if kind in GGUF_SCALARS:
            return self.unpack(GGUF_SCALARS[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            item_kind = self.unpack("I")
            return [self.value(item_kind) for _ in range(self.count())]
        raise H3Error(f"Invalid GGUF metadata type {kind}.")


@lru_cache(maxsize=32)
def _read_gguf_header(path, size, mtime):
    """The tensor table of a GGUF file in the shape of a safetensors header: name -> {"dtype", "shape"}."""
    try:
        with open(path, "rb") as raw:
            if raw.read(4) != GGUF_MAGIC:
                raise H3Error("Invalid GGUF file: missing magic.")
            stream = _GGUFStream(raw)
            if stream.unpack("I") not in (2, 3):
                raise H3Error("Unsupported GGUF version.")
            tensor_count, kv_count = stream.count(), stream.count()
            metadata = {}
            for _ in range(kv_count):
                key = stream.string()
                metadata[key] = stream.value(stream.unpack("I"))
            header = {}
            for _ in range(tensor_count):
                name = stream.string()
                dims = [stream.unpack("Q") for _ in range(stream.unpack("I"))]
                kind, _offset = stream.unpack("I"), stream.unpack("Q")
                if name in header:
                    raise H3Error(f"Duplicate tensor in GGUF header: {name}")
                # ggml lists dimensions innermost first; ComfyUI-GGUF stores reshaped tensors' real shape apart
                shape = metadata.get(f"comfy.gguf.orig_shape.{name}") or dims[::-1]
                header[name] = {"dtype": GGML_TYPES.get(kind, f"type{kind}"), "shape": [int(n) for n in shape]}
    except (OSError, UnicodeError, RecursionError) as exc:
        raise H3Error(f"Cannot read GGUF header: {exc}") from exc
    header["__metadata__"] = {k: v for k, v in metadata.items() if not k.startswith("comfy.gguf.orig_shape.")}
    return header


def read_header(path):
    path = Path(path).resolve()
    try:
        stat = path.stat()
    except OSError as exc:
        raise H3Error(f"Model file is unavailable: {path.name}") from exc
    reader = _read_gguf_header if path.suffix.lower() == ".gguf" else _read_header
    return reader(str(path), stat.st_size, stat.st_mtime_ns)


@dataclass(frozen=True)
class ModelInfo:
    path: Path
    role: str
    quantization: str
    variant: str


def _pk_role(keys):
    if PK_DONOR_KEY in keys:
        return "pk_text_encoder"
    if all(k in keys for k in PK_KEY_TENSORS):
        return "pk_key"
    return None


def _decoder_role(header, keys):
    if all(k in keys for k in STEPPE_KEYS):
        return "steppe"
    bn = header.get("bn.running_mean")
    if isinstance(bn, dict) and bn.get("shape") == [FLUX2_PACKED_CHANNELS] and "decoder.conv_in.weight" in keys:
        return "flux2_vae"
    return None


def _role(keys):
    clean = {k.removeprefix("model.diffusion_model.") for k in keys}
    if "pdd_heads.video_out.weight" in clean:
        # Wan2GP's MiniMax-H3-Image layout, converted on load (native/detect.official_heads)
        clean.add("final_layer.video_out.weight")
    if {"video_patch_proj.weight", "audio_patch_proj.weight",
            "final_layer.video_out.weight", "final_layer.audio_out.weight"} <= clean:
        return "dit"
    if ({"video_patch_proj.weight", "condition_proj.weight", "final_layer.video_out.weight"} <= clean
            and not any(k.startswith(("audio_patch_proj.", "final_layer.audio_out.")) for k in clean)):
        # MiniMax-H3-Image
        return "dit"
    if (any(k.endswith("embed_tokens.weight") for k in keys) and any("visual." in k for k in keys)
            and any("layers.49." in k for k in keys)):
        return "text_encoder"
    if any(k.startswith("decoder.x_embedder.") for k in keys) and any(k.startswith("decoder.register_tokens") for k in keys):
        return "video_vae"
    if {"pre_block.attn.q_bias", "pre_block.attn.v_bias", "pre_block.attn.zero_k_bias"} <= keys:
        return "audio_vae"
    return None


def _ph3_role(header, keys):
    """The P-H3-Image text encoder (Qwen3-VL 4B with its text connector) or VAE (H3's encoder, single-frame decoder);
    checked before _role, which would take the VAE for H3's video VAE."""
    if "text_connector.proj.weight" in keys and any(k.endswith("embed_tokens.weight") for k in keys):
        return "ph3_text_encoder"
    proj = header.get("decoder.proj_out.weight")
    if (isinstance(proj, dict) and proj["shape"][:1] == [PH3_DECODER_OUT]
            and any(k.startswith("decoder.register_tokens") for k in keys)):
        embed = header.get("decoder.x_embedder.weight")
        if isinstance(embed, dict) and embed["shape"][:1] == [H3I_DECODER_WIDTH]:
            return "h3i_vae"
        return "ph3_vae"
    return None


# ComfyUI quantization formats as the files name them, and the short label the Components panel shows
QUANT_LABELS = {"int8_tensorwise": "int8", "asym_w4a8_int8": "w4a8", "w6a8_int8": "w6a8", "convrot_w4a4": "int4",
                "float8_e4m3fn": "fp8", "float8_e5m2": "fp8", "mxfp8": "mxfp8", "nvfp4": "nvfp4"}
MAX_COMFY_QUANT_BYTES = 4096


@lru_cache(maxsize=32)
def _declared_formats(path, size, mtime):
    """The per-layer formats a ComfyUI-quantized safetensors file declares: its _quantization_metadata, else the small
    comfy_quant JSON tensors (a few bytes each, the only tensor data read for discovery)."""
    header = _read_header(path, size, mtime)
    raw = header.get("__metadata__", {}).get("_quantization_metadata")
    if raw:
        try:
            layers = json.loads(raw).get("layers", {})
            return frozenset(v.get("format") for v in layers.values() if isinstance(v, dict)) - {None}
        except (ValueError, AttributeError):
            return frozenset()
    entries = [v for k, v in header.items() if k.endswith(".comfy_quant") and isinstance(v, dict)]
    formats = set()
    if entries:
        try:
            with open(path, "rb") as stream:
                base = 8 + struct.unpack("<Q", stream.read(8))[0]
                for entry in entries:
                    start, end = entry.get("data_offsets", [0, 0])
                    if not 0 < end - start <= MAX_COMFY_QUANT_BYTES:
                        continue
                    stream.seek(base + start)
                    try:
                        formats.add(json.loads(stream.read(end - start)).get("format"))
                    except (ValueError, AttributeError):
                        continue
        except OSError as exc:
            raise H3Error(f"Cannot read {Path(path).name}: {exc}") from exc
    return frozenset(formats) - {None}


def _quantization(header, keys, path=None):
    metadata = json.dumps(header.get("__metadata__", {})).lower()
    if "nvfp4" in metadata or "awq" in metadata or any(k.endswith("weight_scale_2") for k in keys):
        return "nvfp4"
    labels = []
    if path is not None:
        stat = path.stat()
        labels = sorted({QUANT_LABELS.get(f, f) for f in _declared_formats(str(path), stat.st_size, stat.st_mtime_ns)})
    if labels:
        # a mixed file such as tsolful's INT4BQ declares int4 and int8 layers
        return " + ".join(labels)
    if any(k.endswith(".weight_s_rel") for k in keys):
        return "w6a8"
    if _is_quanto(header, keys):
        # Wan2GP's optimum-quanto int8, loaded as int8 with per-row scales (native/quanto.py)
        return "int8"
    if any("weight_scale" in k or "scale_weight" in k for k in keys):
        return "int8" if any(v.get("dtype") == "I8" for k, v in header.items() if k != "__metadata__") else "fp8"
    return "plain"


def _gguf_quantization(path, header, role):
    types = {v["dtype"] for k, v in header.items() if k != "__metadata__"}
    unsupported = sorted(types - GGUF_FORGE)
    if unsupported:
        raise H3Error(f"{path.name} uses GGUF types Forge Neo cannot dequantize ({', '.join(unsupported)}). "
                      "Use a Q2_K to Q8_0 build.")
    if role not in ("dit", "text_encoder"):
        raise H3Error(f"{path.name}: GGUF is supported for the H3 diffusion model and text encoder only. Select a "
                      f"safetensors {ROLE_LABELS[role]}.")
    counts = {}
    for k, v in header.items():
        if k != "__metadata__" and v["dtype"] not in GGUF_PLAIN:
            counts[v["dtype"]] = counts.get(v["dtype"], 0) + 1
    return f"gguf {max(counts, key=counts.get)}" if counts else "gguf"


def _is_quanto(header, keys) -> bool:
    """optimum-quanto's layout: a quantized weight is stored as weight._data and weight._scale."""
    metadata = header.get("__metadata__", {})
    return metadata.get("quantization_format") == "quanto" or any(k.endswith(".weight._data") for k in keys)


def inspect_model(path):
    path = Path(path).resolve()
    suffix = path.suffix.lower()
    if suffix not in (".safetensors", ".gguf"):
        return None
    header = read_header(path)
    keys = set(header) - {"__metadata__"}
    role = _ph3_role(header, keys) or _pk_role(keys) or _decoder_role(header, keys) or _role(keys)
    if role is None:
        if suffix == ".gguf" and any(k.startswith("blk.") for k in keys):
            # llama.cpp keeps Qwen3-VL's vision tower in a separate mmproj file; unsloth's H3 file carries it inside
            raise H3Error(f"{path.name}: llama.cpp GGUF text encoders keep the vision part in a separate file, which "
                          "H3 cannot load. Select unsloth's qwen3vl_32b_minimax_h3 GGUF or a safetensors H3 text "
                          "encoder, such as qwen3vl_32b_minimax_h3_int8_convrot.")
        return None
    metadata = json.dumps(header.get("__metadata__", {})).lower()
    # FastH3 (VSA-trained) carries the sparse-attention gate; repacks may drop its metadata
    fast = "fasth3" in metadata or "fastvideo" in metadata or "blocks.0.attn.to_gate_compress.weight" in keys
    variant = "fast" if fast else "standard"
    if role == "video_vae" and any(k.endswith(".comfy_quant") for k in keys):
        variant = "quantized"
    layout = header.get("__metadata__", {}).get(QKV_LAYOUT_KEY, QKV_LAYOUTS[0])
    if role in ("video_vae", "ph3_vae", "h3i_vae") and layout not in QKV_LAYOUTS:
        # WanGP's qkv_split VAEs are "grouped", which the loader puts back in order (native/vae.py)
        raise H3Error(f"{path.name} stores its decoder q / k / v rows as {layout!r}, which Forge Neo cannot read: select "
                      "the same VAE without qkv_split in its name.")
    if role == "dit" and suffix != ".gguf":
        try:
            dit_qkv_layout(header.get("__metadata__"), keys)
        except ValueError as exc:
            raise H3Error(f"{path.name}: {exc}") from None
    if role == "dit" and not any(k.removeprefix("model.diffusion_model.").startswith("audio_patch_proj.") for k in keys):
        variant = "image"
    if suffix == ".gguf":
        return ModelInfo(path, role, _gguf_quantization(path, header, role), variant)
    return ModelInfo(path, role, _quantization(header, keys, path), variant)


@dataclass(frozen=True)
class Components:
    dit: ModelInfo
    # H3's Qwen3-VL 32B, P-H3-Image's 4B (in front of any H3 DiT: experimental with the video and image checkpoints) or
    # a Qwen 3.5 with its Plato's Key
    text_encoder: ModelInfo
    video_vae: ModelInfo
    # None for P-H3-Image and MiniMax-H3-Image, which have no audio VAE
    audio_vae: ModelInfo | None
    variant: str = H3
    # a pairing the models were not released with, in words for the console and the infotext; empty otherwise
    experimental: str = ""

    @property
    def models(self):
        return tuple(m for m in (self.dit, self.text_encoder, self.video_vae, self.audio_vae) if m is not None)

    @property
    def mode(self):
        # Ref2VA and FL2VA files have the same tensors and no metadata: the name is the only hint
        return "ref2va" if "ref2va" in self.dit.path.name.lower() else "fl2va"


def is_prompt_expander(path) -> bool:
    """A whole language model with its output head, such as the Qwen3.5 9B Comfy-Org suggests for prompt expansion with
    MiniMax-H3-Image; the H3 and P-H3-Image text encoders stop at a hidden layer and have no lm_head."""
    try:
        keys = set(read_header(path)) - {"__metadata__"}
    except H3Error:
        return False
    return any(k.endswith("lm_head.weight") for k in keys) and any(k.endswith("embed_tokens.weight") for k in keys)


def _expander_message(path) -> str:
    return (f"{Path(path).name} is a prompt expander (a language model that writes prompts, as ComfyUI's Generate Text "
            "node uses it), not a text encoder: deselect it and select H3's qwen3vl_32b_minimax_h3 text encoder.")


def resolve_components(dit_path, module_paths):
    """The H3 checkpoint and the three modules selected under VAE / Text Encoder, checked before Forge loads them."""
    dit = inspect_model(dit_path)
    if dit is None or dit.role != "dit":
        raise H3Error("The selected checkpoint is not a recognized H3 diffusion model.")
    resolved = {"dit": dit}
    for path in dict.fromkeys(str(Path(p).resolve()) for p in module_paths):
        item = inspect_model(path)
        if item is None or item.role == "dit":
            if item is None and is_prompt_expander(path):
                raise H3Error(_expander_message(path))
            wanted = ("H3's text encoder and the MiniMax-H3-Image VAE" if dit.variant == "image" else
                      "the H3 text encoder, video VAE and audio VAE, or the P-H3-Image text encoder and VAE")
            raise H3Error(f"Unrecognized H3 component: {Path(path).name}. Select only {wanted}.")
        if item.role in resolved:
            raise H3Error(f"More than one H3 {ROLE_LABELS[item.role]} is selected.")
        resolved[item.role] = item
    platos_key = _platos_key(resolved)
    decoder = _steppe_decoder(resolved)
    if dit.variant == "image" or "h3i_vae" in resolved:
        return _h3_image_components(resolved, " + ".join(p for p in (platos_key, decoder) if p))
    if "ph3_vae" in resolved:
        return _ph3_components(resolved, platos_key)
    if not platos_key and "text_encoder" in resolved and resolved["text_encoder"].quantization == "nvfp4":
        # Forge Neo loads it without a warning, but the conditioning comes out wrong (a prompt for a bird gave a dog)
        raise H3Error("The NVFP4 AWQ text encoder does not encode prompts correctly in Forge Neo yet. Select qwen3vl_32b_minimax_h3_int8_convrot or the bf16 text encoder.")
    experimental = _ph3_text_encoder(resolved) or platos_key
    for role in ("text_encoder", "video_vae", "audio_vae"):
        if role not in resolved:
            raise H3Error(f"Select the H3 {ROLE_LABELS[role]} in Forge's VAE / Text Encoder field.")
    return Components(**resolved, experimental=experimental)


def _ph3_text_encoder(resolved) -> str:
    """P-H3-Image's text encoder in front of an H3 video checkpoint (experimental, Wan2GP's "Distilled Qwen3-VL-4B"
    text encoder choice for every H3 model): Pruna distilled the Qwen3-VL 4B with its text connector to give the 32B
    encoder's conditioning, so the DiT reads it with H3's own presentation, and H3's video and audio VAEs stay. The
    experiment in words, or "" without it. A Plato's Key next to it was refused by _platos_key."""
    encoder = resolved.pop("ph3_text_encoder", None)
    if encoder is None:
        return ""
    if "text_encoder" in resolved:
        raise H3Error("Two text encoders are selected: keep H3's Qwen3-VL 32B or P-H3-Image's 4B, not both.")
    if "video_vae" not in resolved and "audio_vae" not in resolved:
        raise H3Error("Select the P-H3-Image VAE in Forge's VAE / Text Encoder field for P-H3-Image stills, or H3's "
                      "video VAE and audio VAE to run MiniMax H3 video with the P-H3-Image text encoder "
                      "(experimental).")
    resolved["text_encoder"] = encoder
    return "P-H3-Image text encoder"


def _platos_key(resolved) -> str:
    """A selected Qwen 3.5 and Plato's Key become the text encoder (the Qwen 3.5 file stands for both); the experiment
    in words, or "" without them."""
    donor, key = resolved.pop("pk_text_encoder", None), resolved.pop("pk_key", None)
    if donor is None and key is None:
        return ""
    if "text_encoder" in resolved or "ph3_text_encoder" in resolved:
        raise H3Error("Two text encoders are selected: keep H3's Qwen3-VL 32B or the Qwen 3.5 with its Plato's Key, not "
                      "both.")
    if key is None and is_prompt_expander(donor.path):
        # Comfy-Org's Qwen 3.5 9B, taken for H3's text encoder in issue #8; with a Plato's Key it can stand in for it
        raise H3Error(_expander_message(donor.path) + " Experimental: with its Plato's Key selected too, it stands in "
                      "for H3's text encoder.")
    if donor is None or key is None:
        missing = "Qwen 3.5 text encoder" if donor is None else "Plato's Key file (a minimax_h3_32b_pk_* file)"
        raise H3Error(f"A Plato's Key text encoder needs the Qwen 3.5 text encoder and its Plato's Key: select the "
                      f"{missing} too under VAE / Text Encoder.")
    header = read_header(key.path)
    metadata = header.get("__metadata__", {})
    if metadata.get("alignment") not in PK_ALIGNMENTS:
        raise H3Error(f"{key.path.name} is a Plato's Key for Gemma 4 or Inkling, which Forge Neo cannot run as a text "
                      "encoder: select a Qwen 3.5 or Qwen 3.8 key.")
    rows, width = header["R"]["shape"]
    if width != PK_TARGET_DIM:
        raise H3Error(f"{key.path.name} does not project onto H3's 5120-wide conditioning.")
    try:
        layers = len(json.loads(metadata["donor_layers"])) if metadata.get("donor_layers") else 1
    except (ValueError, TypeError):
        raise H3Error(f"{key.path.name}: its donor_layers metadata cannot be read.") from None
    donor_header = read_header(donor.path)
    hidden = donor_header[f"{PK_DONOR_PREFIX}layers.0.input_layernorm.weight"]["shape"][0]
    # the width alone does not tell the donors apart (Gemma 4 E4B and Qwen 3.5 4B are both 2560 wide): each layer the
    # key's LoRA names must exist in this file (Gemma 4 has attention in every layer, Qwen 3.5 in every fourth)
    lora = {k[len(PK_LORA_PREFIX):].rsplit(".", 1)[0] for k in header if k.startswith(PK_LORA_PREFIX)}
    unknown = [m for m in lora if f"{PK_DONOR_PREFIX}{m}.weight" not in donor_header]
    if rows != layers * hidden or unknown:
        raise H3Error(f"{key.path.name} is not made for {donor.path.name}: select the Plato's Key made for this text "
                      "encoder (the same Qwen 3.5 or Qwen 3.8 size).")
    resolved["text_encoder"] = donor
    return f"Qwen 3.5 text encoder with the Plato's Key {key.path.name}"


def _steppe_decoder(resolved) -> str:
    """A selected Steppe translator and FLUX.2 VAE decode MiniMax-H3-Image stills through the FLUX.2 VAE (experimental);
    the experiment in words, or "" without them."""
    translator, flux2 = resolved.pop("steppe", None), resolved.pop("flux2_vae", None)
    if translator is None and flux2 is None:
        return ""
    if resolved["dit"].variant != "image":
        raise H3Error("The Steppe translator and the FLUX.2 VAE decode MiniMax-H3-Image stills only: deselect them for "
                      "this checkpoint.")
    if translator is None or flux2 is None:
        missing = "Steppe translator (steppe_h3_to_flux_2)" if translator is None else "FLUX.2 VAE (flux2-vae)"
        raise H3Error(f"Decoding through the FLUX.2 VAE needs the Steppe translator and the FLUX.2 VAE: select the "
                      f"{missing} too under VAE / Text Encoder, next to the MiniMax-H3-Image VAE.")
    if read_header(translator.path)["linear_base.weight"]["shape"][1] != STEPPE_SOURCE_CHANNELS:
        raise H3Error(f"{translator.path.name} does not translate MiniMax-H3-Image latents: select "
                      "steppe_h3_to_flux_2.")
    flux2_header = read_header(flux2.path)
    if flux2.quantization != "plain" or any(v["dtype"].startswith("F8") for k, v in flux2_header.items()
                                            if k != "__metadata__"):
        raise H3Error(f"{flux2.path.name} is a quantized FLUX.2 VAE: select the plain flux2-vae (or the FLUX.2 small "
                      "decoder) for the Steppe translator.")
    return f"Steppe decoder {translator.path.name} with {flux2.path.name}"


def _h3_image_components(resolved, platos_key=""):
    """MiniMax-H3-Image: its own diffusion model and image VAE with H3's text encoder, and no audio VAE. Two parts of
    P-H3-Image are let through as experiments (aoleg's fork, 0.9.1 and 0.11.1): its 4B text encoder, which Pruna
    distilled with its text connector to stand in for H3's 32B one in front of an H3 DiT, so its conditioning has the
    width this checkpoint reads; and its VAE, the same H3 encoder and latents with another single-frame decoder."""
    if resolved["dit"].variant != "image":
        raise H3Error("The MiniMax-H3-Image VAE needs the MiniMax-H3-Image diffusion model: select a "
                      "minimax_h3_image checkpoint, or the H3 video VAE and audio VAE for this one.")
    if "h3i_vae" not in resolved and "ph3_vae" not in resolved and "video_vae" in resolved:
        raise H3Error("The MiniMax-H3-Image diffusion model needs its own image VAE: select minimax_h3_image_vae in "
                      "place of the H3 video VAE.")
    other = [ROLE_LABELS[role] for role in ("video_vae", "audio_vae") if role in resolved]
    if other:
        raise H3Error(f"MiniMax-H3-Image does not take the {' or the '.join(other)}: deselect "
                      f"{'it' if len(other) == 1 else 'them'}. It uses H3's text encoder and its own image VAE.")
    if "text_encoder" in resolved and "ph3_text_encoder" in resolved:
        raise H3Error("Two text encoders are selected: keep H3's or P-H3-Image's, not both.")
    if "h3i_vae" in resolved and "ph3_vae" in resolved:
        raise H3Error("Two image VAEs are selected: keep MiniMax-H3-Image's or P-H3-Image's, not both.")
    parts = []
    if "ph3_text_encoder" in resolved:
        resolved["text_encoder"] = resolved.pop("ph3_text_encoder")
        parts.append("P-H3-Image text encoder")
    if "ph3_vae" in resolved:
        resolved["h3i_vae"] = resolved.pop("ph3_vae")
        parts.append("P-H3-Image VAE")
    experimental = " + ".join(([platos_key] if platos_key else []) + parts)
    if not platos_key and "text_encoder" in resolved and resolved["text_encoder"].quantization == "nvfp4":
        raise H3Error("The NVFP4 AWQ text encoder does not encode prompts correctly in Forge Neo yet. Select qwen3vl_32b_minimax_h3_int8_convrot or the bf16 text encoder.")
    for role in ("text_encoder", "h3i_vae"):
        if role not in resolved:
            raise H3Error(f"Select the {'H3 text encoder' if role == 'text_encoder' else ROLE_LABELS[role]} in Forge's "
                          "VAE / Text Encoder field: MiniMax-H3-Image uses H3's text encoder and its own image VAE.")
    return Components(dit=resolved["dit"], text_encoder=resolved["text_encoder"], video_vae=resolved["h3i_vae"],
                      audio_vae=None, variant=H3_IMAGE, experimental=experimental)


def grid_from_metadata(metadata) -> tuple[float, ...] | None:
    """The PDD sigma grid a checkpoint's metadata declares ({"config": {"transformer": {"pdd_sigmas": [...]}}}): a
    decreasing grid from 1 to 0, else None."""
    try:
        config = (metadata or {}).get("config")
        grid = json.loads(config).get("transformer", {}).get("pdd_sigmas") if isinstance(config, str) else None
        grid = tuple(float(s) for s in grid) if isinstance(grid, list) else None
    except (ValueError, TypeError, AttributeError):
        return None
    if not grid or len(grid) < 2 or grid[0] != 1.0 or grid[-1] != 0.0 or any(b >= a for a, b in zip(grid, grid[1:])):
        return None
    return grid


def image_grid(path) -> tuple[float, ...] | None:
    """The PDD sigma grid a MiniMax-H3-Image checkpoint declares in its metadata (Comfy-Org's files do), else None."""
    return grid_from_metadata(read_header(path).get("__metadata__"))


def _ph3_components(resolved, platos_key=""):
    """P-H3-Image: its own text encoder and VAE, no audio VAE, and none of H3's components. A Qwen 3.5 with a Plato's
    Key may stand in for its text encoder (experimental): both stand in for H3's 32B conditioning."""
    if platos_key:
        resolved["ph3_text_encoder"] = resolved.pop("text_encoder")
    mixed = [ROLE_LABELS[role] for role in ("text_encoder", "video_vae", "audio_vae") if role in resolved]
    if mixed:
        raise H3Error(f"P-H3-Image and MiniMax H3 components are mixed: deselect the H3 {' and the H3 '.join(mixed)}. "
                      "P-H3-Image uses its own text encoder and VAE, and no audio VAE.")
    for role in ("ph3_text_encoder", "ph3_vae"):
        if role not in resolved:
            raise H3Error(f"Select the {ROLE_LABELS[role]} in Forge's VAE / Text Encoder field: P-H3-Image needs its own "
                          "text encoder and VAE.")
    return Components(dit=resolved["dit"], text_encoder=resolved["ph3_text_encoder"], video_vae=resolved["ph3_vae"],
                      audio_vae=None, variant=PH3_IMAGE, experimental=platos_key)
