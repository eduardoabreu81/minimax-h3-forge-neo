"""Runtime hooks into Forge Neo's loader and sampler.

Every hook hands anything that is not MiniMax H3 to the original Forge Neo function untouched.
"""

import contextlib
import functools
import logging
import os

import torch
from backend import loader, memory_management
from backend.nn import krea
from backend.nn.llm import llama
from backend.operations import using_forge_operations
from backend.sampling import condition
from backend.state_dict import load_state_dict
from huggingface_guess import detection, model_list
from transformers.modeling_utils import no_init_weights

from ..contracts import raise_pending_error
from . import (
    filebacked,
    gguf_vision,
    h3_image,
    model,
    ph3,
    platos_key,
    progress,
    quanto,
    release,
    sol_vae,
    steppe,
    taeh3,
    vae,
)
from .engine import MiniMaxH3Engine
from .islands import floating_dtype, fp32_islands, restore_fp32
from .text_encoder import PH3ImageQwen3VL, Qwen3VL32B
from .transformer import MiniMaxH3Model

logger = logging.getLogger("forge_h3")

TE_KEYS = ("visual.deepstack_merger_list.0.norm.weight", "model.layers.49.self_attn.q_proj.weight")
TE_PREFIX = "qwen3vl_32b.transformer."

# ComfyUI's per-block attention choice in the Comfy-Org MiniMax-H3-Image int8 file ({"attention": "comfy_kitchen_int8"}),
# a small uint8 tensor that is not a weight; Forge's attention runs instead
ATTENTION_CONFIG_SUFFIX = ".comfy_attention.config"

MISSING_PK = ("A Plato's Key text encoder needs both files: the Qwen 3.5 text encoder and its Plato's Key, under VAE / "
              "Text Encoder")
MISSING_TE = ("MiniMax H3 needs its Qwen3-VL 32B text encoder: select a qwen3vl_32b_minimax_h3 file under VAE / Text "
              "Encoder")

MISSING_STEPPE = ("Decoding through the FLUX.2 VAE needs both files, the Steppe translator and the FLUX.2 VAE, next to "
                  "the MiniMax-H3-Image VAE under VAE / Text Encoder")
STEPPE_PREFIX = "steppe."
FLUX2_PREFIX = "flux2."

_applied = False
_sampling_h3 = False


@contextlib.contextmanager
def _swapped(module, name: str, value):
    # the loader imports these classes inside the function, so a temporary swap routes one call to our class
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


TEXT_ENCODER_DTYPE_FLAGS = ("fp32_text_enc", "bf16_text_enc", "fp16_text_enc", "fp8_e4m3fn_text_enc",
                            "fp8_e5m2_text_enc")


@contextlib.contextmanager
def _file_dtype_kept(state_dict: dict):
    """P-H3-Image's bf16 text encoder file stays bf16, as ComfyUI runs it: Forge casts a plain text encoder to fp16 by
    default, a 9 GB copy in system RAM that also drops the file-backed views (ported from aoleg's fork, a324b67). A
    text encoder dtype flag on Forge's command line still wins."""
    from backend.args import args
    if floating_dtype(state_dict) != torch.bfloat16 or any(getattr(args, flag, False) for flag in TEXT_ENCODER_DTYPE_FLAGS):
        yield
        return
    with _swapped(memory_management, "text_encoder_dtype", lambda device=None: torch.bfloat16):
        yield


def begin_sampling() -> None:
    """While H3 samples, prompt and negative prompt never share a batch (see _hook_conditions), and Forge's progress bar
    says how far each step is (progress.py)."""
    global _sampling_h3
    _sampling_h3 = True
    progress.start()


def end_sampling() -> None:
    global _sampling_h3
    _sampling_h3 = False
    progress.stop()


def _is_h3_text_encoder(asd: dict) -> bool:
    return all(k in asd for k in TE_KEYS)


def _hook_detection() -> None:
    original = detection.detect_unet_config

    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        # a Forge Neo with native MiniMax-H3 support hands the file's metadata over (a PDD build's config)
        dit_config = model.detect(state_dict, key_prefix, kwargs.get("metadata"))
        if dit_config is not None:
            return dit_config
        return original(state_dict, key_prefix, *args, **kwargs)

    detection.detect_unet_config = detect_unet_config


def _hook_unet_loader() -> None:
    # WanGP's unquantized DiTs keep MiniMax's head-interleaved qkv rows (models.dit_qkv_layout): only the file's
    # metadata tells them from Comfy-Org's, and the detection hook does not get it, so the rows are regrouped here, on
    # the state dict Forge just read with its metadata and path
    original = getattr(loader, "_load_unet", None)
    if original is None:
        logger.warning("[MiniMax H3] this Forge Neo has no backend.loader._load_unet: WanGP's bf16 diffusion models "
                       "would load with their attention rows out of order; use Comfy-Org's or an int8 file")
        return

    @functools.wraps(original)
    def _load_unet(path, *args, **kwargs):
        sd, metadata, guess = original(path, *args, **kwargs)
        if isinstance(guess, model.MiniMaxH3) and str(path).lower().endswith((".safetensors", ".sft")):
            from ..models import dit_qkv_layout, read_header
            if metadata is None:
                metadata = read_header(path).get("__metadata__", {})
            if dit_qkv_layout(metadata, sd.keys()) == "interleaved":
                from .detect import grouped_qkv
                count = grouped_qkv(sd)
                print(f"[MiniMax H3] {os.path.basename(str(path))}: {count} attention projections from WanGP's "
                      "head-interleaved rows to the grouped ones")
        return sd, metadata, guess

    loader._load_unet = _load_unet


def _replace(sd: dict, prefix: str, asd: dict) -> None:
    for k in [k for k in sd if k.startswith(prefix)]:
        del sd[k]
    for k, v in asd.items():
        sd[prefix + k] = v


def _hook_replace_state_dict() -> None:
    original = loader.replace_state_dict

    def replace_state_dict(sd: dict, asd: dict, *rest):
        # Forge Neo calls (sd, asd, guess, path), and (sd, asd, metadata, guess, path) once its GGUF update lands
        guess = rest[-2]
        if not isinstance(guess, model.MiniMaxH3):
            return original(sd, asd, *rest)
        # the image models' text encoder and VAEs first: their VAEs also have every key H3's video VAE is recognized by
        te = f"{guess.text_encoder_key_prefix[0]}{TE_PREFIX}"
        if steppe.is_translator(asd):
            # the Steppe H3 -> FLUX.2 decoder (experimental): both files ride along with the image VAE
            _replace(sd, f"{guess.vae_key_prefix[0]}{STEPPE_PREFIX}", asd)
        elif steppe.is_flux2_vae(asd):
            _replace(sd, f"{guess.vae_key_prefix[0]}{FLUX2_PREFIX}", asd)
        elif ph3.is_text_encoder(asd):
            _replace(sd, te, ph3.convert_text_encoder(asd))
        elif platos_key.is_donor(asd):
            # a Qwen 3.5 with a Plato's Key (experimental): the two files share the text encoder's prefix
            _replace(sd, f"{te}{platos_key.DONOR_PREFIX}",
                     {k[len(platos_key.DONOR_PREFIX):]: v for k, v in platos_key.donor_state_dict(asd).items()})
        elif platos_key.is_key(asd):
            from ..models import read_header
            metadata = read_header(rest[-1]).get("__metadata__", {})
            _replace(sd, f"{te}{platos_key.PREFIX}", platos_key.convert_key(asd, metadata))
        elif h3_image.is_vae(asd) or ph3.is_vae(asd) or vae.is_video_vae(asd):
            # WanGP's qkv_split files declare their grouped q / k / v rows in the metadata
            from ..models import read_header
            metadata = read_header(rest[-1]).get("__metadata__", {})
            _replace(sd, f"{guess.vae_key_prefix[0]}video.", vae.convert_video_vae(asd, metadata))
        elif quanto.is_quanto(asd) and _is_h3_text_encoder(converted := quanto.convert_text_encoder(asd)):
            # Wan2GP's quanto int8 build of H3's text encoder, as Comfy-Org's int8 file without the rotation
            _replace(sd, te, converted)
        elif _is_h3_text_encoder(asd):
            _replace(sd, te, asd)
        elif vae.is_audio_vae(asd):
            _replace(sd, f"{guess.vae_key_prefix[0]}audio.", vae.convert_audio_vae(asd))
        else:
            return original(sd, asd, *rest)
        return sd

    loader.replace_state_dict = replace_state_dict


def _load_image_vae(state_dict: dict, name: str, vae_class, pair_class):
    # an image model's picture VAE alone (P-H3-Image, MiniMax-H3-Image); an int8 file quantizes the decoder linears as
    # Kijai's H3 video VAE does
    if any(k.startswith("audio.") for k in state_dict):
        raise ValueError(f"{name} has no audio VAE: deselect the H3 audio VAE under VAE / Text Encoder")
    layers = vae.video_layers(state_dict)
    with no_init_weights():
        video = None
        if vae.is_quantized(state_dict, "video."):
            with using_forge_operations(device=memory_management.cpu, dtype=torch.float32, manual_cast_enabled=True,
                                        extra_dtype={"mixed_ops": True, "TE": False}):
                video = vae_class(num_layers=layers)
        with using_forge_operations(device=memory_management.cpu, dtype=torch.float32, extra_dtype="vae"):
            pair = pair_class(video_layers=layers, video=video)
    load_state_dict(pair, state_dict, log_name=f"{name} VAE")
    return pair


def _take(state_dict: dict, prefix: str) -> dict:
    return {k[len(prefix):]: state_dict.pop(k) for k in [k for k in state_dict if k.startswith(prefix)]}


def _translator_dtype() -> torch.dtype:
    # the translator was trained in bf16; a card without native bf16 (Turing and older) runs it in fp32, which costs a
    # few seconds per picture instead of an emulated bf16 pass
    device = memory_management.vae_device()
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float32


def _load_flux2_vae(state_dict: dict):
    """Forge Neo's own FLUX.2 VAE, built as its loader builds it (backend/loader.py, AutoencoderKLFlux2)."""
    from backend.nn.vae import AutoencoderKLFlux2

    state_dict = steppe.flux2_vae_keys(state_dict)
    config = AutoencoderKLFlux2.load_config(os.path.join(loader.HF, "black-forest-labs", "FLUX.2-klein-9B", "vae"))
    if int(state_dict["decoder.conv_in.weight"].shape[0]) == 384:  # the FLUX.2 small decoder
        config["dch"] = 96
    with no_init_weights():
        with using_forge_operations(device=memory_management.cpu, dtype=memory_management.vae_dtype(), extra_dtype="vae"):
            flux2 = AutoencoderKLFlux2.from_config(config)
    load_state_dict(flux2, state_dict, ignore_start="loss.", log_name="FLUX.2 VAE")
    return flux2


def _load_steppe_decoder(state_dict: dict):
    """The Steppe translator and FLUX.2 VAE selected next to the MiniMax-H3-Image VAE (experimental), or None."""
    translator_sd, flux2_sd = _take(state_dict, STEPPE_PREFIX), _take(state_dict, FLUX2_PREFIX)
    if not translator_sd and not flux2_sd:
        return None
    if not translator_sd or not flux2_sd or not h3_image.is_vae(state_dict, "video."):
        raise_pending_error()
        raise ValueError(MISSING_STEPPE)
    return steppe.load_translator(translator_sd, _translator_dtype()), _load_flux2_vae(flux2_sd)


def _load_vae(state_dict: dict) -> vae.AutoencoderMiniMaxH3:
    decoder = _load_steppe_decoder(state_dict) if isinstance(state_dict, dict) else None
    if isinstance(state_dict, dict) and h3_image.is_vae(state_dict, "video."):
        state_dict = h3_image.convert_vae(state_dict, "video.")
        pair = _load_image_vae(state_dict, "MiniMax-H3-Image", h3_image.H3ImageVAE, h3_image.AutoencoderH3Image)
        # a plain tuple, not submodules: the image VAE's patcher keeps its own size
        pair.steppe_decoder = decoder
        return pair
    if isinstance(state_dict, dict) and ph3.is_vae(state_dict, "video."):
        return _load_image_vae(state_dict, "P-H3-Image", ph3.PH3ImageVAE, ph3.AutoencoderPH3Image)
    if not isinstance(state_dict, dict) or not any(k.startswith("video.") for k in state_dict) \
            or not any(k.startswith("audio.") for k in state_dict):
        raise_pending_error()
        raise ValueError(vae.MISSING_VAE)
    layers = vae.video_layers(state_dict)
    # WanGP's Sol-H3-VAE file: H3's encoder with Sol's windowed decoder (sol_vae.py); LightVAE Lite is H3's VAE with
    # 12 decoder layers
    video_class = sol_vae.SolVideoVAE if vae.is_sol_vae(state_dict, "video.") else vae.MiniMaxH3VideoVAE
    with no_init_weights():
        video = None
        if vae.is_quantized(state_dict, "video."):
            # Kijai's int8 video VAE: Forge's mixed-precision operations read each layer's comfy_quant; the audio VAE
            # stays on plain operations in fp32
            with using_forge_operations(device=memory_management.cpu, dtype=torch.float32, manual_cast_enabled=True,
                                        extra_dtype={"mixed_ops": True, "TE": False}):
                video = video_class(num_layers=layers)
        with using_forge_operations(device=memory_management.cpu, dtype=torch.float32, extra_dtype="vae"):
            if video is None and video_class is not vae.MiniMaxH3VideoVAE:
                video = video_class(num_layers=layers)
            pair = vae.AutoencoderMiniMaxH3(video_layers=layers, video=video)
    load_state_dict(pair, state_dict, log_name="MiniMax H3 VAE")
    return pair


def _file_backed(name: str, module, storages: set[int]) -> None:
    # see filebacked.py: weights that return from VRAM become file views again instead of anonymous copies
    try:
        backed, total = filebacked.keep_file_backed(module, storages)
    except Exception as e:
        # the model works without it, with Forge's own copies in system RAM
        logger.warning(f"[MiniMax H3] {name}: weights will be copied to system RAM when they leave VRAM: {e}")
        return
    print(f"[MiniMax H3] {name}: {backed / 2**30:.1f} of {total / 2**30:.1f} GiB stay file-backed in system RAM")


def _load_platos_key(original, guess, component_name, lib_name, cls_name, repo_path, state_dict):
    """A Qwen 3.5 with a Plato's Key in place of H3's 32B encoder: built by the same Forge loader branch, with the
    donor's sizes and the key's shapes read from the state dict first."""
    if f"{platos_key.PREFIX}R" not in state_dict or not any(k.startswith(platos_key.DONOR_PREFIX) for k in state_dict):
        raise_pending_error()
        raise ValueError(MISSING_PK)
    from . import pk_text_encoder

    if not pk_text_encoder.available():
        raise ValueError(pk_text_encoder.MISSING_FORGE)
    build = functools.partial(pk_text_encoder.PlatosKeyQwen35, sizes=platos_key.donor_config(state_dict),
                              spec=platos_key.KeySpec.from_state_dict(state_dict))
    storages = filebacked.file_storages(state_dict)
    with _swapped(llama, "Qwen3VL", build):
        text_encoder = original(guess, component_name, lib_name, cls_name, repo_path, state_dict)
    _file_backed("Plato's Key text encoder", text_encoder, storages)
    return text_encoder


def _hook_components() -> None:
    original = loader.load_huggingface_component

    # wraps leaves __wrapped__ behind, which inspect.getsource follows: the compat checks of the other extensions
    # that read Forge's loader source still reach it through this hook
    @functools.wraps(original)
    def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        if not isinstance(guess, model.MiniMaxH3):
            return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

        if cls_name == "AutoencoderMiniMaxH3":
            return _load_vae(state_dict)
        if cls_name == "MiniMaxH3Transformer3DModel":
            for key in [k for k in state_dict if k.endswith(ATTENTION_CONFIG_SUFFIX)]:
                del state_dict[key]
            # the Krea 2 branch is a generic single-stream DiT load: dtype, quantization and device handling
            islands = fp32_islands(state_dict, curve="adaln_t_table" in state_dict)
            storages = filebacked.file_storages(state_dict)
            with _swapped(krea, "SingleStreamDiT", MiniMaxH3Model):
                dit = original(guess, component_name, lib_name, "Krea2Transformer2DModel", repo_path, state_dict)
            restore_fp32(dit, islands)
            _file_backed("diffusion model", dit, storages)
            return dit
        if cls_name == "Qwen3VLModel":
            if not isinstance(state_dict, dict) or len(state_dict) <= 16:
                # the selection check before Forge loads (integration.before_process) says which file is wrong
                raise_pending_error()
                raise ValueError(MISSING_TE)
            if f"{platos_key.PREFIX}R" in state_dict or any(k.startswith(platos_key.DONOR_PREFIX) for k in state_dict):
                return _load_platos_key(original, guess, component_name, lib_name, cls_name, repo_path, state_dict)
            if ph3.is_text_encoder(state_dict):
                # P-H3-Image's Qwen3-VL 4B, built from its own config instead of H3's 32B one; its text connector
                # gives the same 5120-wide conditioning in front of P-H3-Image, MiniMax-H3-Image or H3 video (the last
                # two experimental), so the DiT and the VAEs load as they are
                storages = filebacked.file_storages(state_dict)
                with _swapped(llama, "Qwen3VL", PH3ImageQwen3VL), _file_dtype_kept(state_dict):
                    text_encoder = original(guess, component_name, lib_name, cls_name, ph3.CONFIG_DIR, state_dict)
                _file_backed("P-H3-Image text encoder", text_encoder, storages)
                return text_encoder
            gguf = gguf_vision.is_gguf(state_dict)
            if gguf:
                from backend.loader_gguf import dequantize

                gguf_vision.plain_vision(state_dict, dequantize)
            storages = filebacked.file_storages(state_dict)
            with _swapped(llama, "Qwen3VL", Qwen3VL32B):
                text_encoder = original(guess, component_name, lib_name, cls_name, repo_path, state_dict)
            if gguf:
                gguf_vision.cast_to_input(text_encoder.visual)
            _file_backed("text encoder", text_encoder, storages)
            return text_encoder

        return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

    loader.load_huggingface_component = load_huggingface_component


def _hook_conditions() -> None:
    # Forge batches the prompt with the negative prompt, repeating the shorter one up to a common length; H3 packs
    # the text into its sequence, so a repeated prompt would be a different prompt. ComfyUI runs them apart.
    original = condition.ConditionCrossAttn.can_concat

    def can_concat(self, other):
        if _sampling_h3:
            return False
        return original(self, other)

    condition.ConditionCrossAttn.can_concat = can_concat


def _hook_unload() -> None:
    # see release.py: a replaced H3 model is emptied before Forge detaches it to system RAM
    original = memory_management.unload_all_models
    types = release.h3_module_types()

    def unload_all_models(*args, **kwargs):
        try:
            from modules import sd_models
            if release.release_replaced(memory_management.current_loaded_models, sd_models.model_data.sd_model, types):
                print("[MiniMax H3] released the replaced H3 model without copying it to system RAM")
        except Exception as e:
            logger.warning(f"[MiniMax H3] could not release the replaced H3 model early: {e}")
        return original(*args, **kwargs)

    memory_management.unload_all_models = unload_all_models

    from modules import processing, sd_models
    original_manage = processing.manage_model_and_prompt_cache

    def manage_model_and_prompt_cache(p):
        if release.reload_instead_of_unload(processing.need_global_unload, sd_models.model_data.sd_model):
            # an emptied hash makes forge_model_reload discard H3 (see above) and load it again from disk
            print("[MiniMax H3] settings changed: reloading H3 from disk instead of moving it to system RAM")
            sd_models.model_data.forge_hash = ""
        return original_manage(p)

    processing.manage_model_and_prompt_cache = manage_model_and_prompt_cache


def _hook_taesd() -> None:
    # Forge's TAESD live preview asks decoder_model() for a decoder; for H3 that is taeh3 (taeh3.py), downloaded once
    # into models/VAE-taesd with Forge's own downloader. Without it Forge falls back to the RGB preview.
    from modules import devices, paths_internal, sd_vae_taesd, shared
    original = sd_vae_taesd.decoder_model
    cache = {}

    def shapes():
        generation = getattr(shared.sd_model, "generation", None)
        return generation.shapes if generation is not None else None

    def decoder_model():
        if not getattr(shared.sd_model, "is_h3", False):
            return original()
        if "decoder" not in cache:
            cache["decoder"] = None
            path = taeh3.path_in(os.path.join(paths_internal.models_path, "VAE-taesd"))
            try:
                sd_vae_taesd.download_model(path, taeh3.URL)
                cache["decoder"] = taeh3.load(path, shapes, devices.device)
            except Exception as e:
                logger.warning(f"[MiniMax H3] taeh3 preview unavailable, using the RGB preview: {e}")
        return cache["decoder"]

    sd_vae_taesd.decoder_model = decoder_model

    # taeh3 is not an H3 VAE (no encoder, and its decoder gives one frame): with Settings > VAE set to TAESD, Forge
    # would encode with an SD encoder and save that one frame instead of the video, so H3 always uses the full VAEs
    original_encoder = sd_vae_taesd.encoder_model

    def encoder_model():
        if getattr(shared.sd_model, "is_h3", False):
            return None
        return original_encoder()

    sd_vae_taesd.encoder_model = encoder_model

    from modules import processing, sd_samplers_common
    warned = []

    def decode_first_stage(model, x):
        if not getattr(model, "is_h3", False):
            return original_decode(model, x)
        if shared.opts.sd_vae_decode_method != "Full" and not warned:
            warned.append(True)
            print("[MiniMax H3] Settings > VAE > VAE for Decoding is TAESD: H3 decodes the video with its full VAE")
        return sd_samplers_common.samples_to_images_tensor(x, 0, model)

    original_decode = sd_samplers_common.decode_first_stage
    sd_samplers_common.decode_first_stage = decode_first_stage
    # processing imported the function by name
    processing.decode_first_stage = decode_first_stage


def _hook_lora_patches() -> None:
    # an adaLN LoRA made for the other H3 build (pruned or full) is converted to the loaded one, or left out with a
    # message, before Forge stores the patches (adaln_lora.py); anything that is not an H3 DiT passes untouched
    from backend.patcher.base import ModelPatcher

    from . import adaln_lora
    ModelPatcher.add_patches = adaln_lora.wrap_add_patches(ModelPatcher.add_patches,
                                                           lambda m: isinstance(m, MiniMaxH3Model))


def apply() -> None:
    global _applied
    if _applied:
        return

    _hook_detection()
    if model.MiniMaxH3 not in model_list.models:
        model_list.models.append(model.MiniMaxH3)
    if MiniMaxH3Engine not in loader.possible_models:
        loader.possible_models = (*loader.possible_models, MiniMaxH3Engine)
    _hook_replace_state_dict()
    _hook_unet_loader()
    _hook_components()
    _hook_conditions()
    _hook_unload()
    try:
        _hook_taesd()
    except Exception as e:
        # the model works without it: the RGB preview stays
        logger.warning(f"[MiniMax H3] could not add the taeh3 preview: {e}")

    try:
        from . import lora_keys

        lora_keys.install()
    except Exception as e:
        # diffusers-named LoRAs (Wan2GP's pDMD) then find no H3 layer; the others load as before
        logger.warning(f"[MiniMax H3] could not add the diffusers LoRA names: {e}")
    try:
        from . import schedules

        schedules.register()
    except Exception as e:
        # MiniMax-H3-Image still runs on Forge's own schedules, which follow its grid
        logger.warning(f"[MiniMax H3] could not add the H3-Image schedules: {e}")
    try:
        from . import lcm

        lcm.register()
    except Exception as e:
        # MiniMax-H3-Image still runs on Forge's own LCM, at a fixed noise scale
        logger.warning(f"[MiniMax H3] could not add the H3-Image LCM sampler: {e}")
    try:
        from . import presets

        presets.register()
    except Exception as e:
        # the model still works without the preset: Res Multistep or Euler, Simple, 20 steps, CFG 1
        logger.warning(f"[MiniMax H3] could not add the h3 UI preset: {e}")
    try:
        _hook_lora_patches()
    except Exception as e:
        # LoRAs still load; an adaLN LoRA made for the other build (pruned or full) is then not converted
        logger.warning(f"[MiniMax H3] could not add the adaLN LoRA conversion: {e}")

    _applied = True
    print(f"[MiniMax H3] native backend enabled (torch {torch.__version__}, {os.path.basename(model.CONFIG_DIR)})")
