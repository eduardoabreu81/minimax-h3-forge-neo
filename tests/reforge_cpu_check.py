"""reForge CPU check of the H3 port (no weights, no GPU): reForge's own pipeline on ComfyUI's H3 models at toy sizes.
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import contextlib
import gzip
import io
import json
import os
import struct
import sys
import tempfile
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT, os.path.join(EXT, "tests")]

import comfy.cli_args  # noqa: E402
import torch  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.lora  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.supported_models  # noqa: E402
from modules import initialize  # noqa: E402

initialize.imports()
from modules import shared_init  # noqa: E402

shared_init.initialize()
from comfy.ldm.minimax.vae import PH3ImageVAE  # noqa: E402
from comfy.text_encoders.minimax import (  # noqa: E402
    MiniMaxH3Tokenizer,
    PH3ImageTokenizer,
)
from modules import sd_samplers, shared  # noqa: E402
from modules_forge import (  # noqa: E402
    families,
    family_controls,
    family_ui,
    native_pipeline,
    role_loader,
)
from modules_forge.unet_patcher import UnetPatcher  # noqa: E402
from PIL import Image  # noqa: E402

from forge_h3 import (  # noqa: E402
    control,
    detail,
    integration,
    media,
    reforge,
    reforge_files,
    reforge_video,
)
from forge_h3.native import h3_image, lcm, pdmd, ph3, pi_h3, schedules  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def fixture(name):
    """The headers of released files, as the extension's other tests keep them: {file: {tensor: [dtype, shape]}}."""
    return json.load(gzip.open(os.path.join(EXT, "tests", "fixtures", f"{name}.json.gz")))


def section(name):
    print(f"\n== {name}")


section("registration")
check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
before = native_pipeline.generate
reforge.apply()
once = native_pipeline.generate
reforge.apply()
check("applied once, also after a UI reload", once is not before and native_pipeline.generate is once)

GRID = list(h3_image.PDD_SIGMAS)
SIZES = dict(hidden_size=64, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32,
             ffn_hidden_size=64, latents_dim=24, text_dim=48, adaln_curve_grid=17, time_embed_dim=8, rope_inv_freq_len=4)
CONFIGS = {
    "MiniMaxH3": lambda: comfy.supported_models.MiniMaxH3(dict(image_model="minimax_h3", audio_latents_dim=32, **SIZES)),
    "MiniMaxH3Image": lambda: comfy.supported_models.MiniMaxH3Image(
        dict(image_model="minimax_h3_image", pdd_steps=6, pdd_sigmas=GRID, **SIZES))}
family = {name: families.describe(make()) for name, make in CONFIGS.items()}
check("Reference images offered for both families", all(family_ui.takes_references(f) for f in family.values()))
check("the Video tab's modes stay reForge's", family_ui.video_capabilities(family["MiniMaxH3"], "fl2va")["modes"]
      == ("Text", "Image", "First & last frame") and "References" in family_ui.video_capabilities(family["MiniMaxH3"], "ref2va")["modes"])
check("ComfyUI's MiniMax text encoder type for both", all(role_loader.clip_type(f) == comfy.sd.CLIPType.MINIMAX for f in family.values()))
check("P-H3-Image is a variant with its own defaults", [family_controls.family_defaults(family["MiniMaxH3"], family_controls.detect_variant(
    family["MiniMaxH3"], "D:/m/p-h3-image_int8_convrot.safetensors"))[k] for k in ("steps", "cfg", "sampler")] == [8, 1.0, "euler"])
check("the other variants as before", [family_controls.detect_variant(family["MiniMaxH3"], f"minimax_h3_{x}_pruned.safetensors")
                                       for x in ("fl2va", "ref2va")] == ["fl2va", "ref2va"])
check("H3-Image LCM in reForge's native samplers", lcm.SAMPLER in native_pipeline.samplers()
      and native_pipeline.sampler_name(lcm.SAMPLER) == "h3_image_lcm" and lcm.SAMPLER in sd_samplers.visible_sampler_names())
check("the four schedules", all(label in native_pipeline.schedulers() for _, label, _ in schedules.SCHEDULES))
check("the sampler pastes from an infotext", sd_samplers.get_sampler_and_scheduler(lcm.SAMPLER, "Simple")[0] == lcm.SAMPLER)


# --- toy models ------------------------------------------------------------------------------------------------------

class ToyClip:
    """Records what the tokenizer is asked for; the conditioning has one token per character, and 4 per picture."""

    def __init__(self):
        self.asked = []

    def tokenize(self, text, images=(), minimax_ref_items=None, picture_label="<Picture %d>: ", **kwargs):
        seen = list(images) or [item["data"] for item in minimax_ref_items or () if item["type"] == "image"]
        self.asked.append(types.SimpleNamespace(text=text, sizes=[tuple(x.shape[1:3]) for x in seen], label=picture_label))
        return {"n": max(len(text), 1) + 4 * len(seen), "vision": 4 * len(seen)}

    def encode_from_tokens_scheduled(self, tokens):
        tags = torch.ones(tokens["n"], dtype=torch.long)
        tags[:tokens["vision"]] = 0
        return [[torch.randn(1, tokens["n"], SIZES["text_dim"], generator=torch.Generator().manual_seed(tokens["n"])),
                 {"minimax_token_tags": tags}]]


class ToyVae:
    """16x16 pixels per latent cell; the first three channels carry the picture."""

    def __init__(self, stage=None):
        self.first_stage_model, self.encoded = stage, []

    def encode(self, pixels):
        self.encoded.append(tuple(pixels.shape[1:3]))
        small = torch.nn.functional.avg_pool2d(pixels[..., :3].movedim(-1, 1).float(), 16)
        return torch.cat([small, small.new_zeros(1, 21, *small.shape[-2:])], 1).unsqueeze(2)

    def decode(self, latent):
        self.decoded = tuple(latent.shape)
        return latent[:, :3, 0].sigmoid().repeat_interleave(16, -1).repeat_interleave(16, -2).movedim(1, -1)


def toy_unet(name):
    torch.manual_seed(0)
    config = CONFIGS[name]()
    config.set_inference_dtype(torch.float32, None)
    config.custom_operations = comfy.ops.manual_cast
    model = config.get_model({})
    with torch.no_grad():
        for tensor in (*model.diffusion_model.parameters(), *model.diffusion_model.buffers()):
            tensor.copy_(torch.randn(tensor.shape) * 0.05)
        model.diffusion_model.rope.inv_freq.copy_(torch.linspace(1.0, 0.01, 4))
    cpu = torch.device("cpu")
    return UnetPatcher(model.eval().requires_grad_(False), cpu, cpu)


UNETS = {name: toy_unet(name) for name in CONFIGS}


def request(name="MiniMaxH3Image", prompt="a red fox", pictures=None, stage=None, **fields):
    objects = types.SimpleNamespace(unet=UNETS[name].clone(), clip=ToyClip(), vae=ToyVae(stage), audio_vae=None)
    p = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(family=family[name], forge_objects=objects, sd_checkpoint_info=None),
        prompts=[prompt], negative_prompts=[""], seeds=[11], seed=11, steps=6, cfg_scale=1.0, sampler_name="Euler",
        scheduler="Simple", batch_size=1, width=128, height=96, scripts=None, extra_generation_params={}, recipes=None, shift=None,
        frames=None, init_latent=None, enable_hr=False, reference_images=pictures, is_api=True)
    p.__dict__.update(fields)
    p.scripts = types.SimpleNamespace(process_before_every_sampling=lambda p, **kwargs: reforge.before_sampling(p))
    return p


calls, drawn = [], []  # what the DiT saw, and each latent it was given


def generate(p, blank=()):
    """reForge's generate; the sigmas and sequence lengths the DiT saw are left in calls."""
    calls.clear()
    drawn.clear()
    model = p.sd_model.forge_objects.unet.model.diffusion_model
    original = model._forward

    def spy(x, timestep, context, transformer_options={}, **kwargs):
        payload = kwargs.get("minimax_payload") or {}
        drawn.append((x if torch.is_tensor(x) else x[0]).detach().clone())
        calls.append(types.SimpleNamespace(
            sigma=round(float(timestep.flatten()[0]) / 1000, 4), refs=[tuple(r["latent"].shape[-2:]) for r in payload.get("refs") or ()],
            keyframes=list(payload.get("keyframes") or ()), text=context.shape[1], size=tuple((x if torch.is_tensor(x) else x[0]).shape[-2:]), options=dict(transformer_options)))
        return original(x, timestep, context, transformer_options, **kwargs)

    model._forward = spy
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), torch.no_grad():
            reforge.start(p, blank)
            images = native_pipeline.generate(p)
    finally:
        del model._forward
        reforge.finish()
    p.printed = out.getvalue()
    return images


def close(sigmas):
    """The DiT saw these sigmas: ComfyUI's Simple reads its table at whole timesteps, up to 0.001 off the grid."""
    return len(calls) == len(sigmas) and all(abs(c.sigma - float(s)) < 0.0015 for c, s in zip(calls, sigmas))


def picture(color="green", size=(200, 120)):
    return Image.new("RGB", size, color)


shared.opts.data[integration.SMALL_SIZE_SETTING] = integration.SMALL_SIZE_AS_ASKED
# the options are added by the script on on_ui_settings; here they are read through their defaults
options = {}
original_option = reforge._option
reforge._option = lambda name, default=None: options.get(name, original_option(name, default))
integration.small_size_choice = lambda: options.get("small", integration.SMALL_SIZE_AS_ASKED)
integration.output_scale = lambda: options.get("scale", ("1", integration.Fraction(1)))

section("MiniMax-H3-Image")
p = request()
images = generate(p)
check("text to image runs on the checkpoint's grid", close(GRID[:-1]), str([c.sigma for c in calls]))
check("... at the size asked", tuple(images[0].shape) == (3, 96, 128) and type(images).__name__ == "DecodedSamples", str(tuple(images[0].shape)))
check("... with the variant in the infotext", p.extra_generation_params["H3 Variant"] == "MiniMax-H3-Image" and p.extra_generation_params["H3 Blank reference"] == "off")
plain = images[0]
p = request(pictures=[picture(), picture("blue", (64, 64))])
edited = generate(p)[0]
asked = p.sd_model.forge_objects.clip.asked
check("edit: the text encoder sees both pictures at a 1024 short edge", asked[0].sizes == [(1024, 1696), (1024, 1024)] and asked[0].label == "Picture %d: ", str(asked[0].sizes))
check("edit: the DiT gets both as references, never denoised", [c.refs for c in calls] == [[(64, 106), (64, 64)]] * 6, str(calls[0].refs))
check("edit: each picture goes through the VAE once", len(p.sd_model.forge_objects.vae.encoded) == 2)
p = request(pictures=[picture()], cfg_scale=2.0, steps=1)
generate(p)
check("edit with CFG above 1: the negative prompt sees the picture too", [len(a.sizes) for a in p.sd_model.forge_objects.clip.asked] == [1, 1] and len(p.sd_model.forge_objects.vae.encoded) == 1)
p = request(pictures=[picture(), picture("blue", (64, 64))])
edited = generate(p)[0]
check("edit: another picture than from text", not torch.equal(edited, plain) and p.extra_generation_params["H3 References"] == 2)
try:
    generate(request(pictures=[picture()] * 17))
    check("17 pictures are refused", False)
except Exception as e:  # noqa: BLE001
    check("17 pictures are refused", "up to 16" in str(e), str(e))
p = request(sampler_name=lcm.SAMPLER)
first = generate(p)[0]
check("H3-Image LCM runs, and a seed gives the same picture", torch.equal(first, generate(request(sampler_name=lcm.SAMPLER))[0]) and not torch.equal(first, plain))
p = request(scheduler=schedules.EIGHT_STEP, steps=8)
generate(p)
check("H3-Image 8-step ends at 0.42", calls[-1].sigma == 0.42 and len(calls) == 8, str(calls[-1].sigma))

section("the noise of an edit")


def start_noise(**fields):
    p = request(**fields)
    generate(p)
    return drawn[0]


from forge_h3.native import edit_noise  # noqa: E402

of_text, pictured = start_noise(), [picture()]
key = edit_noise.pictures_key([native_pipeline.picture(x) for x in pictured])
of_edit = start_noise(pictures=pictured)
check("an edit starts from its seed's noise, shuffled once by its pictures", not torch.equal(of_edit, of_text) and torch.allclose(of_edit, edit_noise.shuffle(of_text, key, (1, 24, 1, 6, 8)), atol=1e-6))
check("... the same for the same seed and picture, another for another picture", torch.equal(of_edit, start_noise(pictures=pictured)) and not torch.equal(of_edit, start_noise(pictures=[picture("blue")])))
check("the blank reference keeps the noise of the text", torch.equal(of_text, (generate(request(), (True, 0, 100)), drawn[0])[1]))
reforge.apply()
check("still once after a UI reload", torch.equal(of_edit, start_noise(pictures=pictured)))
import comfy.k_diffusion.sampling  # noqa: E402

shape, reforge._run["p"] = torch.zeros(1, 24, 1, 6, 8), request()
plain_draw = comfy.k_diffusion.sampling.default_noise_sampler(shape, seed=3)(1.0, 0.5)
reforge._run["still"] = reforge.Still("h3-image", (128, 96), (128, 96), key=key)
edit_draw = comfy.k_diffusion.sampling.default_noise_sampler(shape, seed=3)(1.0, 0.5)
reforge._run.update(still=None, p=None)
check("the LCM sampler's own noise is shuffled too, for an edit only", torch.equal(edit_draw, edit_noise.shuffle(plain_draw, key, (1, 24, 1, 6, 8))) and not torch.equal(edit_draw, plain_draw)
      and torch.equal(plain_draw, comfy.k_diffusion.sampling.default_noise_sampler(shape, seed=3)(1.0, 0.5)))

section("blank reference")
p = request()
generate(p, (True, 33, 100))
check("33-100%: from the third of six steps", [bool(c.refs) for c in calls] == [False, False, True, True, True, True], str([bool(c.refs) for c in calls]))
check("... a black picture of 1024", calls[-1].refs == [(64, 64)] and p.extra_generation_params["H3 Blank reference"] == "33-100%")
generate(request(), (True, 0, 50))
check("0-50%: the first three steps", [bool(c.refs) for c in calls] == [True] * 3 + [False] * 3, str([bool(c.refs) for c in calls]))
generate(request(), (True, 33, 67))
check("33-67%: the middle two", [bool(c.refs) for c in calls] == [False, False, True, True, False, False], str([bool(c.refs) for c in calls]))
generate(request(), (True, 0, 100))
check("0-100%: every step", all(c.refs for c in calls) and len(calls) == 6)
p = request(pictures=[picture()])
generate(p, (True, 0, 100))
check("an edit keeps its own picture", calls[0].refs == [(64, 106)] and "runs without it" in p.printed)

section("sizes")
options["small"] = integration.SMALL_SIZE_CANVAS
p = request(width=256, height=160, steps=1)
images = generate(p)
canvas = h3_image.canvas_size(256, 160)
check("below 4 MP: generated on the canvas", calls[0].size == (canvas[1] // 16, canvas[0] // 16) and canvas[0] * canvas[1] > 4_000_000, f"{canvas}")
check("... and shrunk to the size asked", tuple(images[0].shape) == (3, 160, 256) and (p.width, p.height) == (256, 160) and p.extra_generation_params["H3 Generation size"] == f"{canvas[0]}x{canvas[1]}")
options.pop("small")
options["scale"] = ("1/2", integration.Fraction(1, 2))
p = request()
check("Output scale 1/2", tuple(generate(p)[0].shape) == (3, 48, 64) and p.extra_generation_params["H3 Output scale"] == "1/2")
options.pop("scale")

section("stills of the video checkpoints")
p = request("MiniMaxH3", frames=1, steps=2)
check("from text as reForge does it", tuple(generate(p)[0].shape) == (3, 96, 128) and not calls[0].refs)
p = request("MiniMaxH3", frames=1, steps=2, pictures=[picture()])
generate(p)
asked = p.sd_model.forge_objects.clip.asked[0]
check("edit: the picture at the still's area", asked.sizes == [(96, 128)] and calls[0].refs == [(6, 8)] and asked.label == "<Picture %d>: ", f"{asked.sizes} {calls[0].refs}")
p = request("MiniMaxH3", frames=22, steps=1, recipes={"fl2va": None})
p.sd_model.forge_objects.vae.decode = lambda latent: torch.zeros(1, 22, 96, 128, 3)
generate(p)
check("a video keeps reForge's path", calls[0].size == (6, 8) and "H3 Variant" not in p.extra_generation_params)

section("video: guide, control, soundtrack and audio shift")


class VideoVae(ToyVae):
    """The same for a clip: 17n + 5 frames in 5n + 2 latents, as H3's."""

    def spacial_compression_encode(self):
        return 16

    def encode(self, pixels):
        self.encoded.append(tuple(pixels.shape[:3]))
        small = torch.nn.functional.avg_pool2d(pixels[..., :3].movedim(-1, 1).float(), 16).movedim(0, 1)[None]
        count = 1 if len(pixels) == 1 else (len(pixels) - 5) // 17 * 5 + 2
        small = torch.nn.functional.interpolate(small, size=(count, *small.shape[-2:]))
        return torch.cat([small, small.new_zeros(1, 21, *small.shape[2:])], 1)

    def decode(self, latent):
        frames = 1 if latent.shape[2] == 1 else (latent.shape[2] - 2) // 5 * 17 + 5
        return latent[:, :3, :1].sigmoid().repeat_interleave(frames, 2).repeat_interleave(16, -1).repeat_interleave(16, -2).movedim(1, -1)


class SoundVae:
    """800 samples per latent frame, in stereo."""
    audio_sample_rate = 32000
    first_stage_model = None

    def encode(self, waveform):
        self.samples = waveform.shape
        return torch.ones(1, 32, 2, waveform.shape[1] // 800) * 0.5

    def decode(self, latent):
        return torch.zeros(1, latent.shape[-1] * 800, 2)


def clip_request(frames=22, **fields):
    p = request("MiniMaxH3", frames=frames, steps=2, **fields)
    p.sd_model.forge_objects.vae, p.sd_model.forge_objects.audio_vae = VideoVae(), SoundVae()
    return p


def fields(audio_shift=3.0, soundtrack="Generated", guide_video=None, guide_sound=True, guide_audio=None, guide_frame=0, model="", video=None,
           preprocessor=control.NO_PREPROCESSOR, mask=None, source=None, strength=1.0, start=0.0, end=1.0, second="Off", strength2=0.3):
    """The script's arguments, in the order of reforge_ui.Panel.inputs."""
    return (False, 33, 100, audio_shift, soundtrack, guide_video, guide_sound, guide_audio, guide_frame, model, video, preprocessor, mask,
            source, strength, start, end, None, second, strength2, 0.0, 1.0)


def refused(p, args, text, name):
    try:
        generate(p, args)
        check(name, False)
    except Exception as e:  # noqa: BLE001
        check(name, text in str(e), str(e))


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    import modules_forge.supported_preprocessor  # noqa: F401 - the WebUI loads it with its ControlNet
    import numpy as np
    from comfy.ldm.minimax.controlnet import MiniMaxH3FunControl
    from safetensors.torch import save_file

    rng = np.random.default_rng(1)
    movie, voice = os.path.join(folder, "guide.mp4"), rng.uniform(-0.3, 0.3, (2, 64000)).astype(np.float32)
    media.export_video(rng.integers(0, 255, (48, 96, 128, 3), dtype=np.uint8), voice, movie)
    plain_clip = clip_request()
    plain_image = generate(plain_clip, fields())[0]
    check("panel at rest: reForge's own video", not calls[0].keyframes and not any(k.startswith("H3 ") for k in plain_clip.extra_generation_params)
          and torch.equal(plain_image, generate(clip_request())[0]), str(plain_clip.extra_generation_params))
    p = clip_request(first_frame=picture("green", (128, 96)))
    generate(p, fields(guide_video=movie, guide_frame=-17))
    frames = calls[0].keyframes
    check("a guide joins the first frame, at its own frame", [k["resolved_frame_index"] for k in frames] == [0, 5] and p.extra_generation_params["H3 Guide frame"] == 5, str([k["resolved_frame_index"] for k in frames]))
    check("... with the frames that fit on the 17n + 5 grid", tuple(frames[1]["latent"].shape) == (1, 24, 2, 6, 8), str(tuple(frames[1]["latent"].shape)))
    check("... and the sound that is left after it", tuple(frames[1]["audio_latent"].shape) == (1, 32, 2, 28), str(tuple(frames[1]["audio_latent"].shape)))
    check("... encoded once for all the steps", p.sd_model.forge_objects.vae.encoded.count((5, 96, 128)) == 1 and len(calls) == 2, str(p.sd_model.forge_objects.vae.encoded))
    p = clip_request()
    generate(p, fields(guide_audio=movie, soundtrack="Guide", guide_frame=12))
    check("a guide of sound alone", len(calls[0].keyframes) == 1 and "latent" not in calls[0].keyframes[0])
    sound = p.native_audio[0]
    check("Soundtrack: the guide's own sound from its frame on", sound.shape == (2, 29334) and float(sound[:, :16000].abs().max()) == 0.0 and float(sound[:, 16000:].abs().mean()) > 0.05
          and p.native_sample_rate == 32000 and p.extra_generation_params["H3 Soundtrack"] == "Guide", str(tuple(sound.shape)))
    with open(movie, "rb") as file:
        p = clip_request(reference_videos=[file.read()], variant="ref2va")
    generate(p, fields(soundtrack="Reference video 1"))
    check("Soundtrack: a reference video the Video tab holds as bytes", float(p.native_audio[0].abs().mean()) > 0.05 and calls[0].keyframes == [])
    refused(clip_request(), fields(guide_video=movie, guide_frame=22), "outside the clip's 22 frames", "a guide past the end is refused")
    refused(clip_request(), fields(soundtrack="Control video"), "needs a control video", "a soundtrack without its source is refused")

    p = clip_request()
    generate(p, fields(audio_shift=6.0))
    video_shift = calls[0].options.get("minimax_h3_sigma_shift_video")
    check("Audio shift alone changes the audio stream's shift", calls[0].options["minimax_h3_sigma_shift_audio"] == 6.0 and video_shift == UNETS["MiniMaxH3"].get_model_object("model_sampling").shift
          and p.extra_generation_params["H3 Audio shift"] == 6.0, str(video_shift))
    p = clip_request(shift=5.0)
    generate(p, fields(audio_shift=6.0))
    check("... next to reForge's Shift", (calls[0].options["minimax_h3_sigma_shift_video"], calls[0].options["minimax_h3_sigma_shift_audio"]) == (5.0, 6.0) and p.extra_generation_params["Shift"] == 5.0)

    torch.manual_seed(8)
    net = MiniMaxH3FunControl(injection_layers=(0, 1), hidden_size=64, num_attention_heads=2, attention_head_dim=32, ffn_hidden_size=64,
                              time_embed_dim=8, use_adaln_curves=True, operations=comfy.ops.manual_cast, dtype=torch.float32)
    path = os.path.join(folder, "fun_toy.safetensors")
    save_file({k: torch.randn(v.shape) * 0.05 for k, v in net.state_dict().items()}, path,
              metadata={"control_blocks_places": "[0, 1]", "minimax_h3_fun_controlnet": "adaln_basis"})
    integration.control_folders = lambda: [folder]
    check("the Fun ControlNet is found by its contents", list(integration.control_models()) == ["fun_toy.safetensors"])
    p = clip_request()
    controlled = generate(p, fields(model="fun_toy.safetensors", video=movie, preprocessor="Canny edges", strength=0.8))[0]
    check("a control video moves the result", not torch.equal(controlled, plain_image) and p.sd_model.forge_objects.vae.encoded == [(22, 96, 128)], str(p.sd_model.forge_objects.vae.encoded))
    check("... with its settings in the infotext", {k: v for k, v in p.extra_generation_params.items() if k.startswith("H3 ")} == {
        "H3 Control model": "fun_toy", "H3 Control strength": 0.8, "H3 Control preprocessor": "canny"}, str(p.extra_generation_params))
    check("a range the sampling never reaches leaves it", torch.equal(plain_image, generate(clip_request(), fields(model="fun_toy.safetensors", video=movie, start=0.998, end=0.999))[0]))
    p = clip_request()
    both = generate(p, fields(model="fun_toy.safetensors", video=movie, preprocessor="Canny edges", strength=0.8, second="Gray"))[0]
    check("a second control adds to the first", not torch.equal(both, controlled) and len(p.sd_model.forge_objects.vae.encoded) == 2 and p.extra_generation_params["H3 Control 2 preprocessor"] == "gray")
    Image.new("L", (64, 48), 255).crop((0, 0, 32, 48)).save(os.path.join(folder, "mask.png"))
    p = clip_request()
    masked = generate(p, fields(model="fun_toy.safetensors", mask=os.path.join(folder, "mask.png"), source=movie))[0]
    check("a mask redraws a source video", not torch.equal(masked, plain_image) and p.extra_generation_params["H3 Control inpainting"] is True)
    refused(clip_request(), fields(video=movie), "Select a Fun ControlNet model", "a control video without a model is refused")
    p = clip_request()
    generate(p, fields(model="fun_toy.safetensors", video=movie, preprocessor="Canny edges"))
    saved = os.path.join(folder, "00001-11.png")
    original_media, native_pipeline.media.__closure__[0].cell_contents = native_pipeline.media.__closure__[0].cell_contents, lambda *args: ["result"]
    native_pipeline.media(p, 0, "", saved)
    native_pipeline.media.__closure__[0].cell_contents = original_media
    check("the edges are saved next to the result", os.path.isfile(os.path.join(folder, "00001-11-control.mp4")))
    p = clip_request(frames=1)
    generate(p, fields(guide_video=movie))
    check("a still says that the guide is for video", "for video" in p.printed and not calls[0].keyframes)
    check("nothing is left for the next generation", reforge_video._run["clip"] is None and reforge._panel == {"blank": None, "video": None})
    reforge_video._control.update(path=None, patch=None)

section("P-H3-Image")
stage = PH3ImageVAE.__new__(PH3ImageVAE)
torch.nn.Module.__init__(stage)
native_pipeline_padding = __import__("modules.sd_vae", fromlist=["x"])
native_pipeline_padding.apply_vae_reflective_padding = lambda vae: None
p = request("MiniMaxH3", stage=stage, frames=124, steps=8, pictures=[picture("green", (1500, 1000))], prompt="add a hat")
images = generate(p)
asked = p.sd_model.forge_objects.clip.asked[0]
check("one frame whatever Frames says", p.frames == 1 and tuple(images[0].shape) == (3, 96, 128))
check("its own sigma grid", [c.sigma for c in calls] == [round(s, 4) for s in ph3.SIGMAS[:-1]], str([c.sigma for c in calls]))
check("both flow shifts at 1", calls[0].options["minimax_h3_sigma_shift_video"] == calls[0].options["minimax_h3_sigma_shift_audio"] == 1.0)
check("a short instruction edits <Picture 1>", asked.text == "Edit <Picture 1>. add a hat" and asked.sizes == [(832, 1216)], f"{asked.text} {asked.sizes}")
check("the VAE takes the picture at the still's area, once", p.sd_model.forge_objects.vae.encoded == [(96, 128)], str(p.sd_model.forge_objects.vae.encoded))
check("in the infotext", p.extra_generation_params["H3 Variant"] == "P-H3-Image" and p.extra_generation_params["H3 Sigmas"] == "P-H3-Image grid")
p = request("MiniMaxH3", stage=stage, steps=4)
generate(p)
check("4 steps read the same curve", [c.sigma for c in calls] == [round(float(s), 4) for s in ph3.sigmas(4)[:-1]])

section("the real tokenizers")
encoded = MiniMaxH3Tokenizer().tokenize_with_weights("a fox", images=[torch.zeros(1, 64, 64, 3)], picture_label=h3_image.PICTURE_LABEL.replace("{}", "%d"))
check("MiniMax-H3-Image's label as the extension writes it", len(encoded["qwen3vl_32b"][0]) > 5)
check("P-H3-Image's tokenizer", len(PH3ImageTokenizer().tokenize_with_weights(ph3.edit_prompt("add a hat"))["qwen3vl_4b"][0]) > 5)

section("LoRAs")
unet = UNETS["MiniMaxH3Image"].clone()
keys = comfy.lora.model_lora_keys_unet(unet.model, {})
dit = unet.model.diffusion_model
check("diffusers names on H3's fused layers", keys["transformer.transformer_blocks.1.attn.to_k"] == ("diffusion_model.blocks.1.attn.qkv_proj.weight", (0, 64, 64))
      and "transformer.token_refiner.refiner_blocks.0.ff.net.0.proj" in keys)
check("ComfyUI's own names are kept", keys["blocks.0.mlp.fc2"] == "diffusion_model.blocks.0.mlp.fc2.weight")


def rank1(name, out, into):
    torch.manual_seed(len(name))
    return {f"{name}.lora_A.weight": torch.randn(1, into), f"{name}.lora_B.weight": torch.randn(out, 1) * 0.05}


base = "transformer.transformer_blocks.0."
lora = {**rank1(base + "attn.to_k", 64, 64), **rank1(base + "ff.net.0.proj", 128, 64)}
patches = comfy.lora.load_lora(dict(lora), keys)
unet.add_patches(patches, 0.8, filename="D:/lora/minimax_h3_pdmd_2nfe_bf16.safetensors")
weight = dit.blocks[0].attn.qkv_proj.weight.detach().clone()
fc1 = dit.blocks[0].mlp.fc1.weight.detach().clone()
merged = comfy.lora.calculate_weight(unet.patches["diffusion_model.blocks.0.attn.qkv_proj.weight"], weight.clone(), "qkv")
update = 0.8 * lora[base + "attn.to_k.lora_B.weight"] @ lora[base + "attn.to_k.lora_A.weight"]
check("to_k lands on the middle third", torch.allclose(merged[64:128], weight[64:128] + update, atol=1e-5) and torch.equal(merged[:64], weight[:64]) and torch.equal(merged[128:], weight[128:]))
merged = comfy.lora.calculate_weight(unet.patches["diffusion_model.blocks.0.mlp.fc1.weight"], fc1.clone(), "fc1")
update = 0.8 * lora[base + "ff.net.0.proj.lora_B.weight"] @ lora[base + "ff.net.0.proj.lora_A.weight"]
check("the SwiGLU halves trade places", torch.allclose(merged, fc1 + torch.cat([update[64:], update[:64]]), atol=1e-5))
check("pDMD is told by its file", abs(reforge.pdmd_strength(unet) - 0.8) < 1e-6 and reforge.pdmd_strength(UNETS["MiniMaxH3Image"]) == 0.0)
for steps in (2, 4, 6):
    p = request(steps=steps)
    p.sd_model.forge_objects.unet = unet.clone()
    generate(p)
    wanted = pdmd.sigmas(steps)[:-1] if steps != 6 else GRID[:-1]
    check(f"pDMD, {steps} steps: {'the LoRA' if steps != 6 else 'the model'}'s schedule", close(wanted), p.extra_generation_params["H3 pDMD"])
check("the DiT's output layer is put back", "forward" not in dit.final_layer.__dict__)

# Lakonik's pi-H3 adapter on the video model: its whole tensors as set weights, its schedule and its shifts
video_unet = UNETS["MiniMaxH3"].clone()
vdit, adapter = video_unet.model.diffusion_model, {}
for i, block in enumerate(vdit.blocks):
    adapter[f"transformer_blocks.{i}.adaln_proj.linear.weight"] = block.adaln_proj.linear.weight.detach() * 1.01
final = vdit.final_layer
for name, tensor in (("norm_out.linear.weight", final.adaln_proj.linear.weight), ("norm_out.linear.bias", final.adaln_proj.linear.bias),
                     ("norm_out.norm.weight", final.norm.weight), ("proj_out.weight", final.video_out.weight),
                     ("proj_out.bias", final.video_out.bias), ("audio_proj_out.weight", final.audio_out.weight),
                     ("audio_proj_out.bias", final.audio_out.bias)):
    adapter[name] = tensor.detach() * 1.01
adapter.update(rank1("transformer_blocks.0.attn.to_out.0", vdit.blocks[0].attn.out_proj.weight.shape[0], vdit.blocks[0].attn.out_proj.weight.shape[1]))
video_keys = comfy.lora.model_lora_keys_unet(video_unet.model, {})
patches = comfy.lora.load_lora(dict(adapter), video_keys)
sets = [k for k, v in patches.items() if isinstance(v, tuple) and v[0] == "set"]
check("pi-H3: its whole tensors become set weights", len(sets) == len(vdit.blocks) + 7 and "diffusion_model.blocks.0.attn.out_proj.weight" in patches, str(len(sets)))
video_unet.add_patches(patches, 1.0)
check("... found among the patches", pi_h3.strength(video_unet) == 1.0 and pi_h3.strength(UNETS["MiniMaxH3"]) == 0.0)
p = clip_request()
p.steps, p.sd_model.forge_objects.unet = 4, video_unet
generate(p, fields())
check("pi-H3, 4 steps: its own schedule", close(pi_h3.sigmas(4)[:-1]), str([c.sigma for c in calls]))
check("... on shifts 12 / 3", (calls[0].options["minimax_h3_sigma_shift_video"], calls[0].options["minimax_h3_sigma_shift_audio"]) == (12.0, 3.0)
      and p.extra_generation_params[pi_h3.INFOTEXT] == "flow shift 12 / 3", str(calls[0].options))
misfit = {"diffusion_model.blocks.0.adaln_proj.linear.weight": ("set", (torch.zeros(3, 3),))}
before = dict(UNETS["MiniMaxH3"].clone().patches)
refusing = UNETS["MiniMaxH3"].clone()
with contextlib.redirect_stdout(io.StringIO()):
    refusing.add_patches(misfit, 1.0)
check("a pi-H3 weight of another shape adds nothing", refusing.patches == before)
p = clip_request()
generate(p, fields())
check("without it, reForge's own schedule again", not reforge._run["pi_h3"] and pi_h3.INFOTEXT not in p.extra_generation_params)
# a step over whole intervals weighs the heads as ComfyUI does
x, t_emb = torch.randn(20, 64), torch.randn(1, SIZES["time_embed_dim"])
sigmas = torch.tensor([GRID[0], GRID[2], GRID[5], 0.0])
with torch.no_grad():
    ours = reforge.overlapped_heads(dit.final_layer, x, t_emb, (4, 20, 0), None, GRID[2], sigmas, (GRID,))[0]
    theirs = dit.final_layer(x, t_emb, (4, 20, 0), None, GRID[2], sigmas, (GRID,))[0]
check("overlapped heads match ComfyUI's on whole intervals", torch.allclose(ours, theirs, atol=1e-5), f"{float((ours - theirs).abs().max()):.1e}")

section("the latent upscaler and the Steppe decoder, from files")
from safetensors.torch import save_file  # noqa: E402

from forge_h3.native import latent_upscaler, steppe  # noqa: E402

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    torch.manual_seed(5)
    ours = latent_upscaler.LatentUpscaler3D(channels=32, blocks=2).eval()
    path = os.path.join(folder, "upscaler.safetensors")
    save_file(ours.state_dict(), path)
    latent = torch.randn(1, 24, 1, 6, 8)
    theirs = reforge.upscaled_latent(latent, 12, 16, path)
    check("ComfyUI's upscaler gives the extension's latent", theirs.shape == (1, 24, 1, 12, 16) and torch.allclose(
        theirs, latent_upscaler.upscale(ours, latent, 12, 16), atol=2e-2), f"{float((theirs - latent_upscaler.upscale(ours, latent, 12, 16)).abs().max()):.1e}")
    translator = steppe.SteppeTranslator(steppe.TranslatorConfig(width=64, depth=2, head_dim=32, mlp_hidden=64, condition_dim=32,
                                                                 source_encoder_width=32, source_encoder_blocks=1))
    save_file({k: torch.randn_like(v) * 0.02 if v.is_floating_point() else v for k, v in translator.state_dict().items()}, os.path.join(folder, "steppe.safetensors"))
    shapes = fixture("steppe_headers")["flux2-vae"]
    save_file({k: torch.randn(v[1]) * 0.02 if v[0].startswith(("F", "BF")) else torch.zeros(v[1], dtype=torch.int64) for k, v in shapes.items()
               if isinstance(v, list)}, os.path.join(folder, "flux2.safetensors"))
    reforge.vae_files = lambda: {name: os.path.join(folder, name) for name in ("steppe.safetensors", "flux2.safetensors")}
    options.update({reforge.STEPPE_SETTING: "steppe.safetensors", reforge.FLUX2_SETTING: "flux2.safetensors"})
    p = request(steps=1)
    images = generate(p)
    check("a still decodes through the translator and the FLUX.2 VAE", tuple(images[0].shape) == (3, 96, 128) and not hasattr(p.sd_model.forge_objects.vae, "decoded")
          and p.extra_generation_params["H3 Decoder"] == "Steppe, flux2", str(tuple(images[0].shape)))
    options[reforge.FLUX2_SETTING] = "None"
    try:
        generate(request(steps=1))
        check("one decoder file alone says what is missing", False)
    except Exception as e:  # noqa: BLE001
        check("one decoder file alone says what is missing", "needs both files" in str(e))
    options.clear()
    reforge._steppe.update(files=None, patcher=None, vae=None)
    reforge._upscaler.update(path=None, patcher=None)

section("Regenerate 2K Detail")
with tempfile.TemporaryDirectory() as folder:
    detail.upscaler_path = lambda: os.path.join(folder, "upscaler")
    found = [None]
    detail.find_lora = lambda folders: found[0]
    reforge.detail_unet = lambda unet, path: unet
    seen = []

    def enlarge(video, height, width, path):
        seen.append((tuple(video.shape), height, width))
        return torch.nn.functional.interpolate(video, size=(1, height, width))

    reforge.upscaled_latent = enlarge
    hires = dict(enable_hr=True, hr_scale=2.0, hr_resize_x=0, hr_resize_y=0, hr_upscaler="Latent", hr_second_pass_steps=0, denoising_strength=0.7,
                 hr_cfg=0, hr_upscale_to_x=256, hr_upscale_to_y=192, truncate_x=0, truncate_y=0, hr_sampler_name=None, hr_scheduler=None, hr_prompts=None,
                 hr_negative_prompts=None, latent_scale_mode=shared.latent_upscale_modes["Latent"], hr_checkpoint_info=None, hr_checkpoint_name=None)
    shared.state.nextjob = lambda: None
    p = request(steps=2, **hires)
    generate(p)
    check("without its LoRA reForge's own Hires. fix runs", not seen and "open_h3_regenerate_2k_lora" in p.printed and len(calls) > 2, str([c.sigma for c in calls]))
    found[0] = "lora.safetensors"
    p = request(steps=2, **hires)
    images = generate(p)
    sigmas = [c.sigma for c in calls]
    check("MiniMax-H3-Image: the detail sigmas after the first pass", sigmas[2:] == [round(s, 4) for s in detail.PHASE_2_SIGMAS], str(sigmas))
    check("... twice the size", seen == [((1, 24, 1, 6, 8), 12, 16)] and calls[-1].size == (12, 16) and tuple(images[0].shape) == (3, 192, 256), str(seen))
    check("... in the infotext", detail.INFOTEXT in p.extra_generation_params and p.hr_sampler_name == "Euler")
    seen.clear()
    p = request("MiniMaxH3", stage=stage, steps=8, pictures=[picture()], **hires)
    images = generate(p)
    check("P-H3-Image: both latent streams reach the detail pass", tuple(images[0].shape) == (3, 192, 256) and [c.sigma for c in calls][8:] == [round(s, 4) for s in detail.PHASE_2_SIGMAS])
    check("... with the picture at the size of each pass", (calls[0].refs, calls[-1].refs) == ([(6, 8)], [(8, 12)]), f"{calls[0].refs} {calls[-1].refs}")
    found[0] = None
    try:
        generate(request("MiniMaxH3", stage=stage, steps=8, **hires))
        check("P-H3-Image without the LoRA says what to do", False)
    except Exception as e:  # noqa: BLE001
        check("P-H3-Image without the LoRA says what to do", "open_h3_regenerate_2k_lora" in str(e))
converted, key_map = detail.convert_lora({**rank1(base + "attn.to_q", 64, 64), **rank1(base + "ff.net.0.proj", 128, 64)})
check("ComfyUI loads the converted Regenerate 2K LoRA", set(comfy.lora.load_lora(converted, key_map)) == set(key_map.values()) and len(key_map) == 3)

section("snapback")
torch.manual_seed(3)
scene = torch.nn.functional.interpolate(torch.rand(1, 3, 20, 28), size=(320, 448), mode="bicubic").clamp(0, 1)[0]
edit = scene.clone()
edit[:, 100:200, 150:260] = torch.tensor([0.9, 0.1, 0.1])[:, None, None]
zoomed = torch.nn.functional.interpolate(edit[None], scale_factor=1.008, mode="bicubic", recompute_scale_factor=True)[0]
top, left = (zoomed.shape[-2] - 320) // 2, (zoomed.shape[-1] - 448) // 2
zoomed = zoomed[:, top:top + 320, left:left + 448].clamp(0, 1)
restored = reforge.snapback(zoomed, scene.movedim(0, -1)[None])
far = torch.ones(320, 448, dtype=torch.bool)
far[10:310, 60:350] = False
check("the parts the edit did not change come back", restored is not None and float((restored - scene)[:, far].abs().mean()) < 0.005 < float((zoomed - scene)[:, far].abs().mean()),
      f"{float((zoomed - scene)[:, far].abs().mean()):.4f} -> {float((restored - scene)[:, far].abs().mean()):.4f}")
check("the edit itself stays", float((restored - edit)[:, 120:180, 170:240].abs().mean()) < 0.03, f"{float((restored - edit)[:, 120:180, 170:240].abs().mean()):.4f}")
check("other proportions are left alone", reforge.snapback(zoomed, torch.rand(1, 300, 300, 3)) is None)
options[reforge.SNAPBACK_SETTING] = True
p = request(pictures=[picture("green", (128, 96))])
generate(p)
check("off line edits say so", "Snapback left this edit" in p.printed or p.extra_generation_params.get(reforge.SNAPBACK_INFOTEXT))
options.clear()

section("files")
headers = {}
for name in ("ph3_headers", "h3_headers", "h3image_headers", "steppe_headers"):
    headers.update(fixture(name))


def header_file(folder, name):
    path = os.path.join(folder, f"{name}.safetensors")
    raw = json.dumps({key: {"dtype": value[0], "shape": value[1], "data_offsets": [0, 0]} if isinstance(value, list) else value
                      for key, value in headers[name].items()}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
    return path


with tempfile.TemporaryDirectory() as folder:
    te = {name: types.SimpleNamespace(label=f"TE: {name}", model_name=name, te_info=types.SimpleNamespace(filename=header_file(folder, name)))
          for name in ("p-h3-image_text_encoder_bf16", "qwen3vl_32b_minimax_h3_int8_convrot")}
    vaes = {name: header_file(folder, name) for name in ("p-h3-image_vae_bf16", "minimax_h3_video_vae_fp16", "minimax_h3_audio_vae_fp32",
                                                         "steppe_h3_to_flux_2_200M_1step", "flux2-vae")}
    from modules import sd_text_encoder

    saved = sd_text_encoder.text_encoder_options
    sd_text_encoder.text_encoder_options = list(te.values())
    reforge.vae_files = lambda: {os.path.basename(path): path for path in vaes.values()}
    info = types.SimpleNamespace(filename=os.path.join(folder, "p-h3-image_bf16.safetensors"), model_name="p-h3-image_bf16")
    h3 = family["MiniMaxH3"]
    check("a P-H3-Image checkpoint finds its own text encoder", role_loader.automatic_text_encoder_option(h3, info) is te["p-h3-image_text_encoder_bf16"])
    check("... its own VAE, and no audio VAE", role_loader.vae_file(h3, "vae", info) == vaes["p-h3-image_vae_bf16"] and role_loader.vae_file(h3, "audio_vae", info) is None and role_loader.load_vae(None) is None)
    options["sd_text_encoder"] = "TE: p-h3-image_text_encoder_bf16"
    video = types.SimpleNamespace(filename=os.path.join(folder, "minimax_h3_fl2va.safetensors"), model_name="minimax_h3_fl2va")
    check("P-H3-Image's text encoder, when chosen, stays in front of H3", role_loader.text_encoder_option(h3, video) is te["p-h3-image_text_encoder_bf16"])
    check("the decoder lists", reforge.decoder_choices("steppe") == ["None", "steppe_h3_to_flux_2_200M_1step.safetensors"] and reforge.decoder_choices("flux2_vae") == ["None", "flux2-vae.safetensors"], str(reforge.decoder_choices("flux2_vae")))
    options.clear()
    sd_text_encoder.text_encoder_options = saved

section("Wan2GP's files")
from modules_forge import model_index  # noqa: E402

from forge_h3.native import quanto  # noqa: E402

wan2gp = {**fixture("wan2gp_dit_headers"), **fixture("wan2gp_vae_headers"), **fixture("h3image_headers")}
headers.update(wan2gp)
with tempfile.TemporaryDirectory() as folder:
    def entry(name):
        return model_index.scan(header_file(folder, name))

    for name in ("MiniMax-H3-Image-pruned_rank8_bf16", "MiniMax-H3-Image-pruned_rank8_int8_convrot", "MiniMax-H3-Image_int8_convrot"):
        check(f"{name} is MiniMax-H3-Image", entry(name).get("cls") == "MiniMaxH3Image" and role_loader.rejection(header_file(folder, name)) is None, str(entry(name)))
    for name in ("MiniMax-H3-FL2VA-pruned_rank8_bf16", "Viggle-Animate-pruned_rank8_int8_convrot", "minimax_h3_fl2va_pruned_bf16"):
        check(f"{name} is MiniMax H3", entry(name).get("cls") == "MiniMaxH3")
    headers["te"] = {"language_model.layers.49.self_attn.q_proj.weight._data": ["I8", [8, 16]], "language_model.layers.49.self_attn.q_proj.weight._scale": ["BF16", [8, 1]],
                     "visual.deepstack_merger_list.0.norm.weight": ["BF16", [16]], "__metadata__": {"quantization_format": "quanto"}}
    check("the quanto text encoder is H3's 32B", entry("te").get("te_model") == "QWEN3VL_32B", str(entry("te")))
    headers["other"] = {"language_model.layers.1.self_attn.q_proj.weight._data": ["I8", [8, 16]]}
    check("another quanto file is left alone", entry("other")["role"] == "unknown")
    # what reForge remembered of a file before the extension was there
    path = header_file(folder, "MiniMax-H3-Image-pruned_rank8_bf16")
    remembered = reforge_files.index(lambda: {path: {"role": "unknown", "format": "safetensors", "size": 1, "mtime": 1, "file": path}})()
    check("a file reForge remembers as unknown is looked at again", remembered[path].get("cls") == "MiniMaxH3Image")

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    import comfy.utils
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    from forge_h3.native import vae

    def interleaved(sd):
        """Comfy-Org's grouped rows head by head, as Wan2GP's bf16 files store them."""
        out = dict(sd)
        for key in out:
            if key.endswith("attn.qkv_proj.weight"):
                out[key] = sd[key].reshape(3, 2, 32, 64).transpose(0, 1).reshape(192, 64).contiguous()
        return out

    dit = {k: v.detach().clone() for k, v in UNETS["MiniMaxH3"].model.diffusion_model.state_dict().items()}
    path = os.path.join(folder, "dit.safetensors")
    save_file(interleaved(dit), path, metadata={"repo_id": "MiniMaxAI/MiniMax-H3"})
    loaded, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    check("bf16 diffusion model: the attention rows as Comfy-Org's", loaded.keys() == dit.keys() and all(torch.equal(loaded[k], dit[k]) for k in dit))
    check("... also where the metadata is not asked for", torch.equal(comfy.utils.load_torch_file(path)["blocks.0.attn.qkv_proj.weight"], dit["blocks.0.attn.qkv_proj.weight"]))
    save_file(dit, path)
    check("Comfy-Org's own file is not touched", all(torch.equal(v, dit[k]) for k, v in comfy.utils.load_torch_file(path).items()))

    image = {k: v.detach().clone() for k, v in UNETS["MiniMaxH3Image"].model.diffusion_model.state_dict().items()}
    stacked = interleaved(image)
    for part in ("weight", "bias"):
        rows = stacked.pop(f"final_layer.video_out.{part}").unflatten(0, (6, -1))
        stacked[f"pdd_heads.video_out.{part}"] = torch.cat([rows[:1], rows[1:] + rows[:1]])
    path = os.path.join(folder, "image.safetensors")
    save_file(stacked, path, metadata={"repo_id": "MiniMaxAI/MiniMax-H3-Image", "step_heads": "6"})
    loaded, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    check("MiniMax-H3-Image: the six heads stacked", loaded.keys() == image.keys() and all(torch.allclose(loaded[k].float(), image[k].float(), atol=1e-6) for k in image))
    import comfy.model_detection

    config = comfy.model_detection.model_config_from_unet(loaded, "", metadata=metadata)
    check("... and ComfyUI's grid from the model's own", type(config).__name__ == "MiniMaxH3Image" and config.unet_config["pdd_sigmas"] == GRID and config.unet_config["pdd_steps"] == 6)

    torch.manual_seed(2)
    weight = torch.randn(64, 64)
    scale = weight.abs().amax(1, keepdim=True) / 127
    layer = "language_model.layers.49.self_attn.q_proj"
    path = os.path.join(folder, "te.safetensors")
    save_file({f"{layer}.weight._data": (weight / scale).round().to(torch.int8), f"{layer}.weight._scale": scale, f"{layer}.input_scale": torch.ones(()),
               f"{layer}.output_scale": torch.ones(()), "visual.deepstack_merger_list.0.norm.weight": torch.ones(16)}, path, metadata={"quantization_format": "quanto"})
    loaded, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    layer = "model.layers.49.self_attn.q_proj"
    quant = comfy.utils.detect_layer_quantization(loaded, "")
    linear = comfy.ops.mixed_precision_ops(quant, torch.float32).Linear(64, 64, bias=False, device="cpu", dtype=torch.float32)
    linear.load_state_dict({k.removeprefix(f"{layer}."): v for k, v in loaded.items() if k.startswith(layer)}, strict=False)
    x = torch.randn(3, 64)
    with torch.no_grad():
        given = linear(x)
    wanted = torch.nn.functional.linear(x, quanto.dequantize((weight / scale).round().to(torch.int8), scale, torch.float32))
    check("the quanto text encoder's layers compute what quanto does", float((given - wanted).norm() / wanted.norm()) < 0.02, f"{float((given - wanted).norm() / wanted.norm()):.1%} off, ComfyUI also rounds the input to int8")

    def saved_vae(name, sd, metadata=None):
        path = os.path.join(folder, name)
        save_file({k: v.contiguous().clone() for k, v in sd.items()}, path, metadata=metadata)
        return comfy.utils.load_torch_file(path, return_metadata=True)

    rows = torch.arange(384 * 4.0).reshape(384, 4)
    split = {"decoder.transformer_blocks.0.scale1": torch.ones(4), "decoder.transformer_blocks.0.attn.to_qkv.weight": rows.reshape(2, 3, 64, 4).transpose(0, 1).reshape(384, 4)}
    loaded, metadata = saved_vae("split.safetensors", split, {"qkv_layout": "grouped"})
    check("a qkv_split VAE: the decoder's rows head by head again", torch.equal(loaded["decoder.transformer_blocks.0.attn.to_qkv.weight"], rows) and "qkv_layout" not in metadata)
    published = fixture("wan2gp_vae_headers")["minimax_h3_sol_vae_int8_convrot"]
    with torch.device("meta"):
        model = MiniMaxH3VideoVAE(operations=comfy.ops.disable_weight_init, num_layers=24, noncausal_decoder=True, encoder=True, decoder=True,
                                  encoder_kept_blocks={(int(k.split(".")[2]), int(k.split(".")[4])) for k in published if k.startswith("encoder.down.") and k.endswith(".conv1.weight")})
    sol = {k: torch.empty(v[1], device="meta") for k, v in published.items() if k != "__metadata__"}
    names = reforge_files.convert(sol, published.get("__metadata__"), "sol")[0]
    check("Sol-H3-VAE under ComfyUI's names", {k: tuple(v.shape) for k, v in names.items() if not k.endswith(vae.QUANT_SUFFIXES)} == {k: tuple(v.shape) for k, v in model.state_dict().items()})

section("other models")
p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=types.SimpleNamespace(name="Krea2")))
check("not H3: nothing of the extension runs", reforge.variant_of(p) is None and reforge.family_of(p) is None)

print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)  # ComfyUI's patchers complain when the interpreter takes their modules away first
