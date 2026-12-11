# Installation and troubleshooting

Version 0.8.0. MiniMax H3 runs on Forge Neo's own loader, samplers and memory management; the only Python package the extension may install is `imageio-ffmpeg`, when the machine has no FFmpeg. See the [README](../README.md) for the short version, [Performance and Memory](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Performance-and-Memory) for the measured times and the [wiki](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki) for the detailed guides.

## Requirements

- **Forge Neo**, `neo` branch. Tested with revision `97b26fb` (2 October 2026, reported as `neo-2.29.2`), Python 3.13, Torch 2.13 with CUDA 13.0 and comfy-kitchen 0.2.36 with its CUDA backend.
- **FFmpeg** for the MP4 export. If none is on the `PATH`, the extension installs `imageio-ffmpeg` into Forge's Python environment when Forge starts (about 30 MB, internet needed once). To use your own, keep it on the `PATH` or set the full path of the executable in **Settings → MiniMax H3**. Forge started with `--skip-install` installs nothing.
- **Disk:** about 50 GiB for the four required files.
- **System RAM:** Forge loads the checkpoint, text encoder and VAEs together, about 50 GiB with the tested files. The A40 test machine had about 50 GB; 15-second clips peaked at 46.3 GiB. Changing the text encoder on a loaded model exceeded it.
- **GPU:** tested on an NVIDIA A40 (48 GB) and an RTX 4090 (24 GB). On the 4090 every tested set ran 10-second clips without Never OOM; with Kijai's W4A8 checkpoint and Merserk's INT4 text encoder Forge's RSS peaked at 35 GB. A 16 GB card with 32 GB of RAM works with the smaller files; we have not tested cards under 16 GB.

## Install

1. In Forge Neo, open **Extensions → Install from URL**.
2. Paste `https://github.com/eduardoabreu81/minimax-h3-forge-neo`, click **Install** and restart the WebUI.
3. Check the console at startup:
   - `[MiniMax H3] native backend enabled (torch ...)`: ready.
   - `[MiniMax H3] This Forge Neo is too old for the extension...`: the extension changed nothing and stays disabled. Update Forge Neo (`git pull` on the `neo` branch) and restart. The lines below the message list what is missing.

### Upgrading from 0.1.2

Version 0.1.2 installed a DiffSynth runtime into Forge's environment and needed a processor folder in `models/H3/processor`. Neither is used anymore: the tokenizer ships with the extension. The extension does not uninstall those packages; they do not affect it.

The original MiniMax VAEs used with 0.1.2 still work, so there is no need to download the Comfy-Org VAEs if you have them.

## Model files

### Tested set

| Part | File | Size | Folder |
| --- | --- | ---: | --- |
| H3 checkpoint | [minimax_h3_fl2va_pruned_int8_convrot](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/e5eb578a89295337b8ff433a035929ce0279e0b6/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | 19.5 GiB | `models/Stable-diffusion` |
| Text encoder | [qwen3vl_32b_minimax_h3_int8_convrot](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/e5eb578a89295337b8ff433a035929ce0279e0b6/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) | 25.3 GiB | `models/text_encoder` |
| Video VAE | [minimax_h3_video_vae_fp16](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/e5eb578a89295337b8ff433a035929ce0279e0b6/vae/minimax_h3_video_vae_fp16.safetensors) | 4.9 GiB | `models/VAE` |
| Audio VAE | [minimax_h3_audio_vae_fp32](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/e5eb578a89295337b8ff433a035929ce0279e0b6/vae/minimax_h3_audio_vae_fp32.safetensors) | 0.6 GiB | `models/VAE` |
| Turbo LoRA (optional) | [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/e5eb578a89295337b8ff433a035929ce0279e0b6/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors) | 1.8 GiB | `models/Lora` |

Links point to the Comfy-Org revision `e5eb578`. The text encoder includes the vision weights that first and last frame use.

### Also checked

| File | Result |
| --- | --- |
| Original MiniMax FL2VA [video VAE](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/42ed227ee7df40d41602854ae760620d6eb651fe/FL2VA/video_vae/source/model.safetensors) and [audio VAE](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/42ed227ee7df40d41602854ae760620d6eb651fe/FL2VA/audio_vae/model.safetensors) | Work, identical output to the Comfy-Org VAEs. Both are named `model.safetensors` at the source: give them distinct names. |
| `minimax_h3_fl2va_pruned_w6a8` (14.9 GiB) | Works. |
| `minimax_h3_fl2va_pruned_fp8_scaled` (19.5 GiB) | Works; slower than INT8 on the A40 (Ampere has no FP8 tensor cores). |
| `minimax_h3_fl2va_int8_convrot`, the full (not pruned) DiT (31.7 GiB) | Loads in the CPU layout tests; not generated with, since it needs more system RAM. |
| [larryvrh](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) v4 step600 ema turbo LoRA | Works. |
| [`fastvideo_fasth3_8step_v2_pruned_int8_convrot`](https://huggingface.co/FastVideo/FastVideo-FastH3-Comfy/resolve/main/diffusion_models/fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors) (22.1 GB) | Works at 8 steps, Shift 10, with full attention (its VSA sparse attention is not ported yet). |
| [`minimax_h3_video_vae_int8_convrot`](https://huggingface.co/Kijai/MiniMax-H3-experimental/blob/main/minimax_h3_video_vae_int8_convrot.safetensors) (Kijai) | Works; 47.9 dB PSNR against the fp16 VAE on a test clip. |
| H3 Eros Max beta5 (Civitai, adult-oriented), INT8 and W4A8 | Work at 8 steps without a LoRA (turbo merged in). |
| `qwen3vl_32b_minimax_h3_nvfp4_awq` text encoder | **Refused:** it loads in Forge but encodes prompts wrongly (a bird prompt gave a dog). |
| `minimax_h3_ref2va_*` checkpoints | **Refused:** the reference-to-video mode is not supported yet. |
| [Kijai W4A8 mixed](https://huggingface.co/Kijai/MiniMax-H3-experimental/blob/main/minimax_h3_fl2va_pruned_w4a8_mixed.safetensors) DiT and [Merserk INT4](https://huggingface.co/Merserk/MiniMax-H3-INT4-ConvRot/blob/main/qwen3vl_32b_minimax_h3_int4_convrot.safetensors) text encoder | Work; the recommended pair for 24 GB cards. |
| tsolful INT4BQ mixed DiT | Works, follows actions less precisely. |
| Merserk INT4 DiT (also Civitai 2830162) | Loads, quality broken. |
| GGUF DiTs, Q2_K to Q8_0 (tested: unsloth pruned Q4_K) | Work; slowest format. IQ types are refused. |
| [unsloth GGUF text encoder](https://huggingface.co/unsloth/MiniMax-H3-GGUF) (tested: `qwen3vl_32b_minimax_h3-Q2_K_M`) | Works, first frame included: the vision part is inside the file. llama.cpp GGUF text encoders, which keep it in a separate file, are refused. |

Community files are recognized by their tensor layout, not by their name. A file called H3 on Civitai may still be another architecture or format; the extension says so when it cannot use a file.

## Selecting the components

1. Pick the **MiniMax H3** UI preset (**h3** on an older Forge Neo): Res Multistep, Simple, 20 steps, CFG 1, Shift 12.
2. Select the H3 checkpoint in the checkpoint selector.
3. Under **VAE / Text Encoder**, select the text encoder, the video VAE and the audio VAE. The **Components** section of the **MiniMax H3** panel lists what was recognized.
4. Batch Size becomes **Frames**, on the 17n + 5 grid, with the duration next to it.

Outside the MiniMax H3 preset, the Shift slider belongs to the other preset (for example Distilled CFG) and H3 keeps its shift of 12.

## First and last frame

- **img2img:** the input image is the first frame, resized by Forge's **Resize mode**. Denoising strength is ignored (H3 always generates the whole clip). The "Just resize (latent upscale)" mode is refused.
- **Last frame:** turn on **ImageStitch Integrated** and add one image to its gallery; it is cropped to the output size. With more than one image, the first is used.
- **txt2img + ImageStitch:** last frame only.
- **Still image:** the input image and the gallery are reference pictures (`<Picture 1>`, `<Picture 2>` and so on), with any H3 checkpoint, not a first or last frame. It renders a true single frame, so the same seed gives a different picture than the old 5-frame still. Checked on an RTX 6000 Ada with the INT8 FL2VA checkpoint, from text and as an edit.

Checked on the A40: first, last, both, CFG 3, a turbo LoRA and Never OOM. Use 768 on the short side for clean results; see the wiki's [First and Last Frame](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/First-and-Last-Frame) page.

## P-H3-Image (experimental)

PrunaAI's P-H3-Image is an image-only derivative of H3: the same DiT, a Qwen3-VL 4B text encoder with a small text connector, and a VAE with H3's encoder and a decoder that makes one frame per latent. There is no audio VAE.

- **Files:** `p-h3-image_*` from [PrunaAI/P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy/tree/main): a checkpoint (bf16, int8_convrot or w4a8), a text encoder (same three) and a VAE (bf16 or int8_convrot). H3's own FL2VA checkpoint with `p-h3-image_lora_bf16` replaces the checkpoint.
- **The P-H3-Image UI preset (ph3 on an older Forge Neo):** Euler, 8 steps, CFG 1, 2048x2048, no Shift slider. Forge Neo keeps a checkpoint and a VAE / Text Encoder selection per preset, so after selecting the P-H3-Image files once in **P-H3-Image**, switching between **MiniMax H3** and **P-H3-Image** also switches the files. The preset is a convenience: the files decide.
- **Recognition:** the extension tells P-H3-Image from H3 by the text encoder and VAE selected under **VAE / Text Encoder** (the checkpoints cannot be told apart). Mixing them, or adding the H3 audio VAE, is refused with a message saying what to deselect. The Components section shows **Mode: P-H3-Image**.
- **Output:** Still image only (the panel sets it and locks the choice while the P-H3-Image files are selected; an API call asking for Video gets a still too), from text or edited from pictures (img2img input image as `<Picture 1>`, ImageStitch gallery for the next ones, 9 in all). With pictures, an instruction that does not start with `Edit <Picture` gets `Edit <Picture 1>. ` in front. Guide, Fun ControlNet, reference audio and videos are refused.
- **Sampling:** the checkpoint's own sigma grid (`1.0 ... 0.528718, 0.0`, read off the same curve for another step count), whatever the Schedule type; both flow shifts are 1, whatever the Shift slider and Audio shift. Use Euler, 8 steps, CFG 1. The infotext says `H3 Variant: P-H3-Image`.
- **Not included:** the prompt upsampler (Qwen3.5-9B). The int8 and w4a8 text encoders store the token embedding as ConvRot INT8; it is turned back into a plain bf16 table at load (about 0.8 GB).
- **Status:** checked on the CPU only - the recognition against the headers of all eight published files, the text encoder and VAE layouts against them (the text encoder also built with Forge Neo's own Qwen3-VL code), the text connector, the embedding and the single-frame VAE against ComfyUI's code, and a still through Forge's order with toy models. On an RTX 6000 Ada (48 GB) with the INT8 files: from text at 2048x2048 (about 32 GB of VRAM at peak) and 2912x2912, and edits, which match PrunaAI's own ComfyUI workflow at the same settings. With a short instruction an edit can come back with more contrast and the change left out, in ComfyUI too, even with its prompt upsampler: describe the change in detail.

## MiniMax-H3-Image (experimental)

MiniMaxAI's MiniMax-H3-Image is the image model of the H3 family: H3's DiT without the audio stream, H3's own Qwen3-VL 32B text encoder (unchanged, layer-50 states), and an image VAE with H3's encoder and a 2D ViT decoder (24 layers, 16 heads, 2D rope on half of each head). The DiT carries 6 output heads (PDD), one per interval of its own sigma grid.

- **Files:** from [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main): `minimax_h3_image_pruned_*` (bf16, int8_convrot or w4a8), H3's `qwen3vl_32b_minimax_h3_int8_convrot` (the same file as in Comfy-Org/MiniMax-H3) and `minimax_h3_image_vae_fp16`. MiniMaxAI's original `vae/diffusion_pytorch_model.safetensors` has the same tensors and works too. The NVFP4 text encoder is refused, as for H3. The original sharded `transformer/` folder is not a single file and cannot be selected.
- **The MiniMax-H3-Image UI preset (h3i on an older Forge Neo):** H3-Image LCM, Simple, 6 steps, CFG 1, 2048x2048, no Shift slider. Like **P-H3-Image**, it keeps its own checkpoint and VAE / Text Encoder selection.
- **Recognition:** the checkpoint has no audio stream (no `audio_patch_proj`), and the VAE's decoder is 1024 wide (P-H3-Image's is 2048). The DiT needs the image VAE and H3's text encoder; H3's video or audio VAE are refused with a message saying what to deselect. P-H3-Image's VAE is accepted in place of the image VAE as an experiment, marked as such like the text encoder below. P-H3-Image's 4B text encoder is accepted in place of H3's 32B one as an experiment (from aoleg's fork, 0.9.1: Pruna distilled it with its text connector to stand in for H3's in front of an H3 DiT); the console and the infotext (`H3 Experimental`) say so, and the pictures, sizes and labels stay MiniMax-H3-Image's. The Components section shows **Mode: MiniMax-H3-Image**.
- **Output:** Still image only, as for P-H3-Image; MiniMaxAI/MiniMax-H3-Image and Comfy-Org/MiniMax-H3-Image (configs, README and file headers, read on 10 November 2026) for MiniMax-H3-Image. Editing takes the img2img input image as `<Picture 1>` and the ImageStitch gallery for the next ones, 16 in all. The pictures come before the prompt labelled `Picture 1: `, `Picture 2: ` (ComfyUI's `MiniMaxH3ImageConditioning`); the prompt is used as written and names them `<Picture 1>`, `<Picture 2>`. The text encoder sees each picture at a 1024 short edge, the VAE within a 1024-2048 short edge, whatever the image's size. Guide, Fun ControlNet, reference audio and videos are refused.
- **Sampling:** the default is the **H3-Image LCM** sampler on **Simple** at 6 steps: Simple at 6 steps is the PDD grid the checkpoint declares in its metadata (`pdd_sigmas`; MiniMax's published `1.0 ... 0.232009, 0.0` when a file has none), MiniMax's reference recipe, and LCM noises each clean estimate afresh, so it comes out clean where Euler leaves speckle at the grid's last sigma (aoleg's same-seed tests, #8). For Euler and Heun the Schedule type list has **H3-Image 8-step** (the crispest), **H3-Image 8-step softer**, **H3-Image 6-step** and **P-H3-Image**, each ending at sigma 0.42 or above; Forge's own schedules follow the checkpoint's grid too. Each step blends the heads of the PDD grid intervals it spans. No flow shift, no CFG (MiniMax's servers reject anything but 6 steps and guidance 1). The infotext's `H3 Sigmas` names the schedule. The infotext says `H3 Variant: MiniMax-H3-Image`.
- **Blank reference (experimental, from aoleg's fork, 0.17.0 to 0.18.3):** the panel's **Blank reference** accordion, MiniMax-H3-Image text to image only. A black 1024x1024 picture becomes `<Picture 1>`, sized as an edit sizes any picture: the text encoder sees its vision block before the prompt and the DiT its latent as reference rows. **From** and **to** (33 and 100 by default) are percentages of the denoising, turned into noise levels of the checkpoint's grid, so each sixth is one of its six steps at any step count or schedule. For a partial range the prompt is encoded with and without the picture, carried as one conditioning, and each step takes the half its sigma calls for (the steps without the picture run on the shorter sequence, without the reference rows). The infotext records `H3 Blank reference` (the range, or `off` for a text-to-image picture made without it); pasting sets the panel back, and an infotext without the entry leaves it as it is. An edit keeps its own pictures and ignores it, and so do P-H3-Image and H3. With a Plato's Key the picture stays out of the prompt as any picture does; it still reaches the DiT. Checked on the CPU only.
- **LCM noise (from aoleg's fork, 0.15.0):** **Settings → MiniMax H3 → [H3] LCM noise, first step** and **[H3] LCM noise, last step**, 1.10 and 0.90 by default, 0.5 to 2.0. The H3-Image LCM sampler scales the fresh noise it adds after each step from the first value to the last, linearly over the steps that add noise (the step to sigma 0 adds none; up to 0.12.0 the ramp ran over every step and stopped at 0.94 with 6 steps), as ComfyUI's SamplerLCM does with `s_noise` and `s_noise_end`. Values other than the defaults go into the infotext as `H3 LCM noise first` and `H3 LCM noise last`, and pasting sets the settings back. Other samplers do not use them.
- **Snapback (from aoleg's fork, 0.21.0 and 0.21.1):** the engine answers the stand-alone [Snapback](https://github.com/aoleg/sd-forge-neo-Snapback) extension's `snapback_info` for a Still image edited in img2img whose input image has the output's proportions (within 2 %): `<Picture 1>` at the output's size, the size the VAE took it at (`seen_size`, often half the output's side with MiniMax-H3-Image at 16 MP), the preset (`h3image`, `ph3`, or `h3` for a video checkpoint's still, which Snapback leaves off until turned on in its settings) and `align: affine`: an H3 edit comes back zoomed by 0.5 to 0.8 % about the centre, so Snapback lines the two pictures up before comparing them. Videos, inpainting, other proportions and text to image (a blank reference included) answer nothing.
- **Sizes:** MiniMax gives a working range of about 4 to 20 MP, best around 16 MP (4096x4096, 4736x3552, 5472x3072, 6272x2688). Below 4 MP the console says so. The VAE decodes in 256-pixel tiles, as MiniMax's config does.
- **Not included:** the prompt expanders (MiniMax-H3-Image-PE, or the Qwen3.5-9B Comfy-Org suggests). ComfyUI's int8 attention choice stored in the int8 checkpoint (`comfy_attention.config`) is dropped at load; Forge's attention runs.
- **Status:** checked on the CPU only - the recognition and the layouts against the headers of the three published checkpoints and both VAEs, the PDD head blend and the image VAE against ComfyUI's code (revision `ede4e5f`), and a still and an edit through Forge's order with toy models. On an RTX 6000 Ada (48 GB) with the INT8 files: from text up to 3872x2176 (about 30 s and 22 GB of VRAM), edits with a reference picture, H3's and P-H3-Image's text encoders, P-H3-Image's VAE, the H3-Image LCM, Euler, ER SDE and DPM++ 2M SDE samplers, and Output scale.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| The MiniMax H3 panel does not appear | Select an H3 checkpoint; the panel shows only for H3. If the console says `H3 native controls were not found`, update Forge Neo and restart. |
| `Select the H3 text encoder / video VAE / audio VAE...` | Select all three components under **VAE / Text Encoder**, and only one of each. |
| `Unrecognized H3 component` | A selected module is not an H3 file. Deselect it. |
| `P-H3-Image and MiniMax H3 components are mixed` | Select either the P-H3-Image text encoder and VAE, or H3's text encoder, video VAE and audio VAE. |
| `MiniMax-H3-Image does not take the ...` / `needs its own image VAE` | With a `minimax_h3_image` checkpoint select only H3's text encoder (or P-H3-Image's) and `minimax_h3_image_vae`. |
| `H3 width and height must be multiples of 32` / `H3 Frames must follow 17n + 5` | Use multiples of 32 for the size; the Frames slider moves in steps of 17 from 5 to 362. |
| `The img2img input image did not reach H3` | Set **Settings → VAE → VAE for Encoding** to **Full** and check the console for an earlier error. |
| The process is killed while loading H3 or adding a LoRA | Not enough system RAM. Close other programs, restart Forge before changing the text encoder, and for long clips with a LoRA set **Diffusion in Low Bits** to **Automatic (fp16 LoRA)**. |
| `FFmpeg is missing` / `H3 FFmpeg executable does not exist` | The automatic install did not work (the console says why at startup). Restart Forge with internet access, install FFmpeg, or set the full path of the executable in **Settings → MiniMax H3**. |
| `For video, select Script: None` | Forge's scripts (X/Y/Z plot, Prompts from file...) work with H3 still images only for now. |

Report other errors on the [issue tracker](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues) with the console output.

## Local tests (developers)

```bash
python -m unittest discover -s tests -v
python -m ruff check .
```

The native backend tests need Torch and comfy-kitchen; Gradio is optional. They use the real tensor names and shapes of nine published H3 files, eight P-H3-Image files and five MiniMax-H3-Image files (`tests/fixtures/h3_headers.json.gz`, `tests/fixtures/ph3_headers.json.gz`, `tests/fixtures/h3image_headers.json.gz`, no weights) and stand-ins for Forge Neo (`tests/forge_stubs.py`). They do not replace a GPU run.

## Source provenance

- ComfyUI `e9027f2`: `comfy/ldm/minimax/`, `comfy/text_encoders/minimax.py`, `comfy/model_base.py` (`MiniMaxH3`), `comfy_extras/nodes_minimax_h3.py`.
- ComfyUI `0decb39` for P-H3-Image: `comfy/text_encoders/minimax.py` (`PH3ImageQwen3VL`, `TextConnector`), `comfy/ldm/minimax/vae.py` (`PH3ImageVAE`), `comfy/sd.py`, `comfy_extras/nodes_minimax_h3.py` (`PH3ImageConditioning`).
- ComfyUI `ede4e5f` for MiniMax-H3-Image: `comfy/ldm/minimax/model.py` (`MiniMaxH3ImageModel`, the PDD grid), `comfy/ldm/minimax/sampling.py`, `comfy/ldm/minimax/vae.py` (`MiniMaxH3ImageVAE`), `comfy/text_encoders/minimax.py` (`picture_label`), `comfy_extras/nodes_minimax_h3.py` (`MiniMaxH3ImageConditioning`).
- Forge Neo `97b26fb` (GPU tests) and `d70373e` (source reading).
- Comfy-Org/MiniMax-H3 `e5eb578` and MiniMaxAI/MiniMax-H3 `42ed227` for the model files; PrunaAI/P-H3-Image and P-H3-Image-Comfy (configs, workflows and file headers, read on 8 November 2026) for P-H3-Image.
