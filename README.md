<p align="center">
  <img src=".github/banner.jpg" alt="MiniMax H3 for Forge Neo banner"/>
</p>

# 🎬 MiniMax H3 for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![Version](https://img.shields.io/badge/Version-0.15.0-brightgreen)](https://github.com/eduardoabreu81/minimax-h3-forge-neo)
![Status](https://img.shields.io/badge/Status-Work_in_progress-orange)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

</div>

Generate **videos with sound** with **[MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3)** inside Forge Neo, using the checkpoint, preset and Generate button you already know - describe the scene and its sounds, start from a picture, give it pictures, videos and sounds of the people and things to show, or make it follow the motion of another video, and get an MP4 with picture and audio made together.

<div align="center">

[![A grey wizard on a stone bridge raises his staff and roars: You shall run on sixteen gigabytes of VRAM on Forge Neo](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/gandalf-16gb-subtitled.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/gandalf-16gb.mp4)

*"You shall run... on sixteen gigabytes of VRAM... on Forge Neo!"* - made by this extension on a **16 GB card with 32 GB of RAM** (first frame from Krea 2, 8 seconds with sound). Click for the MP4.

</div>

> [!Important]
> **Work in progress.** Text-to-video with sound, first/last frame, reference pictures, videos and sounds, and motion control with inpainting work. Tested on a 48 GB A40, a 24 GB RTX 4090 and a 16 GB RTX 2000 Ada with 32 GB of system RAM, using the [smaller files](#-installation). Still images with MiniMax-H3-Image also run on an 8 GB RTX 2070 with a [smaller text encoder](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Smaller-Text-Encoders#on-an-8-gb-card). We have not tested video on cards under 16 GB yet, but [Signal Flag "Z"](https://www.youtube.com/watch?v=eBVHwCJ0DgQ) ran a 704×384, 56-frame clip on a 12 GB RTX 4070 Ti.
>
> This extension requires an up-to-date **Forge Neo** (the `neo` branch, revision `d70373e` of 3 October 2026 or later, with comfy-kitchen 0.2.37). On an older version it stays disabled and tells you so in the console - Forge Neo itself keeps working as usual.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Examples](#-examples)
- [Features](#-features)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.15.0 - Forge Neo's New Presets

- **Works with Forge Neo's new UI presets** - after Forge Neo's [presets update](https://github.com/Haoming02/sd-webui-forge-classic/pull/1680) the extension stayed disabled; it now loads on the new Forge Neo and on older ones. The presets are now called **MiniMax H3**, **P-H3-Image** and **MiniMax-H3-Image**, and show in Forge's **Preset Editor** (Settings > System), where you can change them
- **Your own H3 presets count** - a preset you save in the Preset Editor for one of these models, such as *MiniMax H3 Turbo*, is recognized as MiniMax H3: its sampler, schedule, CFG and Shift are used when you pick an H3 checkpoint, and by API requests that leave the Shift out
- **Frames slider on leaving H3** - switching from an H3 checkpoint back to another model restores that preset's Frames or Batch Size slider on the new Forge Neo too
- **Suggestions for Model Profiles** - with [Model Profiles](https://github.com/eduardoabreu81/sd-model-profiles-neo) installed, the README's recommended setups are suggested: the Turbo LoRA (8 steps, and 12 for speech), FastH3, the Acc 8-step LoRA and pDMD in 4 and 2 steps

### v0.14.2 - Direct Download Links

- **Download links save the model, not a web page** - the model links in the README opened the Hugging Face page of each file, so "Save link as" stored that page under the model's name and loading failed with "header too large"; they now download the file itself ([#16](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/16), thanks to [@Island-of-Yiaros](https://github.com/Island-of-Yiaros))
- **Clearer error for a broken download** - when a model file is a saved web page or a damaged file, the message now names the file and says to download it again

### v0.14.1 - Wan2GP's Image VAE and Quanto Text Encoder

- **Wan2GP's MiniMax-H3-Image VAE loads** - its `minimax_h3_image_vae_fp16` stopped with `size mismatch for video.post_quant_conv.weight`: Wan2GP stores one 1x1 convolution of the decoder in 3D, where Comfy-Org's file of the same name stores it in 2D. The extension now reshapes it when it loads the file, and it gives the same picture ([#15](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/15), thanks to [@Legija-Riff](https://github.com/Legija-Riff))
- **Wan2GP's int8 32B text encoder loads** - `Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8` is saved in optimum-quanto's format, which Forge Neo could not read: Forge closed without a message. The extension now converts it on load to the int8 layout Forge already runs, with no extra RAM ([#15](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/15))
- **Checked on a GPU** (A40, 48 GB): Wan2GP's pruned MiniMax-H3-Image checkpoint and VAE, with the quanto 32B and with P-H3-Image's 4B text encoder, 2048x2048 stills without errors

### v0.14.0 - Wan2GP Files, pDMD and Regenerate 2K Detail

- **Wan2GP's MiniMax-H3-Image files load** - the checkpoints from [Wan2GP](https://github.com/deepbeepmeep/Wan2GP) stopped with `KeyError: 'model.diffusion_model.final_layer.video_out.weight'`: Wan2GP stores the model's six output heads in a layout of its own. The extension now turns it into the official one when it loads the file, exactly, so the pruned and the full files work as they are. With Euler and the same seed, Wan2GP's pruned file gives practically the same picture as Comfy-Org's ([Haoming02/sd-webui-forge-classic#1632](https://github.com/Haoming02/sd-webui-forge-classic/issues/1632#issuecomment-7567797029), thanks to [@Legija-Riff](https://github.com/Legija-Riff))
- **Wan2GP's other H3 files** - its bf16 checkpoints (attention stored in another order) and its `qkv_split` VAEs are reordered on load; the `qkv_split` VAEs give the same picture as the regular ones, pixel for pixel. Before, they would have loaded without an error and given a wrong result
- **pDMD: 2 or 4 steps** for MiniMax-H3-Image and P-H3-Image - add `<lora:minimax_h3_pdmd_2nfe_bf16:1>` and pick Euler with 2 or 4 steps; the steps follow the schedule the LoRA was trained on, and the infotext says so
- **Regenerate 2K Detail through Hires. fix** - with P-H3-Image (and MiniMax-H3-Image, experimental), turn on Forge's Hires. fix with Upscale by 2 and a Latent upscaler: the picture is made at half the size, enlarged by the MiniMax H3 latent upscaler (downloaded by itself on first use) and finished in 3 detail steps with the Open-H3 Regenerate 2K LoRA, found by itself in your LoRA folder. Faces can change; a lower Denoising strength keeps them closer
- **MiniMax-H3-Image below 4 MP** - a smaller picture is now generated at 4 MP with the same proportions and scaled down with an exact area filter, as Wan2GP does: small text and fine detail come out much cleaner. **Settings → MiniMax H3 → [H3] MiniMax-H3-Image below 4 MP** switches back to the size asked, and the infotext records the size generated
- **Other video decoders (experimental)** - Wan2GP's **Sol VAE**, a distilled decoder that works on whole frames (about four times faster than the full VAE in Wan2GP's measurements), and the lighter **LightVAE lite** work in place of the video VAE
- **P-H3-Image's text encoder in front of H3 video (experimental)** - the 4B encoder (about 5 GB) can take the place of the 32B with the video checkpoints, as Wan2GP offers
- **LoRAs across the full and pruned builds** - a LoRA made for the full checkpoint works on the pruned one, and the other way round, when a checkpoint of the other build is in your checkpoints folder; without it, the layers that do not fit are left out with one clear message instead of an error for each
- **Prompts written for you** - [Prompt Refiner](https://github.com/eduardoabreu81/sd-webui-prompt-refiner) now has MiniMax H3 presets that turn a short idea into the long description these models want, using a text encoder you already have
- **Checked on a GPU** (A40, 48 GB): 34 generations covering each item above. Not yet on a GPU: Wan2GP's bf16 checkpoints (40 GB and more each) and the LoRA conversion with both builds present, checked on the CPU only

### v0.13.0 - LCM Noise Settings and Snapback

- **LCM noise settings** - **Settings → MiniMax H3 → [H3] LCM noise, first step** and **last step** (1.10 and 0.90 by default, 0.5 to 2.0) set how much fresh noise the H3-Image LCM sampler adds between steps: higher adds fine texture, lower smooths. The infotext records values other than the defaults, and pasting it sets them back
- **The LCM noise now reaches its last value** - the scale used to stop short of it (0.94 instead of 0.90 at 6 steps), so pictures made with H3-Image LCM change slightly, even at the defaults
- **Snapback** - with the stand-alone [Snapback](https://github.com/aoleg/sd-forge-neo-Snapback) extension installed, a Still image edited in img2img gets the parts the edit did not change put back from the original, pixel for pixel, so a chain of edits does not drift. It applies when the input image has the proportions of the output, with MiniMax-H3-Image and P-H3-Image
- **Large stills keep more of the model on the GPU** - a still holds back less VRAM during sampling, sized from a measured run, so at 16 MP on a 32 GB card the whole model can stay loaded; edits with many reference pictures are sized better too
- Ported from [aoleg's fork](https://github.com/aoleg/pruna-P-H3-Image-forge-neo), thanks to [@aoleg](https://github.com/aoleg). Checked on the CPU; not yet on a GPU with this extension

### v0.12.0 - Blank Reference for MiniMax-H3-Image

- **Blank reference (experimental)** - a new **Blank reference** section in the MiniMax H3 panel, for MiniMax-H3-Image in text to image: the model gets a black picture as if for an edit, without editing anything. **From** and **to** set the part of the denoising that sees it, in percent; each sixth is one of the model's six steps
- **The default, 33 to 100,** keeps the composition of the plain prompt and gave about 12% less pixel-level grit and a little more colour at 16 MP; **0 to 100** gives denser colour and deeper shadows, but changes the composition as another seed would
- **The infotext records the range** (or "off"), and pasting it sets the panel back; pictures made before this version leave the panel as it is
- An edit keeps its own pictures and does not use it. Ported from [aoleg's fork](https://github.com/aoleg/pruna-P-H3-Image-forge-neo), whose tests the numbers above come from - thanks to [@aoleg](https://github.com/aoleg). Checked on the CPU; not yet on a GPU with this extension

### v0.11.1 - Midpoint Samplers Fix

- **DPM2, DPM++ 2S a and DPM++ SDE use the right output heads** - these samplers also call the model halfway through a step. With MiniMax-H3-Image, and with H3 and an Acc LoRA, a call past the middle of a step took the output heads of the following step as well; it now takes its own step's. Pictures and clips made with these samplers change; Euler, LCM, Heun and the other samplers give the same results as before. Thanks to [@aoleg](https://github.com/aoleg), whose fork found the problem

### v0.11.0 - Videos Saved Like Forge Neo's

- **Videos in Forge Neo's video folder** - H3 videos now go to the Output directory for videos (or the single Output directory, when Settings sets one), no longer to the image folder. With Save Images to Subdirectory on, they follow the same folder pattern as your images, by date for example ([#14](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/14), thanks to [@AMGarkin](https://github.com/AMGarkin))
- **File names that sort** - videos are named like your images, `<counter>-<filename pattern>.mp4` (by default `00042-123456789.mp4`), so the newest one sorts last; the settings `.json` and the `-upscaled` / `-control` copies keep the same name ([#14](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/14))
- **No more aborted runs from a leftover Refiner** - an H3 generation ignores a Refiner that another preset (Wan) left on, and says so in the console ([#14](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/14))

### v0.10.0 - Smaller Text Encoders and Cleaner Still Images

- **Smaller text encoders (experimental):** a **Qwen 3.5** (2B, 4B or 9B) or **Qwen 3.8 27B** with its **Plato's Key** can take the place of H3's 32B text encoder. With the 2B, reading the prompt takes about 5 GB of VRAM instead of about 27 GB. It works with H3, MiniMax-H3-Image and P-H3-Image (in place of its own text encoder). Select the Qwen 3.5 file and its key under **VAE / Text Encoder**; the keys and the method are by [alisson-anjos](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders). See the [wiki page](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Smaller-Text-Encoders) for the files, clips and stills
- It needs Forge Neo from **October 21, 2026** or later, which has the Qwen 3.5 it runs on
- **Faster Never OOM with a LoRA** ([#13](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/13)): the layers Never OOM moves out of VRAM keep their INT8 and W4A8 weights instead of being rebuilt with the LoRA at every step
- **Checked on a GPU** (A40, 48 GB): clips with the 2B, 4B, 9B and 27B next to the 32B, a first-frame clip, and MiniMax-H3-Image and P-H3-Image stills with each size
- **Cleaner MiniMax-H3-Image stills (experimental):** select TensorForger's **Steppe** translator and a **FLUX.2 VAE** next to the MiniMax-H3-Image VAE, and the picture is decoded by the FLUX.2 VAE instead of H3-Image's own decoder: the fine grain at 100% zoom goes away and the texture stays. It costs about 10-25 seconds more per 4 MP picture on an 8 GB card, and helps most when you crop, print or upscale. Comparison crops in the [wiki](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Image-Decoders)
- **Ostris H3 Image VAE** works as a plain swap for the MiniMax-H3-Image VAE: less grain at no extra cost, slightly softer texture
- **Checked on an 8 GB RTX 2070** with 32 GB of RAM: MiniMax-H3-Image W4A8 with the Qwen 3.5 2B and its key at 2688x1536, with each of the three decoders

### v0.9.0 - MiniMax-H3-Image

- **Works with the latest Forge Neo again** - its GGUF update (November 14) changed how extra VAE and text encoder files are loaded, and every generation stopped with `replace_state_dict() takes 4 positional arguments but 5 were given` ([#10](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/10)). The extension now works with Forge Neo from before and after that update
- **[MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)**, MiniMax's own image model of the H3 family ([#8](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/8)) - detailed stills from text, or edits of a picture with up to 15 more as references. It uses **H3's text encoder** (the file you already have) with its own checkpoint and VAE, and no audio VAE. Select its files and the extension recognizes it; H3 and P-H3-Image work as before. A new **h3i** UI preset keeps its files and settings
- **The H3-Image LCM sampler** on Simple at 6 steps is the h3i default, and the **H3-Image 8-step**, **H3-Image 8-step softer**, **H3-Image 6-step** and **P-H3-Image** schedules are in the Schedule type list for Euler and Heun; Forge's own schedules follow the model's grid too. Thanks to [aoleg](https://github.com/aoleg) for the tests and the schedules
- **Less VRAM:** P-H3-Image's text encoder (about 5 GB) can take the place of H3's 32B one in front of MiniMax-H3-Image, and P-H3-Image's VAE the place of its own. Both are experiments, marked as such in the console and the infotext
- **Settings → MiniMax H3 → [H3] Output scale** shrinks still images (3/4, 2/3, 1/2, 1/4), and Forge's own scripts (X/Y/Z plot, Prompts from file) work with stills
- **Fixes:** the ER SDE and DPM++ SDE samplers no longer turn out NaN; stills keep enough VRAM free for sampling and decoding; a replaced H3 model frees its pinned memory
- **Checked on a GPU** (RTX 6000 Ada, 48 GB): MiniMax-H3-Image up to 3872x2176, P-H3-Image up to 2912x2912, H3's Still image, text to image and edits with all three. P-H3-Image edits follow a detailed instruction better than a short one: with a short one it can return the picture with more contrast and the change left out, as PrunaAI's own ComfyUI workflow does

### v0.8.0 - Still Images and P-H3-Image

- **Still image renders a true single frame** - instead of the first frame of a 5-frame clip, so the same seed gives a different picture than before. In img2img it edits: the input image is `<Picture 1>` and the **ImageStitch Integrated** gallery holds the next pictures, with any H3 checkpoint
- **[P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image-Comfy)** by PrunaAI ([#8](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/8)) - the image-only derivative of H3, with its own text encoder and VAE. Select its files and H3 makes stills from text, or edits a picture with up to 8 more as references. It is recognized from the files you pick; H3 itself works exactly as before. A new **ph3** UI preset keeps its files and settings, so switching between H3 video (**h3**) and P-H3-Image stills (**ph3**) is one click. **Experimental:** checked on the CPU against the published files and against ComfyUI's code, not yet run on a GPU - please report how it goes in [#8](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/8)

### v0.7.5 - Fixes

- **The last frame follows Resize mode** - in img2img it is fitted like the first frame, so **Resize and fill** keeps the whole picture instead of cropping it. Thanks to [Signal Flag "Z"](https://www.youtube.com/watch?v=eBVHwCJ0DgQ) for showing this in their test
- **Preserve Aspect Ratio works** - the video takes the proportions of the first picture, inside the Width and Height you set
- **FFmpeg installs by itself** - if your machine has none, the extension installs it when Forge starts
- **VAE for Decoding set to TAESD** no longer saves one frame instead of the video ([#7](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/7))

### v0.7.4 - Fixes

- **Videos open normally on Windows** - a Forge started as administrator no longer saves videos and stills that the normal user cannot open ([#3](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/3))
- **Reference pictures and input images work with a partly offloaded video VAE** - when VRAM is short, encoding no longer stops with `Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same` ([#4](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/4)). Thanks to @theadamdude for the diagnosis and the patch
- **The h3 preset's sampler, schedule and CFG are honored** - selecting an H3 checkpoint uses the values saved for the h3 preset in Settings instead of resetting them to Res Multistep, Simple and CFG 1 ([#5](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/5))
- **Plays well with other extensions' hooks** - the Forge check no longer breaks when another extension, such as MOSS-Image, loads first and hooks the loader

### v0.7.3 - GGUF Text Encoder, Upscale, Spectrum

- **GGUF text encoder** - unsloth's `qwen3vl_32b_minimax_h3-Q2_K_M.gguf` (12.2 GB) works, from a first frame too (the vision part is inside the file): about half the size of the INT8 text encoder, with no visible loss in our tests
- **Upscale the finished video** - a new **Upscale** section in the MiniMax H3 panel enlarges the video frame by frame with Forge's upscalers and saves it next to the original. For detail use **4x-UltraSharp** (in `models/ESRGAN`), for a clean instant enlargement **Lanczos**; Forge's built-in ESRGAN draws a grid texture ([comparison](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Settings-and-Controls#choosing-an-upscaler))
- **Spectrum Integrated works with H3** - Forge Neo's own option, at its default settings, made clips 21-25% faster with the same scene ([details](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Speed-Options#spectrum-integrated))
- **Cleaner panel** - Hires. fix and the Refiner, which do nothing for H3 video, are hidden while an H3 checkpoint is selected
- **A clear message instead of a black video** when a generation produces invalid values
- **Fix** for Forge Neo's new *Show filenames without folder in the VAE / Text Encoder dropdown* setting: turned off, the H3 panel said the selected text encoder or VAEs were unavailable

### v0.7.2 - Fix for the WebUI

- **Fix** for 0.7.0 and 0.7.1 in the WebUI: every generation without a control video stopped with `The second H3 control uses the Fun ControlNet of the first` ([#2](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/2)). The **Second control** fields now have names of their own (Second preprocessor, Second strength...), so they start switched off. Update the extension and restart Forge Neo.

### v0.7.1 - Faster Saving

- **Clips are saved faster** - the finished video goes straight into the MP4 instead of being stored picture by picture first. On an A40 a 15-second clip is ready about 45 seconds sooner and a 5-second one about 25 seconds sooner; the longer and larger the clip, the bigger the gain. The video itself is exactly the same.

### v0.7.0 - Reference Videos and Sound, Motion Control

- **Reference videos and sounds (Ref2VA)** - up to 3 videos and 3 audio clips next to the pictures: a dance to copy, a voice to speak with, a place to show; a video's own sound comes with it
- **Guide** - anchor a video or a voice at any frame of the clip, for example a voice to speak with from the first frame, or the end of a previous clip to continue it
- **Motion control (Fun ControlNet)** - follow the motion and shapes of any video through a pose, depth or edge map made by Forge's own preprocessors, or two of them together
- **Video inpainting** - redraw only the part of a video under a mask and keep the rest
- **Soundtrack** - keep the original sound of a guide, control or reference video in the result
- **Acc 8-Step LoRAs** - alibaba-pai's acceleration LoRAs, 8 steps with the same look, about 40% faster, and they combine with other LoRAs
- **Long reference videos** - videos longer than H3's 15 seconds are cut to their first seconds instead of refused

### v0.6.1 - Works with Today's Forge Neo

- **Fix** for Forge Neo's Qwen-Image 2.1 update: H3 failed to load with `Qwen3VL32B.__init__() got an unexpected keyword argument 'model_type'` ([#1](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues/1)). Update the extension; older Forge Neo versions keep working too.

### v0.6.0 - Reference Pictures and 16 GB Cards

- **Reference pictures (Ref2VA)** - up to 9 pictures of people, places and objects, kept in a new scene, with a Ref2VA checkpoint and Forge's **ImageStitch Integrated**
- **16 GB cards with 32 GB of RAM** - weights that leave VRAM point back to their file on disk instead of being copied into system RAM, so H3's 15 GB text encoder no longer runs a 32 GB machine out of memory
- **`--use-ck-attention`** - Forge Neo's INT8 attention now runs H3 (comfy-kitchen 0.2.37 or later), 3-10% faster
- **Writing prompts** - MiniMax's prompt layouts, the instruction lines for first and last frame and the reference format, on a [new wiki page](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Writing-Prompts)

### v0.5.0 - Smaller Files and 24 GB Cards

- **Tested on a 24 GB card** - an RTX 4090 made 10-second clips at 960×544 and 576×768 with Forge's own memory management, no Never OOM needed
- **Smaller files, same quality** - Kijai's W4A8 checkpoint (12.5 GB) and an INT4 text encoder (14.9 GB) use about half the system RAM of the INT8 set, and are faster on 24 GB cards
- **GGUF checkpoints** - Q2_K to Q8_0 GGUF diffusion models load as they are
- **Real format names** - the Components list shows what each file actually is (W4A8, INT4, GGUF...)

### v0.4.0 - Faster Attention, Sharper Preview, More Sound Control

- **Sparse Attention made for H3** - with **Sparse Attention Integrated** on, H3 keeps the prompt and the soundtrack exact and speeds up long clips by up to a quarter
- **FastH3 at full speed** - its own sparse attention (VSA), about 25% faster on long clips
- **Sharp live preview** - choose **TAESD** to watch a clear frame of the clip while it is generated
- **Audio shift** - a new slider that changes the delivery and timing of the sound
- **Faster turbo LoRAs in fp16 LoRA mode** - half the extra cost of applying a LoRA on the fly

### v0.3.0 - Pictures, Faster Models and Live Preview

- **First and last frame** - tested and working: start a video from a picture, end it on another, or both
- **FastH3** - the 8-step distilled checkpoint by FastVideo, no LoRA needed
- **Community checkpoints** - H3 fine-tunes in INT8 and W4A8 formats load as they are
- **Smaller video VAE** - Kijai's INT8 video VAE, with the same picture
- **Live preview** - watch the middle frame of the clip while it is generated
- **Safe model switching** - leaving H3 for another model no longer runs out of system RAM
- **Turbo LoRAs on long clips** - 15-second clips with a turbo LoRA, using Forge's *Automatic (fp16 LoRA)* mode

### v0.2.0 - Native Forge Neo Support

- **Much faster** - H3 runs on Forge Neo's own engine: a short clip that took 5 minutes now takes under one
- **Nothing extra to install** - no packages are added to Forge Neo
- **h3 UI preset** and **turbo LoRAs** with the usual `<lora:name:weight>` syntax

### v0.1.2 - First Public Preview

- Text-to-video with sound inside Forge Neo

---

## 🎥 Examples

Made inside Forge Neo, with sound. The previews are silent - **click one to download the MP4 with sound**.

| Bus stop, 15 s | Neon alley, 15 s | Bicycle, from a picture |
| :---: | :---: | :---: |
| [![A young woman poses at a bus stop, cut like a music video](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/bus-stop-15s.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/bus-stop-15s.mp4) | [![A woman paints a door on a wall and steps into a field of giant flowers](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/neon-door-15s.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/neon-door-15s.mp4) | [![A woman rides her bicycle through a park](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/bike-first-frame.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/bike-first-frame.mp4) |
| Turbo LoRA, 8 steps | 20 steps | img2img, first frame |

| Motorcycle, 8 s | Night train, from a picture | Cooking dinner, with speech |
| :---: | :---: | :---: |
| [![A motorcycle rider in a cel-shaded synthwave city](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/motorcycle-8s.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/motorcycle-8s.mp4) | [![A woman by a train window at night looks outside](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/train-first-frame.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/train-first-frame.mp4) | [![A woman cooks dinner and talks to someone off camera](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/kitchen-speech.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/kitchen-speech.mp4) |
| Synthwave soundtrack and engine | img2img, first frame | Dialogue and kitchen sounds |

| Puppy, 5 s | Two friends, in Portuguese | Village festival, 10 s |
| :---: | :---: | :---: |
| [![A golden retriever puppy chases soap bubbles in a backyard](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/rtx4090-puppy.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/rtx4090-puppy.mp4) | [![Two friends in Flamengo and Fluminense shirts laugh and clink beer glasses in a Rio bar](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/rtx4090-boteco.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/rtx4090-boteco.mp4) | [![A drone glides over a fishing village festival as fireworks burst over the sea](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/rtx4090-festival.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/rtx4090-festival.mp4) |
| RTX 4090 (24 GB), smaller files | RTX 4090, 10 s, dialogue | RTX 4090, 960×544 |

**New in 0.7.0** - swapping a character, following a video and redrawing part of it:

| Character swap | Motion control (canny edges) | Inpainting |
| :---: | :---: | :---: |
| [![A dunk filmed from a drone, the player swapped for Hatsune Miku and for a new character](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/dunk-top-compare.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/dunk-top-nerd.mp4) | [![A woman walking down a ramp, redrawn in a red coat on an autumn evening](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/walk-canny-compare.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/walk-canny.mp4) | [![The right side of a street turned into cherry trees in bloom](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/walk-inpaint-compare.gif)](https://raw.githubusercontent.com/wiki/eduardoabreu81/minimax-h3-forge-neo/media/walk-inpaint.mp4) |
| Swap LoRA, 8 steps | Same walk, new person and season | The rest of the video is kept |

Every prompt, the exact settings and the generation times - plus more clips, FastH3 and a community checkpoint - are in the **[Examples](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Examples)** page of the wiki.

---

## 🎯 Features

> [!Tip]
> Step-by-step guides, every setting explained and measured times are in the **[wiki](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki)**.

### 🔊 Video and Sound Together

- Describe what happens and what it sounds like in one prompt - footsteps, rain, engines, music, a line of dialogue
- **Audio shift** slider to vary how speech and sound are delivered
- Picture and sound are generated together and saved as one MP4, shown in Forge's usual result area
- Up to **15 seconds** per clip, at 24 frames per second
- **Include generated audio** checkbox for a silent video
- **Still image** output: a true single frame, in txt2img or edited from an input image and reference pictures, with the method from [Fizgig H3 Still](https://github.com/shootthesound/ComfyUI-Fizgig-H3-Still) by Peter Neill (MIT)

### 🖼️ MiniMax-H3-Image (Experimental)

- MiniMax's **image model** of the H3 family: detailed stills from about 4 to 20 megapixels, from text or edited from pictures
- Pick the **MiniMax-H3-Image** UI preset (**h3i** on an older Forge Neo; H3-Image LCM, Simple, 6 steps, CFG 1, 2048x2048), then its checkpoint, **H3's text encoder** and **its own VAE** - no video VAE, no audio VAE
- **Less VRAM:** P-H3-Image's text encoder (about 5 GB instead of 15 GB) can take the place of H3's. It is an experiment: the model was not released with it, but it gives good results in tests
- The extension recognizes it from the files and sets **Output** to **Still image** by itself. Euler at 8 steps on the **H3-Image 8-step** schedule is a good alternative, a little closer to long prompts in our tests; Euler on Simple leaves grain
- **Bigger is better:** 2048x2048 is the smallest size it is made for, and MiniMax gets its best results around 4096x4096. Forge's Width and Height sliders usually stop at 2048: [Resolution Plus](https://github.com/eduardoabreu81/sd-resolution-plus-neo) raises them to 8192 and adds presets by megapixels
- **Editing** in img2img: the input image is `<Picture 1>`, the ImageStitch gallery the next ones, up to 16 in all. Name them in the prompt: "put the hat from `<Picture 2>` on the man in `<Picture 1>`"
- **Snapback:** with aoleg's stand-alone [Snapback](https://github.com/aoleg/sd-forge-neo-Snapback) extension installed, an edit of `<Picture 1>` gets the parts it did not change put back from the original, pixel for pixel, so a chain of edits does not drift. It applies when the input image has the proportions of the output, with MiniMax-H3-Image and P-H3-Image; Snapback's own settings decide the rest
- **Blank reference (experimental)**, in the MiniMax H3 panel: in text to image, the model gets a black picture as if for an edit, without editing anything. **From** and **to** set the part of the denoising that sees it, as percentages: each sixth is one of the model's six steps. The default, 33 to 100, keeps the composition of the plain prompt and gave about 12% less pixel-level grit and a little more colour at 16 MP; 0 to 100 gives denser colour and deeper shadows, but changes the composition as another seed would. The infotext records the range, and pasting it sets the panel back. From [aoleg's fork](https://github.com/aoleg/pruna-P-H3-Image-forge-neo), whose tests these are; not used in an edit, which has its own pictures
- **LCM noise:** **Settings → MiniMax H3 → [H3] LCM noise, first step** and **last step** (1.10 and 0.90 by default, 0.5 to 2.0) set how much fresh noise the H3-Image LCM sampler adds between steps, which decides how much fine detail the picture gets: higher adds texture, lower smooths. The steps between run linearly from one to the other; the same value in both gives a flat scale. With the blank reference, aoleg found 1.2 and 0.9 gave the least grit. The infotext records values other than the defaults, and pasting it sets them back. From [aoleg's fork](https://github.com/aoleg/pruna-P-H3-Image-forge-neo)
- **Cleaner decoding (experimental):** the Steppe translator and a FLUX.2 VAE, selected next to its VAE, decode the picture through the FLUX.2 VAE - no grain at 100% zoom, the texture kept, about 10% slower. The Ostris H3 Image VAE is a simpler swap with less grain and a softer texture. See [Image Decoders](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Image-Decoders)
- **Wan2GP's files work too:** the MiniMax-H3-Image checkpoints from [Wan2GP](https://github.com/deepbeepmeep/Wan2GP) (pruned and full, int8 and bf16) load as they are, and so do Wan2GP's copy of the MiniMax-H3-Image VAE and its int8 32B text encoder (`Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8`); the extension turns their layout into the official one when it loads them. Comparisons, pDMD and 2K Detail side by side: [Wan2GP Files and Faster Stills](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Wan2GP-Files-and-Faster-Stills)
- **2 or 4 steps with pDMD:** add `<lora:minimax_h3_pdmd_2nfe_bf16:1>` and pick **Euler** with 2 or 4 steps; the steps then follow the schedule the LoRA was trained on. 4 steps are crisper than 2; at 4 MP the whole picture is only a little faster than 6 steps, since reading the prompt and decoding take as long as before
- **Regenerate 2K Detail (experimental here):** turn on Forge's **Hires. fix** with **Upscale by 2** and a **Latent** upscaler: the picture is made at half the size, enlarged by the MiniMax H3 latent upscaler and finished in 3 detail steps with the Open-H3 Regenerate 2K LoRA. Wan2GP made it for P-H3-Image; on MiniMax-H3-Image it gives a lot of fine detail, sometimes too much
- **Below 4 MP:** a smaller Width x Height is generated at 4 MP with the same proportions and scaled down with an exact area filter, as Wan2GP does - small text and fine detail come out much cleaner. **Settings → MiniMax H3 → [H3] MiniMax-H3-Image below 4 MP** switches back to generating at the size asked; the infotext records the size generated
- It follows **long, detailed English descriptions** of the whole picture best. MiniMax's prompt expander is not included: write the detailed prompt yourself, or let [Prompt Refiner](https://github.com/eduardoabreu81/sd-webui-prompt-refiner) write it with its MiniMax presets, using a text encoder you already have

### 🖼️ P-H3-Image (Experimental)

- PrunaAI's **image-only** version of H3: stills up to 8 megapixels, from text or edited from pictures
- Pick the **P-H3-Image** UI preset (**ph3** on an older Forge Neo; Euler, 8 steps, CFG 1, 2048x2048), then its checkpoint (or H3's FL2VA checkpoint with its LoRA), **its text encoder and its VAE** - no audio VAE. Forge remembers the checkpoint and files of each preset, so from then on **MiniMax H3** and **P-H3-Image** switch the files too
- The extension recognizes P-H3-Image from the files and sets **Output** to **Still image** by itself; it always samples on its own schedule with both shifts at 1
- **Editing** in img2img: the input image is `<Picture 1>`, the ImageStitch gallery the next ones. A short instruction ("put the hat from `<Picture 2>` on him") is sent as `Edit <Picture 1>. ...`, as in PrunaAI's workflow
- **2 or 4 steps with pDMD** and **Regenerate 2K Detail** through Hires. fix, as for MiniMax-H3-Image above: Upscale by 2, a Latent upscaler, Width and Height at half the final size. Faces can change in the detail pass; a lower **Denoising strength** (0.5) keeps them closer
- Wan2GP's `qkv_split` VAE files load as they are, and give the same picture as the regular VAE
- PrunaAI's prompt upsampler (a 9B language model) is not included: write the detailed prompt yourself, or let [Prompt Refiner](https://github.com/eduardoabreu81/sd-webui-prompt-refiner) write it with its MiniMax presets

### 🪶 Smaller Text Encoders (Experimental)

- A **Qwen 3.5** (2B, 4B or 9B) or **Qwen 3.8 27B** with its **Plato's Key** in place of H3's 32B text encoder: from about 5 GB of VRAM to read the prompt with the 2B, instead of about 27 GB
- Works with **H3**, **MiniMax-H3-Image** and **P-H3-Image**; select the Qwen 3.5 file and the key made for it, with the usual VAEs
- Spoken lines stay whole and stills keep their written text in our tests; the console and the infotext mark it as an experiment
- The text encoder reads the text only: pictures and reference videos reach the model through the VAE, as before
- **P-H3-Image's text encoder** (a Qwen3-VL 4B, about 5 GB) can also take the place of the 32B in front of the **H3 video** checkpoints, as Wan2GP offers: select it with H3's video and audio VAEs. In our test the clip kept the scene, the motion and a spoken line; Wan2GP notes that it follows long prompts less closely than the 32B
- Files, clips side by side and stills: [Smaller Text Encoders](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Smaller-Text-Encoders) in the wiki

### 🖼️ First and Last Frame

- **img2img** - your input image becomes the first frame of the video
- **Last frame** - turn on **ImageStitch Integrated**, which Forge Neo already has, and add one image to its gallery
- Use both in img2img for a video that goes from one picture to the other; in txt2img the gallery image is the ending
- Works the same way as Wan 2.2 in Forge Neo

### 🧩 Reference Pictures (Ref2VA)

- Up to **9 pictures** of people, places and objects, kept in a new scene - a face, a workshop, a pocket watch, a cat
- Select a **Ref2VA** checkpoint and add the pictures to **ImageStitch Integrated**; in img2img the input image is the first one
- Pictures of any proportions, in the order the prompt numbers them (`<Picture 1>`, `<Picture 2>`...)
- Prompts in MiniMax's [full-reference format](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Reference-Pictures#writing-the-prompt), with lines in any language

### 🎞️ Reference Videos and Sound

- Up to **3 videos** and **3 audio clips** next to the reference pictures, in the **Reference video and audio** part of the MiniMax H3 panel
- A video brings its own sound, or not - your choice
- Numbered in the prompt as `<Video 1>`, `<Audio 1>`...; a video longer than 15 seconds is cut to its first seconds
- **Guide** - a video or a voice anchored at a frame of the clip, with any H3 checkpoint
- **Soundtrack** - keep the original sound of a guide, control or reference video instead of new audio

### 🎯 Motion Control and Inpainting

- **Fun ControlNet** from alibaba-pai: the clip follows the motion and shapes of any video
- Forge's own preprocessors make the map from your video - pose, depth, canny, HED, lines, scribble - and save it next to the result
- A **second control** adds another map, for example pose with a little depth
- **Inpainting** - a mask (a picture or a video, white = redraw) redraws only that part of a video
- **Strength**, **Start** and **End** set how much and how long the video is followed

### 🎛️ Familiar Forge Controls

- Runs inside txt2img and img2img - no separate tab, no extra program
- Works with the Forge Neo model folders and the **VAE / Text Encoder** selector you already use
- **Frames** takes the place of Batch Size and shows the length of the video
- **Steps** stays the quality control, as with any model
- The **MiniMax H3** UI preset (**h3** on an older Forge Neo) sets the sampler, schedule, steps, CFG and Shift; a preset of your own made from it in Forge's **Preset Editor** works the same
- A small **MiniMax H3** panel holds the video options, including an **Upscale** of the finished video with Forge's upscalers
- Hires. fix and the Refiner, which do nothing for H3 video, are hidden while an H3 video checkpoint is selected; with MiniMax-H3-Image and P-H3-Image, Hires. fix stays and runs Regenerate 2K Detail

### ⚡ Faster Generation

- **Turbo LoRAs** - 8 steps instead of 20, about twice as fast
- **Acc 8-Step LoRAs** by alibaba-pai - 8 steps with the look of 20, and they work together with other LoRAs. A LoRA made for the full checkpoint also works on the pruned one and the other way round when a checkpoint of the other build is in your checkpoints folder; without it, the layers that do not fit are left out with one clear message
- **pDMD** - MiniMax-H3-Image and P-H3-Image in 2 or 4 steps
- **Other video decoders** - Wan2GP's **Sol VAE**, a distilled decoder that works on whole frames (about four times faster than the full VAE in Wan2GP's measurements), and the lighter **LightVAE lite**, in place of the video VAE
- **FastH3** - a distilled 8-step checkpoint, no LoRA needed, with the sparse attention it was trained with
- **Community turbo checkpoints** that already include the distillation
- **Sparse Attention Integrated** - long clips up to a quarter faster, with the prompt and the soundtrack kept exact
- **Spectrum Integrated** - Forge Neo's own option, 21-25% faster at its default settings
- **Live preview** of the clip while it is generated, sharp with the **TAESD** method

### 🧠 Forge Memory Management

- The model stays loaded between generations, like any Forge checkpoint
- **24 GB cards** work with Forge's own offloading - 10-second clips on an RTX 4090 without Never OOM
- **Never OOM Integrated** works with H3 - a 6-second clip in about 22 GB of VRAM
- **Smaller formats** - W4A8 and INT4 files, GGUF checkpoints and a GGUF text encoder, for less RAM and disk
- **Wan2GP's files** - its checkpoints, VAEs and LoRAs for H3 load in Forge as they are, without converting anything on disk
- Switching from H3 to another model releases it first, so system RAM does not run out

### 🛡️ Safe by Design

- Changes no Forge Neo file - remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- Checks every model file before loading it, and explains clearly when something is not supported
- Other models are not affected

---

## 📦 Installation

1. Open Forge Neo WebUI
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/minimax-h3-forge-neo`
4. Click **Install** and restart the WebUI
5. Place the H3 files in the usual folders:

| Part | File | Folder |
| :--- | :--- | :--- |
| H3 checkpoint | [minimax_h3_fl2va_pruned_int8_convrot](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/e5eb578a89295337b8ff433a035929ce0279e0b6/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | `models/Stable-diffusion` |
| Text encoder | [qwen3vl_32b_minimax_h3_int8_convrot](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/e5eb578a89295337b8ff433a035929ce0279e0b6/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) | `models/text_encoder` |
| Video VAE | [minimax_h3_video_vae_fp16](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/e5eb578a89295337b8ff433a035929ce0279e0b6/vae/minimax_h3_video_vae_fp16.safetensors) | `models/VAE` |
| Audio VAE | [minimax_h3_audio_vae_fp32](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/e5eb578a89295337b8ff433a035929ce0279e0b6/vae/minimax_h3_audio_vae_fp32.safetensors) | `models/VAE` |
| Turbo LoRA (optional) | [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/e5eb578a89295337b8ff433a035929ce0279e0b6/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors) | `models/Lora` |

**For a 24 GB or 16 GB card**, or to use less system RAM, swap the checkpoint and the text encoder for these smaller files (same folders, same VAEs):

| Part | File | Size |
| :--- | :--- | :--- |
| H3 checkpoint | [minimax_h3_fl2va_pruned_w4a8_mixed](https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/minimax_h3_fl2va_pruned_w4a8_mixed.safetensors) (Kijai) | 12.5 GB |
| Text encoder | [qwen3vl_32b_minimax_h3_int4_convrot](https://huggingface.co/Merserk/MiniMax-H3-INT4-ConvRot/resolve/main/qwen3vl_32b_minimax_h3_int4_convrot.safetensors) (Merserk) | 14.9 GB |
| Text encoder, even smaller | [qwen3vl_32b_minimax_h3-Q2_K_M.gguf](https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve/main/qwen3vl_32b_minimax_h3-Q2_K_M.gguf) (unsloth) | 12.2 GB |

**Optional files for the new features:**

| Part | File | Folder |
| :--- | :--- | :--- |
| Ref2VA checkpoint (reference pictures, videos, sounds) | [minimax_h3_ref2va_pruned_int8_convrot](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | `models/Stable-diffusion` |
| Fun ControlNet (motion control, inpainting) | [minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot](https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors) (Kijai) | `models/ControlNet` |
| Acc 8-Step LoRA, FL2VA | [MiniMax-H3-FL2VA-Acc-8Step_pruned_comfy](https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/MiniMax-H3-FL2VA-Acc-8Step_pruned_comfy.safetensors) (Kijai) | `models/Lora` |
| Acc 8-Step LoRA, Ref2VA | [MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy](https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy.safetensors) (Kijai) | `models/Lora` |
| Sol VAE (faster video decoding) | [minimax_h3_sol_vae_int8_convrot](https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/minimax_h3/minimax_h3_sol_vae_int8_convrot.safetensors) (Wan2GP), in place of the video VAE | `models/VAE` |

**P-H3-Image (experimental), for still images only** - from [PrunaAI/P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy/tree/main). In the **P-H3-Image** UI preset (**ph3** on an older Forge Neo), select the checkpoint with **only** its text encoder and its VAE (no H3 text encoder, no audio VAE):

| Part | File | Size | Folder |
| :--- | :--- | :--- | :--- |
| Checkpoint | [p-h3-image_int8_convrot](https://huggingface.co/PrunaAI/P-H3-Image-Comfy/resolve/main/diffusion_models/p-h3-image_int8_convrot.safetensors), or `_w4a8` (13.4 GB) | 21.2 GB | `models/Stable-diffusion` |
| Text encoder | [p-h3-image_text_encoder_int8_convrot](https://huggingface.co/PrunaAI/P-H3-Image-Comfy/resolve/main/text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors), or `_bf16` | 5.1 GB | `models/text_encoder` |
| VAE | [p-h3-image_vae_bf16](https://huggingface.co/PrunaAI/P-H3-Image-Comfy/resolve/main/vae/p-h3-image_vae_bf16.safetensors), or `_int8_convrot` | 5.6 GB | `models/VAE` |

**MiniMax-H3-Image (experimental), for still images only** - from [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main). In the **MiniMax-H3-Image** UI preset (**h3i** on an older Forge Neo), select the checkpoint with **H3's text encoder** (the one above) and **its own VAE** - no video VAE, no audio VAE. To save VRAM, P-H3-Image's text encoder (above) can replace H3's, as an experiment:

| Part | File | Size | Folder |
| :--- | :--- | :--- | :--- |
| Checkpoint | [minimax_h3_image_pruned_int8_convrot](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors), or `_w4a8` (12.5 GB) | 21 GB | `models/Stable-diffusion` |
| Text encoder | H3's own, as above (also in this repository under the same name) | | `models/text_encoder` |
| VAE | [minimax_h3_image_vae_fp16](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/vae/minimax_h3_image_vae_fp16.safetensors) | 1.2 GB | `models/VAE` |

MiniMax-H3-Image has its own license, different from H3's: a company with more than 1 million USD a year in revenue, or anyone offering it as an online service, needs MiniMax's written permission. Read the [license](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/main/LICENSE) before using it.

**Cleaner decoding for MiniMax-H3-Image (optional, experimental)** - select the translator **and** a FLUX.2 VAE **next to** the MiniMax-H3-Image VAE (keep it selected: edits still use it), all in `models/VAE`. Or swap the MiniMax-H3-Image VAE for Ostris's:

| Part | File | Size |
| :--- | :--- | :--- |
| Steppe translator (TensorForger) | [steppe_h3_to_flux_2_200M_1step](https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2/resolve/main/steppe_h3_to_flux_2_200M_1step.safetensors) | 0.4 GB |
| FLUX.2 VAE, small decoder (Black Forest Labs) | [full_encoder_small_decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/resolve/main/full_encoder_small_decoder.safetensors), or Comfy-Org's `flux2-vae` | 0.25 GB |
| Or, alone: Ostris H3 Image VAE | [ostris_h3_image_vae_fp16](https://huggingface.co/ostris/ostris_h3_image_vae/resolve/main/ostris_h3_image_vae_fp16.safetensors), in place of `minimax_h3_image_vae_fp16` | 1.2 GB |

**For both image models (optional):**

| Part | File | Size | Folder |
| :--- | :--- | :--- | :--- |
| pDMD LoRA (2 or 4 steps) | [minimax_h3_pdmd_2nfe_bf16](https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/minimax_h3_pdmd_2nfe_bf16.safetensors) | 1.4 GB | `models/Lora` |
| Open-H3 Regenerate 2K LoRA (Hires. fix) | [open_h3_regenerate_2k_lora](https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/open_h3_regenerate_2k_lora.safetensors) - found by itself, no `<lora:...>` needed | 6.2 GB | `models/Lora` |
| MiniMax H3 latent upscaler (Hires. fix) | downloaded by itself on first use, from [LBH-123-AI](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | 0.7 GB | `models/latent_upscale_models` |

Instead of its checkpoint, H3's own `minimax_h3_fl2va` checkpoint with PrunaAI's [p-h3-image_lora_bf16](https://huggingface.co/PrunaAI/P-H3-Image-Comfy/resolve/main/loras/p-h3-image_lora_bf16.safetensors) at weight 1 should work too. P-H3-Image has its own license terms - read its model card before using it.

**Smaller text encoder (experimental)** - a Qwen 3.5 and **the key made for it**, both in `models/text_encoder`, selected together in place of H3's text encoder (the 4B and Qwen 3.8 27B are in the [wiki](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Smaller-Text-Encoders)):

| Part | Text encoder (Comfy-Org) | Key (Alissonerdx) |
| :--- | :--- | :--- |
| Qwen 3.5 2B - the smallest | [qwen3.5_2b_bf16](https://huggingface.co/Comfy-Org/Qwen3.5/resolve/main/text_encoders/qwen3.5_2b_bf16.safetensors) (4.5 GB) | [minimax_h3_32b_pk_lora_qwen3.5_2b](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_qwen3.5_2b.safetensors) |
| Qwen 3.5 9B | [qwen3.5_9b_int8_convrot](https://huggingface.co/Comfy-Org/Qwen3.5/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) (9.7 GB) | [minimax_h3_32b_pk_lora_qwen3.5_9b](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_qwen3.5_9b.safetensors) |

6. **FFmpeg** writes the videos: if your machine has none, the extension installs it by itself when Forge starts. To use your own, keep it on the `PATH` or set its path in **Settings** → **MiniMax H3**
7. Pick the **MiniMax H3** UI preset (**h3** on an older Forge Neo), the checkpoint, and **all three** of the text encoder, the video VAE and the audio VAE under **VAE / Text Encoder**

> [!Tip]
> **On a 16 GB card**, start Forge Neo with **`--cuda-malloc`** (for example in `webui-user.bat`). Without it, the memory left behind by the text encoder is too fragmented for the checkpoint and the first step runs out of VRAM. With it, the smaller set ran a 3-second 640×384 clip without Never OOM; for longer or larger clips turn on **Never OOM Integrated**. See the [16 GB page](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/16-GB-Cards).

> [!Note]
> H3 is a large model and Forge keeps its files in system RAM. With the smaller set, a 16 GB card ran with **32 GB of RAM**; on a 24 GB RTX 4090, Forge used about **35 GB of RAM** with the smaller set and about **67 GB** with the INT8 checkpoint and the INT4 text encoder; on a 48 GB card the INT8 set peaked at about 46 GiB. Other files that work - FastH3, GGUF checkpoints, Kijai's INT8 video VAE, community checkpoints - and the measurements are in the **[Models](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Models)** and **[Performance and Memory](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Performance-and-Memory)** pages.

---

## ⚙️ Recommended Settings

| Setup | Sampler | Schedule type | Steps | CFG | Shift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Regular** (the MiniMax H3 preset) | Res Multistep | Simple | 20 | 1 | 12 |
| **Turbo LoRA** at weight 1 | Res Multistep | Simple | 8, or 12 with speech | 1 | 6 |
| **FastH3** checkpoint | Res Multistep | Simple | 8 | 1 | 10 |
| **Acc 8-Step LoRA** at weight 1 | **Euler** | Simple | 8 | 1 | 12 |
| **P-H3-Image** (the P-H3-Image preset) | **Euler** | not used (its own) | 8 | 1 | not used (1) |
| **MiniMax-H3-Image** (the MiniMax-H3-Image preset) | H3-Image LCM | Simple | 6 | 1 | not used |
| **pDMD LoRA** at weight 1, either image model | **Euler** | not used (the LoRA's) | 2 or 4 | 1 | not used (12) |

Start from the **MiniMax H3** preset (**h3** on an older Forge Neo) and change the steps and Shift by hand for a turbo LoRA or FastH3, or keep them in Forge's **Preset Editor**, on that preset or saved as a new one (on an older Forge Neo, on the **H3** page of **Settings**).

**Launch options** - two Forge Neo flags worth adding for H3. They go in `COMMANDLINE_ARGS`, in `webui-user.bat` on Windows or `webui-user.sh` on Linux, for example `set COMMANDLINE_ARGS=--cuda-malloc --use-ck-attention`:

| Flag | What it does | When to use it |
| :--- | :--- | :--- |
| `--cuda-malloc` | Lets the NVIDIA driver organize the graphics card's memory. H3 swaps very large parts in and out of the card (the text encoder, then the model), and the default organizer can leave the free memory in pieces too small to use | **Always on 16 GB cards** - without it the first step can run out of memory. Harmless elsewhere |
| `--use-ck-attention` | A faster way to compute attention, the heaviest part of every step, using 8-bit math | Any time - **3-10% faster**, same picture. Needs the comfy-kitchen that comes with Forge Neo from 3 October 2026 |

More about both on the wiki: [16 GB Cards](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/16-GB-Cards) and [Speed Options](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Speed-Options#ck-attention).


**Sparse Attention Integrated** - speeds up long clips:

| Scene | Timestep Range | Extra Tokens | Saves |
| :--- | :--- | :--- | :--- |
| Simple motion (walking, running, talking) | 0.15 - 0.85 (the default) | 0 | about 25% |
| Turns, spins, flips, vehicles cornering | **0.50 - 1.00** | 256 | about 15% |

With the default range, a person or object turning on itself may "morph" instead of rotating; starting at 0.50 keeps the motion of the regular result. With FastH3 the same switch turns on its own sparse attention.

**Spectrum Integrated** - another 21-25%: turn it on and **keep its default settings**, with CFG 1 as the MiniMax H3 preset sets. A bigger Cache Window skips more steps and changes the scene ([what it looks like](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Bloopers#spectrum-with-a-bigger-cache-window)).

**P-H3-Image** works best at **8 megapixels** (2912x2912, 3360x2496, 3872x2176...) and at 4 megapixels for edits (2048x2048, 2368x1760, 2720x1536...); PrunaAI's ComfyUI files peak at about 56 GB with the bf16 set and 21 GB with the w4a8 one.

**Width and Height** must be multiples of 32. The model looks best at **768 on the short side** - 1152x768, 768x1152, 1024x576 or 576x1024. Use at least 544 with a turbo LoRA.

**Frames** sets the length, at 24 frames per second:

| Frames | Length |
| :--- | :--- |
| 22 | about 1 second |
| 73 | about 3 seconds |
| 124 | about 5 seconds |
| 192 | 8 seconds |
| 362 | about 15 seconds (the maximum) |

---

## 💡 Tips

- Start with a short, small clip to check your setup, then go longer
- Describe the sounds you want, and say whether there should be dialogue or music - "No music, no subtitles" works well
- Give background sounds a moment and some weight - "At 3 seconds a train pulls in with a loud screech of brakes" is heard; "a train in the background" may not be. Use 20 steps when they matter
- Music can be described like a producer would - genre, tempo and instruments, for example "a K-pop trap beat at 160 BPM with a heavy 808 bass, below the voices"
- Try **Audio shift** 6 for a different delivery of the same line - neither value is better, they are different takes
- Put dialogue in quotes after who says it, and keep it short for the clip length. MiniMax's [prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) shows the layout the model was trained with, with each line as `<d>[English] ...</d>` after its speaker
- Describe what every person wears - a detail given to one person may be copied to the others
- For several events, put them in order, give timings for long clips, and leave time for the last one
- At CFG 1 the negative prompt is not used - say what you do not want in the prompt itself
- From a picture, describe the motion and the sound, not what the picture already shows
- With first or last frame, start the prompt with the model's instruction line, which says where each picture sits in the clip - the lines are in the wiki's [Writing Prompts](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Writing-Prompts)
- With reference pictures, say in the prompt what each one should keep - face, hair, clothes, the shape of an object - and keep `ref2va` in the checkpoint's file name, which is how the extension recognizes it
- For first and last frame, use pictures with the same proportions as the video. In img2img both follow **Resize mode**: **Resize and fill** keeps the whole picture, and **Preserve Aspect Ratio** gives the video the proportions of the first one. In txt2img the last frame is cropped to the video size
- With a turbo LoRA on long clips, set **Diffusion in Low Bits** to **Automatic (fp16 LoRA)** to save system RAM; on shorter clips the default **Automatic** is slightly faster
- For a sharp live preview, set **Live Preview Method** to **TAESD** in Forge's settings - the preview decoder downloads by itself
- With **motion control**, describe the person and the place, not the moves - a detailed choreography in the prompt wins over the control video
- With a **pose** control, a person turning sideways may lose a hidden arm or leg in the pose map; add a little **depth** as the second control
- A **reference video** does not need to be large: at about 288×512 it still shows the motion, and the clip is faster and lighter on memory
- To **swap a character**, the [Character Swap LoRA](https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA) works best on 4-5 second shots; see [Character Swap](https://github.com/eduardoabreu81/minimax-h3-forge-neo/wiki/Character-Swap) on the wiki
- The **Acc 8-Step LoRAs** are made for the **Euler** sampler and 8 steps; use the FL2VA one with FL2VA checkpoints and the Ref2VA one with Ref2VA checkpoints
- For still images above 2048x2048, install [Resolution Plus](https://github.com/eduardoabreu81/sd-resolution-plus-neo): Forge's Width and Height sliders usually stop at 2048, and it raises them to 8192, with presets by megapixels (4, 8, 16 MP) and a ratio lock
- Restart Forge before changing the text encoder
- Keep the same seed when comparing settings
- Keep the MP4 and the JSON file saved next to it - it records the settings
- Use the files listed above first; a checkpoint called H3 elsewhere may be a different format
- Commercial use of the videos needs a commercial license from MiniMax - check the model's license first

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3)** by MiniMax
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** - reference implementation of the model
- **[PrunaAI](https://huggingface.co/PrunaAI/P-H3-Image-Comfy)** - P-H3-Image and its ComfyUI files; the port follows ComfyUI's native P-H3-Image support
- **[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3)** - the model files and the turbo LoRAs
- **[FastVideo](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2)** - FastH3
- **[Wan2GP](https://github.com/deepbeepmeep/Wan2GP)** by DeepBeepMeep - its H3 files, the pDMD and Regenerate 2K methods, and the files they use
- **[LBH-123-AI](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)** - the MiniMax H3 latent upscaler (Apache-2.0)
- **[Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model)** by NVIDIA - the reference of the Sol decoder (Apache-2.0)
- **[Kijai](https://huggingface.co/Kijai)** - the INT8 video VAE and the W4A8 checkpoints
- **[Merserk](https://huggingface.co/Merserk/MiniMax-H3-INT4-ConvRot)** - the INT4 text encoder
- **[unsloth](https://huggingface.co/unsloth/MiniMax-H3-GGUF)** - GGUF checkpoints
- **[madebyollin](https://github.com/madebyollin/taehv)** - the taeh3 live preview decoder
- **[lightx2v](https://github.com/ModelTC/Minimax-H3-Turbo)** - turbo LoRA settings
- **[alibaba-pai](https://huggingface.co/alibaba-pai)** - the Fun ControlNet-Union and the Acc 8-Step LoRAs
- **[akatz-ai](https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA)** - the Character Swap LoRA
- **[alisson-anjos](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders)** - the Plato's Key text encoders for H3 (keys at [Alissonerdx/TE-PK-Minimax-H3](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3)), after [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) by Hazy Research; Comfy-Org for the Qwen 3.5 files
- **[TensorForger](https://github.com/TensorForger/ComfyUI-Steppe)** - the Steppe H3 to FLUX.2 latent translator (code under the MIT license, ported into the extension); **[Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder)** - the FLUX.2 VAE and its small decoder; **[ostris](https://huggingface.co/ostris/ostris_h3_image_vae)** - the Ostris H3 Image VAE
- **[Krea 2](https://huggingface.co/Comfy-Org/Krea-2)** - the reference pictures in the examples were made with Krea 2 Turbo in Forge Neo
- **Example sources** - walk and dunk videos from [Pexels](https://www.pexels.com); dance cover by [Innah Bee](https://www.youtube.com/shorts/KEh0kEMlVPc); Hatsune Miku © Crypton Future Media, INC. ([piapro.net](https://piapro.net)), used without commercial purpose

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/minimax-h3-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
