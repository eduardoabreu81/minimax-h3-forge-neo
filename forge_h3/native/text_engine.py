"""MiniMax H3 prompt encoding, ported from ComfyUI comfy/text_encoders/minimax.py.

The H3 presentation is not chat-templated: token ids are the raw prompt text with no special tokens, and the
conditioning is the unnormalized hidden state after layer 50 (the checkpoint is truncated there and has no final
norm). With keyframes (image-to-video) each image comes first as "<Picture i>: " + a vision block, then the prompt;
Ref2VA adds its reference videos after the pictures ("<Video k>: ", then a "<T.T seconds>" label and a two-frame
vision block per pair of frames sampled at 2 FPS, a kept soundtrack being the "<Audio j>: " right before), then
"<Audio j>: " for the audio clips. Every text segment is tokenized on its own, as ComfyUI does.
"""

import torch
from backend.args import dynamic_args
from backend.text_processing import emphasis
from backend.text_processing._comfy import EMBEDDINGS, INF, SDClipModel, SDTokenizer

from .layout import prompt_memory
from .ph3 import HIDDEN_STATES, edit_prompt

PAD = 151643
VISION_START = 151652
VISION_END = 151653
# MiniMax-H3-Image labels the pictures before the prompt "Picture 1: " (ComfyUI MiniMaxH3ImageConditioning)
H3_IMAGE_PICTURE_LABEL = "Picture {}: "


class VisionSpanClipModel(SDClipModel):
    # remembers where the vision embeddings of the last prompt landed, (start, length) per image
    image_spans: list[tuple[int, int]] = []

    def process_tokens(self, tokens, device):
        embeds, attention_mask, num_tokens, embeds_info = super().process_tokens(tokens, device)
        self.image_spans = [(e["index"], e["size"]) for e in embeds_info if e["type"] == "image"]
        return embeds, attention_mask, num_tokens, embeds_info


def vision_spans(image_spans) -> list[tuple[int, int]]:
    """Token ranges [start, stop) of the whole vision blocks, flanking <|vision_start|> / <|vision_end|> included;
    the DiT gives them the video modality tag (0) instead of the text one (1)."""
    return [(max(0, start - 1), start + size + 1) for start, size in image_spans]


class MiniMaxH3TextEngine:
    # the label each picture gets before its vision block
    picture_label = "<Picture {}>: "

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = VisionSpanClipModel(text_encoder, layer="last", special_tokens={"pad": PAD}, layer_norm_hidden_state=False,
                                                enable_attention_masks=False, return_attention_masks=False)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False,
                                     pad_to_max_length=False, max_length=INF, min_length=1, pad_token=PAD)
        # vision block ranges of the last encoded prompt; the keyframes come first, so the prompt and the negative
        # prompt share them
        self.vision_spans: list[tuple[int, int]] = []

    @property
    def emphasis(self) -> "emphasis.Emphasis":
        return emphasis.EmphasisNone()

    def working_memory(self, pictures: list[tuple[int, int]], video_blocks: list[tuple[int, int]]) -> int:
        """The memory one prompt pass needs next to this encoder's weights: its own sizes, the 32B's or the 4B's."""
        encoder = self.text_encoder.transformer
        kept = len(HIDDEN_STATES) if hasattr(encoder, "text_connector") else 0
        return prompt_memory(pictures, video_blocks, encoder.model.config.hidden_size, encoder.model.config.intermediate_size, kept)

    def tokenize(self, texts: str | list[str]) -> EMBEDDINGS | list[EMBEDDINGS]:
        return self.tokenizer.tokenizer(texts, add_special_tokens=False)["input_ids"]

    def __call__(self, texts: list[str], images: list = (), audios: int = 0, videos: list = (),
                 plain_too: bool = False) -> list:
        """plain_too (with images, a blank reference for part of the denoising): each prompt is also encoded without
        the pictures, and the plain states follow the with-picture ones in the same tensor (blank_reference.blank_split
        separates them in the DiT)."""
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        zs = []
        cache = {}
        self.vision_spans = []
        for line in texts:
            if line not in cache:
                z = self.text_encoder.encode_token_weights(self.tokens(line, images, audios, videos))[0]
                self.vision_spans = vision_spans(self.text_encoder.image_spans)
                if plain_too and images:
                    plain = self.text_encoder.encode_token_weights(self.tokens(line, (), audios, videos))[0]
                    z = torch.cat([z, plain.to(device=z.device, dtype=z.dtype)], dim=-2)
                cache[line] = z
            zs.extend(cache[line])  # (L, D) per prompt; the prompt parser stacks the batch
        return zs

    def tokens(self, text: str, images=(), audios: int = 0, videos=()) -> list[list[tuple]]:
        """videos: {"frames": [T, H, W, 3] in [0, 1] sampled at 2 FPS, "timestamps": seconds per frame,
        "soundtrack": bool} each, in <Video k> order."""
        entries = []

        def add_text(segment):
            if not segment:
                return
            batches = self.tokenizer.tokenize_with_weights(segment, disable_weights=True)
            if len(batches) != 1:
                raise ValueError("[MiniMax H3] the prompt is longer than the text encoder accepts")
            entries.extend(batches[0])

        def add_vision(data, video_block=False):
            embed = {"type": "image", "data": data, "original_type": "image"}
            if video_block:
                embed["minimax_video_block"] = True
            entries.extend([(VISION_START, 1.0), (embed, 1.0), (VISION_END, 1.0)])

        for i, image in enumerate(images):
            add_text(self.picture_label.format(i + 1))
            add_vision(image)
        # Ref2VA audio never enters Qwen: only its label
        sounds = 0
        for k, video in enumerate(videos):
            if video["soundtrack"]:
                sounds += 1
                add_text(f"<Audio {sounds}>: ")
            frames, timestamps = video["frames"], list(video["timestamps"])
            if frames.shape[0] % 2:  # repeat-pad to the temporal patch of 2
                frames = torch.cat([frames, frames[-1:]])
                timestamps.append(timestamps[-1])
            add_text(f"<Video {k + 1}>: ")
            for i in range(0, frames.shape[0], 2):
                add_text("<%.1f seconds>" % ((timestamps[i] + timestamps[i + 1]) / 2.0))
                add_vision(frames[i:i + 2], video_block=True)
        for _ in range(audios):
            sounds += 1
            add_text(f"<Audio {sounds}>: ")
        add_text(text)
        return [entries or [(PAD, 1.0)]]


class PH3ImageTextEngine(MiniMaxH3TextEngine):
    """P-H3-Image: the same presentation, and with pictures the prompt edits <Picture 1> (ComfyUI PH3ImageConditioning);
    its text encoder returns the text connector's conditioning as the last-layer output."""

    def tokens(self, text: str, images=(), audios: int = 0, videos=()) -> list[list[tuple]]:
        if images:
            text = edit_prompt(text)
        return super().tokens(text, images, audios, videos)


class PlatosKeyTextEngine(MiniMaxH3TextEngine):
    """A Qwen 3.5 with a Plato's Key in place of the 32B encoder (pk_text_encoder.py, experimental): text only, as the
    node's text-only keys encode it. The pictures, reference videos and audio labels stay out of the prompt (they reach
    the DiT as VAE latents) and no vision block is marked. With a forced-segmentation key the prompt is cut into
    Qwen3-VL tokens as H3 would, each encoded on its own with Qwen 3.5's tokenizer, and the encoder keeps one position
    per Qwen3-VL token; other keys take Qwen 3.5's own tokens. In front of P-H3-Image (edit) a prompt with pictures
    edits <Picture 1>, as PH3ImageTextEngine words it."""

    def __init__(self, text_encoder, tokenizer, donor_tokenizer, edit=False):
        super().__init__(text_encoder, tokenizer)
        self.encoder = text_encoder
        self.donor_tokenizer = donor_tokenizer
        self.edit = edit

    def __call__(self, texts: list[str], images: list = (), audios: int = 0, videos: list = (),
                 plain_too: bool = False) -> list:
        """plain_too: as MiniMaxH3TextEngine's. The pictures never enter this prompt, so the plain one is the same
        states again (no picture prefix for blank_reference.blank_split)."""
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        zs = []
        cache = {}
        self.vision_spans = []
        for line in texts:
            if line not in cache:
                tokens, segment = self.donor_tokens(edit_prompt(line) if self.edit and images else line)
                self.encoder.segment = segment
                try:
                    z = self.text_encoder.encode_token_weights(tokens)[0]
                finally:
                    self.encoder.segment = None
                cache[line] = torch.cat([z, z], dim=-2) if plain_too and images else z
            zs.extend(cache[line])
        return zs

    def working_memory(self, pictures, video_blocks) -> int:
        return prompt_memory([], [])  # the pictures never enter this prompt

    def donor_tokens(self, text: str) -> tuple[list[list[tuple]], list[int] | None]:
        from .platos_key import forced_segmentation

        def encode(piece):
            return self.donor_tokenizer.encode(piece, add_special_tokens=False)

        segment = None
        if not text:
            donor = []
        elif self.encoder.pk_key.is_forced:
            batches = self.tokenizer.tokenize_with_weights(text, disable_weights=True)
            if len(batches) != 1:
                raise ValueError("[MiniMax H3] the prompt is longer than the text encoder accepts")
            target = [token for token, _ in batches[0]]
            hf = self.tokenizer.tokenizer
            donor, segment = forced_segmentation(target, lambda token: hf.decode([token]), encode)
        else:
            donor = encode(text)
        if not donor:
            return [[(PAD, 1.0)]], None
        return [[(token, 1.0) for token in donor]], segment


class H3ImageTextEngine(MiniMaxH3TextEngine):
    """MiniMax-H3-Image: H3's text encoder and presentation, with the pictures labelled "Picture i: "; the prompt is
    used as it is and names them <Picture 1>, <Picture 2>, ..."""

    picture_label = H3_IMAGE_PICTURE_LABEL
