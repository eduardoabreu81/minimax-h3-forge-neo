"""The MiniMax H3 accordion on reForge: only what reForge has no control for. Its own fields stay where they are (the
Family accordion, Reference images, the Video tab), and the accordion shows with an H3 checkpoint only."""

import gradio as gr

from . import blank_reference
from .reforge import IMAGE_FAMILY, VIDEO_FAMILY, _is_ph3_checkpoint
from .ui_media import MediaFields

CHECKPOINT = "setting_sd_model_checkpoint"
PANELS = []


def selected(value) -> tuple[str | None, bool]:
    """reForge's family name of the checkpoint chosen in the list ("MiniMaxH3"...), None for another model, and whether
    it makes video: P-H3-Image has H3's own layout and makes stills."""
    from modules import sd_models
    info = sd_models.get_closet_checkpoint_match(value) if value else None
    name = getattr(getattr(info, "family", None), "cls", None)
    return (name, name == VIDEO_FAMILY and not _is_ph3_checkpoint(info)) if name in (VIDEO_FAMILY, IMAGE_FAMILY) else (None, False)


class Panel(MediaFields):
    """tab: txt2img, img2img or video. Every tab makes every field, so an API call's arguments are the same in all."""

    def __init__(self, tab: str):
        self.tab = tab
        self.bound = False
        with gr.Accordion("MiniMax H3", open=False, visible=False, elem_id=f"{tab}_h3_panel") as self.accordion:
            self._blank()
            with gr.Group(visible=False, elem_id=f"{tab}_h3_video_fields") as self.video_group:
                if tab == "txt2img":
                    gr.Markdown("For a video: set **Frames** above 1 in the Video accordion, or use the Video tab.")
                self.sound_fields()
                self.guide_fields()
                self.control_fields()
        PANELS.append(self)

    def _blank(self):
        with gr.Group(visible=False, elem_id=f"{self.tab}_h3_blank_reference") as self.blank_group:
            gr.Markdown("**Blank reference (experimental)** gives MiniMax-H3-Image a black picture as if for an edit, "
                        "without editing anything: denser colour and less pixel-level grit at 16 MP. **From** and **to** "
                        "are percentages of the denoising: each sixth is one of the model's six steps, so 33 starts at "
                        "the third and keeps the composition of the plain prompt. Not used in an edit, which has its own "
                        "pictures.")
            self.blank = gr.Checkbox(value=False, label="Blank reference", elem_id=f"{self.tab}_h3_blank")
            with gr.Row():
                self.blank_from = gr.Slider(minimum=0, maximum=100, step=1, value=blank_reference.DEFAULT_START,
                                            label="Blank reference from (% of denoising)",
                                            elem_id=f"{self.tab}_h3_blank_from")
                self.blank_to = gr.Slider(minimum=0, maximum=100, step=1, value=blank_reference.DEFAULT_END,
                                          label="Blank reference to (% of denoising)", elem_id=f"{self.tab}_h3_blank_to")

    @property
    def inputs(self):
        # the order reforge.start unpacks: the Blank reference, then reforge_video.settings
        return [self.blank, self.blank_from, self.blank_to, self.audio_shift, self.soundtrack, *self.media_inputs]

    @property
    def infotext_fields(self):
        """As on Forge Neo: "H3 Blank reference: 33-100%" ticks the box and sets the sliders, "off" unticks it, and an
        infotext without the entry leaves them."""
        def state(d):
            return blank_reference.pasted(d.get(blank_reference.INFOTEXT))

        def enabled(d):
            pasted = state(d)
            return None if pasted is None else pasted[0]

        def bound(d, index):
            pasted = state(d)
            return None if pasted is None or pasted[1] is None else (pasted[1].start, pasted[1].end)[index]
        return [(self.blank, enabled), (self.blank_from, lambda d: bound(d, 0)), (self.blank_to, lambda d: bound(d, 1)),
                (self.audio_shift, "H3 Audio shift")]

    def show(self, checkpoint):
        """The accordion's updates for the checkpoint chosen."""
        family, video = selected(checkpoint)
        # neither has a use in img2img: the Blank reference is for text alone, and reForge's videos start from noise
        image, video = family == IMAGE_FAMILY and self.tab == "txt2img", video and self.tab != "img2img"
        return gr.update(visible=image or video), gr.update(visible=image), gr.update(visible=video)

    def bind(self, checkpoint):
        if self.bound:
            return
        quiet = dict(fn=self.show, inputs=[checkpoint], outputs=[self.accordion, self.blank_group, self.video_group],
                     queue=False, show_progress=False)
        checkpoint.change(**quiet)
        gr.context.Context.root_block.load(**quiet)
        self.bound = True


def capture(component, **kwargs):
    """reForge makes the checkpoint list after the tabs: the panels are bound to it once it exists. A copy of it made
    outside the page, when Gradio applies an update, cannot have events."""
    if getattr(component, "elem_id", None) == CHECKPOINT and gr.context.Context.root_block is not None:
        for panel in PANELS:
            panel.bind(component)


def reset():
    PANELS.clear()
