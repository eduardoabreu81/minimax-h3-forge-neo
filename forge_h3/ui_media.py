"""The panel's sound, Guide and Control fields, the same on Forge Neo (ui.py) and reForge (reforge_ui.py)."""

import logging

import gradio as gr

from .contracts import AUDIO_SHIFT, SOUNDTRACKS
from .control import PREPROCESSORS
from .integration import CONTROL2_OFF

logger = logging.getLogger("forge_h3")


def control_names():
    """The Fun ControlNet files Forge's ControlNet folders hold, for the Control dropdown."""
    try:
        from .integration import control_models
        return [""] + list(control_models())
    except Exception as e:
        logger.warning("Could not list the H3 Fun ControlNet models: %s", e)
        return [""]


def control_choices():
    return gr.update(choices=control_names())


class MediaFields:
    """Makes the fields for a panel that has its tab's name in self.tab."""

    def sound_fields(self):
        # the audio stream's own flow shift; Shift (the h3 preset slider) is the video one
        self.audio_shift = gr.Slider(minimum=1.0, maximum=20.0, step=0.5, value=AUDIO_SHIFT, label="Audio shift",
                                     elem_id=f"{self.tab}_h3_audio_shift")
        self.soundtrack = gr.Dropdown(choices=list(SOUNDTRACKS), value=SOUNDTRACKS[0], label="Soundtrack",
                                      info="H3 always makes new audio; a guide or a reference video only steers "
                                           "it. Pick a source to keep its original sound in the video instead.",
                                      elem_id=f"{self.tab}_h3_soundtrack")

    def guide_fields(self):
        """One guide anchored at a frame (ComfyUI MiniMaxH3AddGuide), with any H3 video checkpoint."""
        with gr.Accordion("Guide", open=False, elem_id=f"{self.tab}_h3_guide"):
            gr.Markdown("Anchor a video clip and/or an audio track at a frame of the clip, for example a voice or a "
                        "song to follow from frame 0, or the end of a previous clip to continue. The video is "
                        "cropped to the clip's size and cut to what fits after that frame. Not named in the prompt.")
            self.guide_video = gr.Video(sources=["upload"], label="Guide video", elem_id=f"{self.tab}_h3_guide_video")
            self.guide_soundtrack = gr.Checkbox(value=True, label="Use the guide video's soundtrack",
                                                elem_id=f"{self.tab}_h3_guide_soundtrack")
            self.guide_audio = gr.Audio(sources=["upload"], type="filepath", label="Guide audio (replaces the "
                                        "video's soundtrack)", elem_id=f"{self.tab}_h3_guide_audio")
            self.guide_frame = gr.Number(value=0, precision=0, label="Guide frame (negative counts from the end)",
                                         elem_id=f"{self.tab}_h3_guide_frame")

    def control_fields(self):
        """A Fun ControlNet-Union model patch (ComfyUI MiniMaxH3FunControlNetApply), with any H3 video checkpoint."""
        with gr.Accordion("Control", open=False, elem_id=f"{self.tab}_h3_control"):
            gr.Markdown("Follow the motion and shapes of a video with a **Fun ControlNet** (put "
                        "`minimax_h3_fun_controlnet_union_2.0` in `models/ControlNet`). Any video works: a "
                        "preprocessor turns each frame into a pose, depth or edge map, saved next to the result. "
                        "With a **mask** (white = redraw) the model redraws that part of the source video and keeps "
                        "the rest; the source is the control video itself unless you add one. Use CFG 1.")
            with gr.Row():
                self.control_model = gr.Dropdown(choices=control_names(), value="", label="Fun ControlNet",
                                                 elem_id=f"{self.tab}_h3_control_model")
                refresh = gr.Button("🔄", elem_id=f"{self.tab}_h3_control_refresh", scale=0, min_width=40)
            self.control_video = gr.Video(sources=["upload"], label="Control video",
                                          elem_id=f"{self.tab}_h3_control_video")
            self.preprocessor = gr.Dropdown(choices=list(PREPROCESSORS), value=list(PREPROCESSORS)[1],
                                            label="Preprocessor", elem_id=f"{self.tab}_h3_control_preprocessor")
            with gr.Row():
                self.control_mask = gr.File(file_types=["video", "image"], label="Inpainting mask (video or picture)",
                                            elem_id=f"{self.tab}_h3_control_mask")
                self.control_source = gr.Video(sources=["upload"], label="Source video to redraw (optional)",
                                               elem_id=f"{self.tab}_h3_control_source")
            with gr.Row():
                self.control_strength = gr.Slider(minimum=0.0, maximum=2.0, step=0.05, value=1.0, label="Strength",
                                                  elem_id=f"{self.tab}_h3_control_strength")
                self.control_start = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, value=0.0, label="Start",
                                               elem_id=f"{self.tab}_h3_control_start")
                self.control_end = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, value=1.0, label="End",
                                             elem_id=f"{self.tab}_h3_control_end")
            # labels unique in the panel: Forge keeps ui-config.json values by tab and label, so a second
            # "Preprocessor" would start with the first one's value instead of Off
            with gr.Accordion("Second control", open=False, elem_id=f"{self.tab}_h3_control2"):
                gr.Markdown("Another condition through the same Fun ControlNet, from the control video above unless "
                            "you add one here, for example pose 0.7 with depth 0.3. The two add up: keep their "
                            "strengths around 1 in total.")
                self.control2_video = gr.Video(sources=["upload"], label="Control video (optional)",
                                               elem_id=f"{self.tab}_h3_control2_video")
                self.preprocessor2 = gr.Dropdown(choices=[CONTROL2_OFF] + list(PREPROCESSORS), value=CONTROL2_OFF,
                                                 label="Second preprocessor",
                                                 elem_id=f"{self.tab}_h3_control2_preprocessor")
                with gr.Row():
                    self.control2_strength = gr.Slider(minimum=0.0, maximum=2.0, step=0.05, value=0.3,
                                                       label="Second strength",
                                                       elem_id=f"{self.tab}_h3_control2_strength")
                    self.control2_start = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, value=0.0,
                                                    label="Second start", elem_id=f"{self.tab}_h3_control2_start")
                    self.control2_end = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, value=1.0,
                                                  label="Second end", elem_id=f"{self.tab}_h3_control2_end")
            refresh.click(control_choices, outputs=[self.control_model], queue=False, show_progress=False)

    @property
    def media_inputs(self):
        """The Guide's and the Control's fields, in the order integration.panel_media unpacks them."""
        return [self.guide_video, self.guide_soundtrack, self.guide_audio, self.guide_frame, self.control_model,
                self.control_video, self.preprocessor, self.control_mask, self.control_source, self.control_strength,
                self.control_start, self.control_end, self.control2_video, self.preprocessor2, self.control2_strength,
                self.control2_start, self.control2_end]
