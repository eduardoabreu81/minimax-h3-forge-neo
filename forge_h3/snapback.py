"""What the stand-alone Snapback extension (aoleg/sd-forge-neo-Snapback) asks a model: whether the picture just made is
an edit, and what to restore it from. Snapback puts back, from the picture that was edited, the pixels an edit did not
change; it calls the engine's snapback_info(p, image) (native/engine.py), answered here. This extension has no snapback
of its own. From aoleg's fork (aoleg/pruna-P-H3-Image-forge-neo 0.21.0 and 0.21.1).

An edit Snapback can restore is a Still image edited in img2img whose <Picture 1>, the input image, has the proportions
of the result: the model then redraws the picture in place, at the result's size. The VAE does not see <Picture 1> at
that size: MiniMax-H3-Image holds its short edge between 1024 and 2048 pixels, P-H3-Image and H3 take it at the result's
area (integration.py). "seen_size" says so, so that Snapback can treat detail finer than the model saw as redrawn, not
changed. Nor does the result keep the picture's exact grid: measured on MiniMax-H3-Image (aoleg's fork), an edit comes
back zoomed by 0.5 to 0.8 % about the centre, even one told to keep everything, so the answer asks Snapback to undo a
global misalignment first ("align": "affine"); that brought the share it had to keep as changed from 29-51 % down to
6-26 %. Not one: a video, a <Picture 1> of other proportions (the result is laid out anew), inpainting, and a picture
made without an input image (a blank reference included).
"""

from PIL import Image

from .contracts import H3, H3_IMAGE, PH3_IMAGE

INFO_VERSION = 1
# Snapback undoes a global affine misalignment between the edit and <Picture 1> before comparing them
ALIGN = "affine"
# how far the proportions of <Picture 1> and of the result may differ (relative) for the edit to line up with it;
# the VAE's 32-pixel grid alone moves them by up to about 1.5 % at a 1024-pixel short edge
ASPECT_TOLERANCE = 0.02
# Snapback's preset per variant: its own names for the two image models; H3's video checkpoints have none, so
# Snapback takes its uncalibrated defaults, off until turned on in its settings
PRESETS = {H3_IMAGE: "h3image", PH3_IMAGE: "ph3", H3: "h3"}


def _flattened(picture: Image.Image) -> Image.Image:
    """The input image as Forge's img2img hands it on: transparency on the img2img background colour."""
    try:
        from modules import images
        from modules.shared import opts
        return images.flatten(picture, opts.img2img_background_color)
    except (ImportError, AttributeError):  # outside Forge (CPU tests)
        return picture.convert("RGB")


def edit_info(p, image: Image.Image):
    """None, or for an edit of <Picture 1>: that picture at the size of `image` ("reference"), the size the VAE saw it
    at ("seen_size"), Snapback's preset for the variant ("preset"), the alignment Snapback applies first ("align") and
    the layout version ("version")."""
    request = getattr(p, "h3_request", None)
    if request is None or request.output != "Still image" or request.mode != "ref2va":
        return None
    references = getattr(p, "h3_references", None)
    if not references or getattr(p, "image_mask", None) is not None:
        return None
    pictures = getattr(p, "init_images", None)
    if not pictures or not isinstance(pictures[0], Image.Image):
        return None
    picture = pictures[0]
    width, height = image.size
    if abs((picture.width / picture.height) / (width / height) - 1.0) > ASPECT_TOLERANCE:
        return None
    picture = _flattened(picture)
    if picture.size != image.size:
        picture = picture.resize(image.size, Image.Resampling.LANCZOS)
    seen = references[0]  # (1, h, w, 3), the input image as the VAE took it
    return {"version": INFO_VERSION, "reference": picture.convert("RGB"),
            "seen_size": (int(seen.shape[2]), int(seen.shape[1])),
            "preset": PRESETS.get(request.variant, H3), "align": ALIGN}
