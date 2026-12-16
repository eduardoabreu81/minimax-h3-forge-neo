"""The instruction line MiniMax trained H3 with for a first and/or last frame, put in front of the prompt the text encoder
reads. Plain logic, so CPU tests cover it.

The three lines are verbatim from MiniMax's prompt guide (MiniMaxAI/MiniMax-H3 docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md),
where N is the number of the final shot and S.SS the clip's length with two decimals. The guide has the line first, then
a blank line, then the prompt. A prompt that already has one of the lines is left as it is.
"""

import re

from .contracts import FPS

FIRST = ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully "
         "referenced.")
BOTH = ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
        "0.00-second mark of the target video; Picture 2 (from Shot {shot}) aligns with the {seconds:.2f}-second mark "
        "of the target video.")
LAST = ("How the reference pictures align with the target video — <Picture 1> (from [Shot {shot}]) aligns with the "
        "{seconds:.2f}-second mark of the target video.")

# the infotext entry of a generation with a first or last frame: whether the box was on
INFOTEXT = "H3 Frame instruction"
ON, OFF = "on", "off"

_WRITTEN = re.compile(r"how\s+the\s+reference\s+pictures\s+align\s+with\s+the\s+target\s+video"
                      r"|for\s+the\s+target\s+video,\s+at\s+[\d.]+\s+seconds?\s+into\s+the\s+target\s+video", re.IGNORECASE)
_SHOT = re.compile(r"\[Shot\s+(\d+)\]", re.IGNORECASE)


def written(prompt: str) -> bool:
    """Whether the prompt already has one of the lines."""
    return _WRITTEN.search(prompt) is not None


def last_shot(prompt: str) -> int:
    """The number of the prompt's final [Shot N]; 1 without shots."""
    return max((int(n) for n in _SHOT.findall(prompt)), default=1)


def line(prompt: str, first: bool, last: bool, frames: int) -> str:
    """The line for this prompt and its keyframes, or "" when there is none to add."""
    if not (first or last) or written(prompt):
        return ""
    if not last:
        return FIRST
    return (BOTH if first else LAST).format(shot=max(last_shot(prompt), 1), seconds=frames / FPS)


def add(prompt: str, first: bool, last: bool, frames: int) -> str:
    """The prompt as the text encoder reads it: the line, a blank line, then the prompt."""
    text = line(prompt, first, last, frames)
    return f"{text}\n\n{prompt.lstrip()}" if text else prompt


def pasted(params: dict) -> bool | None:
    """What a pasted infotext says about the box. A generation with a first or last frame made before the box existed
    has no entry: it ran without the line, so the box goes off and the same seed gives the same clip. None (another kind
    of generation) leaves the box as it is."""
    value = params.get(INFOTEXT)
    if value is not None:
        return str(value).strip().lower() == ON
    return False if "H3 First frame" in params or "H3 Last frame" in params else None
