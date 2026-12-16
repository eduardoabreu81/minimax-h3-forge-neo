"""Progress inside a sampling step: "Step 3/20, block 24/50" in the text of Forge's progress bar.

An H3 step runs the 50 blocks of the DiT and can take minutes; Forge's bar only moves between steps. Python queues the
blocks on the GPU much faster than it runs them, so each block leaves a CUDA event behind and only the events the GPU has
reached count. Reading them never waits for the GPU: the sampling speed does not change.

A small thread writes the text twice a second while H3 samples, and takes it away at the end. Forge's step counter, which
its live preview and API read, is not touched.
"""

import threading

INTERVAL = 0.5

_tracker = None


def current():
    """The tracker of the running sampling, or None."""
    return _tracker


def _cuda_event(device):
    """A recorded event on the GPU's current stream, or None where there is none to wait for (a CPU run)."""
    if getattr(device, "type", None) != "cuda":
        return None
    import torch
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event


class Tracker:
    """The step and the blocks of the running model call. The sampling thread writes it, the watcher reads it."""

    def __init__(self, event=_cuda_event):
        self._event = event
        self._grid = (None, ())
        # replaced whole at every model call, so a reader never mixes two of them
        self._call = None

    def begin(self, sigma: float, sample_sigmas, blocks: int, device) -> None:
        """A model call starts: at this sigma of the sampler's schedule, with this many blocks."""
        if sample_sigmas is not None and self._grid[0] is not sample_sigmas:
            values = sample_sigmas.tolist() if hasattr(sample_sigmas, "tolist") else sample_sigmas
            self._grid = (sample_sigmas, tuple(float(s) for s in values))
        points = self._grid[1][:-1] if sample_sigmas is not None else ()
        step = min(range(len(points)), key=lambda i: abs(points[i] - sigma)) + 1 if points else 0
        self._call = {"step": step, "steps": len(points), "blocks": blocks, "device": device, "events": [], "done": 0}

    def block(self) -> None:
        """One more block was handed to the GPU."""
        if self._call is not None:
            self._call["events"].append(self._event(self._call["device"]))

    def text(self) -> str:
        call = self._call
        if call is None:
            return ""
        events = call["events"]
        while call["done"] < len(events) and (events[call["done"]] is None or events[call["done"]].query()):
            call["done"] += 1
        blocks = f"block {call['done']}/{call['blocks']}"
        return f"Step {call['step']}/{call['steps']}, {blocks}" if call["steps"] else blocks.capitalize()


def _shown(text: str, state) -> str:
    # Forge puts its percentage right after the text, from the second step on
    started = getattr(state, "sampling_step", 0) or getattr(state, "job_no", 0)
    return f"{text} |" if text and started else text


def _watch(tracker: Tracker, stopped: threading.Event, state, interval: float) -> None:
    global _tracker
    last = None
    try:
        # an empty job: Forge ended it, also after an error that never reached stop()
        while not stopped.wait(interval) and getattr(state, "job", "") != "":
            text = _shown(tracker.text(), state)
            # another text (a download, an extension) stays
            if text and getattr(state, "textinfo", None) in (None, last):
                state.textinfo = last = text
    except Exception as e:
        print(f"[MiniMax H3] no progress inside the steps: {e}")
    finally:
        if last is not None and getattr(state, "textinfo", None) == last:
            state.textinfo = None
        if _tracker is tracker:
            _tracker = None


_stopped = None
_thread = None


def start(state=None, interval: float = INTERVAL) -> Tracker:
    """H3 starts sampling."""
    global _tracker, _stopped, _thread
    stop()
    if state is None:
        from modules import shared
        state = shared.state
    _tracker, _stopped = Tracker(), threading.Event()
    _thread = threading.Thread(target=_watch, args=(_tracker, _stopped, state, interval), name="h3-progress", daemon=True)
    _thread.start()
    return _tracker


def stop() -> None:
    """H3 stopped sampling; the text is gone when this returns."""
    global _tracker, _stopped, _thread
    thread, stopped = _thread, _stopped
    _tracker = _stopped = _thread = None
    if stopped is not None:
        stopped.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=5)
