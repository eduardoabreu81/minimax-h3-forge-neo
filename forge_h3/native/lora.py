"""On-the-fly LoRAs on H3's quantized layers (INT8, W4A8...) as a separate low-rank term.

Forge Neo leaves a LoRA unmerged in two cases, both as an entry in the layer's weight_function:
- Diffusion in Low Bits on "Automatic (fp16 LoRA)": an OnlineLoRAPatch on every patched layer;
- a layer that stays offloaded in system RAM (Never OOM's "always offload", or a partial load): a LowVramPatch, which
  merges that layer's patches from the model's patch table.
A quantized Linear with any weight_function dequantizes its weight and merges the LoRA at every call: the quantized
kernel is skipped and the step runs in full precision. For the H3 DiT the extension takes plain LoRA patches out of
weight_function, so the layer keeps its quantized matmul, and adds strength * alpha * up(down(x)) to its output
instead. A patch on a row range of the weight (Forge's offset, as the fused q/k/v projection takes a diffusers LoRA's
to_q / to_k / to_v, lora_keys.py) adds to those output rows only, and a SwapHalves transform (a diffusers SwiGLU
projection on mlp.fc1) becomes two such row ranges. Anything else (DoRA, LoCon mid weights, reshapes such as the PDD
head banks, other offsets or transforms, model strength, a weight backup) stays on Forge's own path.

An offloaded layer's LoRA is moved to the GPU at each call, as Forge's own LowVramPatch does, rather than kept there.

The swap lasts one DiT forward and weight_function is put back afterwards, so Forge's own state is never changed and
a new LoRA set (or none) is simply what the next forward finds.
"""

import contextlib

import torch
import torch.nn.functional as F

_applied_log = set()
# token rows per piece of a low-rank update: the update of a whole clip is tokens x output rows (32 000 x 28 672 for
# mlp.fc1 at 1344x768, 124 frames: 1.8 GB in bf16), next to the layer's own output of the same size; in pieces of this many
# rows it stays under half a gigabyte, which the script reserves (integration._reserve_low_rank)
ROWS = 8192


def piece_bytes(out_features: int, element_size: int = 2) -> int:
    """The working memory of one piece of a low-rank update for a layer with this many output rows."""
    return ROWS * int(out_features) * int(element_size)


def _add_update(out, low, up, scale, row):
    """out (the layer's output, a fresh tensor) += scale * up(low), on rows row..row + len(up) of its last axis or all of
    them, in pieces of ROWS tokens and scaled in place, so the update never holds a whole clip at once."""
    target = out if row is None else out[..., row:row + up.shape[0]]
    if target.dim() != 2 or target.shape[0] <= ROWS:
        target += F.linear(low, up).mul_(scale).to(out.dtype)
        return out
    for start in range(0, target.shape[0], ROWS):
        target[start:start + ROWS] += F.linear(low[start:start + ROWS], up).mul_(scale).to(out.dtype)
    return out


class SwapHalves:
    """A patch transform that swaps the two row halves of a LoRA's update. A diffusers SwiGLU projection (ff.net.0.proj)
    keeps its rows as (up, gate), H3's mlp.fc1 as (gate, up); Forge applies the transform to the update it merges
    (weight += transform(update)), the low-rank path below to the rows the two halves of up add to."""

    def __call__(self, update):
        return torch.cat(update.chunk(2, dim=0)[::-1], dim=0)


SWAP_HALVES = SwapHalves()


def _patch_entries(function):
    """The (strength, adapter, strength_model, offset, transform) entries a weight_function item merges, or None."""
    kind = type(function).__name__
    if kind == "OnlineLoRAPatch":
        return list(getattr(function, "patch", ()))
    if kind == "LowVramPatch":
        return list(getattr(function, "patches", {}).get(getattr(function, "key", None), ()))
    return None


def _plain_lora(entry):
    """[(down, up, scale, row)] of a plain LoRA patch entry, or None for anything else. row is the first output row the
    term adds to, None for all of them: Forge's offset (0, start, size) narrows the patched weight to rows
    start..start + size, and a SwapHalves transform sends each half of up to the other half of the rows."""
    if len(entry) != 5:
        return None
    strength, adapter, strength_model, offset, transform = entry
    if strength_model != 1.0 or (transform is not None and not isinstance(transform, SwapHalves)):
        return None
    if getattr(adapter, "name", None) != "lora":
        return None
    up, down, alpha, mid, dora_scale, reshape = (list(adapter.weights) + [None] * 6)[:6]
    if mid is not None or dora_scale is not None or reshape is not None or up.ndim != 2 or down.ndim != 2:
        return None
    row = None
    if offset is not None:
        if len(offset) != 3 or int(offset[0]) != 0 or int(offset[2]) != up.shape[0]:
            return None
        row = int(offset[1])
    scale = float(strength) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
    if transform is None:
        return [(down, up, scale, row)]
    if up.shape[0] % 2:
        return None
    half, first = up.shape[0] // 2, row or 0
    return [(down, up[half:], scale, first), (down, up[:half], scale, first + half)]


def _fits(term, module):
    """Whether a LoRA term fits the layer: one made for another shape (an adaLN LoRA of the other H3 build) stays on
    Forge's path, which reports it, instead of failing in the matmul. A term with a first row (a fused q/k/v part, a
    swapped half) has to fit inside the layer's rows."""
    down, up, _, row = term
    n_in, n_out = getattr(module, "in_features", None), getattr(module, "out_features", None)
    fits_in = n_in is None or down.shape[1] == n_in
    if n_out is None:
        fits_out = True
    elif row is None:
        fits_out = up.shape[0] == n_out
    else:
        fits_out = row + up.shape[0] <= n_out
    return fits_in and fits_out and up.shape[1] == down.shape[0]


def _plain_loras(functions, module=None):
    """(key, terms) for a weight_function made only of plain LoRAs, or None. The key changes with the LoRA set."""
    key, terms = [], []
    for function in functions:
        entries = _patch_entries(function)
        if not entries:
            return None
        for entry in entries:
            term = _plain_lora(entry)
            if term is None or not all(_fits(t, module) for t in term):
                return None
            terms += term
        key.append((id(function),) + tuple((id(entry[1]), entry[0], entry[2]) for entry in entries))
    return tuple(key), terms


class LowRankForward:
    """The layer's own forward (quantized while its weight_function is set aside) plus its LoRAs as low-rank terms."""

    def __init__(self, module):
        self.original = module.forward
        self.module = module
        self.key = None     # identities of the patches (and LoRA entries) the terms come from
        self.terms = []     # (down, up, scale, row) as Forge stores them; row None for every output row
        self.active = False
        self._cache = {}    # (device, dtype) -> [(down, up, scale, row)] ready for the input

    def set_terms(self, key, terms):
        # (down, up, scale) covers the whole output
        self.key, self.terms, self._cache = key, [tuple(term) + (None,) * (4 - len(term)) for term in terms], {}

    def __call__(self, x, *args, **kwargs):
        out = self.original(x, *args, **kwargs)
        if not self.active:
            return out
        key = (x.device, x.dtype)
        terms = self._cache.get(key)
        if terms is None:
            terms = [(down.to(x.device, x.dtype), up.to(x.device, x.dtype), scale, row)
                     for down, up, scale, row in self.terms]
            # a layer offloaded to system RAM moves its LoRA to the GPU at each call, as Forge's LowVramPatch does
            weight = getattr(self.module, "weight", None)
            if weight is None or weight.device == x.device:
                self._cache = {key: terms}
        projected = {}  # the fused q/k/v terms and the two halves of a SwapHalves share their down projection
        for down, up, scale, row in terms:
            low = projected.get(id(down))
            if low is None:
                low = projected[id(down)] = F.linear(x, down)
            # the layer's output is a fresh tensor: it takes the update in place
            out = _add_update(out, low, up, scale, row)
        return out


def _quantized_layers(diffusion_model):
    return [m for m in diffusion_model.modules() if hasattr(m, "weight_function") and getattr(m, "layout_type", None) is not None]


def reserve_bytes(unet) -> int:
    """Working memory to reserve for the on-the-fly low-rank updates of this UNet patcher's LoRAs: two pieces (the piece
    and a cast of it) of the widest quantized layer they patch; 0 when they patch none. Forge sizes the sampling memory
    from the packed latent alone and would leave no room for them."""
    diffusion_model = getattr(getattr(unet, "model", None), "diffusion_model", None)
    keys = set(getattr(unet, "weight_wrapper_patches", None) or {}) | set(getattr(unet, "patches", None) or {})
    widest = 0
    for key in keys:
        if not (isinstance(key, str) and key.startswith("diffusion_model.") and key.endswith(".weight")):
            continue
        module = diffusion_model
        for part in key[len("diffusion_model."):-len(".weight")].split("."):
            module = getattr(module, part, None)
            if module is None:
                break
        if module is not None and getattr(module, "layout_type", None) is not None:
            widest = max(widest, int(getattr(module, "out_features", 0) or 0))
    return 2 * piece_bytes(widest) if widest else 0


@contextlib.contextmanager
def low_rank(diffusion_model):
    """For one DiT forward: the quantized layers whose weight_function holds only plain LoRAs keep their quantized
    matmul plus the low-rank terms; their weight_function is put back afterwards, so Forge's own state never changes."""
    swapped = []
    for module in _quantized_layers(diffusion_model):
        functions = module.weight_function
        if not functions or getattr(module, "bias_function", None):
            continue
        hook = module.__dict__.get("forward")
        plain = _plain_loras(functions, module)
        if plain is None:
            continue
        key, terms = plain
        if not isinstance(hook, LowRankForward) or hook.key != key:
            if not isinstance(hook, LowRankForward):
                hook = LowRankForward(module)
                module.forward = hook
            hook.set_terms(key, terms)
        module.weight_function = []
        hook.active = True
        swapped.append((module, functions, hook))
    if swapped and len(swapped) not in _applied_log:
        _applied_log.add(len(swapped))
        print(f"[MiniMax H3] on-the-fly LoRA: {len(swapped)} quantized layers keep their quantized matmul, with the LoRA as a low-rank term")
    try:
        yield len(swapped)
    finally:
        for module, functions, hook in swapped:
            module.weight_function = functions
            hook.active = False
