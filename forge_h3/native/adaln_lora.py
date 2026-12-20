"""adaLN LoRAs across H3's two builds: a LoRA made for the full build on a pruned checkpoint, and the other way.

The full build feeds every adaLN projection s(t) = silu(time_embedder(t)), 2688 wide. A pruned build has no time
embedder: it stores adaln_t_table, the principal components c(t) of that curve on a grid of t (8 of them), and folds
the rest into its projections. With s(t) ~ [c(t), 1] @ M, where M stacks the basis and the mean of the curve, a
projection W s + b becomes (W M[:-1].T) c + (b + W M[-1]). An adaLN LoRA's down matrix reads one of the two inputs,
so it fits one build only.

- Full LoRA on a pruned checkpoint: down @ s = (down @ M[:-1].T) @ c + down @ M[-1], a down of the pruned width plus a
  constant, which up turns into an offset of the projection's bias.
- Pruned LoRA on a full checkpoint: c = (s - M[-1]) @ pinv(M[:-1]), so the down reads pinv(M[:-1]) @ s and the mean
  goes to the bias offset with a minus sign.

M is fitted by least squares from a pruned table to the full curve on the table's grid. Neither build holds both:
- a pruned checkpoint has no time embedder, so the curve comes from a full checkpoint of the same model;
- a full checkpoint gives the curve, and with it the principal components up to the sign of each one, but the
  published pruned files differ in those signs (Comfy-Org's and Wan2GP's tables of one model), so the table a
  pruned LoRA was trained on comes from a pruned checkpoint of the same model. Kijai's pruned Acc LoRAs use
  Comfy-Org's.
Both are looked up among Forge's checkpoints: four small tensors of a full file (the time embedder) or the table of a
pruned one. A counterpart is the same model when its table is the principal components of the curve up to signs: the
published pruned files are within 1e-4 of their own model's, and 1.3e-2 from the other model's (FL2VA and Ref2VA).

On the grid the conversion is exact up to the pruned build's own approximation of the curve (8 components keep all
but 1.5e-5 of it on the published FL2VA and Ref2VA files). An adaLN LoRA that cannot be converted is left out with a
message, and the rest of the LoRA applies.
"""

import copy
import functools
import math
import os
import weakref

import torch
import torch.nn.functional as F

ADALN_WEIGHT = ".adaln_proj.linear.weight"
TIME_KEYS = ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias")
# a counterpart table this close to the principal components of the curve (relative, up to column signs) comes from
# the same timestep embedding
SAME_MODEL = 1e-3
# Wan2GP's pruner marks its files; Comfy-Org's carry no metadata
WAN2GP_METADATA = "adaln_curve_centered"

_maps = weakref.WeakKeyDictionary()   # diffusion model -> {LoRA input width: (map, direction, source) or None}


# --- math ---------------------------------------------------------------------------------------------------------

def time_curve(tensors: dict, grid: int) -> torch.Tensor:
    """[grid, D] float64: the full build's adaLN input silu(time_embedder(t)) at t = i / (grid - 1), computed in fp32
    as dit.TimeEmbedder does. tensors: the time embedder's proj_in/proj_out weights and biases (TIME_KEYS)."""
    w1, b1, w2, b2 = (tensors[k].detach().to("cpu", torch.float32) for k in TIME_KEYS)
    t = torch.linspace(0.0, 1.0, grid, dtype=torch.float32)
    half = w1.shape[1] // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return F.silu(F.linear(F.silu(F.linear(emb, w1, b1)), w2, b2)).double()


def model_distance(table: torch.Tensor, curve: torch.Tensor) -> float:
    """How far a pruned table is from the principal components of a full curve on the same grid, up to the sign of
    each component (relative): ~1e-4 or less for the same model, ~1e-2 between FL2VA and Ref2VA."""
    table = table.detach().to("cpu", torch.float64)
    if table.shape[0] != curve.shape[0] or table.shape[1] > min(curve.shape):
        return math.inf
    u, s, _ = torch.linalg.svd(curve - curve.mean(0), full_matrices=False)
    scores = u[:, :table.shape[1]] * s[:table.shape[1]]
    signs = torch.where((table * scores).sum(0) < 0, -1.0, 1.0).to(torch.float64)
    return float((table - scores * signs).norm() / table.norm().clamp_min(1e-30))


def affine_map(table: torch.Tensor, curve: torch.Tensor) -> tuple[torch.Tensor, float]:
    """M [w + 1, D] float64 with curve ~ [table, 1] @ M on the grid, and the residual relative to the curve's spread."""
    c = table.detach().to("cpu", torch.float64)
    h = torch.cat([c, torch.ones(c.shape[0], 1, dtype=torch.float64)], dim=1)
    solution = torch.linalg.lstsq(h, curve).solution
    spread = (curve - curve.mean(0)).norm().clamp_min(1e-30)
    return solution, float((h @ solution - curve).norm() / spread)


def to_curve(down: torch.Tensor, amap: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A down that reads the full curve [r, D] as one that reads the pruned table [r, w], plus the constant [r]."""
    mapped = down.to(torch.float64) @ amap.T
    return mapped[:, :-1], mapped[:, -1]


def to_full(down: torch.Tensor, amap: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A down that reads the pruned table [r, w] as one that reads the full curve [r, D], plus the constant [r]."""
    encoder = torch.linalg.pinv(amap[:-1], rtol=1e-10)        # [D, w]: table ~ (curve - mean) @ encoder
    full = down.to(torch.float64) @ encoder.T
    return full, -(full @ amap[-1])


# --- Forge patches ------------------------------------------------------------------------------------------------

def _lora_factors(patch):
    """(up, down, alpha) of a plain LoRA adapter as Forge's load_lora builds it, or None."""
    if getattr(patch, "name", None) != "lora":
        return None
    up, down, alpha, mid, dora_scale, reshape = (list(patch.weights) + [None] * 6)[:6]
    if mid is not None or dora_scale is not None or reshape is not None or up.ndim != 2 or down.ndim != 2:
        return None
    return up, down, alpha


def _diff(patch):
    """The tensor of a ("diff", (tensor,)) patch, or None."""
    if isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "diff" and len(patch[1]) >= 1:
        return patch[1][0]
    return None


def input_width(patch):
    """The adaLN input width a patch of an adaLN projection's weight reads, None when the patch is no LoRA or diff."""
    factors = _lora_factors(patch)
    if factors is not None:
        return factors[1].shape[1]
    diff = _diff(patch)
    if isinstance(diff, torch.Tensor) and diff.ndim == 2:
        return diff.shape[1]
    if getattr(patch, "name", None) == "lora":
        down = patch.weights[1]
        return down.shape[-1] if isinstance(down, torch.Tensor) and down.ndim >= 2 else None
    return None


def convert_patch(patch, amap, direction):
    """(weight patch, bias offset) for the other build, or None for a patch this cannot convert (DoRA, LoCon...)."""
    move = to_curve if direction == "to_curve" else to_full
    factors = _lora_factors(patch)
    if factors is not None:
        up, down, alpha = factors
        new_down, inner = move(down, amap)
        # Forge scales up @ down by alpha / rank; the bias offset takes the same scale (the strength comes with the
        # patch, as for the weight)
        scale = float(alpha) / down.shape[0] if alpha is not None else 1.0
        converted = copy.copy(patch)
        converted.weights = (up, new_down.to(torch.float32), *patch.weights[2:])
        return converted, (up.to(torch.float64) @ inner * scale).to(torch.float32)
    diff = _diff(patch)
    if isinstance(diff, torch.Tensor) and diff.ndim == 2:
        new_diff, inner = move(diff, amap)
        return ("diff", (new_diff.to(torch.float32), *patch[1][1:])), inner.to(torch.float32)
    return None


def adaln_width(diffusion_model) -> int:
    return diffusion_model.blocks[0].adaln_proj.linear.in_features


def own_curve(diffusion_model, grid: int) -> torch.Tensor:
    embedder = diffusion_model.time_embedder
    tensors = {"proj_in.weight": embedder.proj_in.weight, "proj_in.bias": embedder.proj_in.bias,
               "proj_out.weight": embedder.proj_out.weight, "proj_out.bias": embedder.proj_out.bias}
    return time_curve(tensors, grid)


def _find_map(diffusion_model, width, counterparts):
    """(M, direction, source name, note) for an adaLN LoRA of input width `width` on this model, or (None, reason)."""
    if getattr(diffusion_model, "use_adaln_curves", False):
        table = diffusion_model.adaln_t_table
        if not is_full_width(width):
            return None, "other_rank"
        for candidate in counterparts:
            tensors = _read(candidate.time_embedder)
            if tensors is None or tensors["proj_out.weight"].shape[0] != width:
                continue
            curve = time_curve(tensors, table.shape[0])
            if model_distance(table, curve) > SAME_MODEL:
                continue
            amap, _ = affine_map(table, curve)
            return amap, "to_curve", candidate.name, ""
        return None, "no_full"
    if is_full_width(width):
        return None, "other_width"
    curve_cache = {}
    matches = []
    for candidate in counterparts:
        table = _read(candidate.table)
        if table is None or table.ndim != 2 or table.shape[1] != width:
            continue
        grid = table.shape[0]
        if grid not in curve_cache:
            curve_cache[grid] = own_curve(diffusion_model, grid)
        curve = curve_cache[grid]
        if model_distance(table, curve) <= SAME_MODEL:
            matches.append((candidate, table, curve))
    if not matches:
        return None, "no_pruned"
    # the published pruned files of one model differ in the signs of their components: Comfy-Org's first (Kijai's
    # pruned LoRAs use it), and a note when the files found disagree
    matches.sort(key=lambda m: m[0].wan2gp)
    candidate, table, curve = matches[0]
    note = ""
    if any(not _same_signs(table, other) for _, other, _ in matches[1:]):
        note = (f" (the pruned files found differ in their basis; this assumes the LoRA was made on "
                f"{candidate.name}'s)")
    amap, _ = affine_map(table, curve)
    return amap, "to_full", candidate.name, note


def _read(reader):
    try:
        return reader()
    except Exception as e:
        print(f"[MiniMax H3] could not read an H3 checkpoint for the adaLN LoRA conversion: {e}")
        return None


def _same_signs(a, b) -> bool:
    if a.shape != b.shape:
        return False
    a, b = a.to(torch.float64), b.to(torch.float64)
    return float((a - b).norm() / a.norm().clamp_min(1e-30)) <= SAME_MODEL


def is_full_width(width) -> bool:
    # the full build reads the 2688-wide time embedding, the pruned builds a table of rank 4, 8 or 64
    return width > 256


def _build(width) -> str:
    return "full" if is_full_width(width) else f"pruned (rank {width})"


def _cached_map(diffusion_model, width, counterparts):
    """_find_map, kept per model and LoRA width while the counterparts found stay the same files."""
    candidates = list(counterparts("full" if getattr(diffusion_model, "use_adaln_curves", False) else "pruned"))
    stamp = tuple(getattr(c, "stamp", c.name) for c in candidates)
    try:
        per_model = _maps.setdefault(diffusion_model, {})
    except TypeError:
        per_model = {}
    cached = per_model.get(width)
    if cached is None or cached[0] != stamp:
        cached = per_model[width] = (stamp, _find_map(diffusion_model, width, candidates))
    return cached[1]


def adapt(diffusion_model, patches: dict, filename=None, counterparts=None) -> dict:
    """Forge's LoRA patches for this H3 model (model key -> patch, as load_lora gives them) with the adaLN ones made
    for the other build converted, or left out with a message when they cannot be; every other patch is unchanged.
    counterparts(build) lists the checkpoints of a build ("full" or "pruned") to take the conversion from."""
    width = adaln_width(diffusion_model)
    mismatched = {k: v for k, v in patches.items()
                  if isinstance(k, str) and k.endswith(ADALN_WEIGHT) and input_width(v) not in (None, width)}
    if not mismatched:
        return patches
    name = os.path.basename(filename) if filename else "a LoRA"
    build = f"pruned (rank {width})" if getattr(diffusion_model, "use_adaln_curves", False) else "full"
    out = {k: v for k, v in patches.items() if k not in mismatched}
    widths = {input_width(v) for v in mismatched.values()}
    other = _build(next(iter(widths)))
    found = (None, "mixed") if len(widths) != 1 else _cached_map(diffusion_model, next(iter(widths)),
                                                                  counterparts or forge_counterparts)
    if found[0] is None:
        print(f"[MiniMax H3] {name}: its {len(mismatched)} adaLN layers are made for the {other} build of H3 and this "
              f"checkpoint is the {build} build, so they are left out and the rest of the LoRA applies. "
              f"{_advice(found[1], other)}")
        return out
    amap, direction, source, note = found
    left_out = 0
    for key, patch in mismatched.items():
        bias_key = key[: -len("weight")] + "bias"
        converted = convert_patch(patch, amap, direction)
        existing = out.get(bias_key)
        if converted is None or (existing is not None and _diff(existing) is None):
            left_out += 1
            continue
        weight_patch, offset = converted
        out[key] = weight_patch
        if existing is not None:
            offset = offset + _diff(existing).to(offset.device, torch.float32)
        out[bias_key] = ("diff", (offset,))
    done = len(mismatched) - left_out
    skipped = f"; {left_out} that are not plain LoRAs are left out" if left_out else ""
    print(f"[MiniMax H3] {name}: its adaLN layers are made for the {other} build of H3; {done} converted to this "
          f"{build} checkpoint through the time-embedding basis of {source}{note}{skipped}")
    return out


def wrap_add_patches(original, is_h3):
    """Forge's ModelPatcher.add_patches(patches, strength_patch, strength_model, *, filename, online_mode), with the
    patches for an H3 DiT (is_h3(diffusion_model)) adapted first; anything else passes untouched."""

    @functools.wraps(original)
    def add_patches(self, patches, *args, **kwargs):
        diffusion_model = getattr(getattr(self, "model", None), "diffusion_model", None)
        if isinstance(patches, dict) and patches and is_h3(diffusion_model):
            # a pi-H3 adapter's whole weights first: they replace the adaLN, so they are never converted (pi_h3.py)
            from . import pi_h3
            checked = pi_h3.check_patches(diffusion_model, patches, kwargs.get("filename"))
            patches = {} if checked is None else checked
            try:
                patches = adapt(diffusion_model, patches, kwargs.get("filename")) if patches else patches
            except Exception as e:
                print(f"[MiniMax H3] the adaLN LoRA conversion failed, the LoRA loads as it is: {e}")
        return original(self, patches, *args, **kwargs)

    return add_patches


def _advice(reason, other):
    if reason == "no_full":
        return ("Use the pruned version of the LoRA, or keep a full (non-pruned) checkpoint of the same model among "
                "Forge's checkpoints to convert them.")
    if reason == "no_pruned":
        return ("Use the full version of the LoRA, or keep the pruned checkpoint it was made for among Forge's "
                "checkpoints to convert them.")
    if reason == "mixed":
        return "Its adaLN layers mix input widths, which no H3 build has."
    return f"Use the version of the LoRA made for this build, or a checkpoint of the {other} build."


# --- counterparts among Forge's checkpoints -----------------------------------------------------------------------

class Counterpart:
    """An H3 checkpoint of either build, its tensors read on demand (the time embedder, or the pruned table)."""

    def __init__(self, path, header):
        self.path, self.name = path, os.path.basename(path)
        stat = os.stat(path)
        self.stamp = (path, stat.st_size, stat.st_mtime_ns)
        self.wan2gp = WAN2GP_METADATA in (header.get("__metadata__") or {})
        self._keys = {}
        for key in header:
            for suffix in (*(f"time_embedder.{k}" for k in TIME_KEYS), "adaln_t_table"):
                if key.endswith(suffix) and key[: -len(suffix)] in ("", "model.diffusion_model.", "diffusion_model."):
                    self._keys[suffix] = key

    @property
    def full(self):
        return all(f"time_embedder.{k}" in self._keys for k in TIME_KEYS)

    @property
    def pruned(self):
        return "adaln_t_table" in self._keys

    def _read(self, suffixes):
        from safetensors import safe_open
        with safe_open(self.path, framework="pt", device="cpu") as f:
            return {s: f.get_tensor(self._keys[s]) for s in suffixes}

    def time_embedder(self):
        if not self.full:
            return None
        tensors = self._read([f"time_embedder.{k}" for k in TIME_KEYS])
        return {k: tensors[f"time_embedder.{k}"] for k in TIME_KEYS}

    def table(self):
        return self._read(["adaln_t_table"])["adaln_t_table"] if self.pruned else None


def forge_counterparts(build):
    """The H3 checkpoints of a build ("full" or "pruned") among Forge's checkpoints (safetensors only)."""
    from modules import sd_models

    from ..models import read_header
    seen = set()
    for info in list(sd_models.checkpoints_list.values()):
        path = getattr(info, "filename", None)
        if not path or path in seen or not path.lower().endswith((".safetensors", ".sft")):
            continue
        seen.add(path)
        try:
            candidate = Counterpart(path, read_header(path))
        except Exception:
            continue
        if getattr(candidate, build):
            yield candidate
