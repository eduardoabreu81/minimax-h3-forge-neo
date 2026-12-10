"""MiniMax H3 audio-video DiT layers for Forge Neo.

Ported from ComfyUI comfy/ldm/minimax/model.py (see native.COMFYUI_COMMIT). Single-stream packed-token
transformer denoising video (24ch, patch 1x2x2) and stereo audio (32ch, 40 Hz) latents jointly, conditioned on
Qwen3-VL layer-50 hidden states. The model itself is in transformer.py.

Layers are plain torch modules: inside Forge's using_forge_operations they become Forge operations (dtype,
quantization, offload, LoRA), outside it they stay torch modules for CPU tests. ComfyUI's prefetch queue, block
replace patches and training paths are left out.
"""

import math

import torch
import torch.nn as nn

from . import half, kernels, sparse
from .layout import time_shift_sigma

# modality tags of the adaLN rows: each timestep has three rows (video, text, audio)
SEGMENT_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}


class TimeEmbedder(nn.Module):
    def __init__(self, freq_dim, hidden, out, dtype=None, device=None):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = nn.Linear(freq_dim, hidden, bias=True, dtype=dtype, device=device)
        self.proj_out = nn.Linear(hidden, out, bias=True, dtype=dtype, device=device)

    def forward(self, t):
        # t: [M] in [0, 1]; fp32 throughout, cos before sin
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.to(torch.float32)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.proj_out(nn.functional.silu(self.proj_in(emb)))


def rope_rotation_table(angles, dtype):
    """[S, rot_dim] pair angles -> [1, S, 1, rot_dim/2, 2, 2] rotation matrices."""
    half = angles.shape[-1] // 2
    ang = angles[:, :half]  # duplicated halves: [:, :half] == [:, half:]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)


class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, eps, gate_compress=False, dtype=None, device=None):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden, inner * 3, bias=False, dtype=dtype, device=device)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.out_proj = nn.Linear(inner, hidden, bias=False, dtype=dtype, device=device)
        self.to_gate_compress = None
        if gate_compress:
            # VSA gate of the FastH3 weights, unused by the dense forward
            self.to_gate_compress = nn.Linear(hidden, inner, bias=False, dtype=dtype, device=device)

    def forward(self, x, rope_freqs=None, transformer_options=None):
        sparse_attention = (transformer_options or {}).get("minimax_h3_sparse")
        if sparse_attention is not None:
            # H3's own sparse path (native/sparse.py) replaces Forge's Sparse Attention Integrated override
            if sparse_attention.eligible(self, x, rope_freqs, transformer_options):
                return sparse_attention.attention(self, x, rope_freqs, transformer_options)
            transformer_options = sparse.dense_options(transformer_options)
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            # fused per-head RMSNorm + partial split-half rope, in place on the qkv buffer
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            qw = kernels.cast_to(self.q_norm.weight, dtype=q.dtype, device=x.device)
            kw = kernels.cast_to(self.k_norm.weight, dtype=k.dtype, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            kernels.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        out = kernels.attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                                v.transpose(0, 1).unsqueeze(0), self.heads, transformer_options)
        return self.out_proj(out.squeeze(0))


class MLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=None, device=None):
        super().__init__()
        self.fc1 = nn.Linear(hidden, ffn * 2, bias=False, dtype=dtype, device=device)
        self.fc2 = nn.Linear(ffn, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        gate, up = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(nn.functional.silu(gate).mul_(up))


class AdalnProj(nn.Module):
    def __init__(self, t_dim, hidden, expand, modalities, apply_silu=True, dtype=None, device=None):
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = nn.Linear(t_dim, expand * hidden * modalities, bias=True, dtype=dtype, device=device)

    def forward(self, t_emb):
        # [M, t_dim] -> expand tensors of [M*modalities, hidden]
        x = self.linear(nn.functional.silu(t_emb) if self.apply_silu else t_emb)
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


def _mod_row(vecs, row, dtype):
    # row is a mod-row index, or a per-token LongTensor of mod-row indices
    return vecs[row].to(dtype)


def _mod_scale_shift(h, shift, scale, segments):
    # segments: [(start, stop, mod_row)] covering h contiguously
    for a, b, row in segments:
        h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
    return h


def _mod_gate(x, gate, other, segments):
    # other is the fresh attn/mlp output: accumulate the gated residual into the stream in place
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
    return x


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, eps, qk_eps, dtype=None, device=None):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, dtype=dtype, device=device)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device)

    def forward(self, x, guard=None):
        if guard is not None:
            # float16 on a float32 stream (half.py)
            x = half.attention(self.attn, half.rms_norm(self.norm1, x), None, None, guard).add_(x)
            return half.mlp(self.mlp, half.rms_norm(self.norm2, x), guard).add_(x)
        # attn/mlp outputs are fresh: accumulate residuals in place
        x = self.attn(self.norm1(x)).add_(x)
        return self.mlp(self.norm2(x)).add_(x)


class TokenRefiner(nn.Module):
    def __init__(self, num_layers, hidden, heads, head_dim, ffn, eps, qk_eps, final_eps, dtype=None, device=None):
        super().__init__()
        self.blocks = nn.ModuleList([RefinerBlock(hidden, heads, head_dim, ffn, eps, qk_eps, dtype=dtype, device=device)
                                     for _ in range(num_layers)])
        self.final_norm = nn.RMSNorm(hidden, eps=final_eps, dtype=dtype, device=device)

    def forward(self, x, guard=None):
        for block in self.blocks:
            x = block(x, guard)
        return half.rms_norm(self.final_norm, x)


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, t_dim, eps, qk_eps, apply_silu=True, adaln_dtype=None,
                 gate_compress=False, dtype=None, device=None):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, gate_compress=gate_compress, dtype=dtype, device=device)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype, device=device)

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options=None):
        guard = (transformer_options or {}).get(half.OPTION)
        if guard is not None:
            return self._forward_half(x, t_emb, mod_segments, rope_freqs, transformer_options, guard)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        attn = self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
        x = _mod_gate(x, gate_msa, attn, mod_segments)
        h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)

    def _forward_half(self, x, t_emb, mod_segments, rope_freqs, transformer_options, guard):
        # x is the float32 stream; attention and MLP run in float16 (half.py)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = _mod_scale_shift(half.rms_norm(self.norm1, x), shift_msa, scale_msa, mod_segments)
        x = _mod_gate(x, gate_msa, half.attention(self.attn, h, rope_freqs, transformer_options, guard), mod_segments)
        h = _mod_scale_shift(half.rms_norm(self.norm2, x), shift_mlp, scale_mlp, mod_segments)
        return _mod_gate(x, gate_mlp, half.mlp(self.mlp, h, guard), mod_segments)


# a sigma this close to a scheduled one is that step's own (the schedule is float32; the sampler may hand it over in
# another dtype)
PDD_SIGMA_TOLERANCE = 1e-3


def pdd_step(sigma, sample_sigmas) -> tuple[float, float]:
    """The sampler step a model call at `sigma` belongs to, as its (start, end) sigmas.

    A call at a scheduled sigma (within PDD_SIGMA_TOLERANCE) starts its step and ends at the next scheduled sigma,
    which is what ComfyUI's nearest-sigma lookup gives. A call between two scheduled sigmas, the midpoint evaluation
    of DPM2, DPM++ 2S a or DPM++ SDE, belongs to the step it lies in: the lowest scheduled sigma above it to the
    highest one below. ComfyUI rounds such a call to the nearest scheduled sigma, so one closer to its step's end
    took the heads of the following step (aoleg/pruna-P-H3-Image-forge-neo 0.18.2 caught it for the end of the
    span; the start has to follow the step too, or on the checkpoint's own grid it still lands on the next head).
    A sigma above the whole schedule starts at itself."""
    sigma = float(sigma)
    listed = sample_sigmas.detach().to(device="cpu", dtype=torch.float32).flatten().tolist()
    above = [s for s in listed if s >= sigma - PDD_SIGMA_TOLERANCE]
    below = [s for s in listed if s < sigma - PDD_SIGMA_TOLERANCE]
    start = min(above) if above else sigma
    end = max(below) if below else min(listed)
    return start, end


class FinalLayer(nn.Module):
    def __init__(self, hidden, t_dim, video_dim, audio_dim, eps, apply_silu=True, adaln_dtype=None, pdd_steps=1,
                 dtype=None, device=None):
        super().__init__()
        self.norm = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype, device=device)
        # output heads are the checkpoint's fp32 island; norm/adaln are stored at model dtype. A PDD checkpoint
        # (MiniMax-H3-Image) ships pdd_steps stacked heads; MiniMax-H3-Image has no audio head
        self.video_dim = video_dim
        self.video_out = nn.Linear(hidden, video_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)
        self.audio_out = None
        if audio_dim is not None:
            self.audio_out = nn.Linear(hidden, audio_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)

    def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, shifts, grid=None, overlap=False):
        # video_seg / audio_seg: (start, stop, row) of the target streams, where row is a mod-row index or a per-token
        # blend; audio_seg is None for MiniMax-H3-Image, which returns the video output alone. grid: the sigma grid a
        # PDD checkpoint's heads were distilled on (MiniMax-H3-Image), None for the shifted uniform grid of the Acc LoRAs.
        # overlap: a step on the grid weighs each head by the share of its interval the step covers (Wan2GP's head
        # plans, for the pDMD LoRA's schedule) rather than taking the heads between the grid points nearest its ends
        shift, scale = self.adaln_proj(t_emb)

        def mod(seg):
            a, b, row = seg
            out = half.rms_norm(self.norm, x[a:b]) * (1.0 + _mod_row(scale, row, scale.dtype)) + _mod_row(shift, row, shift.dtype)
            return out.to(torch.float32)

        # a PDD LoRA bank stacks n heads in the rows of the output projection: in the weight once Forge merged the
        # LoRA into it, otherwise in the reshape of the patch it applies at every call
        n = head_count(self.video_out, self.video_dim)
        if n == 1:
            if self.audio_out is None:
                return self.video_out(mod(video_seg))
            return self.video_out(mod(video_seg)), self.audio_out(mod(audio_seg))

        # PDD head bank: row block 0 is a full head, later blocks are offsets from it;
        # a step consumes the dt-weighted mean of the heads it spans
        if sample_sigmas is None:
            raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
        sigma_start, sigma_next = pdd_step(sigma, sample_sigmas)
        if grid is not None:
            if len(grid) != n + 1:
                raise ValueError(f"MiniMax H3: {n} PDD heads need a grid of {n + 1} sigmas, not {len(grid)}")
            plan = overlap_plan(grid, sigma_start, sigma_next) if overlap else None
            if plan is not None:
                start, stop, w = plan
                h = mod(video_seg)
                return _blend_heads(self.video_out, h, n, start, stop, w.to(h))
            # the checkpoint's own grid (ComfyUI MiniMaxH3ImageModel): the nearest grid points of the step's two sigmas
            start, stop = (min(range(n + 1), key=lambda k: abs(grid[k] - s)) for s in (sigma_start, sigma_next))
            start = min(start, n - 1)
            stop = max(stop, start + 1)
            return _grid_head(self.video_out, mod(video_seg), grid, start, stop)
        start, stop = (round(float(1.0 - time_shift_sigma(s, shifts[0], 1.0)) * n) for s in (sigma_start, sigma_next))
        start = min(start, n - 1)
        stop = max(stop, start + 1)
        return (_pdd_head(self.video_out, mod(video_seg), n, start, stop, shifts[0]),
                _pdd_head(self.audio_out, mod(audio_seg), n, start, stop, shifts[1]))


def overlap_plan(grid, high, low):
    """(start, stop, weights) of the heads of a step from sigma high down to low on a head grid (decreasing, n + 1
    sigmas for n heads): each head the step overlaps, weighted by the length of the overlap, the weights summing to
    1 (Wan2GP h3_image_head_plans). On the grid itself a step takes its one head; a step of the pDMD LoRA's schedule,
    from 1 to 0.923 say, takes all of the first interval and part of the second. None when it overlaps no interval."""
    high, low = float(high), float(low)
    overlaps = [max(0.0, min(float(grid[k]), high) - max(float(grid[k + 1]), low)) for k in range(len(grid) - 1)]
    used = [k for k, length in enumerate(overlaps) if length > 0.0]
    if not used:
        return None
    start, stop = used[0], used[-1] + 1
    total = sum(overlaps[start:stop])
    return start, stop, torch.tensor([length / total for length in overlaps[start:stop]], dtype=torch.float64)


def bank_size(patches, out_dim):
    """The heads a LoRA's reshape_weight gives an output projection of out_dim rows (a PDD head bank, Kijai's
    ComfyUI conversion of alibaba-pai's Acc LoRAs); 1 without one. patches: Forge's (strength, adapter, ...) tuples."""
    n = 1
    for patch in patches:
        weights = getattr(patch[1], "weights", None)
        reshape = weights[5] if weights is not None and len(weights) > 5 else None
        if reshape:
            n = max(n, int(reshape[0]) // out_dim)
    return n


def head_count(layer, out_dim):
    """The PDD heads of an output projection: from its weight when the LoRA is merged into it, otherwise from the
    patches Forge merges at every call (Automatic (fp16 LoRA), or a low-VRAM load)."""
    n = layer.weight.shape[0] // out_dim
    for function in getattr(layer, "weight_function", None) or ():
        if hasattr(function, "patch"):      # OnlineLoRAPatch
            n = max(n, bank_size(function.patch, out_dim))
        elif hasattr(function, "patches"):  # LowVramPatch
            n = max(n, bank_size(function.patches.get(function.key, ()), out_dim))
    return n


def _pdd_head(head, h, n, start, stop, flow_shift):
    grid = torch.linspace(1.0, 0.0, n + 1, dtype=torch.float64)
    dt = (1.0 - flow_shift * grid / (1.0 + (flow_shift - 1.0) * grid)).diff()[start:stop]
    return _blend_heads(head, h, n, start, stop, (dt / dt.sum()).to(h))


def _grid_head(head, h, grid, start, stop):
    # the step from grid[start] to grid[stop] takes the dt-weighted mean of the heads it spans
    dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    w = torch.tensor(dt, dtype=h.dtype, device=h.device) / sum(dt)
    return _blend_heads(head, h, len(grid) - 1, start, stop, w)


def _blend_heads(head, h, n, start, stop, w):
    with kernels.weight_and_bias(head, h) as (weight, bias):
        rows = weight.reshape(n, -1, weight.shape[1])
        brows = bias.reshape(n, -1)
        first = max(start, 1)
        return nn.functional.linear(h, rows[0] + torch.einsum("n,noi->oi", w[first - start:], rows[first:stop]),
                                    brows[0] + torch.einsum("n,no->o", w[first - start:], brows[first:stop]))
