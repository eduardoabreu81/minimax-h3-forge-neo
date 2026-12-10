"""Sol-H3-VAE: H3's video encoder with a 24-layer noncausal decoder distilled from H3's, about four times faster.

WanGP ships it as one file (DeepBeepMeep/MiniMax-H3 minimax_h3/minimax_h3_sol_vae_int8_convrot): H3's encoder and
post-quant convolution with Sol's decoder, which has the keys of H3's decoder (24 blocks, no mask token). The decoder
math follows the plain PyTorch reference of Efficient-Large-Model/Sol-H3-VAE (code/sol_h3_vae/model.py,
NonCausalViTDecoder, Apache-2.0):

- it decodes whole frames, no 256-pixel tiles, and the whole clip at once, no 7-latent chunks: each native block of
  5 latents (17 frames) is attended bidirectionally;
- attention runs in windows of 5 latents x 16 x 16 tokens; odd layers shift them by 2 latents and 8 tokens, so a window
  then spans the end of one block and the start of the next;
- every block has 5 global tokens (H3's 4 registers and a zero token): they attend to their whole block, and every
  window also attends to the global tokens of the blocks it covers;
- rotary ids are local to the window (time over the 5 latents of a block, space over 16 tokens);
- the first latent of every block keeps the last of its 4 frames, as H3's decoder does, so 5k + 2 latents give the same
  17k + 5 frames.
"""

import math

import torch
import torch.nn.functional as F

from . import kernels
from .video_vae import MiniMaxH3VideoVAE, ViT3DDecoder, _rms_norm

LAYERS = 24
BLOCK = 5            # latents of a native block (17 frames)
WINDOW = 16          # tokens per side of a spatial window (256 pixels, H3's tile)
TIME_SHIFT = 2       # latents the windows of odd layers are shifted by (and WINDOW // 2 tokens in space)
FRAMES_TO_TRIM = 3   # frames the first latent of a block drops
ROWS = 8192          # token rows per projection or feed-forward call
# the attention scores one call may hold if SDPA falls back to its math path (CPU, or a mask the fast kernels refuse)
SCORE_BYTES = 512 * 2**20
# decode_memory: token rows of the model width held at once per token, and the rest (feed-forward chunks, output head)
DECODE_ROWS_PER_TOKEN = 6
DECODE_FIXED_BYTES = 2 * 2**30


def output_frames(latents: int) -> int:
    """Pixel frames of a clip of latents: 4 per latent, 1 for the first latent of every block of 5."""
    return latents * 4 - FRAMES_TO_TRIM * math.ceil(latents / BLOCK)


def compute_dtype(z: torch.Tensor) -> torch.dtype:
    """Sol's decoder was distilled in bfloat16 and its reference runs it so: a half-precision VAE runs it in bfloat16 on
    a card that has it (Ampere and newer), else in the VAE's own dtype (fp16, or fp32 with --fp32-vae)."""
    if z.dtype == torch.float16 and z.device.type == "cuda" and torch.cuda.get_device_capability(z.device)[0] >= 8:
        return torch.bfloat16
    return z.dtype


def _partition(rows, length, height, width, shift):
    """[length * height * width, ...] token rows -> [windows, length * WINDOW * WINDOW, ...], the grid shifted by
    `shift` tokens and zero-padded to whole windows."""
    rest = rows.shape[1:]
    padded_h, padded_w = -(-(height + shift) // WINDOW) * WINDOW, -(-(width + shift) // WINDOW) * WINDOW
    grid = rows.new_zeros(length, padded_h, padded_w, *rest)
    grid[:, shift:shift + height, shift:shift + width] = rows.view(length, height, width, *rest)
    nh, nw = padded_h // WINDOW, padded_w // WINDOW
    grid = grid.view(length, nh, WINDOW, nw, WINDOW, *rest).permute(1, 3, 0, 2, 4, *range(5, 5 + len(rest)))
    return grid.reshape(nh * nw, length * WINDOW * WINDOW, *rest)


def _unpartition(windows, length, height, width, shift):
    """The inverse of _partition, padding dropped: [windows, length * WINDOW * WINDOW, C] -> [length * height * width, C]."""
    padded_h, padded_w = -(-(height + shift) // WINDOW) * WINDOW, -(-(width + shift) // WINDOW) * WINDOW
    nh, nw = padded_h // WINDOW, padded_w // WINDOW
    grid = windows.view(nh, nw, length, WINDOW, WINDOW, -1).permute(2, 0, 3, 1, 4, 5).reshape(length, padded_h, padded_w, -1)
    return grid[:, shift:shift + height, shift:shift + width].reshape(length * height * width, -1)


class SolDecoder(ViT3DDecoder):
    """H3's decoder blocks (the same weights and layout), run over windows of the whole clip."""

    def __init__(self, num_layers=LAYERS, **kwargs):
        super().__init__(num_layers=num_layers, **kwargs)
        del self.mask_token

    def _rope(self, frames, height, width, odd, device, dtype):
        shift, time_shift = (WINDOW // 2, TIME_SHIFT) if odd else (0, 0)

        def local(count, offset, period):
            return ((torch.arange(count, device=device) + offset) % period + 0.5) / period * 2.0 - 1.0

        ids = torch.stack(torch.meshgrid(local(frames, time_shift, BLOCK), local(height, shift, WINDOW),
                                         local(width, shift, WINDOW), indexing="ij"), dim=-1)
        return self.pos_embed(ids.reshape(1, -1, 3).float()).to(dtype)

    @staticmethod
    def _qkv(block, x):
        """q, k, v [1, rows, heads, head_dim] of the token rows x, from the head-interleaved fused projection."""
        attn = block.attn
        weight = kernels.cast_to(block.norm1.weight, dtype=x.dtype, device=x.device)
        q, k, v = (x.new_empty(1, x.shape[0], attn.heads, attn.dim_head) for _ in range(3))
        for start in range(0, x.shape[0], ROWS):
            rows = slice(start, start + ROWS)
            qkv = attn.to_qkv(_rms_norm(x[rows], weight, block.norm1.eps))
            qkv = qkv.view(-1, attn.heads, 3, attn.dim_head)
            q[0, rows], k[0, rows], v[0, rows] = qkv.unbind(2)
        return q, k, v

    @staticmethod
    def _finish(block, x, attention):
        """x += to_out(attention) * scale1, then x += FFN(norm2(x)) * scale2, in place, a slice of rows at a time."""
        scale1 = kernels.cast_to(block.scale1, dtype=x.dtype, device=x.device)
        scale2 = kernels.cast_to(block.scale2, dtype=x.dtype, device=x.device)
        for start in range(0, x.shape[0], ROWS):
            rows = slice(start, start + ROWS)
            out = torch.addcmul(x[rows], block.attn.to_out(attention[rows]), scale1)
            x[rows] = block.ff(out, pre_norm=block.norm2, residual=out, residual_scale=scale2)

    @staticmethod
    def _attend(q, k, v, mask):
        """q [n, Lq, heads, d], k / v [n, Lk, heads, d], mask [n, Lk] or None -> [n, Lq, heads * d], a few windows per
        call so that a math-path fallback stays bounded."""
        n, lq, heads, dim_head = q.shape
        per_call = max(1, SCORE_BYTES // (heads * lq * k.shape[1] * 4))
        out = q.new_empty(n, lq, heads * dim_head)
        for start in range(0, n, per_call):
            part = slice(start, start + per_call)
            attn_mask = mask[part, None, None, :] if mask is not None else None
            result = F.scaled_dot_product_attention(q[part].transpose(1, 2), k[part].transpose(1, 2),
                                                    v[part].transpose(1, 2), attn_mask=attn_mask)
            out[part] = result.transpose(1, 2).reshape(result.shape[0], lq, heads * dim_head)
        return out

    def _layer(self, block, x, g, rope, grid, odd, last):
        """One layer over the token rows x [T * H * W, C] and the global tokens g [blocks * S, C], both updated in
        place; every q / k / v comes from the layer input."""
        frames, height, width = grid
        area, globals_per_block = height * width, self.num_register_tokens + 1
        shift, time_shift = (WINDOW // 2, TIME_SHIFT) if odd else (0, 0)
        attn = block.attn

        q, k, v = self._qkv(block, x)
        # fused per-head RMSNorm + partial split-half rope, in place, as in H3's decoder
        kernels.ck.rms_rope_split_half_(q, k, rope, attn.qk_norm_scale.to(q), epsilon=attn.eps, rot_dim=rope.shape[-3] * 2)
        qg, kg, vg = self._qkv(block, g)
        qg, kg = _rms_norm(qg, None, attn.eps), _rms_norm(kg, None, attn.eps)

        global_out = None
        if not last:
            # the global tokens of a block attend to its tokens and to themselves (the last layer's are not used)
            global_out = g.new_empty(g.shape)
            for b in range(g.shape[0] // globals_per_block):
                rows = slice(b * BLOCK * area, min((b + 1) * BLOCK, frames) * area)
                own = slice(b * globals_per_block, (b + 1) * globals_per_block)
                keys, values = torch.cat([k[0, rows], kg[0, own]]), torch.cat([v[0, rows], vg[0, own]])
                global_out[own] = self._attend(qg[:, own], keys[None], values[None], None)[0]

        # the real tokens of each window of one latent frame [windows, WINDOW ** 2]: the edge windows are partly padding
        valid = _partition(torch.ones(area, 1, dtype=torch.bool, device=x.device), 1, height, width, shift)[..., 0]
        padded = not bool(valid.all())
        for j in range(-(-(frames + time_shift) // BLOCK)):
            # a temporal window: its latents lo..hi, and the global tokens of the one or two blocks they belong to
            lo, hi = max(0, j * BLOCK - time_shift), min(frames, (j + 1) * BLOCK - time_shift)
            length, rows = hi - lo, slice(lo * area, hi * area)
            own = slice(lo // BLOCK * globals_per_block, ((hi - 1) // BLOCK + 1) * globals_per_block)
            qw = _partition(q[0, rows], length, height, width, shift)
            kw = _partition(k[0, rows], length, height, width, shift)
            vw = _partition(v[0, rows], length, height, width, shift)
            windows, shared = qw.shape[0], own.stop - own.start
            kw = torch.cat([kw, kg[:, own].expand(windows, -1, -1, -1)], dim=1)
            vw = torch.cat([vw, vg[:, own].expand(windows, -1, -1, -1)], dim=1)
            mask = None
            if padded:
                mask = torch.cat([valid.repeat(1, length), valid.new_ones(windows, shared)], dim=1)
            out = _unpartition(self._attend(qw, kw, vw, mask), length, height, width, shift)
            del qw, kw, vw
            # these rows are final for this layer: their windows are attended
            self._finish(block, x[rows], out)
        if global_out is not None:
            self._finish(block, g, global_out)

    def forward(self, z, emit, dtype=None):
        """z: [1, 24, T, H, W] after the post-quant convolution. emit(pixels [1, C, frames, 16H, 16W], float32) gets
        the decoded frames latent frame after latent frame, in order."""
        _, _, frames, height, width = z.shape
        dtype = dtype or z.dtype
        area, count = height * width, frames * height * width
        blocks = -(-frames // BLOCK)

        tokens = z[0].permute(1, 2, 3, 0).reshape(count, -1).float()
        x = torch.empty(count, self.x_embedder.out_features, dtype=dtype, device=z.device)
        with kernels.weight_and_bias(self.x_embedder, tokens) as (weight, bias):
            for start in range(0, count, ROWS):
                x[start:start + ROWS] = F.linear(tokens[start:start + ROWS], weight, bias).to(dtype)
        del tokens
        registers = kernels.cast_to(self.register_tokens, dtype=dtype, device=z.device)[0]
        g = torch.cat([registers, registers.new_zeros(1, registers.shape[-1])]).repeat(blocks, 1)

        ropes = [self._rope(frames, height, width, odd, z.device, dtype) for odd in (False, True)]
        for layer, block in enumerate(self.transformer_blocks):
            odd = layer % 2 == 1
            self._layer(block, x, g, ropes[odd], (frames, height, width), odd, layer == len(self.transformer_blocks) - 1)

        # the output head in float32, one latent frame at a time
        norm_weight = kernels.cast_to(self.norm_out.weight, dtype=torch.float32, device=z.device)
        norm_bias = kernels.cast_to(self.norm_out.bias, dtype=torch.float32, device=z.device)
        p, pt, channels = self.patch_size, self.patch_size_t, self.out_channels
        for t in range(frames):
            hidden = F.layer_norm(x[t * area:(t + 1) * area].float(), (x.shape[-1],), norm_weight, norm_bias,
                                  self.norm_out.eps)
            with kernels.weight_and_bias(self.proj_out, hidden) as (weight, bias):
                pixels = F.linear(hidden, weight, bias)
            pixels = pixels.view(height, width, channels, pt, p, p).permute(2, 3, 0, 4, 1, 5)
            pixels = pixels.reshape(1, channels, pt, height * p, width * p)
            emit(pixels[:, :, FRAMES_TO_TRIM:] if t % BLOCK == 0 else pixels)


class SolVideoVAE(MiniMaxH3VideoVAE):
    """H3's encoder with Sol's decoder; it encodes as H3's VAE and decodes whole clips."""

    label = "Sol-H3-VAE"

    def __init__(self, num_layers=LAYERS, **kwargs):
        super().__init__(num_layers=0, **kwargs)
        self.decoder = SolDecoder(patch_size=self.vae_ratio, patch_size_t=self.vae_ratio_t, in_channels=24,
                                  out_channels=3, num_layers=num_layers)

    def decode_output_shape(self, input_shape):
        b, _, t, h, w = input_shape
        return (b, self.decoder.out_channels, 1 if t == 1 else output_frames(t), h * self.vae_ratio, w * self.vae_ratio)

    def decode_memory(self, input_shape, dtype) -> int:
        """VRAM a decode works in, next to the weights: unlike H3's 256-pixel tiles, the whole clip is in flight. Per
        token the residual and its q, k and v, the windows of one temporal window gathered (about two more), plus the
        feed-forward rows, the output head and the attention."""
        _, _, t, h, w = input_shape
        tokens = (BLOCK if t == 1 else t) * h * w
        # bfloat16 in place of float16 is the same size
        size = torch.empty((), dtype=dtype).element_size()
        return int(tokens * self.decoder.x_embedder.out_features * size * DECODE_ROWS_PER_TOKEN + DECODE_FIXED_BYTES)

    def decode(self, z, output_buffer=None):
        # z: [B, 24, T_lat, H_lat, W_lat] normalized latents -> float32 pixels [B, 3, T, H, W] in [0, 1]
        shape = self.decode_output_shape(z.shape)
        z = z * self.latents_std.view(1, -1, 1, 1, 1).to(z) + self.latents_mean.view(1, -1, 1, 1, 1).to(z)
        still = z.shape[2] == 1
        if still:
            # a lone latent decodes poorly alone: one block of copies, its first frame kept, as H3's decoder does
            z = z.repeat(1, 1, BLOCK, 1, 1)
        if output_buffer is None:
            # a video goes to system RAM frame after frame, as H3's chunked decode does
            output_buffer = torch.empty(shape, dtype=torch.float32, device=z.device if still else "cpu")
        dtype = compute_dtype(z)
        for item in range(z.shape[0]):
            written = 0

            def emit(pixels, item=item):
                nonlocal written
                count = min(pixels.shape[2], shape[2] - written)
                if count > 0:
                    output_buffer[item:item + 1, :, written:written + count].copy_(
                        self._finalize_pixels(pixels[:, :, :count]))
                written += count

            self.decoder(self.post_quant_conv(z[item:item + 1]), emit, dtype)
        return output_buffer
