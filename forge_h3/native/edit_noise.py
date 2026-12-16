"""The noise of a still image's edit. A picture grows from random noise, and the seed and the size decide that noise: an
edit made with the seed and the size that made its picture meets the very noise the picture grew from, and the model
reads the match as detail: harsh contrast and heavy colours. So the noise of an edit is shuffled, in an order that
follows from its pictures. Any seed works, the same seed and pictures still give the same edit, and the edit of an edit
is shuffled another way. The same fix as in the Qwen-Image 2.1, SenseNova, Ideogram and Ming extensions.

Not only the starting noise: the H3-Image LCM and the ancestral samplers add fresh noise at every step, from the same
seed, so both are shuffled. Text to image and video never are. Torch only, for both Forges.
"""

import hashlib
import math

import torch


def pictures_key(pictures) -> int:
    """A number that stands for an edit's pictures (tensors in [0, 1]), 0 without any."""
    if not pictures:
        return 0
    digest = hashlib.sha256()
    for picture in pictures:
        pixels = picture.detach().float().mul(255).round().clamp(0, 255).to(torch.uint8)
        digest.update(str(tuple(pixels.shape)).encode())
        digest.update(pixels.cpu().contiguous().numpy().tobytes())
    return (int.from_bytes(digest.digest()[:8], "little") >> 1) or 1


def _shuffled(noise: torch.Tensor, key: int) -> torch.Tensor:
    height, width = noise.shape[-2:]
    order = torch.randperm(height * width, generator=torch.Generator().manual_seed(key)).to(noise.device)
    return noise.flatten(-2)[..., order].reshape(noise.shape)


def shuffle(noise: torch.Tensor, key: int, video) -> torch.Tensor:
    """The noise with the positions of its picture in the order of key, each with its channels, so it stays Gaussian; 0
    changes nothing. video: the shape of the picture's latent, (batch, 24, 1, h, w). The noise is that latent, or the
    sampler's packed one, where the latent comes first and the sound's rows, which stay, after it."""
    if not key:
        return noise
    if tuple(noise.shape[-2:]) == tuple(video[-2:]) and noise.ndim == len(video):
        return _shuffled(noise, key)
    size = math.prod(video[1:])
    if noise.shape[-1] < size:
        raise ValueError(f"noise of {tuple(noise.shape)} does not hold a latent of {tuple(video)}")
    picture = noise[..., :size]
    moved = _shuffled(picture.reshape(*picture.shape[:-1], *video[1:]), key).reshape(picture.shape)
    return torch.cat([moved, noise[..., size:]], dim=-1)


class ShuffledRNG:
    """Forge Neo's ImageRNG of an edit, which every sampler draws its noise from."""

    def __init__(self, rng, key: int, video):
        self._rng, self._key, self._video = rng, key, tuple(video)

    def __getattr__(self, name):
        return getattr(self._rng, name)

    def next(self):
        return shuffle(self._rng.next(), self._key, self._video)
