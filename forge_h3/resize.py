"""Exact area downscaling for the [H3] Output scale setting (aoleg's fork, aoleg/pruna-P-H3-Image-forge-neo 0.13.1).
Torch only, so CPU tests cover it.

Each output pixel is the mean of the source area it covers, partial pixels weighted by the share they cover
(the same result as cv2's INTER_AREA). It is applied as one weight matrix per axis, so 3/4 and 2/3 are as exact
as 1/2 and 1/4. torch's own "area" mode is adaptive average pooling, which at 3/4 averages uneven windows of one and
two pixels and leaves a faint grid.
"""

from fractions import Fraction

import torch


def scaled_size(size: int, scale) -> int:
    """The side after scaling: the nearest whole pixel, at least 1 (2/3 of 4096 is 2731)."""
    return max(int(round(size * Fraction(scale))), 1)


def area_matrix(size_in: int, size_out: int, dtype=torch.float32, device=None) -> torch.Tensor:
    """(size_out, size_in): row j holds the share of each source pixel in output pixel j, which covers the source
    interval [j * r, (j + 1) * r) with r = size_in / size_out. Every row sums to 1."""
    edges = torch.arange(size_out + 1, dtype=torch.float64) * (size_in / size_out)
    start, stop = edges[:-1, None], edges[1:, None]
    pixel = torch.arange(size_in, dtype=torch.float64)[None, :]
    overlap = (torch.minimum(stop, pixel + 1) - torch.maximum(start, pixel)).clamp(min=0.0)
    return (overlap / (stop - start)).to(dtype=dtype, device=device)


def area_resize(image: torch.Tensor, scale) -> torch.Tensor:
    """(..., H, W) shrunk by `scale` (at most 1) on both axes with an exact area filter."""
    if Fraction(scale) >= 1:
        return image
    height, width = image.shape[-2:]
    return area_resize_to(image, scaled_size(height, scale), scaled_size(width, scale))


def area_resize_to(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(..., H, W) shrunk to (height, width), each at most the source's, with the same exact area filter; the two axes
    may shrink by slightly different factors (a canvas rounded to 32 pixels back to the requested size)."""
    source_height, source_width = image.shape[-2:]
    if (height, width) == (source_height, source_width):
        return image
    if height > source_height or width > source_width:
        raise ValueError(f"area_resize_to only shrinks: {source_width}x{source_height} to {width}x{height}")
    rows = area_matrix(source_height, height, image.dtype, image.device)
    cols = area_matrix(source_width, width, image.dtype, image.device)
    return rows @ image @ cols.T
