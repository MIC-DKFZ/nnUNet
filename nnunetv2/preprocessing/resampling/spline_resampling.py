"""
Order-3 resampling of images as skimage.transform.resize(image, shape, order=3, mode='edge', anti_aliasing=False)
computes it, evaluated separably.

skimage hands this to scipy.ndimage.zoom(grid_mode=True, mode='nearest'). scipy pads the image by 12 voxels (edge
values), computes the cubic B-spline coefficients in float64 (spline_filter), and then sums, for every output voxel,
4**ndim coefficients, each times the product of one weight per axis. That sum is most of the time: about 15 of 17 s
for a 333 x 512 x 512 CT resampled to 333 x 575 x 575, single-threaded. The tensor-product spline is separable, so
resize_order3 applies the same weights at the same coordinates one axis at a time, 4 taps per axis.

Same as scipy and skimage: the padding, the prefilter call, the coordinates and the weights (NI_ZoomShift in scipy's
ni_interpolation.c), float64 accumulation, the cast to float32 and the clipping to the input range. Only the order of
the float64 summation differs. The result is still bit-identical to skimage's: summing in another order moves the
float64 value by at most TOLERANCE times the largest coefficient (a rigorous bound, as the weights are non-negative and
add up to 1), and that changes the float32 value only where the float64 value lies that close to a float32 rounding
midpoint. Those voxels, about 1 in 10**5, are recomputed in scipy's own summation order (_scipy_sum), which gives
scipy's float64 value bit for bit. nnunetv2/tests/test_resampling.py checks both against scipy and skimage.
Requires scipy >= 1.6 (the 12-voxel prepadding for mode 'nearest').
"""
import itertools
from typing import Sequence, Tuple

import numpy as np
from scipy.ndimage import spline_filter

# scipy.ndimage._interpolation._prepad_for_spline_filter pads by this much for mode 'nearest'
SCIPY_PREPAD = 12
# memory for the float64 intermediates of one chunk (the output is computed in chunks along one axis)
CHUNK_BYTES = 64 << 20
# Bound on |separable sum - scipy's sum| relative to the largest |coefficient|. Each is a sum of at most 4**3 products
# of a coefficient and 3 weights; with non-negative weights that add up to 1, each errs by at most about
# 70 * 2**-53 * max|coefficient|, so the two differ by at most ~1.6e-14 * max|coefficient|. 2**-44 is 3.5x that.
TOLERANCE = 2.0 ** -44


def _axis_weights(n_in: int, n_out: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    First coefficient index (in the padded array) and the 4 weights for each output position along one axis,
    computed as scipy's NI_ZoomShift does for grid_mode with the prepadding.
    """
    zoom = n_in / n_out
    cc = (np.arange(n_out, dtype=np.float64) + 0.5) * zoom - 0.5 + SCIPY_PREPAD
    fl = np.floor(cc)
    y = cc - fl
    z = 1.0 - y
    w0 = z * z * z / 6.0
    w1 = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0
    w2 = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0
    w3 = 1.0 - w0 - w1 - w2  # scipy: the weights add up to 1, the last one is what is left
    return fl.astype(np.int64) - 1, np.stack([w0, w1, w2, w3], 1)


def _apply_axis(coef: np.ndarray, axis: int, start: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """sum over t of coef[..., start + t, ...] * weights[:, t] along `axis` (float64)."""
    shape = [1] * coef.ndim
    shape[axis] = -1
    out = None
    for t in range(4):
        tap = np.take(coef, start + t, axis=axis)
        tap *= weights[:, t].reshape(shape)
        if out is None:
            out = tap
        else:
            out += tap
    return out


def _scipy_sum(coef: np.ndarray, tables, positions: Tuple[np.ndarray, ...]) -> np.ndarray:
    """
    The float64 values at the output `positions` (one index array per axis), summed as scipy's NI_ZoomShift does:
    over the 4**ndim taps in C order, each the coefficient times the weights of axis 0, 1, ... in that order.
    """
    starts = [tables[a][0][p] for a, p in enumerate(positions)]
    weights = [tables[a][1][p] for a, p in enumerate(positions)]
    total = np.zeros(len(positions[0]), dtype=np.float64)
    for taps in itertools.product(range(4), repeat=coef.ndim):
        term = coef[tuple(s + t for s, t in zip(starts, taps))]
        for w, t in zip(weights, taps):
            term = term * w[:, t]
        total += term
    return total


def _skimage_resize(image: np.ndarray, output_shape: Tuple[int, ...]) -> np.ndarray:
    from skimage.transform import resize
    return resize(image, output_shape, 3, mode='edge', anti_aliasing=False)


def resize_order3(image: np.ndarray, output_shape: Sequence[int]) -> np.ndarray:
    """
    skimage.transform.resize(image, output_shape, order=3, mode='edge', anti_aliasing=False) for a float32 image
    of any dimensionality, separably (see the module docstring). Returns float32.
    """
    assert image.dtype == np.float32, 'resize_order3 is for float32 images'
    output_shape = tuple(int(s) for s in output_shape)
    assert len(output_shape) == image.ndim and image.size > 0 and all(s > 0 for s in output_shape)
    if output_shape == image.shape:  # recent scipy returns the image unchanged (gh-20999), older ones interpolate
        return _skimage_resize(image, output_shape)
    coef = spline_filter(np.pad(image, SCIPY_PREPAD, mode='edge'), 3, output=np.float64, mode='nearest')
    tolerance = TOLERANCE * np.abs(coef).max()
    if not np.isfinite(tolerance):  # NaN or inf in the image: skimage's resize, which spreads them the same way
        return _skimage_resize(image, output_shape)
    tables = [_axis_weights(n_in, n_out) for n_in, n_out in zip(image.shape, output_shape)]
    # Axes that shrink most first, so later axes work on less data. The last axis is computed in chunks of its output
    # positions; each chunk needs only the coefficients from its first to its last tap along that axis.
    order = sorted(range(image.ndim), key=lambda a: output_shape[a] / image.shape[a])
    chunk_axis = order[-1]
    other = int(np.prod([max(coef.shape[a], output_shape[a]) for a in range(image.ndim) if a != chunk_axis]))
    step = max(1, CHUNK_BYTES // (3 * 8 * other))
    start, weights = tables[chunk_axis]
    out = np.empty(output_shape, dtype=np.float32)
    for o0 in range(0, output_shape[chunk_axis], step):
        o1 = min(o0 + step, output_shape[chunk_axis])
        lo, hi = int(start[o0]), int(start[o1 - 1]) + 4
        part = np.take(coef, np.arange(lo, hi), axis=chunk_axis)
        for a in order[:-1]:
            part = _apply_axis(part, a, *tables[a])
        part = _apply_axis(part, chunk_axis, start[o0:o1] - lo, weights[o0:o1])
        index = [slice(None)] * image.ndim
        index[chunk_axis] = slice(o0, o1)
        result = part.astype(np.float32)  # rounded to nearest, like scipy's cast
        # where scipy's float64 value, within tolerance of ours, could round to another float32: scipy's order
        unsure = np.nonzero((part - tolerance).astype(np.float32) != (part + tolerance).astype(np.float32))
        if len(unsure[0]):
            positions = list(unsure)
            positions[chunk_axis] = positions[chunk_axis] + o0
            result[unsure] = _scipy_sum(coef, tables, tuple(positions))
        out[tuple(index)] = result
    np.clip(out, image.min(), image.max(), out=out)  # as skimage (mode 'edge': no cval to keep)
    return out
