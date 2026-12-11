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
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import spline_filter, spline_filter1d

# scipy.ndimage._interpolation._prepad_for_spline_filter pads by this much for mode 'nearest'
SCIPY_PREPAD = 12
# memory for the float64 intermediates of the chunks being computed (the output is computed in chunks along one axis;
# with several threads each chunk gets a share, but at least MIN_CHUNK_BYTES)
CHUNK_BYTES = 64 << 20
MIN_CHUNK_BYTES = 8 << 20
# More threads than this made it slower (memory bandwidth): a 678 x 531 x 531 output took 2.1 s with 8 threads, 2.5 s
# with 16 and 3.0 s with 32 on a 16-core Ryzen 9 7950X (8.7 s with 1).
MAX_THREADS = 8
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


def _spline_coefficients(image: np.ndarray, pool: Optional[ThreadPoolExecutor], num_threads: int) -> np.ndarray:
    """
    scipy's prepadding and spline_filter(padded, 3, output=np.float64, mode='nearest'). With a pool, each axis pass is
    split into blocks along another axis and the blocks are filtered in parallel; every line is filtered on its own,
    so the coefficients are the same.
    """
    padded = np.pad(image, SCIPY_PREPAD, mode='edge')
    if pool is None or padded.ndim == 1:
        return spline_filter(padded, 3, output=np.float64, mode='nearest')
    coef = np.empty(padded.shape, dtype=np.float64)
    source = padded
    for axis in range(padded.ndim):  # as spline_filter: one axis after the other, in place after the first
        split = max((a for a in range(padded.ndim) if a != axis), key=lambda a: padded.shape[a])
        bounds = np.linspace(0, padded.shape[split], min(num_threads, padded.shape[split]) + 1).astype(int)

        def run(b, source=source, axis=axis, split=split, bounds=bounds):
            index = [slice(None)] * padded.ndim
            index[split] = slice(bounds[b], bounds[b + 1])
            spline_filter1d(source[tuple(index)], 3, axis, output=coef[tuple(index)], mode='nearest')
        list(pool.map(run, range(len(bounds) - 1)))
        source = coef
    return coef


def resize_order3(image: np.ndarray, output_shape: Sequence[int], num_threads: int = 1) -> np.ndarray:
    """
    skimage.transform.resize(image, output_shape, order=3, mode='edge', anti_aliasing=False) for a float32 image
    of any dimensionality, separably (see the module docstring). Returns float32. num_threads > 1 computes the
    prefilter and the output chunks in parallel threads (numpy and scipy release the GIL), at most MAX_THREADS; the
    result is the same.
    """
    assert image.dtype == np.float32, 'resize_order3 is for float32 images'
    output_shape = tuple(int(s) for s in output_shape)
    assert len(output_shape) == image.ndim and image.size > 0 and all(s > 0 for s in output_shape)
    if output_shape == image.shape:  # recent scipy returns the image unchanged (gh-20999), older ones interpolate
        return _skimage_resize(image, output_shape)
    num_threads = max(1, min(num_threads, MAX_THREADS))
    pool = ThreadPoolExecutor(num_threads) if num_threads > 1 else None
    try:
        coef = _spline_coefficients(image, pool, num_threads)
        tolerance = TOLERANCE * np.abs(coef).max()
        if not np.isfinite(tolerance):  # NaN or inf in the image: skimage's resize, which spreads them the same way
            return _skimage_resize(image, output_shape)
        tables = [_axis_weights(n_in, n_out) for n_in, n_out in zip(image.shape, output_shape)]
        # Axes that shrink most first, so later axes work on less data. The output is computed in chunks along the
        # first of them: a chunk takes the coefficients from its first to its last tap along that axis (a view), and
        # every value it computes belongs to its own output, so no work is repeated between chunks.
        order = sorted(range(image.ndim), key=lambda a: output_shape[a] / image.shape[a])
        chunk_axis = order[0]
        other = int(np.prod([max(coef.shape[a], output_shape[a]) for a in range(image.ndim) if a != chunk_axis]))
        budget = max(CHUNK_BYTES // num_threads, MIN_CHUNK_BYTES)
        n_chunk_axis = output_shape[chunk_axis]
        step = max(1, min(budget // (3 * 8 * other), -(-n_chunk_axis // num_threads)))
        start, weights = tables[chunk_axis]
        lo_val, hi_val = image.min(), image.max()
        out = np.empty(output_shape, dtype=np.float32)

        def compute(o0):
            o1 = min(o0 + step, n_chunk_axis)
            lo, hi = int(start[o0]), int(start[o1 - 1]) + 4
            index = [slice(None)] * image.ndim
            index[chunk_axis] = slice(lo, hi)
            part = _apply_axis(coef[tuple(index)], chunk_axis, start[o0:o1] - lo, weights[o0:o1])
            for a in order[1:]:
                part = _apply_axis(part, a, *tables[a])
            result = part.astype(np.float32)  # rounded to nearest, like scipy's cast
            # where scipy's float64 value, within tolerance of ours, could round to another float32: scipy's order
            unsure = np.nonzero((part - tolerance).astype(np.float32) != (part + tolerance).astype(np.float32))
            if len(unsure[0]):
                positions = list(unsure)
                positions[chunk_axis] = positions[chunk_axis] + o0
                result[unsure] = _scipy_sum(coef, tables, tuple(positions))
            np.clip(result, lo_val, hi_val, out=result)  # as skimage (mode 'edge': no cval to keep)
            index[chunk_axis] = slice(o0, o1)
            out[tuple(index)] = result

        chunks = range(0, n_chunk_axis, step)
        if pool is None:
            for o0 in chunks:
                compute(o0)
        else:
            list(pool.map(compute, chunks))
        return out
    finally:
        if pool is not None:
            pool.shutdown()
