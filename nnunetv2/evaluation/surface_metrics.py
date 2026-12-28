from functools import lru_cache
from itertools import permutations, product
from typing import Dict, Tuple

import numpy as np
from scipy.spatial import KDTree

# The ways in which a surface can pass between 2x2 pixels or 2x2x2 voxels, up to rotation, mirroring and swapping inside
# and outside. The keys have one bit per voxel, the values are the normals of the surface patches in eighths of a voxel
# face. These are the patches of https://github.com/google-deepmind/surface-distance. Its 256 cases follow from these 13
SURFACE_PATCHES = {
    2: {0b0001: [(4, 4)],
        0b0011: [(0, 8)],
        0b0110: [(4, 4)] * 2},
    3: {0b00000001: [(1, 1, 1)],
        0b00000011: [(0, 2, 2)] * 2,
        0b00000110: [(1, 1, 1)] * 2,
        0b00000111: [(1, 1, 1), (2, 2, 2), (0, 0, 4)],
        0b00001111: [(0, 0, 4)] * 2,
        0b00010110: [(1, 1, 1)] * 3,
        0b00010111: [(1, 1, 1)] * 2 + [(2, 2, 2)] * 2,
        0b00011000: [(1, 1, 1)] * 2,
        0b00011001: [(2, 2, 0)] * 2 + [(1, 1, 1)],
        0b00011011: [(2, 2, 0), (1, 1, 1), (2, 0, 2), (3, 3, 3)],
        0b00011110: [(1, 1, 1)] * 2 + [(2, 2, 2), (0, 0, 4)],
        0b00111100: [(0, 2, 2)] * 4,
        0b01101001: [(1, 1, 1)] * 4}
}


def get_bounding_boxes(seg: np.ndarray) -> Dict[int, Tuple[slice, ...]]:
    """
    Bounding boxes of all labels > 0 in seg, as slices. These are the boxes of scipy.ndimage.find_objects. Looking only
    at voxels where the label changes along the last axis makes this several times faster, and seg can have any dtype
    """
    padded = np.pad(seg, [(0, 0)] * (seg.ndim - 1) + [(1, 1)])
    flat = padded.ravel()
    changes = np.flatnonzero(flat[1:] != flat[:-1])
    starts, ends = changes[flat[changes + 1] > 0] + 1, changes[flat[changes] > 0]
    order = np.argsort(flat[starts], kind='stable')
    labels, first = np.unique(flat[starts][order], return_index=True)
    if len(labels) == 0:
        return {}
    lower, upper = [reduce(np.stack(np.unravel_index(i[order], padded.shape)), first, axis=1)
                    for reduce, i in ((np.minimum.reduceat, starts), (np.maximum.reduceat, ends))]
    lower[-1] -= 1
    upper[-1] -= 1
    return {int(l): tuple(slice(int(a), int(b) + 1) for a, b in zip(*box))
            for l, *box in zip(labels, lower.T, upper.T)}


@lru_cache(maxsize=128)
def _size_per_pattern(spacing: Tuple[float, ...]) -> np.ndarray:
    """
    Size (mm^2, or mm in 2D) of the surface inside each of the 256 possible 2x2x2 neighborhoods (16 in 2D). Bit
    x + 2 * y + 4 * z of the index stands for the voxel at position (x, y, z) of the neighborhood
    """
    dim = len(spacing)
    corners = [tuple(bit >> axis & 1 for axis in range(dim)) for bit in range(2 ** dim)]
    face = np.prod(spacing) / np.array(spacing) / 8
    sizes = np.zeros(2 ** len(corners))
    for pattern, normals in SURFACE_PATCHES[dim].items():
        for axes, flip in product(permutations(range(dim)), corners):
            moved = sum(1 << corners.index(tuple(corner[a] ^ f for a, f in zip(axes, flip)))
                        for bit, corner in enumerate(corners) if pattern >> bit & 1)
            size = sum(np.linalg.norm(np.array(n)[list(axes)] * face) for n in normals)
            sizes[[moved, len(sizes) - 1 - moved]] = size
    return sizes


@lru_cache(maxsize=128)
def _steps_within(reach: float, spacing: Tuple[float, ...]) -> Tuple[np.ndarray, np.ndarray]:
    """
    All steps on the voxel grid that are not longer than reach (mm), shortest first, and their lengths
    """
    # the small margin keeps steps that are exactly as long as reach, whatever the rounding
    most = [int(reach / s + 1e-6) for s in spacing]
    steps = np.array(list(product(*[range(-m, m + 1) for m in most])))
    lengths = np.sqrt(((steps * np.array(spacing)) ** 2).sum(1))
    order = np.argsort(lengths, kind='stable')
    order = order[lengths[order] <= reach * (1 + 1e-6)]
    return steps[order], lengths[order]


def _patterns(mask: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """
    The 2x2x2 neighborhoods of mask, see _size_per_pattern. The result has margin additional entries on every side. It
    is C contiguous, whatever the memory layout of mask
    """
    patterns = np.pad(np.ascontiguousarray(mask, dtype=np.uint8), [(m + 1, m + 1) for m in margin])
    for axis in range(mask.ndim):
        first, second = [(slice(None),) * axis + (s,) for s in (slice(None, -1), slice(1, None))]
        patterns = patterns[first] | patterns[second] << 2 ** axis
    return patterns


def _evaluate_distant_elements(elements: np.ndarray, sizes: np.ndarray, targets: np.ndarray,
                               spacing: Tuple[float, ...], size_to_cover: float,
                               tolerance: float) -> Tuple[float, float]:
    """
    elements and targets are voxel coordinates. Returns the smallest distance (mm) for which the elements that are no
    farther than that from targets add up to size_to_cover, and the total size of the elements within tolerance (mm).

    The distance to targets changes by no more than the step from one element to the next. So we look up one element per
    block of 3x3x3 voxels, which gives bounds for the others, and then only those that could change the result.
    """
    positions = elements * spacing
    tree = KDTree(targets * spacing, leafsize=64, compact_nodes=False, balanced_tree=False)

    def look_up(which):
        nearest = targets[tree.query(positions[which])[1]]
        return np.sqrt((((elements[which] - nearest) * spacing) ** 2).sum(1)), nearest * spacing

    def distance_that_covers(distances):
        order = np.argsort(distances)
        return distances[order[min(np.searchsorted(np.cumsum(sizes[order]), size_to_cover), len(order) - 1)]]

    block_index = np.ravel_multi_index((elements // 3).T, elements.max(0) // 3 + 1)
    _, first, block = np.unique(block_index, return_index=True, return_inverse=True)
    distance, nearest = look_up(first)
    # the small margin covers rounding errors
    upper = np.linalg.norm(positions - nearest[block], axis=1) + 1e-6
    lower = distance[block] - np.linalg.norm(positions - positions[first][block], axis=1) - 1e-6
    undecided = (upper >= distance_that_covers(lower)) & (lower <= distance_that_covers(upper))
    undecided |= (upper > tolerance) & (lower <= tolerance)
    upper[undecided] = look_up(undecided)[0]
    return distance_that_covers(upper), sizes[upper <= tolerance].sum()


def compute_hd95_and_nsd(mask_ref: np.ndarray, mask_pred: np.ndarray, spacing: Tuple[float, ...],
                         nsd_tolerance: float = 1., ignore_mask: np.ndarray = None) -> Tuple[float, float]:
    """
    Returns the 95th percentile of the Hausdorff distance (mm) and the normalized surface Dice at nsd_tolerance (mm).
    Both are defined as in https://github.com/google-deepmind/surface-distance: surface elements lie between the voxels
    and are weighted by their size.

    This does not need a distance transform of the image. Most surface elements have a counterpart within a few voxels,
    so we look there first. The others matter only if they make up more than 5% of a surface or if the tolerance is
    larger.

    If a structure is in neither mask, both values are nan. If it is in only one of them, HD95 is inf and NSD is 0.
    Surface elements that touch ignore_mask are not counted.

    mask_ref and mask_pred are boolean arrays of the same shape. An image with a single slice (first axis) is treated
    as 2D.
    """
    if mask_ref.ndim == 3 and mask_ref.shape[0] == 1:
        mask_ref, mask_pred, spacing = mask_ref[0], mask_pred[0], spacing[1:]
        ignore_mask = None if ignore_mask is None else ignore_mask[0]
    if ignore_mask is not None:
        mask_ref, mask_pred = mask_ref & ~ignore_mask, mask_pred & ~ignore_mask
    if not (mask_ref.any() and mask_pred.any()):
        return (np.inf, 0.) if mask_ref.any() or mask_pred.any() else (np.nan, np.nan)

    spacing = tuple(float(s) for s in spacing)
    size_per_pattern = _size_per_pattern(spacing)
    steps, lengths = _steps_within(3 * min(spacing), spacing)
    margin = steps.max(0)
    patterns = [_patterns(m, margin) for m in (mask_ref, mask_pred)]
    is_surface = [((p != 0) & (p != len(size_per_pattern) - 1)).ravel() for p in patterns]
    is_counted = is_surface
    if ignore_mask is not None:
        is_counted = [i & (_patterns(ignore_mask, margin).ravel() == 0) for i in is_surface]
    shape, strides = patterns[0].shape, np.array(patterns[0].strides)

    hd95, size_within_tolerance, size_total = 0., 0., 0.
    for this, other in ((0, 1), (1, 0)):
        elements = np.flatnonzero(is_counted[this])
        sizes = size_per_pattern[patterns[this].ravel()[elements]]
        size_total += sizes.sum()
        size_95 = 0.95 * sizes.sum() * (1 - 1e-9)
        covered, distance_95 = 0., None
        for step, length in zip(steps @ strides, lengths):
            if distance_95 is not None and length > nsd_tolerance:
                break
            found = is_surface[other][elements + step]
            size_found = sizes[found].sum()
            elements, sizes = elements[~found], sizes[~found]
            covered += size_found
            if length <= nsd_tolerance:
                size_within_tolerance += size_found
            if distance_95 is None and covered >= size_95:
                distance_95 = length
            if len(elements) == 0:
                break
        if len(elements) > 0 and (distance_95 is None or nsd_tolerance > lengths[-1]):
            elements, targets = [np.stack(np.unravel_index(i, shape), 1)
                                 for i in (elements, np.flatnonzero(is_surface[other]))]
            distance, size_found = _evaluate_distant_elements(elements, sizes, targets, spacing, size_95 - covered,
                                                              nsd_tolerance if nsd_tolerance > lengths[-1] else 0)
            size_within_tolerance += size_found
            distance_95 = distance if distance_95 is None else distance_95
        hd95 = max(hd95, distance_95)
    if size_total == 0:
        return np.nan, np.nan
    return float(hd95), float(size_within_tolerance / size_total)
