"""
Linear segmentation resampling at a cost that hardly grows with the number of labels, with exactly the output of the
per-label implementations it stands in for:

  - resample_seg_corners: resample_torch_simple's linear seg branches (_resample_seg_running_argmax, and
    _resample_seg_score_stack with legacy=True), i.e. the *_torchres plans;
  - resize_segmentation_corners: batchgenerators' resize_segmentation at order 1, which nnU-Net's default
    resampling (resample_data_or_seg) uses for segmentations.

Each reference interpolates every label's indicator over the whole volume, one interpolation per label (F.interpolate
or skimage's resize), and keeps the argmax. But linear interpolation computes an output voxel from the 2^dim input voxels around it
(its corners), and a label that does not occur at them scores exactly 0 there. So:

  1. Voxels whose corners all carry the same label: that label wins, whatever the tie-break (it scores ~1000, every
     other label 0). This is decided from the corner labels alone, one axis at a time.
  2. The other voxels (label boundaries, 1-2 % of a CT volume): every label occurring at their corners needs the
     score torch computes. Labels that never meet at a voxel's corners can share an interpolation: the indicator of
     their union equals, at the corners of a voxel, the indicator of the one of them that is there. So the labels are
     coloured such that labels meeting at some boundary voxel's corners get different colours, and each colour costs
     one F.interpolate over the volume instead of one per label. 100 anatomical structures took 6 colours.
  3. The reference's decision rule, applied to these scores at the boundary voxels.

Nothing here reproduces the interpolation arithmetic: every score is computed by the reference's own call
(F.interpolate, or skimage resize = scipy.ndimage.zoom) on exactly the input shape and layout the reference uses, and
only read where its input equals the reference's input at every voxel it is computed from. The scores are converted
and compared as the reference does (float16 for torch, float64 for skimage). This only relies on an output voxel
depending on no input voxels but its corners. Where floating point rounding could move a corner (a source coordinate
within _eps() of an integer), both neighbours count as corners (3 per axis instead of 2), which only makes the
conditions above stricter.

Several channels (in nnU-Net: the in-plane step of the torch path's separate z, where the channels are the z slices;
the skimage path resamples slice by slice and has one channel): every colour is interpolated over all channels at
once, so the result is exactly that of the running argmax over all channels (restrict_channels=False), and that of
_resample_seg_score_stack (legacy=True, which evaluates the score stack's exact expressions). The running argmax by
default interpolates each label only over the channels it occupies,
and torch's CPU bilinear kernel can compute a channel differently depending on the batch of channels it comes in
(seen for batches of 3 channels and for small outputs, a few ulp), which can tip a near tie after the float16
rounding. So for several channels the two can differ at single near-tie voxels; on 14 real separate-z cases (CT
with 100-110 labels, MRI, AMOS) they never did. Single channel inputs (the 3D path, 2D label maps) are bit-identical.

The nearest neighbour for the 'nearest' tie-break comes from the reference's own nearest interpolation of the label
map (same call, same shape: nearest-exact for torch, order 0 resize for skimage). Per-axis index tables taken from torch on thinner volumes are not the same: at an
exact .5 coordinate (2 -> 55, output 27) torch's kernels for different shapes round to different neighbours.

Covers CPU tensors and integer valued labels that fit the result dtype (supported(), resize_segmentation_supported());
anything else stays on the reference path. Order 1 only for the
skimage path: higher orders run a spline prefilter over the whole image, so an output voxel depends on all of it.
"""
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

_EPS = 1e-3


def _eps(n_in: int) -> float:
    """
    How close to an integer a source coordinate must be for a corner to possibly move. torch computes the coordinates
    in float32 (scipy in float64), so their rounding grows with the extent: about n_in * 2^-23 voxels, 5e-4 at 4096.
    _EPS covers that with a margin of 2 up to 4096, and the margin is kept beyond by growing with the extent.
    """
    return _EPS * max(1., n_in / 4096)

# torch path, measured on a CT label map (512 x 512 x 365 -> 295 x 295 x 608, 8 threads), against the reference: as
# fast at 2-3 labels, 1.4x at 4, 1.8x at 6, 3.2x at 12, 20x at 100. Below MIN_LABELS the gain is small, and the
# datasets most people train on stay on the reference path.
MIN_LABELS = 8
# skimage path: one resize costs far more than the bookkeeping here, so it pays off from 3 labels on (MRI label map
# 512 x 512 x 76 -> 253 x 253 x 223: 2 labels 1.0 vs 1.1 s, 3 labels 1.4 vs 1.1 s, 6 labels 2.4 vs 1.1 s).
MIN_LABELS_RESIZE = 3
# voxels per chunk for temporaries that would otherwise cover the whole volume
_CHUNK = 1 << 22
# boundary voxels per chunk for what is computed per corner
_BOUNDARY_CHUNK = 1 << 19
# Per boundary voxel this holds its index (4 bytes), a label rank (1 byte up to 255 labels) per colour and for the
# winner and the nearest neighbour, and a score (float16 for torch, float64 for skimage): about 13 and 19 bytes at 5
# colours. Above this many bytes per output voxel (noise-like maps) the reference is used instead, whose memory does
# not depend on the boundary; below it the corner path needs no more memory than the reference, which holds ~12 bytes
# per output voxel (torch) or ~23 (skimage: float64 best and score, winner, masks).
MAX_BOUNDARY_BYTES_PER_VOXEL = 4.0
MAX_BOUNDARY_BYTES_PER_VOXEL_RESIZE = 8.0


def supported(data: torch.Tensor, unique_values: torch.Tensor, new_shape: Sequence[int]) -> bool:
    if data.device.type != 'cpu' or len(unique_values) < MIN_LABELS or data.dtype == torch.bool:
        return False
    u = unique_values
    if u.dtype.is_floating_point and not bool(torch.all(u == torch.round(u))):
        return False
    # the labels must fit the result dtype the caller picks from the largest label (int8 below 127): where they do
    # not, the reference raises on the overflow and this path would wrap
    lo, hi = float(u.min()), float(u.max())
    return lo >= (-128 if hi < 127 else -32768) and hi <= 32767


def _axis_candidates(n_in: int, n_out: int) -> torch.Tensor:
    """
    (n_out, k) input indices along one axis that F.interpolate(linear, align_corners=False) may read for each output
    index: k = 2 (the two corners), k = 3 if some source coordinate is within _eps(n_in) of an integer r (r - 1, r, r + 1
    for those; the two corners and a duplicate for the others), k = 1 if the axis is not resampled (torch reads a
    second corner there as well, but with a weight of exactly 0).
    """
    if n_in == n_out:
        return torch.arange(n_out)[:, None]
    src = np.maximum((np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5, 0)
    i0 = np.minimum(np.floor(src), n_in - 1).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    r = np.round(src).astype(np.int64)
    # at r = 0 the two corners (0, 1) cover either outcome already, as torch clamps a negative coordinate to 0; and
    # upsampling has its first output there on every axis. At r = n_in - 1 they do not: a coordinate that is n_in - 1
    # in float64 can come out just below it in torch's float32 (2 -> 50: output 37), which reads n_in - 2 as well.
    near = (np.abs(src - r) < _eps(n_in)) & (r >= 1)
    if not near.any():
        cols = [i0, i1]
    else:
        cols = [np.where(near, r - 1, i0), np.where(near, r, i1), np.where(near, r + 1, i1)]
    return torch.from_numpy(np.clip(np.stack(cols, 1), 0, n_in - 1))


def _chunks(shape: Sequence[int], skip_dim: int):
    """(dim, start, length): slices along the outermost dim of size > 1 other than skip_dim, about _CHUNK voxels each"""
    d = next((i for i in range(len(shape)) if i != skip_dim and shape[i] > 1), 0 if skip_dim != 0 else 1)
    per = max(1, int(np.prod(shape)) // shape[d])
    step = max(1, _CHUNK // per)
    for s in range(0, shape[d], step):
        yield d, s, min(step, shape[d] - s)


def _uniform(data: torch.Tensor, tables: List[torch.Tensor], dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    data (c, *spatial): for every output voxel the label at its first corner (as dtype, which the labels must fit)
    and whether all its corners carry that label, one axis at a time (a voxel's corners are the product of the per-axis candidates). Axes that
    shrink go first so the intermediate volumes stay small, and each axis is done in chunks along another one, so
    nothing but the two results of an axis is ever allocated at full size.
    """
    nd = len(tables)
    order = [a for a in sorted(range(nd), key=lambda a: tables[a].shape[0] / data.shape[a + 1])
             if tables[a].shape[1] > 1 or tables[a].shape[0] != data.shape[a + 1]]
    val, same = data, None
    for a in order:
        t, d = tables[a], a + 1
        shape = list(val.shape)
        shape[d] = t.shape[0]
        new_val = torch.empty(shape, dtype=dtype)
        new_same = torch.empty(shape, dtype=torch.bool)
        for cd, s, n in _chunks(shape, d):
            v = val.narrow(cd, s, n)
            first = v.index_select(d, t[:, 0])
            acc = None if same is None else same.narrow(cd, s, n).index_select(d, t[:, 0])
            for j in range(1, t.shape[1]):
                eq = first == v.index_select(d, t[:, j])
                if same is not None:
                    eq.logical_and_(same.narrow(cd, s, n).index_select(d, t[:, j]))
                acc = eq if acc is None else acc.logical_and_(eq)
            new_val.narrow(cd, s, n).copy_(first)
            if acc is None:
                new_same.narrow(cd, s, n).fill_(True)
            else:
                new_same.narrow(cd, s, n).copy_(acc)
        val, same = new_val, new_same
    if same is None:  # nothing resampled, cannot happen from resample_torch_simple
        return data.to(dtype), torch.ones(data.shape, dtype=torch.bool)
    return val, same


def _greedy_colouring(n: int, edges: np.ndarray) -> np.ndarray:
    """a colour per label rank such that the ends of every edge differ; largest degree first (Welsh-Powell)"""
    nbrs = [[] for _ in range(n)]
    for a, b in edges.tolist():
        nbrs[a].append(b)
        nbrs[b].append(a)
    colour = np.full(n, -1, dtype=np.int64)
    for v in sorted(range(n), key=lambda i: -len(nbrs[i])):
        used = {colour[w] for w in nbrs[v]}
        c = 0
        while c in used:
            c += 1
        colour[v] = c
    return colour


def _add_edges(ranks: torch.Tensor, n: int, edges):
    """
    Adds the pairs of distinct labels that meet at some voxel's corners to edges; ranks (n_corners, m). edges is an
    (n, n) bool matrix, or a sorted tensor of codes a * n + b where that matrix would be large.
    """
    def add(a, b):
        nonlocal edges
        a, b = a.to(torch.int64), b.to(torch.int64)
        if edges.dtype == torch.bool:
            edges[a, b] = True
        else:
            edges = torch.unique(torch.cat((edges, a * n + b)))

    srt = torch.sort(ranks, dim=0).values
    n_distinct = 1 + (srt[1:] != srt[:-1]).sum(0)
    two = n_distinct == 2
    add(srt[0, two], srt[-1, two])
    many = torch.nonzero(n_distinct > 2).squeeze(1)
    if many.numel():
        srt = srt[:, many]
        for i in range(srt.shape[0] - 1):
            # the first corner of each run of equal labels stands for the label
            first = torch.nonzero(srt[i] != srt[i - 1]).squeeze(1) if i else torch.arange(srt.shape[1])
            for j in range(i + 1, srt.shape[0]):
                sel = first[(srt[j, first] != srt[i, first]) & (srt[j, first] != srt[j - 1, first])]
                add(srt[i, sel], srt[j, sel])
    return edges


def _colour_map(data: torch.Tensor, labels: torch.Tensor, colour_of_rank: torch.Tensor) -> torch.Tensor:
    """
    colour of every input voxel's label, (c, *spatial) int8/int16, via a lookup table in chunks. Laid out like data
    (empty_like keeps a view's strides), so that what is computed from it has the layout of what the reference
    computes from data.
    """
    lo = int(labels.min())
    dtype = torch.int8 if int(colour_of_rank.max()) < 127 else torch.int16
    lut = torch.zeros(int(labels.max()) - lo + 1, dtype=dtype)
    lut[labels - lo] = colour_of_rank.to(dtype)
    col = torch.empty_like(data, dtype=dtype)
    for cd, s, n in _chunks(data.shape, -1):
        col.narrow(cd, s, n).copy_(lut[data.narrow(cd, s, n).to(torch.int64) - lo])
    return col


class _TorchScores:
    """resample_torch's running argmax: F.interpolate of indicator * scale, float16 scores, nearest-exact sample"""
    score_dtype = torch.float16

    @property
    def max_boundary_bytes(self):
        return MAX_BOUNDARY_BYTES_PER_VOXEL

    def __init__(self, data, new_shape, torch_mode, scale):
        self.data, self.new_shape, self.mode = data, new_shape, torch_mode
        self.hi, self.zero = torch.tensor(float(scale)), torch.tensor(0.)
        self.onehot = self.out = None

    def _buffers(self):
        if self.onehot is None:
            self.onehot = torch.empty((1, *self.data.shape), dtype=torch.float32)
            self.out = torch.empty((1, self.data.shape[0], *self.new_shape), dtype=torch.float32)

    def scores(self, col_map: torch.Tensor, r: int) -> torch.Tensor:
        from nnunetv2.preprocessing.resampling.resample_torch import _interpolate_into  # it imports this module
        self._buffers()
        torch.where(col_map[None] == r, self.hi, self.zero, out=self.onehot)
        return _interpolate_into(self.onehot, self.new_shape, self.mode, out=self.out).reshape(-1)

    def nearest(self) -> torch.Tensor:
        from nnunetv2.preprocessing.resampling.resample_torch import _interpolate_into
        self._buffers()
        self.onehot.copy_(self.data[None])
        return _interpolate_into(self.onehot, self.new_shape, 'nearest-exact', out=self.out).reshape(-1)

    def free(self):
        self.onehot = self.out = None


class _TorchLegacyScores(_TorchScores):
    """
    resample_torch_simple's memefficient_seg_resampling=False branch: F.interpolate of (data == label).float() * 1000,
    float16 scores, nearest-exact sample of data.float(). Its inputs keep data's strides (a separate-z view is not
    contiguous), and the interpolation kernel can depend on them, so the same expressions are evaluated here.
    """

    def scores(self, col_map: torch.Tensor, r: int) -> torch.Tensor:
        x = (col_map[None] == r).float() * float(self.hi)
        return F.interpolate(x, self.new_shape, mode=self.mode, antialias=False)[0].reshape(-1)

    def nearest(self) -> torch.Tensor:
        return F.interpolate(self.data[None].float(), self.new_shape, mode='nearest-exact')[0].reshape(-1)


class _ScipyScores:
    """
    batchgenerators' resize_segmentation at order 1: skimage resize (scipy.ndimage.zoom, grid_mode) of each label's
    float64 indicator, mode 'edge', clipped to the input range, float64 scores; order 0 resize for the nearest
    neighbour. data is (1, *spatial).
    """
    score_dtype = torch.float64

    @property
    def max_boundary_bytes(self):
        return MAX_BOUNDARY_BYTES_PER_VOXEL_RESIZE

    def __init__(self, data, new_shape):
        self.data, self.new_shape = data, new_shape

    def scores(self, col_map: torch.Tensor, r: int) -> torch.Tensor:
        from skimage.transform import resize
        indicator = (col_map[0] == r).numpy().astype(float)
        return torch.from_numpy(resize(indicator, self.new_shape, 1, mode='edge', clip=True,
                                       anti_aliasing=False)).reshape(-1)

    def nearest(self) -> torch.Tensor:
        from skimage.transform import resize
        return torch.from_numpy(resize(self.data[0].numpy().astype(float), self.new_shape, 0, mode='edge', clip=True,
                                       anti_aliasing=False)).reshape(-1)

    def free(self):
        pass


def _corner_argmax(data: torch.Tensor, new_shape: Tuple[int, ...], seg_tiebreak: str, unique_values: torch.Tensor,
                   result_dtype: torch.dtype, backend, fallback):
    """
    The shared part of both entry points (steps 1-3 of the module docstring). data: (c, *spatial). Returns the
    (c, *new_shape) result in result_dtype, or fallback() for noise-like maps.
    """
    c = data.shape[0]
    in_shape = tuple(data.shape[1:])
    nd = len(in_shape)
    tables = [_axis_candidates(i, o) for i, o in zip(in_shape, new_shape)]

    # 1. voxels whose corners carry one label
    val, same = _uniform(data, tables, result_dtype)  # the callers checked that the labels fit result_dtype
    n_voxels = same.numel()
    m = n_voxels - int(same.sum())  # boundary voxels
    if m == 0:
        return val
    labels = unique_values.to(torch.int64)
    n = len(labels)  # also the rank that stands for 'no label'
    rank_dtype = torch.uint8 if n <= 255 else torch.int16 if n <= 32767 else torch.int32
    idx_dtype = torch.int32 if n_voxels < 2 ** 31 else torch.int64

    def too_much(n_colours):
        """what is held per boundary voxel: its index, a rank per colour, the best score, winner, nearest neighbour"""
        size = {t: torch.empty((), dtype=t).element_size() for t in (idx_dtype, rank_dtype, backend.score_dtype)}
        per_voxel = size[idx_dtype] + (n_colours + 2) * size[rank_dtype] + size[backend.score_dtype]
        return m * per_voxel > backend.max_boundary_bytes * n_voxels

    if too_much(2):
        del val, same
        return fallback()
    bidx = torch.nonzero(~same.reshape(-1)).squeeze(1).to(idx_dtype)  # flat output indices of the boundary voxels
    del same
    combos = [[]]
    for k in range(nd):
        combos = [p + [j] for p in combos for j in range(tables[k].shape[1])]

    def corner_ranks(idx):
        """(n_corners, len(idx)) ranks in labels of the labels at the corners of these output voxels"""
        coords, rem = [], idx.to(torch.int64)
        for size in reversed((c,) + new_shape):
            coords.append(rem % size)
            rem = rem // size
        coords = coords[::-1]  # channel, then the spatial axes
        per_axis = [tables[k].index_select(0, coords[k + 1]) for k in range(nd)]  # (len(idx), n_candidates) each
        ranks = torch.empty((len(combos), len(idx)), dtype=rank_dtype)
        for i, combo in enumerate(combos):
            lab = data[(coords[0],) + tuple(per_axis[k][:, j] for k, j in enumerate(combo))]
            ranks[i] = torch.searchsorted(labels, lab.to(torch.int64), out_int32=True)
        return ranks

    # 2. colours, and per boundary voxel the label of each colour at its corners (at most one, n if there is none)
    edges = torch.zeros((n, n), dtype=torch.bool) if n <= 4096 else torch.empty(0, dtype=torch.int64)
    for idx in bidx.split(_BOUNDARY_CHUNK):
        edges = _add_edges(corner_ranks(idx), n, edges)
    edges = torch.nonzero(edges) if edges.dtype == torch.bool else torch.stack((edges // n, edges % n), 1)
    colour_of_rank = torch.from_numpy(_greedy_colouring(n, edges.numpy()))
    n_colours = int(colour_of_rank.max()) + 1
    if too_much(n_colours):
        del val, bidx
        return fallback()
    rank_of_colour = torch.full((n_colours, m), n, dtype=rank_dtype)
    for s in range(0, m, _BOUNDARY_CHUNK):
        part = rank_of_colour[:, s:s + _BOUNDARY_CHUNK]
        for ranks in corner_ranks(bidx[s:s + _BOUNDARY_CHUNK]):
            part.scatter_(0, colour_of_rank[ranks.to(torch.int64)][None], ranks[None])
    col_map = _colour_map(data, labels, colour_of_rank)

    # 3. one interpolation per colour. At a boundary voxel with a label of that colour it is the reference's score of
    # that label, as the input equals the reference's input at all its corners. The reference's decision rule on these
    # scores, one colour after the other: the top score wins, and among equal ones the nearest neighbour's label if it
    # is one of them, otherwise the smallest (or the largest) label. Labels not at a voxel's corners score 0 there and
    # cannot win: every voxel has a label scoring > 0 (the indicators sum to ~1 inside the image).
    nearest = seg_tiebreak == 'nearest'
    if nearest:
        # exactly as the reference computes its nearest neighbour sample
        nn_lab = backend.nearest()
        nn = torch.empty(m, dtype=rank_dtype)
        for s in range(0, m, _BOUNDARY_CHUNK):
            lab = nn_lab.index_select(0, bidx[s:s + _BOUNDARY_CHUNK]).to(torch.int64)
            nn[s:s + _BOUNDARY_CHUNK] = torch.searchsorted(labels, lab, out_int32=True)
        del nn_lab
    best = torch.full((m,), float('-inf'), dtype=backend.score_dtype)
    win = torch.full((m,), n, dtype=rank_dtype)
    for r in range(n_colours):
        scores = backend.scores(col_map, r)
        for s in range(0, m, _BOUNDARY_CHUNK):
            sl = slice(s, s + _BOUNDARY_CHUNK)
            rank, best_s, win_s = rank_of_colour[r, sl], best[sl], win[sl]
            score = scores.index_select(0, bidx[sl]).to(best.dtype)
            tied = score == best_s
            if seg_tiebreak == 'highest':
                tied &= rank > win_s
            elif nearest:
                tied &= (rank == nn[sl]) | ((win_s != nn[sl]) & (rank < win_s))
            else:
                tied &= rank < win_s
            better = (tied | (score > best_s)) & (rank != n)
            torch.where(better, score, best_s, out=best_s)
            torch.where(better, rank, win_s, out=win_s)
        del scores
    backend.free()
    del col_map, rank_of_colour, best
    for s in range(0, m, _BOUNDARY_CHUNK):
        sl = slice(s, s + _BOUNDARY_CHUNK)
        val.view(-1)[bidx[sl].to(torch.int64)] = labels[win[sl].to(torch.int64)].to(result_dtype)
    return val


def resample_seg_corners(data: torch.Tensor, new_shape: Sequence[int], torch_mode: str, seg_tiebreak: str,
                         unique_values: torch.Tensor, result_dtype: torch.dtype, scale: float,
                         fallback=None, legacy: bool = False) -> torch.Tensor:
    """
    _resample_seg_running_argmax(data, new_shape, torch_mode, seg_tiebreak, unique_values, result_dtype, cpu), for
    torch_mode 'bilinear' / 'trilinear' and inputs where supported() holds. data: (c, *spatial). With c > 1 the
    reference is the running argmax with restrict_channels=False (see the module docstring).
    legacy=True: resample_torch_simple's memefficient_seg_resampling=False branch instead (which never restricted
    channels), bit-identical also with c > 1. fallback(): what to return for noise-like maps, by default the running
    argmax.
    """
    new_shape = tuple(int(i) for i in new_shape)
    if fallback is None:
        from nnunetv2.preprocessing.resampling.resample_torch import _resample_seg_running_argmax  # it imports us

        def fallback():
            return _resample_seg_running_argmax(data, new_shape, torch_mode, seg_tiebreak, unique_values,
                                                result_dtype, torch.device('cpu'))
    backend = (_TorchLegacyScores if legacy else _TorchScores)(data, new_shape, torch_mode, scale)
    return _corner_argmax(data, new_shape, seg_tiebreak, unique_values, result_dtype, backend, fallback)


def resize_segmentation_supported(segmentation: np.ndarray, labels: np.ndarray, new_shape: Sequence[int]) -> bool:
    """for resize_segmentation_corners: like supported(), with batchgenerators' unique_labels and its result dtype"""
    if segmentation.dtype == bool or len(labels) < MIN_LABELS_RESIZE:
        return False
    if labels.dtype.kind == 'f' and not np.all(labels == np.round(labels)):
        return False
    return float(labels.min()) >= -32768 and float(labels.max()) <= 32767


def resize_segmentation_corners(segmentation: np.ndarray, new_shape: Sequence[int], seg_tiebreak: str = 'nearest',
                                labels: np.ndarray = None) -> np.ndarray:
    """
    batchgenerators.augmentations.utils.resize_segmentation(segmentation, new_shape, order=1,
    seg_tiebreak=seg_tiebreak), bit-identical, where resize_segmentation_supported() holds. The scores are the same
    skimage resize calls on the same shapes, made once per colour instead of once per label.
    """
    from batchgenerators.augmentations.utils import resize_segmentation, unique_labels
    new_shape = tuple(int(i) for i in new_shape)
    if labels is None:
        labels = unique_labels(segmentation)
    data = torch.from_numpy(np.ascontiguousarray(segmentation))[None]
    out = _corner_argmax(
        data, new_shape, seg_tiebreak, torch.from_numpy(labels), data.dtype, _ScipyScores(data, new_shape),
        lambda: torch.from_numpy(resize_segmentation(segmentation, new_shape, 1, seg_tiebreak=seg_tiebreak))[None])
    return out[0].numpy()
