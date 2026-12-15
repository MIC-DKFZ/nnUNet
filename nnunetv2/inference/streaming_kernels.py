"""
Triton kernels for nnUNetPredictorStreaming. Both reproduce the predictor's torch path bit for bit, for an fp16 and an
fp32 ring; the predictor uses them on CUDA when Triton imports (no Windows wheels) and kernels_selftest passes for the
ring dtype (compute capability >= 7.0, both kernels bit-identical, no exception), and keeps the torch path otherwise.
Triton launches a kernel on the calling thread's current CUDA device, so both wrappers make the device of their tensors
current for the launch: a predictor on cuda:1 works while cuda:0 is current.
Tests: nnunetv2/tests/test_predict_streaming_kernels.py.

accumulate_: ring_slice += pred * gaussian in one pass instead of two, with torch's roundings: round16(pred * g)
    (pred and g are fp16), then ring + . rounded to the ring dtype -> identical to `pred.mul_(g); ring_slice += pred`.
    pred is read through its strides (a permuted network output, a ring-wrap segment of it), not copied first. When
    its last axis is not the unit-stride one (slab axis = the last xyz axis), the kernel works on (slab, last) tiles,
    so that both the pred loads and the ring stores are coalesced.
emit_argmax: one target plane straight from the ring, the torch emit's arithmetic operation for operation:
    normalisation in the ring dtype (IEEE fp32 divide, rounded to fp16 for an fp16 ring; with fp16 inputs the kernels
    get the same quotient from one reciprocal per voxel and a multiply plus a correction step per channel, see
    _norm), bilinear per source slice
    with ATen's coordinate rule and the fma contraction nvcc applied when it compiled ATen's upsample_bilinear2d, slab
    blend with float32(1 - w), and the first-maximum argmax as a running max over channels -> uint8/int16 labels.
    Nothing C-sized exists at output resolution (the torch path holds ~3 (C, target cross-section) fp32 planes). The
    contraction pattern is a property of the torch build, hence kernels_selftest.
emit_features / head_apply: the feature ring's plane (the ring holds decoder features, the output layer is linear):
    the same normalisation (fp32), bilinear and blend applied to the features, then logits = b + W u in a fixed order
    of fused multiply-adds and the argmax / region threshold, in one kernel: no fp32 logit slices (C x source
    cross-section) and no separate GEMM. head_apply is that head alone, for the torch emit (probability export), so
    the segmentation is the same with and without export.
emit_regions: the same plane for region-based (sigmoid) models: the same per-channel values, then the ordered
    threshold of the torch emit instead of the argmax: each voxel gets the label of the last region (channel order =
    regions_class_order) whose value is > 0 (sigmoid > 0.5), background where there is none.
"""
import numpy as np
import torch
import triton
import triton.language as tl
from torch.cuda import device as cuda_device


@triton.jit
def _accumulate_rows(ring, pred, g, x, m, c, z, y, rs_c, rs_z, rs_y, ps_c, ps_z, ps_y, ps_x, gs_z, gs_y, gs_x):
    p = tl.load(pred + c * ps_c + z * ps_z + y * ps_y + x * ps_x, mask=m).to(tl.float32)
    gv = tl.load(g + z * gs_z + y * gs_y + x * gs_x, mask=m).to(tl.float32)
    prod = (p * gv).to(tl.float16).to(tl.float32)
    off = c * rs_c + z * rs_z + y * rs_y + x
    r = tl.load(ring + off, mask=m).to(tl.float32)
    tl.store(ring + off, (r + prod).to(ring.dtype.element_ty), mask=m)          # fp16 ring: round; fp32: as is


@triton.jit
def _accumulate_kernel(ring_ptr, pred_ptr, g_ptr, rs_c, rs_z, rs_y, ps_c, ps_z, ps_y, ps_x, gs_z, gs_y, gs_x, n_zy,
                       P1: tl.constexpr, P2: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)         # one (channel, z, y) row of the patch; int64: rings exceed 2^31
    c = row // n_zy
    zy = row % n_zy
    z = zy // P1
    y = zy % P1
    x = tl.arange(0, BLOCK)
    _accumulate_rows(ring_ptr, pred_ptr, g_ptr, x, x < P2, c, z, y, rs_c, rs_z, rs_y, ps_c, ps_z, ps_y, ps_x, gs_z,
                     gs_y, gs_x)


@triton.jit
def _accumulate_tiles_kernel(ring_ptr, pred_ptr, g_ptr, rs_c, rs_z, rs_y, ps_c, ps_z, ps_y, ps_x, gs_z, gs_y, gs_x,
                             P0, P1, P2, BZ: tl.constexpr, BX: tl.constexpr):
    cy = tl.program_id(0).to(tl.int64)          # one (channel, y) pair, a (BZ, BX) tile of its (z, x) plane
    c = cy // P1
    y = cy % P1
    z = (tl.program_id(1) * BZ + tl.arange(0, BZ)).to(tl.int64)[:, None]
    x = (tl.program_id(2) * BX + tl.arange(0, BX))[None, :]
    _accumulate_rows(ring_ptr, pred_ptr, g_ptr, x, (z < P0) & (x < P2), c, z, y, rs_c, rs_z, rs_y, ps_c, ps_z, ps_y,
                     ps_x, gs_z, gs_y, gs_x)


def accumulate_(ring_slice: torch.Tensor, pred: torch.Tensor, gaussian: torch.Tensor):
    """ring_slice (C, a, b, c) fp16 or fp32 view with unit last stride; pred (C, a, b, c) and gaussian (a, b, c) fp16
    views with any strides (read in place, no copies)."""
    C, P0, P1, P2 = pred.shape
    assert ring_slice.stride(3) == 1 and ring_slice.dtype in (torch.float16, torch.float32)
    assert pred.dtype == gaussian.dtype == torch.float16 and gaussian.shape == pred.shape[1:]
    args = (ring_slice, pred, gaussian, *ring_slice.stride()[:3], *pred.stride(), *gaussian.stride())
    with cuda_device(ring_slice.device):             # Triton launches on the current device and its stream
        if pred.stride(3) == 1 or P2 == 1:           # rows along the last axis are contiguous in pred and ring
            _accumulate_kernel[(C * P0 * P1,)](*args, P0 * P1, P1=P1, P2=P2, BLOCK=triton.next_power_of_2(P2),
                                               enable_fp_fusion=False)
        else:                                        # (z, x) tiles: Triton transposes between pred and ring layouts
            grid = (C * P1, triton.cdiv(P0, 64), triton.cdiv(P2, 128))
            _accumulate_tiles_kernel[grid](*args, P0, P1, P2, BZ=64, BX=128, num_warps=8, enable_fp_fusion=False)


def bilinear_tables(src_len: int, dst_len: int, device, select: torch.Tensor = None):
    """Per output index: (i0, i1, lambda1) exactly as ATen's upsample_bilinear2d (align_corners=False) computes them:
    scale = float32(src) / float32(dst), source coordinate = fma(scale, dst + 0.5, -0.5) (nvcc contracts that line;
    one rounding), clamped at 0. With `select` (separate-z axis in the cross-section: nearest source index per output)
    lambda1 = 0."""
    if select is not None:
        idx = select.to(device=device, dtype=torch.int32)
        return idx, idx, torch.zeros(len(idx), dtype=torch.float32, device=device)
    scale = np.float32(np.float32(src_len) / np.float32(dst_len))
    d = np.arange(dst_len, dtype=np.float32)
    src = (np.float64(scale) * (d + np.float32(0.5)).astype(np.float64) - 0.5).astype(np.float32)   # = fma
    src = np.maximum(src, np.float32(0))
    i0 = src.astype(np.int32)
    i1 = np.where(i0 < src_len - 1, i0 + 1, i0).astype(np.int32)
    lam1 = (src - i0.astype(np.float32)).astype(np.float32)
    return tuple(torch.from_numpy(x).to(device) for x in (i0, i1, lam1))


@triton.jit
def _recip(npred, FP16_IN: tl.constexpr):
    """The correctly rounded 1 / npred that _norm needs for fp16 inputs; computed once per voxel, not per channel."""
    if FP16_IN:
        return tl.math.div_rn(1.0, npred)
    return npred


@triton.jit
def _norm(value, npred, rcp, FP16_IN: tl.constexpr, ROUND16: tl.constexpr):
    """torch's division: the IEEE fp32 quotient value / npred, rounded to fp16 if ROUND16 (an fp16 logit ring).
    FP16_IN (value and npred are fp16 numbers): the same quotient without a divide per channel. q0 = value * rcp with
    rcp = RN(1 / npred), then one correction step (Markstein): the remainder value - q0 * npred is exact as an fma, and
    q0 + remainder * rcp rounds to the correctly rounded quotient. Checked bitwise against the IEEE divide for every
    fp16 value and every positive fp16 npred, fp32 and fp16-rounded results (test_norm_matches_ieee_division). A zero
    remainder keeps q0 (exact; this also keeps the sign of -0). fp32 inputs keep the divide: their range is not
    bounded, and the remainder can underflow for tiny values."""
    if FP16_IN:
        q0 = value * rcp
        rem = tl.fma(-q0, npred, value)
        q = tl.where(rem == 0., q0, tl.fma(rem, rcp, q0))
    else:
        q = tl.math.div_rn(value, npred)
    if ROUND16:
        q = q.to(tl.float16).to(tl.float32)
    return q


@triton.jit
def _bilinear_norm(lp, base, oaa, oab, oba, obb, naa, nab, nba, nbb, raa, rab, rba, rbb, m, h0, h1, w0, w1,
                   FP16_IN: tl.constexpr, ROUND16: tl.constexpr):
    """One channel of one source slice: normalisation as torch's division (_norm), then ATen's bilinear expression
    with nvcc's contraction: fma(h0, fma(w0, a, w1*b), h1*fma(w0, c, w1*d))."""
    a = _norm(tl.load(lp + base + oaa, mask=m, other=0.).to(tl.float32), naa, raa, FP16_IN, ROUND16)
    b = _norm(tl.load(lp + base + oab, mask=m, other=0.).to(tl.float32), nab, rab, FP16_IN, ROUND16)
    c = _norm(tl.load(lp + base + oba, mask=m, other=0.).to(tl.float32), nba, rba, FP16_IN, ROUND16)
    d = _norm(tl.load(lp + base + obb, mask=m, other=0.).to(tl.float32), nbb, rbb, FP16_IN, ROUND16)
    return tl.fma(h0, tl.fma(w0, a, w1 * b), h1 * tl.fma(w0, c, w1 * d))


@triton.jit
def _emit_kernel(l0_ptr, l1_ptr, n0_ptr, n1_ptr, out_ptr, best_ptr, lab_ptr, a0_ptr, a1_ptr, al_ptr, b0_ptr, b1_ptr,
                 bl_ptr, w, wc, C, ls_c, ls_y, ns_y, T1, BLOCK: tl.constexpr, BLEND: tl.constexpr,
                 STORE_BEST: tl.constexpr, RING_FP16: tl.constexpr, REGIONS: tl.constexpr):
    t0 = tl.program_id(0)
    t1 = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = t1 < T1
    ya = tl.load(a0_ptr + t0)
    yb = tl.load(a1_ptr + t0)
    h1 = tl.load(al_ptr + t0)
    h0 = 1.0 - h1
    xa = tl.load(b0_ptr + t1, mask=m, other=0)
    xb = tl.load(b1_ptr + t1, mask=m, other=0)
    w1 = tl.load(bl_ptr + t1, mask=m, other=0.)
    w0 = 1.0 - w1
    oaa = ya * ls_y + xa
    oab = ya * ls_y + xb
    oba = yb * ls_y + xa
    obb = yb * ls_y + xb
    n0aa = tl.load(n0_ptr + ya * ns_y + xa, mask=m, other=1.).to(tl.float32)
    n0ab = tl.load(n0_ptr + ya * ns_y + xb, mask=m, other=1.).to(tl.float32)
    n0ba = tl.load(n0_ptr + yb * ns_y + xa, mask=m, other=1.).to(tl.float32)
    n0bb = tl.load(n0_ptr + yb * ns_y + xb, mask=m, other=1.).to(tl.float32)
    n1aa = tl.load(n1_ptr + ya * ns_y + xa, mask=m, other=1.).to(tl.float32)
    n1ab = tl.load(n1_ptr + ya * ns_y + xb, mask=m, other=1.).to(tl.float32)
    n1ba = tl.load(n1_ptr + yb * ns_y + xa, mask=m, other=1.).to(tl.float32)
    n1bb = tl.load(n1_ptr + yb * ns_y + xb, mask=m, other=1.).to(tl.float32)
    r0aa, r0ab = _recip(n0aa, RING_FP16), _recip(n0ab, RING_FP16)    # per voxel, shared by all channels
    r0ba, r0bb = _recip(n0ba, RING_FP16), _recip(n0bb, RING_FP16)
    r1aa, r1ab = _recip(n1aa, RING_FP16), _recip(n1ab, RING_FP16)
    r1ba, r1bb = _recip(n1ba, RING_FP16), _recip(n1bb, RING_FP16)
    best = tl.full([BLOCK], float('-inf'), tl.float32)
    arg = tl.zeros([BLOCK], tl.int32)
    for c in range(0, C):
        base = c.to(tl.int64) * ls_c            # ring channel stride * C can exceed 2^31 (126 classes, large images)
        v = _bilinear_norm(l0_ptr, base, oaa, oab, oba, obb, n0aa, n0ab, n0ba, n0bb, r0aa, r0ab, r0ba, r0bb, m, h0,
                           h1, w0, w1, RING_FP16, RING_FP16)
        if BLEND:                               # torch: (1 - w) * sl0 + w * sl1, three separately rounded ops
            v1 = _bilinear_norm(l1_ptr, base, oaa, oab, oba, obb, n1aa, n1ab, n1ba, n1bb, r1aa, r1ab, r1ba, r1bb, m,
                                h0, h1, w0, w1, RING_FP16, RING_FP16)
            v = wc * v + w * v1
        if REGIONS:                             # torch: seg[v > 0] = label, region by region (the last one wins)
            arg = tl.where(v > 0., tl.load(lab_ptr + c), arg)
        else:
            upd = v > best                      # strict: first maximum wins, as torch.argmax
            best = tl.where(upd, v, best)
            arg = tl.where(upd, c, arg)
    tl.store(out_ptr + t0 * T1 + t1, arg.to(out_ptr.dtype.element_ty), mask=m)
    if STORE_BEST:                              # self-test only: the winning value, for a bitwise comparison
        tl.store(best_ptr + t0 * T1 + t1, best, mask=m)


def _launch_emit(l0, l1, n0, n1, w, blend, tab0, tab1, out, block, best, region_labels):
    C = l0.shape[0]
    T0, T1 = out.shape
    assert l0.stride() == l1.stride() and l0.stride(2) == 1 and n0.stride() == n1.stride() and n0.stride(1) == 1
    assert l0.dtype == l1.dtype == n0.dtype == n1.dtype and l0.dtype in (torch.float16, torch.float32)
    assert out.is_contiguous()
    if region_labels is not None:
        assert region_labels.dtype == torch.int32 and region_labels.shape == (C,) and region_labels.is_contiguous()
        assert region_labels.device == out.device
    grid = (T0, triton.cdiv(T1, block))
    # torch multiplies a float32 tensor by the python double (1.0 - w) rounded to float32, not by 1 - float32(w)
    with cuda_device(out.device):                    # Triton launches on the current device and its stream
        _emit_kernel[grid](l0, l1, n0, n1, out, out if best is None else best,
                           out if region_labels is None else region_labels, *tab0, *tab1, float(w), float(1.0 - w),
                           C, l0.stride(0), l0.stride(1), n0.stride(0), T1, BLOCK=block, BLEND=bool(blend),
                           STORE_BEST=best is not None, RING_FP16=l0.dtype == torch.float16,
                           REGIONS=region_labels is not None, enable_fp_fusion=False)


def emit_argmax(l0: torch.Tensor, l1: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, w: float, blend: bool,
                tab0, tab1, out: torch.Tensor, block: int = 128, best: torch.Tensor = None):
    """One target plane, bit-identical to the torch emit of nnUNetPredictorStreaming (this torch build; see
    selftest). l0/l1: (C, s0, s1) ring views (unit last stride, same strides); n0/n1: (s0, s1); all four fp16 or
    all four fp32 (the ring dtype); out (T0, T1) uint8/int16. blend=False: the plane copies source slice 0 (i0 == i1)."""
    _launch_emit(l0, l1, n0, n1, w, blend, tab0, tab1, out, block, best, None)


def emit_regions(l0: torch.Tensor, l1: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, w: float, blend: bool,
                 tab0, tab1, region_labels: torch.Tensor, out: torch.Tensor, block: int = 128):
    """emit_argmax for region-based (sigmoid) models: region_labels (C,) int32 on the device holds the label painted
    for each channel (regions_class_order); a voxel gets the label of the last channel whose value is > 0, else 0.
    Bit-identical to the torch emit (nnUNetPredictorStreaming._reduce_to_seg) for the same per-channel values."""
    _launch_emit(l0, l1, n0, n1, w, blend, tab0, tab1, out, block, None, region_labels)


@triton.jit
def _head_acc(acc, w_ptr, cc, mc, KF, k, u):
    """acc[c, :] = fma(W[c, k], u, acc[c, :]): one feature's share of the logits, the order both kernels share."""
    wv = tl.load(w_ptr + cc * KF + k, mask=mc, other=0.)
    return tl.fma(wv[:, None], u[None, :], acc)


@triton.jit
def _argmax_or_regions(acc, cc, mc, lab_ptr, m, REGIONS: tl.constexpr):
    """Labels of a (CP, BLOCK) logit tile: first maximum (torch.argmax; NaN never wins), or the last region > 0."""
    if REGIONS:
        lastc = tl.max(tl.where((acc > 0.) & mc[:, None], cc[:, None], -1), axis=0)
        hit = lastc >= 0
        arg = tl.where(hit, tl.load(lab_ptr + lastc, mask=hit & m, other=0), 0)
        best = tl.zeros_like(lastc).to(tl.float32)
    else:
        vv = tl.where(mc[:, None] & (acc == acc), acc, float('-inf'))
        best = tl.max(vv, axis=0)
        arg = tl.min(tl.where(vv == best[None, :], cc[:, None], 1 << 30), axis=0)
        arg = tl.where(best == float('-inf'), 0, arg)
    return arg, best


@triton.jit
def _emit_feat_kernel(f0_ptr, f1_ptr, n0_ptr, n1_ptr, w_ptr, b_ptr, out_ptr, best_ptr, lab_ptr, a0_ptr, a1_ptr, al_ptr,
                      b0_ptr, b1_ptr, bl_ptr, w, wc, KF, C, fs_c, fs_y, ns_y, T1, BLOCK: tl.constexpr,
                      CP: tl.constexpr, BLEND: tl.constexpr, STORE_BEST: tl.constexpr, REGIONS: tl.constexpr,
                      FP16_IN: tl.constexpr):
    t0 = tl.program_id(0)
    t1 = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = t1 < T1
    ya = tl.load(a0_ptr + t0)
    yb = tl.load(a1_ptr + t0)
    h1 = tl.load(al_ptr + t0)
    h0 = 1.0 - h1
    xa = tl.load(b0_ptr + t1, mask=m, other=0)
    xb = tl.load(b1_ptr + t1, mask=m, other=0)
    w1 = tl.load(bl_ptr + t1, mask=m, other=0.)
    w0 = 1.0 - w1
    oaa = ya * fs_y + xa
    oab = ya * fs_y + xb
    oba = yb * fs_y + xa
    obb = yb * fs_y + xb
    n0aa = tl.load(n0_ptr + ya * ns_y + xa, mask=m, other=1.).to(tl.float32)
    n0ab = tl.load(n0_ptr + ya * ns_y + xb, mask=m, other=1.).to(tl.float32)
    n0ba = tl.load(n0_ptr + yb * ns_y + xa, mask=m, other=1.).to(tl.float32)
    n0bb = tl.load(n0_ptr + yb * ns_y + xb, mask=m, other=1.).to(tl.float32)
    n1aa = n0aa
    n1ab = n0ab
    n1ba = n0ba
    n1bb = n0bb
    if BLEND:
        n1aa = tl.load(n1_ptr + ya * ns_y + xa, mask=m, other=1.).to(tl.float32)
        n1ab = tl.load(n1_ptr + ya * ns_y + xb, mask=m, other=1.).to(tl.float32)
        n1ba = tl.load(n1_ptr + yb * ns_y + xa, mask=m, other=1.).to(tl.float32)
        n1bb = tl.load(n1_ptr + yb * ns_y + xb, mask=m, other=1.).to(tl.float32)
    r0aa, r0ab = _recip(n0aa, FP16_IN), _recip(n0ab, FP16_IN)        # per voxel, shared by all features
    r0ba, r0bb = _recip(n0ba, FP16_IN), _recip(n0bb, FP16_IN)
    r1aa, r1ab, r1ba, r1bb = r0aa, r0ab, r0ba, r0bb
    if BLEND:
        r1aa, r1ab = _recip(n1aa, FP16_IN), _recip(n1ab, FP16_IN)
        r1ba, r1bb = _recip(n1ba, FP16_IN), _recip(n1bb, FP16_IN)
    cc = tl.arange(0, CP)
    mc = cc < C
    acc = tl.zeros([CP, BLOCK], tl.float32) + tl.load(b_ptr + cc, mask=mc, other=0.)[:, None]
    for k in range(0, KF):
        base = k.to(tl.int64) * fs_c            # feature stride * KF can exceed 2^31 (large images)
        u = _bilinear_norm(f0_ptr, base, oaa, oab, oba, obb, n0aa, n0ab, n0ba, n0bb, r0aa, r0ab, r0ba, r0bb, m, h0,
                           h1, w0, w1, FP16_IN, False)
        if BLEND:
            u1 = _bilinear_norm(f1_ptr, base, oaa, oab, oba, obb, n1aa, n1ab, n1ba, n1bb, r1aa, r1ab, r1ba, r1bb, m,
                                h0, h1, w0, w1, FP16_IN, False)
            u = wc * u + w * u1
        acc = _head_acc(acc, w_ptr, cc, mc, KF, k, u)
    arg, best = _argmax_or_regions(acc, cc, mc, lab_ptr, m, REGIONS)
    tl.store(out_ptr + t0 * T1 + t1, arg.to(out_ptr.dtype.element_ty), mask=m)
    if STORE_BEST:                              # self-test only: the winning value, for a bitwise comparison
        tl.store(best_ptr + t0 * T1 + t1, best, mask=m)


@triton.jit
def _head_kernel(u_ptr, w_ptr, b_ptr, out_ptr, KF, C, V, BLOCK: tl.constexpr, CP: tl.constexpr):
    v = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = v < V
    cc = tl.arange(0, CP)
    mc = cc < C
    acc = tl.zeros([CP, BLOCK], tl.float32) + tl.load(b_ptr + cc, mask=mc, other=0.)[:, None]
    for k in range(0, KF):
        u = tl.load(u_ptr + k.to(tl.int64) * V + v, mask=m, other=0.)
        acc = _head_acc(acc, w_ptr, cc, mc, KF, k, u)
    tl.store(out_ptr + (cc.to(tl.int64) * V)[:, None] + v[None, :], acc, mask=mc[:, None] & m[None, :])


def _feat_block(c: int):
    """(voxels per program, warps): ~128 fp32 logits per thread (RTX 4090, 120 classes: 0.18-0.22 ms per 469^2 /
    512^2 plane vs 0.23-0.31 at 32 per thread; 250 classes 0.40 vs 0.83 ms)."""
    cp = triton.next_power_of_2(c)
    warps = 4 if cp <= 128 else 8
    return max(16, min(256, 128 * 32 * warps // cp)), warps


def emit_features(f0: torch.Tensor, f1: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, head_w: torch.Tensor,
                  head_b: torch.Tensor, w: float, blend: bool, tab0, tab1, out: torch.Tensor,
                  region_labels: torch.Tensor = None, best: torch.Tensor = None):
    """One target plane of the feature ring: f0/f1 (KF, s0, s1) feature-sum views of the two source slices (unit last
    stride, same strides), n0/n1 (s0, s1) their weight sums, fp16 or fp32 (the ring dtype); head_w (C, KF) and
    head_b (C,) fp32 (the stacked output layer). Per output voxel: u = slab blend of the bilinear f / n (fp32 divide,
    then the emit's ATen arithmetic), logits = head_b + sum_k head_w[:, k] * u_k (fused multiply-adds in k order),
    then the first-maximum argmax (or the regions' ordered threshold with region_labels). The output layer is linear
    and the weights of bilinear and blend sum to 1, so this is the logit ring's emit (W f + b n, divided by n,
    resampled, blended) up to rounding, without any C-sized tensor; bit-identical to the torch emit on features
    (normalize, F.interpolate, blend) followed by head_apply."""
    KF, C = f0.shape[0], head_w.shape[0]
    T0, T1 = out.shape
    assert f0.stride() == f1.stride() and f0.stride(2) == 1 and n0.stride() == n1.stride() and n0.stride(1) == 1
    assert f0.dtype == f1.dtype == n0.dtype == n1.dtype and f0.dtype in (torch.float16, torch.float32)
    assert head_w.dtype == head_b.dtype == torch.float32 and head_w.is_contiguous() and head_w.shape[1] == KF
    assert out.is_contiguous()
    if region_labels is not None:
        assert region_labels.dtype == torch.int32 and region_labels.shape == (C,) and region_labels.is_contiguous()
    block, warps = _feat_block(C)
    with cuda_device(out.device):
        _emit_feat_kernel[(T0, triton.cdiv(T1, block))](
            f0, f1, n0, n1, head_w, head_b, out, out if best is None else best,
            out if region_labels is None else region_labels, *tab0, *tab1, float(w), float(1.0 - w), KF, C,
            f0.stride(0), f0.stride(1), n0.stride(0), T1, BLOCK=block, CP=triton.next_power_of_2(C),
            BLEND=bool(blend), STORE_BEST=best is not None, REGIONS=region_labels is not None,
            FP16_IN=f0.dtype == torch.float16, enable_fp_fusion=False, num_warps=warps)


def head_apply(u: torch.Tensor, head_w: torch.Tensor, head_b: torch.Tensor) -> torch.Tensor:
    """Logits (C, ...) = head_b + head_w @ u for features u (KF, ...) fp32, with emit_features' fused multiply-adds in
    the same order (the torch emit path of the feature ring uses it where these kernels are available, so the
    segmentation is the same with and without probability export)."""
    KF, C = u.shape[0], head_w.shape[0]
    u = u.contiguous()
    V = u[0].numel()
    out = torch.empty((C, *u.shape[1:]), device=u.device, dtype=torch.float32)
    block, warps = _feat_block(C)
    with cuda_device(u.device):
        _head_kernel[(triton.cdiv(V, block),)](u, head_w, head_b, out, KF, C, V, BLOCK=block,
                                               CP=triton.next_power_of_2(C), enable_fp_fusion=False, num_warps=warps)
    return out


_SELFTEST = {}


def _selftest_cases(device, ring_dtype):
    import torch.nn.functional as F
    g = torch.Generator(device=device).manual_seed(0)
    # accumulate: bitwise against `pred.mul_(g); ring_slice += pred` for permuted preds (rows and tiles kernel) and a
    # ring-wrap segment of one
    raw = (torch.randn(3, 10, 12, 14, device=device, generator=g) * 5).half()
    for dims, seg in (((0, 2, 1, 3), slice(None)), ((0, 3, 1, 2), slice(None)), ((0, 3, 1, 2), slice(3, 11))):
        pred = raw.permute(*dims)[:, seg]
        gauss = (torch.rand(*pred.shape[1:], device=device, generator=g) * 10).half()
        ring = (torch.randn(3, 20, 24, 28, device=device, generator=g) * 3).to(ring_dtype)
        sl = (slice(None), slice(2, 2 + pred.shape[1]), slice(3, 3 + pred.shape[2]), slice(4, 4 + pred.shape[3]))
        ref = ring.clone()
        ref[sl] += pred * gauss
        accumulate_(ring[sl], pred, gauss)
        if not torch.equal(ring, ref):
            return False
    # emit: winning values bitwise (labels alone hide last-bit drift; they rarely flip on random data)
    for (C, S0, S1, T0, T1, w) in ((7, 61, 47, 97, 31, 0.6180339887498949), (5, 90, 64, 41, 128, 0.25)):
        n0 = (torch.rand(S0, S1, device=device, generator=g) * 30 + 1).to(ring_dtype)
        n1 = (torch.rand(S0, S1, device=device, generator=g) * 30 + 1).to(ring_dtype)
        l0 = (torch.randn(C, S0, S1, device=device, generator=g) * 400).to(ring_dtype)
        l1 = (torch.randn(C, S0, S1, device=device, generator=g) * 400).to(ring_dtype)
        b0 = F.interpolate((l0 / n0).float()[None], size=(T0, T1), mode='bilinear', align_corners=False)[0]
        b1 = F.interpolate((l1 / n1).float()[None], size=(T0, T1), mode='bilinear', align_corners=False)[0]
        ref_val, ref_arg = ((1.0 - w) * b0 + w * b1).max(0)
        out = torch.empty((T0, T1), dtype=torch.uint8, device=device)
        best = torch.empty((T0, T1), dtype=torch.float32, device=device)
        emit_argmax(l0, l1, n0, n1, w, True, bilinear_tables(S0, T0, device), bilinear_tables(S1, T1, device), out,
                    best=best)
        if not (torch.equal(out, ref_arg.to(torch.uint8)) and torch.equal(best, ref_val)):
            return False
        # regions: the ordered threshold on the same values, labels in an order that is not sorted
        labels = torch.tensor([(3 * k) % C + 1 for k in range(C)], dtype=torch.int32, device=device)   # C = 7, 5
        ref_seg = torch.zeros((T0, T1), dtype=torch.uint8, device=device)
        blended = (1.0 - w) * b0 + w * b1
        for k in range(C):
            ref_seg[blended[k] > 0] = int(labels[k])
        emit_regions(l0, l1, n0, n1, w, True, bilinear_tables(S0, T0, device), bilinear_tables(S1, T1, device),
                     labels, out)
        if not torch.equal(out, ref_seg):
            return False
    # feature ring emit: bitwise against the torch emit on features + head_apply (labels, winning values, regions)
    for (KF, C, S0, S1, T0, T1, w) in ((6, 9, 37, 29, 53, 23, 0.3819660112501051), (4, 70, 21, 40, 21, 64, 0.0)):
        f0 = (torch.randn(KF, S0, S1, device=device, generator=g) * 40).to(ring_dtype)
        f1 = (torch.randn(KF, S0, S1, device=device, generator=g) * 40).to(ring_dtype)
        n0 = (torch.rand(S0, S1, device=device, generator=g) * 30 + 1).to(ring_dtype)
        n1 = (torch.rand(S0, S1, device=device, generator=g) * 30 + 1).to(ring_dtype)
        hw = torch.randn(C, KF, device=device, generator=g) * 0.3
        hb = torch.randn(C, device=device, generator=g)
        u0 = F.interpolate((f0.float() / n0.float())[None], size=(T0, T1), mode='bilinear', align_corners=False)[0]
        u1 = F.interpolate((f1.float() / n1.float())[None], size=(T0, T1), mode='bilinear', align_corners=False)[0]
        lg = head_apply((1.0 - w) * u0 + w * u1, hw, hb)
        ref_val, ref_arg = lg.max(0)
        tabs = bilinear_tables(S0, T0, device), bilinear_tables(S1, T1, device)
        out = torch.empty((T0, T1), dtype=torch.uint8, device=device)
        best = torch.empty((T0, T1), dtype=torch.float32, device=device)
        emit_features(f0, f1, n0, n1, hw, hb, w, True, *tabs, out, best=best)
        if not (torch.equal(out, ref_arg.to(torch.uint8)) and torch.equal(best, ref_val)):
            return False
        labels = torch.tensor([(5 * k) % C + 1 for k in range(C)], dtype=torch.int32, device=device)
        ref_seg = torch.zeros((T0, T1), dtype=torch.uint8, device=device)
        for k in range(C):
            ref_seg[lg[k] > 0] = int(labels[k])
        emit_features(f0, f1, n0, n1, hw, hb, w, True, *tabs, out, region_labels=labels)
        if not torch.equal(out, ref_seg):
            return False
    return True


def kernels_selftest(device, ring_dtype: torch.dtype = torch.float16) -> bool:
    """
    Once per process, device and ring dtype (fp16 / fp32): may the predictor use these kernels? Needs compute
    capability >= 7.0 (Triton's minimum; older GPUs import Triton fine but fail to compile) and both kernels
    reproducing the torch path bit for bit. The emit's fma pattern is a property of how ATen was compiled, so a
    different torch build may differ; any failure or exception (compile error, unsupported GPU) means the predictor
    keeps the torch path.
    """
    if ring_dtype not in (torch.float16, torch.float32):
        return False
    key = (str(device), ring_dtype)
    if key not in _SELFTEST:
        try:
            ok = torch.cuda.get_device_capability(device) >= (7, 0) and _selftest_cases(device, ring_dtype)
        except Exception as e:
            print(f'[streaming] Triton kernels unavailable on {device} ({type(e).__name__}: {e}); using the torch path')
            ok = False
        _SELFTEST[key] = ok
    return _SELFTEST[key]
