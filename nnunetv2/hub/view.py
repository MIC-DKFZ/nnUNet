"""
`nnUNetv2_hub view`: a segmentation over its image in the three standard views, for checking results by eye (meant
for AI agents as much as for people).

One PNG with an axial, a coronal and a sagittal slice through one point, in radiological orientation (patient right on
the left of the image, anterior and superior up), the labels overlaid with nnU-Net's generate_overlay, and dashed lines
where the other two planes cut. The point is chosen per axis the way nnUNetv2_plot_overlay_pngs chooses its slice
(select_slice_to_plot2), or given with --at. Axis ticks show voxel indices (i, j, k) of the image file as stored, the
same indices --at takes, so the next view can be asked for anywhere. A text summary gives each label's size, number
of connected components (voxels touching at a face, edge or corner belong together), centroid and bounding box in
these indices.

With --3d the PNG shows the labels as surfaces with the same three slices through the same point instead, from four
directions (drawn by view3d.py).
"""
import json
import os
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# CT windows (Hounsfield units)
WINDOWS = {'soft': (-160, 240), 'lung': (-1350, 150), 'bone': (-500, 1300), 'brain': (0, 80)}
PANELS = ('axial', 'coronal', 'sagittal')


def _luminance(hex_color: str) -> float:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _colors(n: int) -> Tuple[str, ...]:
    """
    nnU-Net's color cycle (index 0 = background) without its darkest colors, which vanish on dark image regions,
    extended for datasets with many labels.
    """
    import matplotlib
    extra = [matplotlib.colors.to_hex(c)[1:] for c in matplotlib.colormaps['tab20'].colors]
    extra += [matplotlib.colors.to_hex(matplotlib.colormaps['hsv'](i / 40))[1:] for i in range(40)]
    from nnunetv2.utilities.overlay_plots import color_cycle as nnunet_colors
    cycle = ['000000'] + [c for c in list(nnunet_colors[1:]) + extra if _luminance(c) >= 0.25]
    # repeats the colors (never black) for label values beyond the cycle
    return tuple(cycle[1 + (i - 1) % (len(cycle) - 1)] if i else '000000' for i in range(max(n, len(cycle))))


def _axis_maps(original, oriented) -> List[Tuple[int, int, int]]:
    """For each index axis of the reoriented image: (axis of the original image, index there at 0, step +1/-1)."""
    maps = []
    origin = np.array(original.TransformPhysicalPointToIndex(oriented.TransformIndexToPhysicalPoint((0, 0, 0))))
    for a in range(3):
        idx = [0, 0, 0]
        idx[a] = 1
        p = np.array(original.TransformPhysicalPointToIndex(oriented.TransformIndexToPhysicalPoint(tuple(idx))))
        d = p - origin
        axis = int(np.argmax(np.abs(d)))
        maps.append((axis, int(origin[axis]), int(np.sign(d[axis]))))
    return maps


def _window(image: np.ndarray, window) -> Tuple[float, float]:
    if isinstance(window, (tuple, list)):
        return float(window[0]), float(window[1])
    if window in WINDOWS:
        return WINDOWS[window]
    sample = image.ravel()[::max(1, image.size // 2_000_000)]  # percentiles of a subsample are close enough
    if window == 'auto' and np.percentile(sample, 1) < -500:  # looks like CT in Hounsfield units
        return WINDOWS['soft']
    fg = sample[sample > sample.min()]
    lo, hi = np.percentile(fg if fg.size else sample, (0.5, 99.5))
    return float(lo), float(hi)


def _box(mask: np.ndarray) -> Tuple[slice, ...]:
    """Bounding box of a non-empty mask."""
    out = []
    for a in range(mask.ndim):
        nz = np.nonzero(mask.any(axis=tuple(i for i in range(mask.ndim) if i != a)))[0]
        out.append(slice(int(nz[0]), int(nz[-1]) + 1))
    return tuple(out)


def _values(seg: np.ndarray) -> List[int]:
    """The label values present (faster than np.unique for label maps)."""
    if seg.size and seg.min() < 0:
        return [int(v) for v in np.unique(seg) if v != 0]
    counts = np.bincount(seg.ravel())
    return [v for v in range(1, len(counts)) if counts[v]]


def label_stats(seg: np.ndarray, spacing_zyx: Sequence[float], to_original) -> List[dict]:
    """
    Per label: voxels, volume (ml), connected components, centroid and bounding box in original (i, j, k). Voxels that
    touch at a face, edge or corner are one component, so a thin structure running diagonally counts as one piece.
    """
    from scipy.ndimage import find_objects, label as cc_label
    out = []
    values = _values(seg)
    boxes = find_objects(seg.astype(np.int32, copy=False)) if values else []
    for v in values:
        box = boxes[v - 1]
        mask = seg[box] == v  # everything of label v is inside its bounding box
        _, n = cc_label(mask, structure=np.ones((3,) * mask.ndim))
        corners = [to_original([s.start for s in box]), to_original([s.stop - 1 for s in box])]
        lo = [int(min(c[a] for c in corners)) for a in range(3)]
        hi = [int(max(c[a] for c in corners)) for a in range(3)]
        centroid = to_original(np.round(np.argwhere(mask).mean(0) + [s.start for s in box]).astype(int))
        out.append({'value': v, 'voxels': int(mask.sum()), 'volume_ml': float(mask.sum() * np.prod(spacing_zyx) / 1000),
                    'components': int(n), 'centroid_ijk': [int(c) for c in centroid],
                    'bbox_ijk': [[lo[a], hi[a]] for a in range(3)]})
    return out


def label_names_from(seg_file: str, model: Optional[str] = None) -> Dict[int, str]:
    """
    Label names from the hub model named, or from the provenance file predict wrote next to seg_file (which has them,
    so no index has to be fetched).
    """
    from nnunetv2.hub.client import provenance_file
    if model is None:
        for p in (provenance_file(seg_file, folder=False), provenance_file(os.path.dirname(seg_file), folder=True)):
            if os.path.isfile(p):
                with open(p, encoding='utf-8') as f:
                    provenance = json.load(f)
                if provenance.get('labels'):
                    return {int(v): n for v, n in provenance['labels'].items()}
                model = provenance.get('model')
                break
    if model is None:
        return {}
    try:
        from nnunetv2.hub.client import load_index, resolve
        index = load_index()
        record, _ = resolve(index, model)
        ds = index['datasets'][record['dataset']]
        return {int(v): ds['labels'].get(k, k) for k, v in (ds.get('label_values') or {}).items()}
    except Exception:
        return {}


def _load(image_file: str, seg_file: str, at: Optional[Sequence[int]], label: Optional[int]) -> SimpleNamespace:
    """
    Reads image and segmentation, reorients them to LPS (array axes (k2, j2, i2)) and chooses the point: `at` (voxel
    indices (i, j, k) of the file), else per axis the slice nnUNetv2_plot_overlay_pngs would pick for the labels (or
    `label`).
    """
    import SimpleITK as sitk
    img_o, seg_o = sitk.ReadImage(image_file), sitk.ReadImage(seg_file)
    if img_o.GetNumberOfComponentsPerPixel() > 1:
        img_o = sitk.VectorIndexSelectionCast(img_o, 0)
    if img_o.GetSize() != seg_o.GetSize():
        raise ValueError(f'image {img_o.GetSize()} and segmentation {seg_o.GetSize()} differ in size')
    two_d = img_o.GetDimension() == 2
    if two_d:
        img_o, seg_o = sitk.JoinSeries(img_o), sitk.JoinSeries(seg_o)
        img, seg = img_o, seg_o
    else:
        img, seg = sitk.DICOMOrient(img_o, 'LPS'), sitk.DICOMOrient(seg_o, 'LPS')
    maps = _axis_maps(img_o, img)  # per oriented index axis (i2, j2, k2)
    image = sitk.GetArrayFromImage(img).astype(np.float32)  # (k2, j2, i2)
    lab = sitk.GetArrayFromImage(seg).astype(np.int32)

    def to_original(zyx):  # oriented array index (k2, j2, i2) -> original (i, j, k)
        out = [0, 0, 0]
        for a2, n in zip((2, 1, 0), zyx):
            axis, start, step = maps[a2]
            out[axis] = start + step * int(n)
        return out

    def from_original(ijk):  # original (i, j, k) -> oriented array index (k2, j2, i2)
        zyx = [0, 0, 0]
        for a2, pos in zip((2, 1, 0), range(3)):
            axis, start, step = maps[a2]
            zyx[pos] = (int(ijk[axis]) - start) * step
        return zyx

    focus = (lab == label) if label is not None else (lab != 0)
    if at is not None:
        point = from_original(at)
    elif focus.any():  # per axis, the slice nnUNetv2_plot_overlay_pngs would pick
        from nnunetv2.utilities.overlay_plots import select_slice_to_plot2
        # within the bounding box of the labels: the slices outside it hold none, so the choice is the same
        box = _box(focus)
        sel = lab[box] if label is None else np.where(focus[box], lab[box], 0)
        point = [b.start + select_slice_to_plot2(m, m) for b, m in zip(box, (np.moveaxis(sel, a, 0) for a in range(3)))]
    else:
        point = [s // 2 for s in lab.shape]
    point = [int(np.clip(p, 0, s - 1)) for p, s in zip(point, lab.shape)]
    return SimpleNamespace(img_o=img_o, two_d=two_d, maps=maps, image=image, lab=lab,
                           spacing_zyx=list(img.GetSpacing())[::-1], to_original=to_original, focus=focus,
                           point=point)


def _bounds(d: SimpleNamespace, crop: Optional[float]) -> List[Tuple[int, int]]:
    """Region shown: everything, or the labels (or `label`) plus a margin of `crop` mm."""
    bounds = [(0, s) for s in d.lab.shape]
    if crop is not None and d.focus.any():
        margin = [int(np.ceil(crop / s)) for s in d.spacing_zyx]
        bounds = [(max(0, b.start - m), min(n, b.stop + m)) for b, m, n in zip(_box(d.focus), margin, d.lab.shape)]
    return bounds


def _summary(d: SimpleNamespace, image_file: str, seg_file: str, output_file: str, names: Dict[int, str]) -> dict:
    ijk = d.to_original(d.point)
    world = d.img_o.TransformIndexToPhysicalPoint(tuple(int(v) for v in ijk)) if not d.two_d else None
    return {'image': image_file, 'segmentation': seg_file, 'view': output_file, 'point_ijk': ijk,
            'point_mm_lps': [round(w, 2) for w in world] if world else None,
            'size_ijk': list(d.img_o.GetSize()[:3]) if not d.two_d else list(d.img_o.GetSize()[:2]),
            'spacing_ijk': [round(s, 4) for s in d.img_o.GetSpacing()],
            'labels': [{**s, 'name': names.get(s['value'])}
                       for s in label_stats(d.lab, d.spacing_zyx, d.to_original)]}


def render_views(image_file: str, seg_file: str, output_file: str, at: Optional[Sequence[int]] = None,
                 label: Optional[int] = None, window='auto', style: str = 'fill', crop: Optional[float] = None,
                 names: Optional[Dict[int, str]] = None) -> dict:
    """
    Writes the three-view PNG and returns the summary (point, labels with stats). at: (i, j, k) voxel indices of the
    image file. label: choose the point (and crop) by this label only. crop: show only the region around the labels
    (or `label`) plus this margin in mm. style: fill or contour.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    d = _load(image_file, seg_file, at, label)
    img_o, two_d, maps, image, lab = d.img_o, d.two_d, d.maps, d.image, d.lab
    spacing_zyx, to_original, point = d.spacing_zyx, d.to_original, d.point

    lo_w, hi_w = _window(image, window)
    values = _values(lab)
    colors = _colors(max(values, default=0) + 1)
    mapping = {v: v for v in values}

    bounds = _bounds(d, crop)

    def panel(name):
        k2, j2, i2 = point
        if name == 'axial':      # rows j2 (anterior first), columns i2 (patient right first)
            sl = (k2, slice(*bounds[1]), slice(*bounds[2]))
            rows, cols, flip, aspect = 1, 2, False, spacing_zyx[1] / spacing_zyx[2]
            lines = (('v', i2, 2), ('h', j2, 1))
        elif name == 'coronal':  # rows k2 (superior up), columns i2
            sl = (slice(*bounds[0]), j2, slice(*bounds[2]))
            rows, cols, flip, aspect = 0, 2, True, spacing_zyx[0] / spacing_zyx[2]
            lines = (('v', i2, 2), ('h', k2, 0))
        else:                    # sagittal: rows k2 (superior up), columns j2 (anterior left)
            sl = (slice(*bounds[0]), slice(*bounds[1]), i2)
            rows, cols, flip, aspect = 0, 1, True, spacing_zyx[0] / spacing_zyx[1]
            lines = (('v', j2, 1), ('h', k2, 0))
        g, s = np.clip((image[sl] - lo_w) / max(hi_w - lo_w, 1e-6), 0, 1), lab[sl]
        if style == 'contour':
            from skimage.segmentation import find_boundaries
            s = np.where(find_boundaries(s, mode='inner'), s, 0)
        # generate_overlay stretches each slice to its own min..max: one extra column holding 0 and 1 keeps the
        # window as chosen (and a uniform slice from dividing by zero); it is cut off again
        g = np.concatenate([g, np.zeros((g.shape[0], 1), g.dtype)], 1)
        g[-1, -1] = 1
        s = np.concatenate([s, np.zeros((s.shape[0], 1), s.dtype)], 1)
        from nnunetv2.utilities.overlay_plots import generate_overlay
        rgb = generate_overlay(g, s, mapping={0: 0, **mapping}, color_cycle=colors,
                               overlay_intensity=1.0 if style == 'contour' else 0.6)[:, :-1]
        if flip:
            rgb = rgb[::-1]
        return rgb, rows, cols, flip, aspect, lines

    names = names or {}
    panels = ['axial'] if two_d else list(PANELS)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.8), facecolor='black', squeeze=False)
    for ax, name in zip(axes[0], panels):
        rgb, rows, cols, flip, aspect, lines = panel(name)
        h, w = rgb.shape[:2]
        ax.imshow(rgb, aspect=aspect, interpolation='nearest')
        r0, c0 = bounds[rows][0], bounds[cols][0]

        def tick_labels(axis, n, start, reverse):
            orig_axis = maps[2 - axis][0]
            pos = np.linspace(0, n - 1, min(6, n)).round().astype(int)
            idx = [start + (n - 1 - p if reverse else p) for p in pos]
            return pos, [str(to_original([i if a == axis else 0 for a in range(3)])[orig_axis]) for i in idx], orig_axis

        xp, xl, xa = tick_labels(cols, w, c0, False)
        yp, yl, ya = tick_labels(rows, h, r0, flip)
        ax.set_xticks(xp, xl, color='white', fontsize=8)
        ax.set_yticks(yp, yl, color='white', fontsize=8)
        ax.set_xlabel('ijk'[xa], color='white', fontsize=9, labelpad=1)
        ax.set_ylabel('ijk'[ya], color='white', fontsize=9, labelpad=1)
        for kind, pos, axis in lines:
            p = pos - bounds[axis][0]
            if kind == 'v':
                ax.axvline(p, color='yellow', lw=0.6, ls='--', alpha=0.6)
            else:
                ax.axhline((h - 1 - p) if flip else p, color='yellow', lw=0.6, ls='--', alpha=0.6)
        fixed_axis = {'axial': 0, 'coronal': 1, 'sagittal': 2}[name]
        fixed = maps[2 - fixed_axis][0]
        ax.set_title(f'{name}  ({"ijk"[fixed]} = {to_original(point)[fixed]})', color='white', fontsize=11)
        for spine in ax.spines.values():
            spine.set_color('gray')
    ijk = to_original(point)
    world = img_o.TransformIndexToPhysicalPoint(tuple(int(v) for v in ijk)) if not two_d else None
    fig.suptitle(f'point (i, j, k) = {tuple(ijk)}' + (f',  {tuple(round(w, 1) for w in world)} mm (LPS)' if world
                                                         else '') + f'   window {lo_w:g}..{hi_w:g}',
                 color='white', fontsize=11)
    cropped = any(b != (0, n) for b, n in zip(bounds, lab.shape))
    shown = _values(lab[tuple(slice(*b) for b in bounds)]) if cropped else values
    handles = [Patch(facecolor='#' + colors[v], label=f'{v}: {names.get(v, "")}'.rstrip(': ')) for v in shown]
    if handles:
        fig.legend(handles=handles, loc='lower center', ncol=min(6, len(handles)), frameon=False, fontsize=9,
                   labelcolor='white')
    rows_legend = int(np.ceil(len(handles) / 6))
    fig.tight_layout(rect=(0, 0.05 * rows_legend + 0.02, 1, 0.95))
    fig.savefig(output_file, dpi=100, facecolor='black')
    plt.close(fig)

    return _summary(d, image_file, seg_file, output_file, names)


def render_3d(image_file: str, seg_file: str, output_file: str, at: Optional[Sequence[int]] = None,
              label: Optional[int] = None, window='auto', crop: Optional[float] = None,
              names: Optional[Dict[int, str]] = None, smooth: bool = True, opacity: Optional[float] = None,
              frame: Tuple[int, int] = (2400, 1600)) -> dict:
    """
    Writes the 3D view (labels as surfaces with the three image slices of the 2D view through the same point, from
    four directions) and returns the same summary as render_views. label: this label in color, the others gray and
    see-through, and the point chosen by it. crop: only the region around the labels (or `label`) plus this margin in
    mm. smooth: lightly smoothed surfaces, else exactly the voxels (see view3d.label_surfaces). opacity: of the
    labels in color; default see-through (0.65) when all labels are shown, solid with `label`.
    """
    from nnunetv2.hub.view3d import render_3d_figure
    d = _load(image_file, seg_file, at, label)
    if d.two_d:
        raise ValueError('the 3D view needs a 3D image; use the 2D view for 2D images')
    names = names or {}
    box = tuple(slice(*b) for b in _bounds(d, crop))
    lab = d.lab[box]
    point = [int(np.clip(p - b.start, 0, b.stop - b.start - 1)) for p, b in zip(d.point, box)]
    values = _values(d.lab)
    hex_colors = _colors(max(values, default=0) + 1)
    colors = {v: tuple(int(hex_colors[v][i:i + 2], 16) / 255 for i in (0, 2, 4)) for v in values}
    render_3d_figure(lab, d.image[box], _window(d.image, window), d.spacing_zyx, point, output_file, colors, names,
                     focus=label, smooth=smooth, opacity=opacity, frame=frame)
    return _summary(d, image_file, seg_file, output_file, names)


def summary_text(summary: dict) -> str:
    lines = [f'view: {summary["view"]}',
             f'image size (i, j, k) {tuple(summary["size_ijk"])}, spacing {tuple(summary["spacing_ijk"])} mm',
             f'point (i, j, k) {tuple(summary["point_ijk"])}' + (f', {tuple(summary["point_mm_lps"])} mm (LPS)'
                                                               if summary['point_mm_lps'] else ''),
             'labels (value name: volume, components, centroid (i, j, k), bounding box i, j, k):']
    for s in summary['labels']:
        box = ', '.join(f'{a}-{b}' for a, b in s['bbox_ijk'])
        lines.append(f'  {s["value"]} {s["name"] or ""}: {s["volume_ml"]:.2f} ml, {s["components"]} component(s), '
                     f'centroid {tuple(s["centroid_ijk"])}, bbox {box}')
    if not summary['labels']:
        lines.append('  (none: the segmentation is empty)')
    return '\n'.join(lines)
