"""
The drawing behind `nnUNetv2_hub view --3d`: the labels as shaded surfaces together with the three image slices of the
2D view, seen from the front, from the patient's left side, from the top and obliquely (one PNG, four quadrants).

Only uses what nnU-Net depends on anyway: surfaces from scikit-image's marching cubes on the label masks (lightly
smoothed, or exactly as they are; see label_surfaces), drawn by matplotlib with an orthographic projection. In an
orthographic view every image slice is an affine map of a flat picture, so the slices are warped with Pillow at full
resolution and the labels are drawn on top of them (always in front; matplotlib could not intersect them with the
slices anyway).

Arrays here are (k, j, i) = (z, y, x) of an image reoriented to LPS (x towards the patient's left, y posterior, z
superior); 3D coordinates are mm from the center of voxel (0, 0, 0).
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VIEWS = (  # (title, elevation, azimuth, image slices shown: 0 axial, 1 coronal, 2 sagittal)
    ('front (anterior)', 0, -90, (1,)),
    ("patient's left side", 0, 0, (2,)),
    ('top (superior)', 90, -90, (0,)),
    ('oblique (front left, from above)', 25, -60, (0, 1, 2)),
)
CONTEXT_COLOR, CONTEXT_ALPHA = (0.75, 0.75, 0.75), 0.10
SEE_THROUGH = 0.65  # default opacity when all labels are shown, so that labels inside others show
MAX_LEGEND = 30
MAX_GRID_VOXELS = 60e6  # per label: the surface grid is coarsened above this


def _triangle_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per triangle the mean of its vertex normals (smooth shading, which matplotlib cannot do itself)."""
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    vn = np.stack([sum(np.bincount(faces[:, k], weights=fn[:, a], minlength=len(verts)) for k in range(3))
                   for a in range(3)], 1)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    tn = vn[faces].mean(1)
    return tn / (np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12)


def _resample(a: np.ndarray, factors: np.ndarray, order: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    a with `factors` times as many samples per axis: block means where the factor is below 1, spline interpolation
    of this order where it is above. Also returns per axis (scale, offset): new index i lies at old index
    i * scale + offset.
    """
    from scipy.ndimage import zoom
    scale, offset = np.ones(3), np.zeros(3)
    blocks = np.array([max(1, int(round(1 / f))) if f < 0.75 else 1 for f in factors])
    if (blocks > 1).any():
        a = np.pad(a, [(0, (-n) % b) for n, b in zip(a.shape, blocks)], mode='edge')
        a = a.reshape([x for n, b in zip(a.shape, blocks) for x in (n // b, b)]).mean(axis=(1, 3, 5), dtype=np.float32)
        scale, offset = blocks.astype(float), (blocks - 1) / 2
    up = np.where(blocks == 1, np.maximum(factors, 1), 1)
    if (up > 1.01).any():
        n_in = np.array(a.shape)
        a = zoom(a.astype(np.float32, copy=False), up, order=order)
        scale = np.where(up > 1.01, (n_in - 1) / np.maximum(np.array(a.shape) - 1, 1), scale)
    return a.astype(np.float32, copy=False), scale, offset


def _field(mask: np.ndarray, spacing: np.ndarray, target: float, thick: Optional[int]
           ) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    The label mask on a grid of about `target` mm as a scalar field (higher inside), the level of its surface, and
    per axis (scale, offset) from field to mask indices.
    """
    from scipy.ndimage import distance_transform_edt as edt
    if thick is not None:
        # slices much thicker than the grid: interpolate the shape between them (signed distance within each slice,
        # in mm, cubic between slices so that there is no crease at every slice), otherwise every slice shows as a
        # terrace. Empty slices get half a slice thickness: the ends are rounded off about half a slice out
        c = 4 * spacing[thick]
        in_plane = [s for a, s in enumerate(spacing) if a != thick]
        per_slice = np.moveaxis(mask, thick, 0)
        sdf = np.empty(per_slice.shape, np.float32)
        for k, sl in enumerate(per_slice):
            if not sl.any():
                sdf[k] = spacing[thick] / 2
            elif sl.all():
                sdf[k] = -c
            else:
                sdf[k] = np.clip(edt(~sl, sampling=in_plane) - edt(sl, sampling=in_plane), -c, c)
        field, scale, offset = _resample(-np.moveaxis(sdf, 0, thick), spacing / target, order=3)
        return field, 0.0, scale, offset
    field, scale, offset = _resample(mask, spacing / target, order=1)
    return field, 0.5, scale, offset


def _taubin(verts: np.ndarray, faces: np.ndarray, iterations: int = 10, lam: float = 0.5, mu: float = -0.53
            ) -> np.ndarray:
    """Light mesh smoothing (Taubin's lambda/mu filter): removes the voxel steps without shrinking small parts."""
    from scipy.sparse import coo_matrix, diags
    n = len(verts)
    i = faces[:, [0, 1, 2, 1, 2, 0]].ravel()
    j = faces[:, [1, 2, 0, 0, 1, 2]].ravel()
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    adj.data[:] = 1
    deg = np.asarray(adj.sum(1)).ravel()
    w = diags(1 / np.maximum(deg, 1)) @ adj
    for _ in range(iterations):
        verts = verts + lam * (w @ verts - verts)
        verts = verts + mu * (w @ verts - verts)
    return verts


def label_surfaces(seg: np.ndarray, spacing_zyx: Sequence[float], context: Sequence[int] = (),
                   smooth: bool = True, max_faces: int = 400000, context_faces: int = 80000
                   ) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Per label value: (vertices (x, y, z) in mm, triangles, one shading normal per triangle).

    smooth: labels are meshed on the image's own grid (coarser grids break thin structures apart), thick slices are
    interpolated (see _field), and the meshes are lightly smoothed, which keeps every piece as it is. If the labels
    together exceed max_faces, the most compact ones (large organs, where it does not show) get coarser grids.
    Components below 1000 voxels are always meshed on the image grid. Not smooth: marching cubes through the label
    masks on the image grid, nothing else (thick slices show as steps).
    `context` labels (drawn faint, for orientation) get a coarse, smoothed mesh either way.
    """
    from scipy.ndimage import find_objects, label as cc_label
    from skimage.measure import marching_cubes
    sp = np.asarray(spacing_zyx, dtype=float)
    seg = seg.astype(np.int32, copy=False)
    counts = np.bincount(seg.ravel())
    values = [v for v in range(1, len(counts)) if counts[v]]
    boxes = find_objects(seg)
    native = float(sp.min())
    # slices at least twice as thick as the finest spacing are interpolated (otherwise each shows as a step)
    thick_axis = int(np.argmax(sp)) if sp.max() >= 2 * native else None

    def crop(v):
        # the label's bounding box plus empty voxels around it, so surfaces close at the image border
        lo = np.array([max(0, s.start - 1) for s in boxes[v - 1]])
        hi = np.array([min(n, s.stop + 1) for s, n in zip(boxes[v - 1], seg.shape)])
        return np.pad(seg[tuple(slice(a, b) for a, b in zip(lo, hi))] == v, 2), lo - 2

    def mesh(mask, origin, target, interpolate=True):
        if target is None:  # the image grid (thick slices interpolated to the in-plane spacing)
            if thick_axis is None or not interpolate:
                field, level, scale, offset = mask.astype(np.float32), 0.5, np.ones(3), np.zeros(3)
            else:
                field, level, scale, offset = _field(mask, sp, native, thick_axis)
        else:
            field, level, scale, offset = _field(mask, sp, target, thick_axis if sp.max() >= 2 * target else None)
        if field.max() <= level or field.min() >= level:
            return None
        verts, faces, _, _ = marching_cubes(field, level)
        return verts * scale + offset + origin, faces

    small_parts, big, targets, meshes = {}, {}, {}, {}
    for v in values:
        mask, origin = crop(v)
        comps, n = cc_label(mask)
        sizes = np.bincount(comps.ravel())
        cboxes = find_objects(comps)
        small = sizes < 1000
        small[0] = False
        if thick_axis is not None:  # a single slice cannot be interpolated
            for c in range(1, n + 1):
                small[c] |= cboxes[c - 1][thick_axis].stop - cboxes[c - 1][thick_axis].start == 1
        small_parts[v] = []
        for c in np.nonzero(small)[0]:
            b = cboxes[c - 1]
            verts, faces, _, _ = marching_cubes(np.pad(comps[b] == c, 1).astype(np.float32), 0.5)
            small_parts[v].append((verts + [s.start - 1 for s in b] + origin, faces))
        big[v] = (mask & ~small[comps], origin) if (sizes[1:][~small[1:]]).any() else None
        # memory and time: never more than MAX_GRID_VOXELS per label (images are rarely that fine)
        voxels = np.prod(mask.shape) * (sp.max() / native if thick_axis is not None else 1)
        targets[v] = None if voxels <= MAX_GRID_VOXELS else native * (voxels / MAX_GRID_VOXELS) ** (1 / 3)
        if v in context:
            targets[v] = 3 * native if targets[v] is None else max(targets[v], 3 * native)
        meshes[v] = mesh(big[v][0], big[v][1], targets[v], smooth or v in context) if big[v] is not None else None

    def n_faces(vs):
        return sum(len(meshes[v][1]) for v in vs if meshes[v] is not None) + \
            sum(len(f) for v in vs for _, f in small_parts[v])

    def coarsen(v, factor):
        targets[v] = (targets[v] or native) * factor
        meshes[v] = mesh(big[v][0], big[v][1], targets[v])

    # see-through context: within its own budget
    ctx = [v for v in values if v in context and meshes[v] is not None]
    for _ in range(3):
        if n_faces(ctx) <= context_faces:
            break
        f = np.sqrt(n_faces(ctx) / context_faces)
        for v in ctx:
            coarsen(v, f)
    # the others: coarsen the most compact labels first (voxels per triangle), thin ones last or never
    shown = [v for v in values if v not in context]
    for _ in range(4 if smooth else 0):
        if n_faces(shown) <= max_faces:
            break
        candidates = sorted((v for v in shown if meshes[v] is not None),
                            key=lambda v: -counts[v] / max(len(meshes[v][1]), 1))
        excess = n_faces(shown) - max_faces
        for v in candidates:
            before = len(meshes[v][1])
            coarsen(v, 2)
            excess -= before - (len(meshes[v][1]) if meshes[v] is not None else 0)
            if excess <= 0:
                break
    out = {}
    for v in values:
        parts = small_parts[v] + ([meshes[v]] if meshes[v] is not None else [])
        if not parts:
            continue
        offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        verts = (np.concatenate([p[0] for p in parts]) * sp)[:, ::-1]
        faces = np.concatenate([p[1] + o for p, o in zip(parts, offsets)])
        if smooth or v in context:
            verts = _taubin(verts, faces)
        out[v] = (verts, faces, _triangle_normals(verts, faces))
    return out


def image_planes(image: np.ndarray, window: Tuple[float, float], spacing_zyx: Sequence[float], point: Sequence[int]
                 ) -> Tuple[List[list], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """
    The axial, coronal and sagittal slice of image through point (k, j, i), in gray values of window (low, high).
    Per slice {'whole': piece,
    'quarters': [pieces]}, a piece being (RGBA texture, corner, u, v): the corner is where texture pixel (0, 0)
    starts, u and v are one texture pixel along its columns and rows, all in mm (x, y, z). The quarters are cut where
    the other two slices cross, so that they can be drawn back to front; they overlap by a voxel, so that no seam
    shows. Black (air around the body or sample) is transparent. Also returns the bounding box (lo, hi) of what is
    visible.
    """
    sp = np.asarray(spacing_zyx, dtype=float)

    def xyz(zyx):
        return (np.asarray(zyx, dtype=float) * sp)[::-1]

    planes, visible = [], []
    for axis, (ra, ca) in enumerate(((1, 2), (0, 2), (0, 1))):  # fixed axis -> (row axis, column axis)
        sl = np.clip((np.take(image, point[axis], axis=axis) - window[0]) / max(window[1] - window[0], 1e-6), 0, 1)
        on = sl > 0.02
        g = (np.clip(sl, 0, 1) * 255).astype(np.uint8)
        rgba = np.dstack([g, g, g, on.astype(np.uint8) * 255])
        if on.any():
            r, c = np.nonzero(on)
            for rr, cc in ((r.min(), c.min()), (r.max(), c.max())):
                p = np.zeros(3)
                p[axis], p[ra], p[ca] = point[axis], rr, cc
                visible.append(xyz(p))
        u, v = np.zeros(3), np.zeros(3)
        u[ca], v[ra] = 1, 1

        def piece(r0, r1, c0, c1):
            corner = np.zeros(3)
            corner[axis], corner[ra], corner[ca] = point[axis], r0 - 0.5, c0 - 0.5
            return np.ascontiguousarray(rgba[r0:r1, c0:c1]), xyz(corner), xyz(u), xyz(v)

        rs, cs = point[ra], point[ca]
        quarters = [piece(r0, r1, c0, c1)
                    for r0, r1 in ((0, min(rs + 2, sl.shape[0])), (max(rs - 1, 0), sl.shape[0]))
                    for c0, c1 in ((0, min(cs + 2, sl.shape[1])), (max(cs - 1, 0), sl.shape[1]))
                    if rgba[r0:r1, c0:c1, 3].any()]
        planes.append({'whole': piece(0, sl.shape[0], 0, sl.shape[1]), 'quarters': quarters})
    box = (np.min(visible, 0), np.max(visible, 0)) if visible else None
    return planes, box


def _axes3d(fig, elev, azim, lo, hi):
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')
    ax.set_proj_type('ortho')
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_axis_off()
    return ax


def _corners(lo, hi) -> np.ndarray:
    """The 8 corners of the box, as 3 x 8."""
    return np.array(np.meshgrid(*zip(lo, hi), indexing='ij')).reshape(3, -1)


def _toward_viewer(elev, azim) -> np.ndarray:
    a, e = np.radians(azim), np.radians(elev)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _world_to_px(fig, ax, lo, hi) -> np.ndarray:
    """The (affine, the view is orthographic) map from (x, y, z, 1) in mm to image pixels (column, row), as 2x4."""
    from mpl_toolkits.mplot3d import proj3d
    c = _corners(lo, hi)
    x, y, _ = proj3d.proj_transform(c[0], c[1], c[2], ax.get_proj())
    d = ax.transData.transform(np.c_[x, y])
    px = np.c_[d[:, 0], fig.canvas.get_width_height()[1] - d[:, 1]]
    return np.linalg.lstsq(np.c_[c.T, np.ones(c.shape[1])], px, rcond=None)[0].T


def _box_px(m: np.ndarray, lo, hi) -> Tuple[float, float, float, float]:
    """Pixel bounding box (left, top, right, bottom) of the data box under the map m from _world_to_px."""
    c = _corners(lo, hi)
    p = m @ np.r_[c, np.ones((1, c.shape[1]))]
    return p[0].min(), p[1].min(), p[0].max(), p[1].max()


def _measure(size, elev, azim, lo, hi) -> Tuple[float, float]:
    """Width and height in pixels of the data box seen this way, in a figure of size (w, h) pixels."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    ax = _axes3d(fig, elev, azim, lo, hi)
    fig.canvas.draw()
    left, top, right, bottom = _box_px(_world_to_px(fig, ax, lo, hi), lo, hi)
    plt.close(fig)
    return right - left, bottom - top


def _projected_aspect(elev, azim, lo, hi) -> float:
    w, h = _measure((400, 400), elev, azim, lo, hi)
    return w / max(h, 1e-6)


def _draw_planes(canvas, pieces, m: np.ndarray, elev, azim) -> None:
    """Warps the slice pieces into the canvas, back to front."""
    from PIL import Image
    to_viewer = _toward_viewer(elev, azim)
    order = sorted(pieces, key=lambda p: (p[1] + p[2] * p[0].shape[1] / 2 + p[3] * p[0].shape[0] / 2) @ to_viewer)
    w, h = canvas.size
    for tex, corner, u, v in order:
        # texture coordinates (column, row, 1) -> canvas pixels, and the part of the canvas the piece covers
        f = np.array([[*(m[:, :3] @ u)], [*(m[:, :3] @ v)], [*(m @ np.r_[corner, 1])]]).T
        if abs(np.linalg.det(f[:, :2])) < 1e-6:
            continue  # seen edge-on
        corners = f @ np.array([[0, tex.shape[1], 0, tex.shape[1]], [0, 0, tex.shape[0], tex.shape[0]], [1, 1, 1, 1]])
        x0, y0 = (max(0, int(np.floor(corners[i].min()))) for i in (0, 1))
        x1, y1 = min(w, int(np.ceil(corners[0].max()))), min(h, int(np.ceil(corners[1].max())))
        if x1 <= x0 or y1 <= y0:
            continue
        g = np.linalg.inv(np.r_[f, [[0, 0, 1]]]) @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
        warped = Image.fromarray(tex).transform((x1 - x0, y1 - y0), Image.AFFINE, tuple(g[:2].ravel()),
                                                resample=Image.BILINEAR)
        canvas.alpha_composite(warped, dest=(x0, y0))


def _render_view(tris, normals, colors, alphas, planes, shown, elev, azim, lo, hi, size, crop_to_box) -> np.ndarray:
    """
    One orthographic view as an RGB array that fits into size (w, h). The views along the axes are cropped exactly to
    the data box, the oblique one to its content. Rendered at 1.5x and scaled down, which smooths the edges.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image
    # how large does the data box come out in a figure of this size?
    box_w, box_h = _measure(size, elev, azim, lo, hi)
    k = 1.5 * (min(size[0] / box_w, size[1] / box_h) if crop_to_box else 1)
    fig_px = np.minimum(np.array(size) * k, 5000)
    # the labels, on a transparent background
    fig = plt.figure(figsize=(fig_px[0] / 100, fig_px[1] / 100), dpi=100)
    fig.patch.set_alpha(0)
    ax = _axes3d(fig, elev, azim, lo, hi)
    ax.patch.set_alpha(0)
    if len(tris):
        light = _toward_viewer(elev, azim) + np.array([0, 0, 0.5])  # from the viewer, a bit from above
        light /= np.linalg.norm(light)
        fc = np.c_[np.clip(colors * (0.35 + 0.65 * np.abs(normals @ light))[:, None], 0, 1), alphas]
        # one collection for all labels, so that every triangle is sorted against every other. Edges in the face
        # color hide hairline seams between opaque triangles; on see-through context labels they would show as a mesh
        ec = fc.copy()
        ec[alphas < 1, 3] = 0
        ax.add_collection3d(Poly3DCollection(tris, facecolors=fc, edgecolors=ec, linewidths=0.2))
    fig.canvas.draw()
    labels = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())
    m = _world_to_px(fig, ax, lo, hi)
    plt.close(fig)
    canvas = Image.new('RGBA', labels.size, (0, 0, 0, 255))
    if planes and shown:
        pieces = [planes[shown[0]]['whole']] if len(shown) == 1 else [p for a in shown for p in planes[a]['quarters']]
        _draw_planes(canvas, pieces, m, elev, azim)
    canvas.alpha_composite(labels)
    img = np.asarray(canvas.convert('RGB'))
    if crop_to_box:
        left, top, right, bottom = _box_px(m, lo, hi)
        img = img[max(0, int(round(top))):int(round(bottom)), max(0, int(round(left))):int(round(right))]
    else:
        ys, xs = np.nonzero(img.max(-1) > 12)
        if len(ys):
            img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    f = min(size[0] / img.shape[1], size[1] / img.shape[0])
    new = (max(1, int(round(img.shape[1] * f))), max(1, int(round(img.shape[0] * f))))
    return np.asarray(Image.fromarray(img).resize(new, Image.LANCZOS))


def render_3d_figure(seg: np.ndarray, image: np.ndarray, window: Tuple[float, float], spacing_zyx: Sequence[float],
                     point: Sequence[int], output_file: str, colors: Dict[int, Tuple[float, float, float]],
                     names: Optional[Dict[int, str]] = None, focus: Optional[int] = None, smooth: bool = True,
                     opacity: Optional[float] = None, frame: Tuple[int, int] = (2400, 1600)) -> None:
    """
    Writes the four views to output_file. seg and image are (k, j, i) arrays of an LPS-oriented image, window the
    image's gray value range, colors one RGB color per label value; point (k, j, i) is where the three image slices
    cross. focus: draw
    this label in color, the others gray and see-through. smooth: see label_surfaces. opacity of the labels in
    color: default SEE_THROUGH, or 1 (solid) for a single focus label. frame: the largest size of the PNG in pixels.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    names = names or {}
    if opacity is None:
        opacity = 1.0 if focus is not None else SEE_THROUGH
    context = [v for v in colors if focus is not None and v != focus]
    surfaces = label_surfaces(seg, spacing_zyx, context=context, smooth=smooth)
    planes, visible = image_planes(image, window, spacing_zyx, point)
    in_focus = {v: v not in context for v in surfaces}
    tris, normals, tri_colors, alphas = np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    if surfaces:
        tris = np.concatenate([xyz[f] for xyz, f, _ in surfaces.values()])
        normals = np.concatenate([n for _, _, n in surfaces.values()])
        tri_colors = np.concatenate([np.tile(colors[v] if in_focus[v] else CONTEXT_COLOR, (len(f), 1))
                                     for v, (_, f, _) in surfaces.items()])
        alphas = np.concatenate([np.full(len(f), float(opacity) if in_focus[v] else CONTEXT_ALPHA)
                                 for v, (_, f, _) in surfaces.items()])
    # frame the labels and what is visible of the slices (not the air around them)
    pts = [tris.reshape(-1, 3)] + (list(visible) if visible is not None else [])
    pts = np.concatenate([np.atleast_2d(p) for p in pts])
    if not len(pts):
        pts = np.array([[0, 0, 0], (np.array(seg.shape) - 1)[::-1] * np.asarray(spacing_zyx)[::-1]], dtype=float)
    lo, hi = pts.min(0), pts.max(0)
    hi = np.maximum(hi, lo + 1e-3 * max(1.0, float((hi - lo).max())))

    entries = [(colors[v] if in_focus[v] else CONTEXT_COLOR,
                f'{v}' + (f': {names[v]}' if names.get(v) else '') + ('' if in_focus[v] else ' (context)'))
               for v in surfaces]
    if len(entries) > MAX_LEGEND:
        entries = entries[:MAX_LEGEND - 1] + [((0, 0, 0), f'... and {len(entries) - MAX_LEGEND + 1} more labels')]
    gap, title_h, title_pt, legend_pt = 24, 56, 22, 18
    if entries:
        entry_w = 70 + 0.6 * legend_pt * 1.39 * max(len(e[1]) for e in entries)  # patch + text, in pixels
        ncol = int(max(1, min(len(entries), (frame[0] - 40) // entry_w)))
        legend_h = int(np.ceil(len(entries) / ncol) * legend_pt * 2.1 + 28)
    else:
        ncol, legend_h = 1, 16

    # four equal cells, shaped so that the views, each fitted into its cell, cover as much of the frame as possible
    aspects = [_projected_aspect(elev, azim, lo, hi) for _, elev, azim, _ in VIEWS]
    avail_w, avail_h = (frame[0] - gap) / 2, (frame[1] - 2 * title_h - gap - legend_h) / 2
    best = None
    for a in np.linspace(0.5, 3, 101):  # cell width / height
        ch = min(avail_h, avail_w / a)
        cw = ch * a
        cover = sum(min(cw, ch * r) * min(ch, cw / r) for r in aspects)
        if best is None or cover > best[0] * 1.001:
            best = (cover, int(cw), int(ch))
    _, cw, ch = best
    total_w, total_h = 2 * cw + gap, 2 * (title_h + ch) + gap + legend_h
    fig = plt.figure(figsize=(total_w / 100, total_h / 100), dpi=100, facecolor='black')
    for i, ((title, elev, azim, shown), r) in enumerate(zip(VIEWS, aspects)):
        x0, y0 = (i % 2) * (cw + gap), (i // 2) * (title_h + ch + gap) + title_h  # cell's top left, below its title
        im = _render_view(tris, normals, tri_colors, alphas, planes, shown, elev, azim, lo, hi,
                          (int(min(cw, ch * r)), int(min(ch, cw / r))), crop_to_box=i < 3)
        fig.text((x0 + cw / 2) / total_w, 1 - (y0 - 10) / total_h, title, color='white', fontsize=title_pt,
                 ha='center', va='bottom')
        x, y = x0 + (cw - im.shape[1]) / 2, y0 + (ch - im.shape[0]) / 2
        ax = fig.add_axes([x / total_w, 1 - (y + im.shape[0]) / total_h, im.shape[1] / total_w, im.shape[0] / total_h])
        ax.imshow(im, interpolation='none')
        ax.set_axis_off()
    if entries:
        fig.legend(handles=[Patch(facecolor=c, label=lab) for c, lab in entries], loc='lower center', ncol=ncol,
                   frameon=False, labelcolor='white', fontsize=legend_pt, handlelength=1.6, columnspacing=1.6,
                   borderaxespad=0.6)
    fig.savefig(output_file, dpi=100, facecolor='black')
    plt.close(fig)
