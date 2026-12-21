"""
preview.png for the model card: one slice of a validation case, three times side by side: the image, the reference
segmentation and the cross-validation prediction of the default variant (the model did not see this case in
training).

Only made when the data license allows sharing adapted material (metadata.preview_allowed): the picture shows the
image and its annotation. It is read from nnUNet_raw, so it needs the raw dataset.
"""
import copy
import os
from typing import Optional

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json, save_json

from nnunetv2.hub import metadata as md

PREVIEW_FILE = 'preview.png'
# the categorical palette (8 hues, colorblind-checked); more labels continue with tab20
PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#0ca30c', '#9085e9', '#e34948']
SURFACE, TEXT = '#1a1a19', '#f0efec'
MAX_CASES_SCANNED = 20


def _colors(values):
    import matplotlib
    extra = [matplotlib.colors.to_hex(c) for c in matplotlib.colormaps['tab20'].colors]
    hsv = [matplotlib.colors.to_hex(matplotlib.colormaps['hsv'](i / 32)) for i in range(32)]
    pool = PALETTE + extra + hsv
    return {v: pool[i % len(pool)] for i, v in enumerate(sorted(values))}


def _window(image_slice: np.ndarray, plans: dict, configuration: str):
    """CT: nnU-Net's foreground percentiles of the dataset. Everything else: percentiles of the slice."""
    scheme = plans['configurations'][configuration]['normalization_schemes'][0]
    props = (plans.get('foreground_intensity_properties_per_channel') or {}).get('0')
    if scheme == 'CTNormalization' and props:
        return props['percentile_00_5'], props['percentile_99_5']
    nz = image_slice[image_slice != 0]
    nz = nz if nz.size else image_slice.ravel()
    return float(np.percentile(nz, 1)), float(np.percentile(nz, 99))


def _load_for_display(image_file: str, reference_file: str, prediction_file: str, reader):
    """
    First channel, reference and prediction as arrays (z, y, x) in LPS orientation, so that axial slices show the
    usual radiological view (anterior up, patient left on the right), plus the spacing in that axis order. Files
    SimpleITK cannot read (png, tif, ...) are used as the nnU-Net reader gives them.
    """
    try:
        import SimpleITK as sitk
        arrays, spacing = [], None
        for f in (image_file, reference_file, prediction_file):
            img = sitk.ReadImage(f)
            if img.GetDimension() == 3:
                img = sitk.DICOMOrient(img, 'LPS')
            arrays.append(sitk.GetArrayFromImage(img))
            spacing = spacing or list(img.GetSpacing())[::-1]
        if arrays[0].ndim == 2:
            arrays = [a[None] for a in arrays]
            spacing = [1.0] + spacing
        return arrays[0], arrays[1], arrays[2], spacing
    except Exception:
        image, props = reader.read_images([image_file])
        ref, pred = reader.read_seg(reference_file)[0][0], reader.read_seg(prediction_file)[0][0]
        return image[0], ref, pred, list(props['spacing'])


def make_preview(package_folder: str, raw_folder: Optional[str] = None) -> Optional[dict]:
    """
    Writes preview.png into a packaged folder and records it in model_info.json ('preview'). Returns that record, or
    None if the license does not allow it or the raw data is not available (an older preview is then removed).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.utilities.utils import get_filenames_of_train_images_and_targets

    info_file = join(package_folder, 'model_info.json')
    info = load_json(info_file)
    dataset_meta = md.load_yaml(join(package_folder, 'dataset.yaml'))
    dataset, variant = info['dataset'], info['default_variant']
    if raw_folder is None:
        from nnunetv2.paths import nnUNet_raw
        raw_folder = nnUNet_raw
    allowed, reason = md.preview_allowed(dataset_meta)
    raw_dataset = join(raw_folder, dataset) if raw_folder else None
    if allowed and not info.get('cross_validation', True):  # the preview shows a cross-validation prediction
        allowed, reason = False, 'the model has no cross-validation predictions'
    if info.get('private_data'):  # never an image of non-public data, whatever dataset.yaml says
        allowed, reason = False, 'the data is not public'
    if not allowed or raw_dataset is None or not os.path.isdir(raw_dataset):
        print(f'{dataset}: no preview image ({reason if not allowed else "raw dataset not found"})')
        if os.path.isfile(join(package_folder, PREVIEW_FILE)):
            os.remove(join(package_folder, PREVIEW_FILE))
        info.pop('preview', None)
        save_json(info, info_file, sort_keys=False)
        return None

    vdir = join(package_folder, dataset, variant)
    plans = load_json(join(vdir, 'plans.json'))
    dataset_json = load_json(join(vdir, 'dataset.json'))
    configuration = info['variants'][variant]['configuration']
    reader = PlansManager(plans).image_reader_writer_class()
    # the raw dataset.json says where the raw files are (it can list them explicitly, e.g. from another dataset); the
    # packaged one is the public version without that
    raw_json_file = join(raw_dataset, 'dataset.json')
    files = get_filenames_of_train_images_and_targets(
        raw_dataset, copy.deepcopy(load_json(raw_json_file) if isfile(raw_json_file) else dataset_json))
    splits = load_json(join(package_folder, dataset, 'splits_final.json'))
    ending = info['file_ending']

    # the case with the most labels (then the most foreground) among the first validation cases of fold 0, unless
    # dataset.yaml names one (preview_case)
    fold = 0
    case = dataset_meta.get('preview_case')
    if case is not None and case not in splits[fold]['val']:
        raise ValueError(f'preview_case {case} is not a validation case of fold {fold}')
    best = None
    for c in ([] if case else sorted(splits[fold]['val'])[:MAX_CASES_SCANNED]):
        seg = reader.read_seg(files[c]['label'])[0][0]
        counts = np.bincount(seg.ravel().astype(np.int64, copy=False))[1:]
        score = (int(np.count_nonzero(counts)), int(counts.sum()))  # labels present, foreground voxels
        if best is None or score > best[0]:
            best = (score, c)
    case = case or best[1]
    image, ref, pred, spacing = _load_for_display(files[case]['images'][0], files[case]['label'],
                                                  join(vdir, f'fold_{fold}', 'validation', case + ending), reader)

    # slice through the lowest-resolution axis (axial for typical scans), where the reference shows the most
    axis = int(np.argmax(spacing)) if max(spacing) / min(spacing) > 1.5 else 0
    scores = [(len(np.unique(s[s > 0])), int((s > 0).sum()))
              for s in (np.take(ref, i, axis=axis) for i in range(ref.shape[axis]))]
    idx = max(range(len(scores)), key=lambda i: scores[i])
    img2d = np.take(image, idx, axis=axis).astype(np.float32)
    ref2d, pred2d = np.take(ref, idx, axis=axis), np.take(pred, idx, axis=axis)
    in_plane = [s for i, s in enumerate(spacing) if i != axis]
    if axis != 0:  # rows are then the z axis, which runs inferior to superior: show superior at the top
        img2d, ref2d, pred2d = img2d[::-1], ref2d[::-1], pred2d[::-1]
    # for datasets whose image headers get the orientation wrong (dataset.yaml preview_flip)
    if dataset_meta.get('preview_flip') == 'vertical':
        img2d, ref2d, pred2d = img2d[::-1], ref2d[::-1], pred2d[::-1]
    elif dataset_meta.get('preview_flip') == 'horizontal':
        img2d, ref2d, pred2d = img2d[:, ::-1], ref2d[:, ::-1], pred2d[:, ::-1]

    rco = info.get('regions_class_order') or dataset_json.get('regions_class_order')
    values = md.label_values(info['labels'], rco)
    readable = {v: dataset_meta['labels'].get(k, k) for k, v in values.items()}
    colors = _colors(set(values.values()))
    lo, hi = _window(img2d, plans, configuration)
    gray = np.clip((img2d - lo) / max(hi - lo, 1e-6), 0, 1)

    def overlay(seg2d):
        rgb = np.repeat(gray[..., None], 3, axis=-1)
        for v, c in colors.items():
            m = seg2d == v
            if m.any():
                rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(matplotlib.colors.to_rgb(c))
        return rgb

    rows, cols = gray.shape
    aspect = in_plane[0] / in_plane[1]
    panel_w = 4.0
    panel_h = float(np.clip(panel_w * rows * aspect / cols, 1.5, 6.0))
    present = sorted(set(np.unique(ref2d)) | set(np.unique(pred2d)) - {0})
    legend_rows = int(np.ceil(len([v for v in present if v in readable]) / 4))
    fig, axes = plt.subplots(1, 3, figsize=(3 * panel_w, panel_h + 0.5 + 0.3 * legend_rows), facecolor=SURFACE)
    for ax, (title, pic) in zip(axes, [('image', gray), ('reference', overlay(ref2d)),
                                       ('prediction (cross-validation)', overlay(pred2d))]):
        ax.imshow(pic, cmap='gray' if pic.ndim == 2 else None, vmin=0, vmax=1, aspect=aspect, interpolation='nearest')
        ax.set_title(title, color=TEXT, fontsize=11)
        ax.axis('off')
    handles = [Patch(facecolor=colors[v], edgecolor='none', label=readable[v]) for v in present if v in readable]
    if handles:
        fig.legend(handles=handles, loc='lower center', ncol=min(4, len(handles)), frameon=False, fontsize=9,
                   labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.3 * legend_rows / (panel_h + 0.5 + 0.3 * legend_rows) + 0.02, 1, 1))
    fig.savefig(join(package_folder, PREVIEW_FILE), dpi=100, facecolor=SURFACE, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

    record = {'file': PREVIEW_FILE, 'case': case, 'fold': fold, 'variant': variant, 'axis': axis, 'slice': int(idx)}
    info['preview'] = record
    save_json(info, info_file, sort_keys=False)
    print(f'{dataset}: preview image of {case}, axis {axis} slice {idx}')
    return record
