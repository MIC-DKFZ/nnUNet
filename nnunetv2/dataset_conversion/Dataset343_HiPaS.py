"""
HiPaS: pulmonary artery and vein segmentation on chest CT (Chu et al., Nat Commun 2025), Zenodo, MIT licence.

Download (Zenodo record 14879605, "HiPaS Artery-vein Segmentation on non-contrast CT", published 2025-02-17):
    https://zenodo.org/records/14879605
    ct_scan.zip (23,978,140,355 bytes, md5 2f4349c995f6442e0716a6e5d6f73285)
    annotation.zip (68,883,107 bytes, md5 404076d6728455383ce77ac9839cf05f)
    metadata.xlsx (14,887 bytes, md5 859c1c04e7fd07d7be8c88b54f7d2e2d)
The other versions of the record are not needed: v2.0.1 (10.5281/zenodo.14334240) is a snapshot of the authors' GitHub
code and record 17073997 (2025-09-09) is a model checkpoint. The zips are read directly, no need to extract them:
    python Dataset343_HiPaS.py ct_scan.zip annotation.zip metadata.xlsx [-o output_base] [-np 8]

What the release contains (checked 2026-11-20):
- 250 cases 001-250: ct_scan/<id>.npz, annotation/artery/<id>.npz and annotation/vein/<id>.npz, each holding one int16
  array under the key 'data' with shape (512, 512, n_slices). The CT is in HU at its original resolution (the
  "resampled to 512^3 and normalized to [0, 1]" in the authors' GitHub readme is about other sample data). Masks are
  0/1.
- The npz files carry no spacing or orientation. metadata.xlsx lists the voxel size of every case ("Resolution",
  [x, y, z] in mm in array axis order): in-plane 0.50-0.98 mm, slice spacing 1.0 mm for 240 cases (two of them listed
  as 0.9999999 and 0.99999976), 0.625 mm for 6, 1.25 mm for 3 and 0.8 mm for 1. With these values every case is
  plausible: body width 258-459 mm, lung height 202-468 mm, lung volume 2.2-10 l, artery and vein volume 96-436 ml.
- Array axes: axis 0 runs anterior -> posterior, axis 1 patient right -> left, axis 2 inferior -> superior (lungs are
  upright in all cases; heart, liver and spine position checked on a sample, and heart and spine on an axial slice of
  every converted case). This is the usual DICOM axial layout, so images are written with axes (2, 0, 1) as (z, y, x)
  and identity direction (LPS), which viewers show in standard orientation. The origin is unknown and set to 0.
- Intensities are kept as released (int16 HU). They come from different exports: the value outside the reconstruction
  FOV is -1024, -2048, -3000 or -3024, some cases have rare extreme values (as low as -32686, as high as 32708), and
  cases 197-250 were clipped to [-1000, 400] before release.
- The record is titled "non-contrast CT", but most cases are contrast enhanced: the median HU in the vessel interior
  (vessel masks eroded by 3 voxels) is about 260 for cases 001-102, about 40 for 103-196 and about 220 for 197-250.
  125 of the 235 converted cases are above 150 HU, 102 below 100; see vessel_core_median_hu in cases.csv.
- Artery and vein masks overlap in every case: 0.5-6.3% (median 1.4%) of the smaller mask. In the cases inspected this
  is a seam one or two voxels thick where the two trees touch. Each overlap voxel goes to the class whose nearest
  non-overlapping voxel is closer (physical distance, ties -> artery).
- 15 scans are in the release twice (see EXCLUDED): the CT of the later case equals the earlier one after clipping to
  [-1000, 400] (up to 1 HU), but the annotations differ (Dice 0.69-0.89). The later annotation is the more complete one:
  29 of its 30 masks are larger (more peripheral vessels) and every later artery tree is one connected component
  (earlier ones have up to 21). So the later case is kept and the earlier one is left out. Matching axial slices
  between all cases found no other duplicates, also none with a different z range.

Labels: 1 = artery (pulmonary arteries including the pulmonary trunk), 2 = vein (pulmonary veins including the left
atrium). All 235 remaining cases go to imagesTr; there is no official train/test split. cases.csv in the dataset folder
lists source id, spacing, intensity range, voxel counts and overlap per case.
"""
import argparse
import csv
import io
import json
import zipfile
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p
from scipy import ndimage

from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw

DATASET_NAME = 'Dataset343_HiPaS'

# excluded case -> case with the same scan and the more complete annotation (kept)
EXCLUDED = {
    '026': '202', '028': '224', '029': '226', '031': '208', '032': '210', '034': '218', '035': '228', '036': '250',
    '037': '240', '038': '229', '041': '209', '045': '242', '046': '230', '047': '233', '049': '249',
}

CSV_COLUMNS = ['case', 'source_id', 'spacing_x', 'spacing_y', 'spacing_z', 'size_x', 'size_y', 'size_z', 'ct_min',
               'ct_max', 'vessel_core_median_hu', 'artery_voxels', 'vein_voxels', 'overlap_voxels',
               'overlap_to_artery', 'overlap_to_vein', 'replaces']


def read_metadata_spacings(xlsx_file: str) -> dict:
    """metadata.xlsx -> {source id: [sx, sy, sz]} in array axis order. Plain zip/xml so that openpyxl is not needed."""
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with zipfile.ZipFile(xlsx_file) as z:
        shared = [''.join(t.text or '' for t in si.iter(f'{ns}t'))
                  for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(f'{ns}si')]
        sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    rows = []
    for row in sheet.iter(f'{ns}row'):
        cells = []
        for c in row.findall(f'{ns}c'):
            assert c.get('t') == 's', 'expected only text cells in metadata.xlsx'
            cells.append(shared[int(c.find(f'{ns}v').text)].strip())
        rows.append(cells)
    assert rows[0] == ['CT scan', 'Resolution'], rows[0]
    spacings = {}
    for name, resolution in rows[1:]:
        assert name.endswith('.npz'), name
        spacings[name[:-4]] = [float(i) for i in json.loads(resolution)]
    return spacings


def read_npz(zip_file: str, member: str) -> np.ndarray:
    with zipfile.ZipFile(zip_file) as z:
        raw = z.read(member)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        assert f.files == ['data'], (member, f.files)
        return f['data']


def resolve_overlap(artery: np.ndarray, vein: np.ndarray, spacing) -> tuple:
    """
    In place: gives every voxel in both masks to the class whose nearest exclusive voxel is closer (ties -> artery).
    Returns the number of overlap voxels given to artery and to vein.
    """
    both = artery & vein
    if not both.any():
        return 0, 0
    idx = np.argwhere(artery | vein)
    crop = tuple(slice(lo, hi + 1) for lo, hi in zip(idx.min(0), idx.max(0)))
    a, v, b = artery[crop], vein[crop], both[crop]  # views
    a_only, v_only = a & ~v, v & ~a
    dist_a = ndimage.distance_transform_edt(~a_only, sampling=spacing) if a_only.any() else np.full(b.shape, np.inf)
    dist_v = ndimage.distance_transform_edt(~v_only, sampling=spacing) if v_only.any() else np.full(b.shape, np.inf)
    to_vein = b & (dist_v < dist_a)
    to_artery = b & ~to_vein
    a[to_vein] = False
    v[to_artery] = False
    return int(to_artery.sum()), int(to_vein.sum())


def write_nifti(arr: np.ndarray, spacing, filename: str):
    # arr axes (0, 1, 2) = (anterior->posterior, right->left, inferior->superior); sitk wants (z, y, x)
    itk = sitk.GetImageFromArray(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    itk.SetSpacing((spacing[1], spacing[0], spacing[2]))
    sitk.WriteImage(itk, filename, True)


def convert_case(source_id: str, spacing, ct_zip: str, annotation_zip: str, out_dir: str) -> dict:
    case = f'HiPaS_{source_id}'
    ct = read_npz(ct_zip, f'ct_scan/{source_id}.npz')
    artery = read_npz(annotation_zip, f'annotation/artery/{source_id}.npz')
    vein = read_npz(annotation_zip, f'annotation/vein/{source_id}.npz')
    assert ct.dtype == np.int16 and ct.ndim == 3 and ct.shape == artery.shape == vein.shape, source_id
    assert set(np.unique(artery)) <= {0, 1} and set(np.unique(vein)) <= {0, 1}, source_id
    artery, vein = artery.astype(bool), vein.astype(bool)

    n_artery, n_vein, n_overlap = int(artery.sum()), int(vein.sum()), int((artery & vein).sum())
    core = ndimage.binary_erosion(artery | vein, iterations=3)
    core_median = float(np.median(ct[core])) if core.any() else float('nan')
    to_artery, to_vein = resolve_overlap(artery, vein, spacing)
    seg = artery.astype(np.uint8)
    seg[vein] = 2

    write_nifti(ct, spacing, join(out_dir, 'imagesTr', f'{case}_0000.nii.gz'))
    write_nifti(seg, spacing, join(out_dir, 'labelsTr', f'{case}.nii.gz'))
    replaced = [k for k, v in EXCLUDED.items() if v == source_id]
    return {
        'case': case, 'source_id': source_id,
        'spacing_x': spacing[1], 'spacing_y': spacing[0], 'spacing_z': spacing[2],
        'size_x': ct.shape[1], 'size_y': ct.shape[0], 'size_z': ct.shape[2],
        'ct_min': int(ct.min()), 'ct_max': int(ct.max()), 'vessel_core_median_hu': core_median,
        'artery_voxels': n_artery, 'vein_voxels': n_vein, 'overlap_voxels': n_overlap,
        'overlap_to_artery': to_artery, 'overlap_to_vein': to_vein,
        'replaces': replaced[0] if replaced else '',
    }


def convert(ct_zip: str, annotation_zip: str, metadata_xlsx: str, output_base: str, num_processes: int = 8):
    spacings = read_metadata_spacings(metadata_xlsx)
    with zipfile.ZipFile(ct_zip) as z:
        ct_ids = sorted(i.filename[len('ct_scan/'):-4] for i in z.infolist() if i.filename.endswith('.npz'))
    with zipfile.ZipFile(annotation_zip) as z:
        names = [i.filename for i in z.infolist() if i.filename.endswith('.npz')]
    artery_ids = sorted(n[len('annotation/artery/'):-4] for n in names if n.startswith('annotation/artery/'))
    vein_ids = sorted(n[len('annotation/vein/'):-4] for n in names if n.startswith('annotation/vein/'))
    assert len(ct_ids) == 250 and ct_ids == artery_ids == vein_ids == sorted(spacings), 'unexpected release content'
    source_ids = [i for i in ct_ids if i not in EXCLUDED]

    out_dir = join(output_base, DATASET_NAME)
    maybe_mkdir_p(join(out_dir, 'imagesTr'))
    maybe_mkdir_p(join(out_dir, 'labelsTr'))
    with Pool(num_processes) as p:
        rows = p.starmap(convert_case, [(i, spacings[i], ct_zip, annotation_zip, out_dir) for i in source_ids])

    with open(join(out_dir, 'cases.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    generate_dataset_json(
        out_dir,
        channel_names={0: 'CT'},
        labels={'background': 0, 'artery': 1, 'vein': 2},
        num_training_cases=len(rows),
        file_ending='.nii.gz',
        dataset_name=DATASET_NAME,
        reference='https://doi.org/10.5281/zenodo.14879605',
        citation='Chu Y, Luo G, Zhou L, et al. (2025). Deep learning-driven pulmonary artery and vein segmentation '
                 'reveals demography-associated vasculature anatomical differences. Nature Communications 16, 2262. '
                 'https://doi.org/10.1038/s41467-025-56505-6',
        release='Zenodo record 14879605 (published 2025-02-17)',
        description='Chest CT (non-contrast and contrast enhanced, original resolution, spacing from the release\'s '
                    'metadata.xlsx) with pulmonary artery and vein annotations. One case per scan, HiPaS_<release id>. '
                    '15 scans that the release contains twice are only included once, with the more complete '
                    'annotation. Where the released artery and vein masks overlap, each voxel goes to the class with '
                    'the closer non-overlapping voxel. Per-case details are in cases.csv.',
        license='MIT',
        converted_by='Fabian Isensee',
    )
    return out_dir, len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ct_zip', type=str, help='ct_scan.zip from the Zenodo record')
    parser.add_argument('annotation_zip', type=str, help='annotation.zip from the Zenodo record')
    parser.add_argument('metadata_xlsx', type=str, help='metadata.xlsx from the Zenodo record')
    parser.add_argument('-o', '--output_base', type=str, default=nnUNet_raw,
                        help='Folder in which Dataset343_HiPaS is created. Default: nnUNet_raw')
    parser.add_argument('-np', '--num_processes', type=int, default=8,
                        help='Default: 8')
    args = parser.parse_args()
    out, n = convert(args.ct_zip, args.annotation_zip, args.metadata_xlsx, args.output_base, args.num_processes)
    print(f'Wrote {n} cases to {out}')
