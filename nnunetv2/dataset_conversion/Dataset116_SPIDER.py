"""
SPIDER lumbar spine MRI -> nnU-Net raw dataset.

van der Graaf JW et al. (2024). Lumbar spine segmentation in MR images: a dataset and a public benchmark. Scientific
Data 11, 264. Data: https://doi.org/10.5281/zenodo.10159290 (CC BY 4.0).

Download images.zip and masks.zip from the Zenodo record and extract both into one folder, which then holds images/
and masks/ with files like 1_t1.mha, 1_t2.mha and 1_t2_SPACE.mha. Then

    python Dataset116_SPIDER.py -i EXTRACTED_FOLDER [-d 116] [-np 8]

Every MR series becomes one case, SPIDER_<patient>_<t1|t2|t2SPACE>, so the series of one patient share the patient
number (447 series of 218 patients). The series are not registered to each other. splits_final.json (5 folds) is
written next to the data and keeps all series of a patient in the same fold; nnU-Net uses it during planning. Random
folds would put series of the same patient into training and validation.

Labels. SPIDER numbers the vertebrae from the bottom up: 1 is the most caudal lumbar vertebra, usually but not always
L5 (transitional vertebrae), so the numbers are not anatomical levels. The sacrum is not segmented. SPIDER disc 200+k
is the disc below vertebra k, so disc 201 lies between vertebra 1 and the sacrum. The spinal canal is 100. The values
are made consecutive here: vertebrae 1-9 stay, spinal canal 100 -> 10, discs 201-209 -> 11-19, so disc_k (10 + k) is
the disc below vertebra_k.
"""
import argparse
import multiprocessing
import os
import re
from collections import defaultdict
from typing import List, Tuple

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, save_json

from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw
from nnunetv2.utilities.crossval_split import generate_crossval_split

SERIES = {'t1': 't1', 't2': 't2', 't2_SPACE': 't2SPACE'}
NUM_VERTEBRAE = 9  # the most vertebrae SPIDER labels in one series


def case_identifier(file_name: str) -> str:
    match = re.match(r'^(\d+)_(t1|t2|t2_SPACE)\.mha$', file_name)
    if match is None:
        raise ValueError(f'Unexpected SPIDER file name: {file_name}')
    return f'SPIDER_{int(match.group(1)):03d}_{SERIES[match.group(2)]}'


def remap_labels(seg: np.ndarray) -> np.ndarray:
    """Vertebrae 1-9 stay, spinal canal 100 -> 10, discs 201-209 -> 11-19."""
    out = np.zeros(seg.shape, dtype=np.uint8)
    for value in np.unique(seg):
        if value == 0:
            continue
        if 1 <= value <= NUM_VERTEBRAE:
            new = value
        elif value == 100:
            new = 10
        elif 201 <= value <= 200 + NUM_VERTEBRAE:
            new = value - 190
        else:
            raise ValueError(f'Unexpected SPIDER label value {value}')
        out[seg == value] = new
    return out


def convert_case(source_folder: str, file_name: str, images_dir: str, labels_dir: str) -> str:
    identifier = case_identifier(file_name)
    image = sitk.ReadImage(join(source_folder, 'images', file_name))
    mask = sitk.ReadImage(join(source_folder, 'masks', file_name))
    if image.GetSize() != mask.GetSize():
        raise RuntimeError(f'{file_name}: image and mask differ in size')
    # the masks' geometry differs from the images' only by floating point noise (< 1e-11)
    geometry_difference = max(np.abs(np.subtract(image.GetSpacing(), mask.GetSpacing())).max(),
                              np.abs(np.subtract(image.GetOrigin(), mask.GetOrigin())).max(),
                              np.abs(np.subtract(image.GetDirection(), mask.GetDirection())).max())
    if geometry_difference > 1e-3:
        raise RuntimeError(f'{file_name}: image and mask geometry differ by {geometry_difference}')
    seg = sitk.GetImageFromArray(remap_labels(sitk.GetArrayFromImage(mask)))
    seg.CopyInformation(image)
    sitk.WriteImage(image, join(images_dir, f'{identifier}_0000.nii.gz'), useCompression=True)
    sitk.WriteImage(seg, join(labels_dir, f'{identifier}.nii.gz'), useCompression=True)
    return identifier


def patient_grouped_splits(identifiers: List[str], n_splits: int = 5) -> List[dict]:
    """nnU-Net's default 5-fold split, drawn over patients instead of series."""
    series_of = defaultdict(list)
    for identifier in identifiers:
        series_of[identifier.rsplit('_', 1)[0]].append(identifier)
    patient_splits = generate_crossval_split(sorted(series_of), n_splits=n_splits)
    return [{k: sorted(i for p in split[k] for i in series_of[p]) for k in ('train', 'val')}
            for split in patient_splits]


def convert_spider(source_folder: str, dataset_id: int = 116, num_processes: int = 8) -> Tuple[str, int]:
    out_dir = join(nnUNet_raw, f'Dataset{dataset_id:03d}_spider')
    images_dir, labels_dir = join(out_dir, 'imagesTr'), join(out_dir, 'labelsTr')
    maybe_mkdir_p(images_dir)
    maybe_mkdir_p(labels_dir)
    file_names = sorted(f for f in os.listdir(join(source_folder, 'images')) if f.endswith('.mha'))
    with multiprocessing.get_context('spawn').Pool(num_processes) as pool:
        identifiers = pool.starmap(convert_case, [(source_folder, f, images_dir, labels_dir) for f in file_names])

    labels = {'background': 0}
    labels.update({f'vertebra_{i}': i for i in range(1, NUM_VERTEBRAE + 1)})
    labels['spinal_canal'] = 10
    labels.update({f'disc_{i}': 10 + i for i in range(1, NUM_VERTEBRAE + 1)})
    generate_dataset_json(
        out_dir,
        channel_names={0: 'MR'},
        labels=labels,
        num_training_cases=len(identifiers),
        file_ending='.nii.gz',
        dataset_name='SPIDER',
        reference='https://doi.org/10.5281/zenodo.10159290',
        citation='van der Graaf JW, van Hooff ML, Buckens CFM, et al. (2024). Lumbar spine segmentation in MR images: '
                 'a dataset and a public benchmark. Scientific Data 11, 264. '
                 'https://doi.org/10.1038/s41597-024-03090-w',
        description='Sagittal lumbar spine MRI (T1, T2 and T2-SPACE series of 218 patients with low back pain) with '
                    'segmentations of the vertebrae, the intervertebral discs and the spinal canal. One case per MR '
                    'series, SPIDER_<patient>_<t1|t2|t2SPACE>. Vertebrae are numbered from the bottom up '
                    '(vertebra_1 is the most caudal lumbar vertebra, not necessarily L5), the sacrum is not '
                    'segmented, and disc_k is the disc below vertebra_k.',
        license='CC-BY-4.0',
        converted_by='Fabian Isensee',
    )
    save_json(patient_grouped_splits(identifiers), join(out_dir, 'splits_final.json'), sort_keys=False)
    return out_dir, len(identifiers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_folder', type=str, required=True,
                        help='Folder with the extracted images.zip and masks.zip of the Zenodo record (images/, '
                             'masks/)')
    parser.add_argument('-d', '--dataset_id', type=int, default=116, help='nnU-Net dataset ID, default: 116')
    parser.add_argument('-np', '--num_processes', type=int, default=8, help='Number of processes, default: 8')
    args = parser.parse_args()
    folder, n = convert_spider(args.input_folder, args.dataset_id, args.num_processes)
    print(f'Converted {n} series into {folder}')
