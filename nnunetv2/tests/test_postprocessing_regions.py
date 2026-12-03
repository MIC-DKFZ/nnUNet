import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import load_json

from nnunetv2.postprocessing.remove_connected_components import determine_postprocessing

PLANS = {'dataset_name': 'Dataset001_Test', 'plans_name': 'nnUNetPlans', 'image_reader_writer': 'SimpleITKIO',
         'transpose_forward': [0, 1, 2], 'transpose_backward': [0, 1, 2], 'configurations': {},
         'label_manager': 'LabelManager'}
REGIONS = {'labels': {'background': 0, 'whole': [1, 2, 3], 'core': [2, 3], 'enhancing': 3},
           'regions_class_order': [1, 2, 3], 'channel_names': {'0': 'x'}, 'file_ending': '.nii.gz', 'numTraining': 2}
NESTED = {'labels': {'background': 0, 'organ': [1, 2], 'tumor': [2]}, 'regions_class_order': [1, 2],
          'channel_names': {'0': 'x'}, 'file_ending': '.nii.gz', 'numTraining': 2}
LABELS = {'labels': {'background': 0, 'a': 1, 'b': 2}, 'channel_names': {'0': 'x'}, 'file_ending': '.nii.gz',
          'numTraining': 2}


class _InlinePool:
    """stand-in for the spawn pools of determine_postprocessing and compute_metrics_on_folder (they dominate the
    runtime of these tiny cases)"""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def starmap(self, fn, iterable):
        return list(itertools.starmap(fn, iterable))


class _InlineContext:
    Pool = _InlinePool


def _run(tmp: str, dataset_json: dict, cases):
    ref, pred = Path(tmp) / 'ref', Path(tmp) / 'pred'
    ref.mkdir()
    pred.mkdir()
    for i, (r, p) in enumerate(cases):
        sitk.WriteImage(sitk.GetImageFromArray(r.astype(np.uint8)), str(ref / f'case{i}.nii.gz'))
        sitk.WriteImage(sitk.GetImageFromArray(p.astype(np.uint8)), str(pred / f'case{i}.nii.gz'))
    with mock.patch('multiprocessing.get_context', return_value=_InlineContext()):
        determine_postprocessing(str(pred), str(ref), PLANS, dataset_json, num_processes=1)
    return load_json(str(pred / 'postprocessing.json'))


def _tumor():
    """a lesion (edema rim around enhancing) and a second, small lesion that is necrotic core (label 2) only"""
    r = np.zeros((20, 20, 20), dtype=np.uint8)
    r[2:10, 2:10, 2:10] = 1
    r[3:9, 3:9, 3:9] = 3
    r[14:18, 14:18, 14:18] = 2
    return r


class TestRegionPostprocessing(unittest.TestCase):
    def test_no_step_that_lowers_an_enclosing_region(self):
        # the small lesion is predicted as enhancing: correct for 'whole' and 'core', wrong for 'enhancing'. Keeping
        # only the largest 'enhancing' component improves 'enhancing' but removes the lesion from 'whole' and 'core'
        cases = []
        for _ in range(2):
            r = _tumor()
            p = r.copy()
            p[14:18, 14:18, 14:18] = 3
            cases.append((r, p))
        with TemporaryDirectory() as tmp:
            pp = _run(tmp, REGIONS, cases)
        self.assertEqual(pp['postprocessing_fns'], [])
        self.assertGreaterEqual(pp['postprocessed']['foreground_mean']['Dice'],
                                pp['input_folder']['foreground_mean']['Dice'])

    def test_no_step_that_lowers_a_contained_region(self):
        # organ = (1, 2) contains tumor = (2,). A small separate tumor lesion is predicted correctly but wrapped in
        # false positive organ voxels: keeping only the largest organ component improves organ (more false than true
        # positives removed) but removes the lesion from tumor
        cases = []
        for _ in range(2):
            r = np.zeros((24, 24, 24), dtype=np.uint8)
            r[2:14, 2:14, 2:14] = 1
            r[5:9, 5:9, 5:9] = 2
            r[18:20, 18:20, 18:20] = 2
            p = r.copy()
            p[17:21, 17:21, 17:21] = 1
            p[18:20, 18:20, 18:20] = 2
            cases.append((r, p))
        with TemporaryDirectory() as tmp:
            pp = _run(tmp, NESTED, cases)
        self.assertEqual(pp['postprocessing_fns'], [])
        self.assertGreaterEqual(pp['postprocessed']['foreground_mean']['Dice'],
                                pp['input_folder']['foreground_mean']['Dice'])

    def test_step_that_helps_every_region_is_kept(self):
        # two true lesions (the second one is edema only), so keeping only the largest foreground or 'whole'
        # component would delete a true lesion and is rejected. A false positive 'core' blob in the background is a
        # separate 'core' component: removing it helps 'whole' and 'core' and hurts nothing, so it must be kept
        cases = []
        for _ in range(2):
            r = np.zeros((20, 20, 20), dtype=np.uint8)
            r[2:10, 2:10, 2:10] = 1
            r[3:8, 3:8, 3:8] = 3
            r[14:18, 14:18, 14:18] = 1
            p = r.copy()
            p[15:17, 3:5, 15:17] = 2
            cases.append((r, p))
        with TemporaryDirectory() as tmp:
            pp = _run(tmp, REGIONS, cases)
        self.assertEqual(pp['postprocessing_kwargs'], [{'labels_or_regions': [2, 3]}])
        self.assertGreater(pp['postprocessed']['foreground_mean']['Dice'],
                           pp['input_folder']['foreground_mean']['Dice'])

    def test_later_steps_compare_against_postprocessed_predictions(self):
        # a false positive edema blob away from the lesion: keeping only the largest foreground component removes it
        # and helps 'whole' without hurting anything. After that the 'whole' step changes nothing and must not be
        # chosen as well, which it would be if it were compared against the predictions from before the first step
        cases = []
        for _ in range(2):
            r = np.zeros((20, 20, 20), dtype=np.uint8)
            r[2:10, 2:10, 2:10] = 1
            r[3:8, 3:8, 3:8] = 3
            p = r.copy()
            p[15:17, 15:17, 15:17] = 1
            cases.append((r, p))
        with TemporaryDirectory() as tmp:
            pp = _run(tmp, REGIONS, cases)
        self.assertEqual(len(pp['postprocessing_fns']), 1)
        self.assertEqual(pp['postprocessing_kwargs'][0]['labels_or_regions'], [1, 2, 3])
        self.assertEqual(pp['postprocessed']['foreground_mean']['Dice'], 1)


class TestLabelPostprocessing(unittest.TestCase):
    def test_per_label_step_still_used(self):
        # label 2 has a spurious small component inside label 1 (so the foreground-wide step keeps it), separate from
        # the true label 2. Removing it only changes label 2, so the per-label step must still be chosen
        cases = []
        for _ in range(2):
            r = np.zeros((20, 20, 20), dtype=np.uint8)
            r[2:10, 2:10, 2:10] = 1
            r[4:8, 4:8, 4:8] = 2
            p = r.copy()
            p[9:10, 2:4, 2:4] = 2
            cases.append((r, p))
        with TemporaryDirectory() as tmp:
            pp = _run(tmp, LABELS, cases)
        self.assertIn({'labels_or_regions': 2}, pp['postprocessing_kwargs'])


if __name__ == '__main__':
    unittest.main()
