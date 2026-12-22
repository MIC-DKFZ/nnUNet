import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import load_json, save_json

import nnunetv2.experiment_planning.experiment_planners.default_experiment_planner as planner_module
from nnunetv2.configuration import ANISO_THRESHOLD
from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import ExperimentPlanner


def _planner(shapes, spacings, suppress_transpose=False):
    """Only what determine_transpose reads: the fingerprint's shapes and spacings."""
    p = object.__new__(ExperimentPlanner)
    p.suppress_transpose = suppress_transpose
    p.overwrite_target_spacing = None
    p.anisotropy_threshold = ANISO_THRESHOLD
    p.dataset_fingerprint = {'shapes_after_crop': shapes, 'spacings': spacings}
    return p


class TestDetermineTranspose(unittest.TestCase):
    def test_2d_slice_axis_comes_first_wherever_it_is_stored(self):
        # 2D images in 3D files with a real spacing on the size 1 axis, e.g. a sagittal (size 1 axis last when read)
        # or coronal (middle) slice
        cases = [
            ([[52, 36, 1], [50, 40, 1]], [[1, 1, 1], [1, 1, 1]], [2, 0, 1]),
            ([[52, 1, 36], [50, 1, 40]], [[1, 1, 1], [1, 1, 1]], [1, 0, 2]),
            # already first, but its spacing is the smallest, so the spacing rule would have moved it away
            ([[1, 52, 36], [1, 50, 40]], [[0.5, 1, 1], [0.5, 1, 1]], [0, 1, 2]),
        ]
        for shapes, spacings, expected in cases:
            with self.subTest(shapes=shapes[0], spacings=spacings[0]):
                forward, backward = _planner(shapes, spacings).determine_transpose()
                self.assertEqual(list(forward), expected)
                self.assertEqual([list(forward).index(i) for i in range(3)], list(backward))

    def test_unchanged_where_the_spacing_rule_applies(self):
        cases = [
            # 2D images read as 2D: the readers put the slice axis first, with spacing 999 x the largest spacing
            ([[1, 52, 36], [1, 50, 40]], [[999, 1, 1], [999, 1, 1]], [0, 1, 2]),
            # 3D, anisotropic along axis 0 or axis 2
            ([[20, 256, 256], [24, 256, 256]], [[5, 0.8, 0.8], [5, 0.8, 0.8]], [0, 1, 2]),
            ([[256, 256, 20], [256, 256, 24]], [[0.8, 0.8, 5], [0.8, 0.8, 5]], [2, 0, 1]),
            # size 1 in some cases only, even in most of them: not 2D data
            ([[52, 36, 1], [50, 40, 3]], [[1, 1, 1], [1, 1, 1]], [0, 1, 2]),
            ([[52, 36, 1]] * 3 + [[50, 40, 3]] * 2, [[1, 1, 1]] * 5, [0, 1, 2]),
        ]
        for shapes, spacings, expected in cases:
            with self.subTest(shapes=shapes, spacings=spacings[0]):
                forward, _ = _planner(shapes, spacings).determine_transpose()
                self.assertEqual(list(forward), expected)

    def test_suppress_transpose(self):
        forward, backward = _planner([[52, 36, 1]], [[1, 1, 1]], suppress_transpose=True).determine_transpose()
        self.assertEqual((list(forward), list(backward)), ([0, 1, 2], [0, 1, 2]))


class TestPlans2D(unittest.TestCase):
    @staticmethod
    def _plan(shapes, spacings, overwrite_target_spacing=None, old_plans=None):
        """Plans the dataset and returns the plans file it writes (on top of old_plans, if given)."""
        with tempfile.TemporaryDirectory() as tmp:
            name = 'Dataset999_Plans2D'
            raw, pre = os.path.join(tmp, 'raw', name), os.path.join(tmp, 'pre', name)
            for d in (os.path.join(raw, 'imagesTr'), os.path.join(raw, 'labelsTr'), pre):
                os.makedirs(d)
            if old_plans is not None:
                save_json(old_plans, os.path.join(pre, 'nnUNetPlans.json'))
            for i in range(len(shapes)):  # the planner only needs the files to exist (to pick the reader)
                for f in (os.path.join(raw, 'imagesTr', f'case{i}_0000.nii.gz'),
                          os.path.join(raw, 'labelsTr', f'case{i}.nii.gz')):
                    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((2, 2), dtype=np.uint8)), f)
            save_json({'channel_names': {'0': 'MRI'}, 'labels': {'background': 0, 'a': 1},
                       'numTraining': len(shapes), 'file_ending': '.nii.gz'}, os.path.join(raw, 'dataset.json'))
            save_json({'shapes_after_crop': shapes, 'spacings': spacings, 'median_relative_size_after_cropping': 1,
                       'foreground_intensity_properties_per_channel': {'0': {}}},
                      os.path.join(pre, 'dataset_fingerprint.json'))
            with mock.patch.object(planner_module, 'nnUNet_raw', os.path.join(tmp, 'raw')), \
                    mock.patch.object(planner_module, 'nnUNet_preprocessed', os.path.join(tmp, 'pre')), \
                    redirect_stdout(StringIO()):
                ExperimentPlanner(name, overwrite_target_spacing=overwrite_target_spacing).plan_experiment()
            return load_json(os.path.join(pre, 'nnUNetPlans.json'))

    def test_2d_data_gets_2d_plans_only(self):
        cases = [
            # coronal slices: the size 1 axis is in the middle when read
            ([[52 + i, 1, 36] for i in range(5)], [[1, 1, 1]] * 5, [1, 0, 2]),
            # read as 2D, with different pixel spacings: the placeholder spacing of the slice axis differs between
            # cases, and resampling to the target spacing would give most of them 2 slices
            ([[1, 128, 128]] * 5, [[999 * s, s, s] for s in (0.1, 0.1, 0.2, 0.2, 0.2)], [0, 1, 2]),
        ]
        for shapes, spacings, transpose_forward in cases:
            with self.subTest(shapes=shapes[0], spacings=spacings[0]):
                plans = self._plan(shapes, spacings)
                self.assertEqual(plans['transpose_forward'], transpose_forward)
                self.assertEqual(list(plans['configurations'].keys()), ['2d'])
                self.assertEqual(len(plans['configurations']['2d']['patch_size']), 2)

    def test_2d_data_with_overwrite_target_spacing(self):
        # a target spacing for 3d_fullres that would resample the size 1 axis to several slices changes nothing
        plans = self._plan([[192, 192, 1]] * 5, [[1, 1, 1]] * 5, overwrite_target_spacing=(1., 1., 0.25))
        self.assertEqual(plans['transpose_forward'], [2, 0, 1])
        self.assertEqual(list(plans['configurations'].keys()), ['2d'])

    def test_replanning_2d_data_drops_old_3d_configurations(self):
        # as planned by older versions: 3d configurations, and for (H, W, 1) data another transpose_forward
        for shapes, spacings, old_transpose in (
                ([[52 + i, 36, 1] for i in range(5)], [[1, 1, 1]] * 5, [0, 1, 2]),
                ([[1, 128, 128]] * 5, [[999 * s, s, s] for s in (0.1, 0.1, 0.2, 0.2, 0.2)], None)):
            with self.subTest(shapes=shapes[0], spacings=spacings[0]):
                old_plans = self._plan(shapes, spacings)
                new_transpose = old_plans['transpose_forward']
                if old_transpose is not None:
                    old_plans['transpose_forward'] = old_plans['transpose_backward'] = old_transpose
                old_plans['configurations']['3d_fullres'] = {'patch_size': [56, 40, 1]}
                old_plans['configurations']['3d_lowres'] = {'inherits_from': '3d_fullres'}
                old_plans['configurations']['my_config'] = {'inherits_from': '2d'}
                plans = self._plan(shapes, spacings, old_plans=old_plans)
                self.assertEqual(plans['transpose_forward'], new_transpose)
                self.assertEqual(sorted(plans['configurations'].keys()), ['2d', 'my_config'])

    def test_replanning_3d_data_keeps_custom_configurations(self):
        shapes, spacings = [[20 + i, 64, 64] for i in range(5)], [[3, 1, 1]] * 5
        old_plans = self._plan(shapes, spacings)
        old_plans['transpose_forward'] = old_plans['transpose_backward'] = [2, 0, 1]  # e.g. the data changed since
        old_plans['configurations']['3d_fullres_bs4'] = {'inherits_from': '3d_fullres', 'batch_size': 4}
        plans = self._plan(shapes, spacings, old_plans=old_plans)
        self.assertIn('3d_fullres_bs4', plans['configurations'])
        self.assertIn('3d_fullres', plans['configurations'])

    def test_3d_data_keeps_3d_plans(self):
        plans = self._plan([[20 + i, 64, 64] for i in range(5)], [[3, 1, 1]] * 5)
        self.assertEqual(plans['transpose_forward'], [0, 1, 2])
        self.assertIn('3d_fullres', plans['configurations'])


if __name__ == '__main__':
    unittest.main()
