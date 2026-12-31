import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import save_json

from nnunetv2.evaluation.accumulate_cv_results import accumulate_cv_results
from nnunetv2.evaluation.evaluate_predictions import load_summary_json


def _segmentation(num_slices: int) -> np.ndarray:
    seg = np.zeros((8, 8, 8), dtype=np.uint8)
    seg[:num_slices, 2:6, 2:6] = 1
    return seg


def _write(seg: np.ndarray, file: Path):
    file.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.GetImageFromArray(seg), str(file))


class TestReferenceSegmentations(unittest.TestCase):
    """
    The merged cross-validation predictions must be compared with the same reference segmentations as the validation
    of the folds, the ensembles and the postprocessing: nnUNet_preprocessed/<dataset>/gt_segmentations
    """
    DATASET = 'Dataset001_Test'
    CASE = 'case0.nii.gz'

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw, self.preprocessed, self.model = (Path(tmp.name) / i for i in ('raw', 'preprocessed', 'model'))
        self.env = {'nnUNet_raw': str(self.raw), 'nnUNet_preprocessed': str(self.preprocessed)}
        self.labels_tr = self.raw / self.DATASET / 'labelsTr'
        self.gt_segmentations = self.preprocessed / self.DATASET / 'gt_segmentations'

        plans = {'dataset_name': self.DATASET, 'plans_name': 'nnUNetPlans', 'image_reader_writer': 'SimpleITKIO',
                 'label_manager': 'LabelManager', 'configurations': {}}
        dataset_json = {'labels': {'background': 0, 'a': 1}, 'channel_names': {'0': 'x'}, 'file_ending': '.nii.gz',
                        'numTraining': 1}
        # the prediction has 4 foreground slices
        _write(_segmentation(4), self.model / 'fold_0' / 'validation' / self.CASE)
        save_json(plans, str(self.model / 'plans.json'))
        save_json(dataset_json, str(self.model / 'dataset.json'))

    def _dice(self) -> float:
        merged = self.model / 'crossval_results_folds_0'
        with patch.dict(os.environ, self.env):
            accumulate_cv_results(str(self.model), str(merged), (0,), num_processes=1)
        return load_summary_json(str(merged / 'summary.json'))['mean'][1]['Dice']

    def test_label_files_with_other_names(self):
        # the 'dataset' key of dataset.json allows label files that are not named after their case
        _write(_segmentation(4), self.labels_tr / 'case0_seg.nii.gz')
        _write(_segmentation(4), self.gt_segmentations / self.CASE)
        self.assertEqual(self._dice(), 1)

    def test_labels_tr_is_not_what_was_trained_on(self):
        # 'dataset' refers to another folder, but there is a labelsTr as well
        _write(_segmentation(4), self.raw / self.DATASET / 'labelsTr_corrected' / self.CASE)
        _write(_segmentation(1), self.labels_tr / self.CASE)
        _write(_segmentation(4), self.gt_segmentations / self.CASE)
        self.assertEqual(self._dice(), 1)

    def test_labels_tr_without_gt_segmentations(self):
        _write(_segmentation(2), self.labels_tr / self.CASE)
        self.assertAlmostEqual(self._dice(), 2 * 2 / (2 + 4))

    def test_only_one_of_the_folders_is_configured(self):
        for variable, file, num_slices in (('nnUNet_raw', self.labels_tr / self.CASE, 2),
                                           ('nnUNet_preprocessed', self.gt_segmentations / self.CASE, 4)):
            with self.subTest(variable=variable), patch.dict(os.environ):
                _write(_segmentation(num_slices), file)
                for i in self.env:
                    os.environ.pop(i, None)
                with patch.object(self, 'env', {variable: self.env[variable]}):
                    self.assertAlmostEqual(self._dice(), 2 * num_slices / (num_slices + 4))


if __name__ == '__main__':
    unittest.main()
