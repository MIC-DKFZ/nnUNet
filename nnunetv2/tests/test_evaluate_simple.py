import os
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import join, load_json, maybe_mkdir_p, save_json

from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder_simple
from nnunetv2.imageio.tif_reader_writer import Tiff3DIO


class TestEvaluateSimple(unittest.TestCase):
    """nnUNetv2_evaluate_simple has no dataset.json, it infers the file ending from the files in the reference folder"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref, self.pred = join(tmp.name, 'ref'), join(tmp.name, 'pred')
        maybe_mkdir_p(self.ref)
        maybe_mkdir_p(self.pred)
        self.seg_ref = np.zeros((6, 8, 10), dtype=np.uint8)
        self.seg_ref[1:3, 2:6, 2:6] = 1
        self.seg_pred = np.zeros_like(self.seg_ref)
        self.seg_pred[1:3, 2:6, 2:4] = 1  # half of the reference: Dice 2 / 3

    def _check(self):
        compute_metrics_on_folder_simple(self.ref, self.pred, [1], num_processes=1)
        summary = load_json(join(self.pred, 'summary.json'))
        self.assertEqual(len(summary['metric_per_case']), 1)
        self.assertAlmostEqual(summary['foreground_mean']['Dice'], 2 / 3)

    def test_3d_tiff_with_spacing_files(self):
        # write_seg also writes the spacing file case.json, which is sorted before case.tif
        for folder, seg in ((self.ref, self.seg_ref), (self.pred, self.seg_pred)):
            Tiff3DIO().write_seg(seg, join(folder, 'case.tif'), {'spacing': [3., 1., 1.]})
        self.assertEqual(sorted(os.listdir(self.ref)), ['case.json', 'case.tif'])
        self._check()

    def test_nifti_next_to_other_files(self):
        for folder, seg in ((self.ref, self.seg_ref), (self.pred, self.seg_pred)):
            sitk.WriteImage(sitk.GetImageFromArray(seg), join(folder, 'patient.nii.gz'))
        save_json({}, join(self.ref, 'dataset.json'))
        self._check()


if __name__ == '__main__':
    unittest.main()
