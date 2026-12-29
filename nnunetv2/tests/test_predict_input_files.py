"""
nnUNetv2_predict names the input files that do not fit the model (no _XXXX channel suffix, more files than channels)
instead of stopping with an IndexError, or with a dead preprocessing worker.
"""
import os
import tempfile
import unittest
from unittest import mock

import torch
from batchgenerators.utilities.file_and_folder_operations import join

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.tests.test_predict_streaming_batch import write_model_folder


class TestPredictInputFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        write_model_folder(join(cls._tmp.name, 'model'))  # one input channel
        with mock.patch.dict(os.environ, {'nnUNet_compile': 'f'}):
            cls.predictor = nnUNetPredictor(device=torch.device('cpu'), allow_tqdm=False)
            cls.predictor.initialize_from_trained_model_folder(join(cls._tmp.name, 'model'), (0,))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def folder(self, *names):
        folder = tempfile.mkdtemp(dir=self._tmp.name)
        for n in names:
            open(join(folder, n + '.nii.gz'), 'w').close()
        return folder

    def test_valid_folder_and_lists(self):
        folder = self.folder('a_0000', 'b_0000')
        lists, _, _ = self.predictor._manage_input_and_output_lists(folder, join(folder, 'out'))
        self.assertEqual([os.path.basename(i[0]) for i in lists], ['a_0000.nii.gz', 'b_0000.nii.gz'])
        self.predictor._manage_input_and_output_lists(lists, join(folder, 'out'))

    def test_file_without_channel_suffix_is_named(self):
        with self.assertRaisesRegex(ValueError, r"b\.nii\.gz"):
            self.predictor._manage_input_and_output_lists(self.folder('a_0000', 'b'), 'out')

    def test_too_many_channel_files(self):
        with self.assertRaisesRegex(ValueError, '1 input channel'):
            self.predictor._manage_input_and_output_lists(self.folder('a_0000', 'a_0001'), 'out')

    def test_one_file_can_hold_several_channels(self):
        folder = self.folder('a_0000')
        with mock.patch.dict(self.predictor.dataset_json, {'channel_names': {'0': 'R', '1': 'G', '2': 'B'}}):
            lists, _, _ = self.predictor._manage_input_and_output_lists(folder, 'out')
        self.assertEqual(lists, [[join(folder, 'a_0000.nii.gz')]])


if __name__ == '__main__':
    unittest.main()
