"""
nnUNetv2_predict -num_parts N -part_id k: each of the N calls predicts only its share of the cases, also without
multiprocessing (-npp 0 -nps 0, predict_from_files_sequential).
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import nibabel
import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, subfiles

from nnunetv2.inference import predict_from_raw_data
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.tests.test_predict_streaming_batch import _image, write_model_folder

CASES = ['case_000', 'case_001', 'case_002', 'case_003', 'case_004']


class TestSequentialPredictionParts(unittest.TestCase):
    def test_each_part_predicts_only_its_cases(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'nnUNet_compile': 'f'}):
            write_model_folder(join(tmp, 'model'))
            predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                                        device=torch.device('cpu'), allow_tqdm=False)
            predictor.initialize_from_trained_model_folder(join(tmp, 'model'), (0,))
            maybe_mkdir_p(join(tmp, 'in'))
            for i, c in enumerate(CASES):
                nibabel.save(nibabel.Nifti1Image(_image(i, (20, 20, 20))[0], np.eye(4)),
                             join(tmp, 'in', c + '_0000.nii.gz'))
            for part_id in range(2):
                out = join(tmp, f'part_{part_id}')
                maybe_mkdir_p(out)
                predictor.predict_from_files_sequential(join(tmp, 'in'), out, num_parts=2, part_id=part_id)
                self.assertEqual(subfiles(out, suffix='.nii.gz', join=False),
                                 [c + '.nii.gz' for c in CASES[part_id::2]])

    def test_invalid_part_id_is_refused(self):
        predictor = nnUNetPredictor(device=torch.device('cpu'))
        with tempfile.TemporaryDirectory() as tmp:
            for method in (predictor.predict_from_files, predictor.predict_from_files_sequential):
                for part_id in (2, -1):
                    with self.subTest(method=method.__name__, part_id=part_id), self.assertRaises(AssertionError):
                        method(join(tmp, 'in'), join(tmp, 'out'), num_parts=2, part_id=part_id)


class TestEntryPointPassesParts(unittest.TestCase):
    def _run_entry_point(self, npp_nps):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ['nnUNetv2_predict', '-i', join(tmp, 'in'), '-o', join(tmp, 'out'), '-d', 'Dataset999_Test',
                    '-c', '3d_fullres', '-device', 'cpu', '-npp', npp_nps, '-nps', npp_nps,
                    '-num_parts', '3', '-part_id', '2']
            with mock.patch.object(sys, 'argv', argv), \
                    mock.patch.object(predict_from_raw_data, 'get_output_folder', return_value=join(tmp, 'model')), \
                    mock.patch.object(torch, 'set_num_threads'), \
                    mock.patch.object(nnUNetPredictor, 'initialize_from_trained_model_folder'), \
                    mock.patch.object(nnUNetPredictor, 'predict_from_files') as multiprocessing, \
                    mock.patch.object(nnUNetPredictor, 'predict_from_files_sequential') as sequential:
                predict_from_raw_data.predict_entry_point()
        return multiprocessing, sequential

    def test_sequential(self):
        multiprocessing, sequential = self._run_entry_point('0')
        multiprocessing.assert_not_called()
        sequential.assert_called_once()
        self.assertEqual((sequential.call_args.kwargs['num_parts'], sequential.call_args.kwargs['part_id']), (3, 2))

    def test_multiprocessing(self):
        multiprocessing, sequential = self._run_entry_point('1')
        sequential.assert_not_called()
        multiprocessing.assert_called_once()
        self.assertEqual((multiprocessing.call_args.kwargs['num_parts'], multiprocessing.call_args.kwargs['part_id']),
                         (3, 2))


if __name__ == '__main__':
    unittest.main()
