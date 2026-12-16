import os
import sys
import unittest
import zipfile
from tempfile import TemporaryDirectory
from unittest import mock

import nnunetv2.model_sharing.model_export as model_export_module
import nnunetv2.utilities.file_path_utilities as file_path_utilities
from nnunetv2.model_sharing import entry_points


class TestExportEntryPointStrict(unittest.TestCase):
    def _strict_for(self, extra_args):
        argv = ['nnUNetv2_export_model_to_zip', '-d', '4', '-o', 'model.zip'] + extra_args
        with mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(entry_points, 'export_pretrained_model') as export:
            entry_points.export_pretrained_model_entry()
        export.assert_called_once()
        return export.call_args.kwargs['strict']

    def test_strict_by_default(self):
        self.assertIs(self._strict_for([]), True)

    def test_not_strict_flag_disables_strict(self):
        self.assertIs(self._strict_for(['--not_strict']), False)


class TestExportInferenceInformation(unittest.TestCase):
    """The files nnUNetv2_find_best_configuration writes next to the models belong in the zip, with or without
    ensembles."""

    def _touch(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, 'w').close()

    def _export(self, with_ensembles_folder):
        with TemporaryDirectory() as tmp:
            results = os.path.join(tmp, 'results')
            model = os.path.join(results, 'Dataset004_X', 'nnUNetTrainer__nnUNetPlans__3d_fullres')
            for f in ('plans.json', 'dataset.json', 'dataset_fingerprint.json', 'fold_0/checkpoint_final.safetensors',
                      'fold_0/progress.png', 'fold_0/validation/summary.json'):
                self._touch(os.path.join(model, f))
            for f in ('inference_information.json', 'inference_instructions.txt'):
                self._touch(os.path.join(results, 'Dataset004_X', f))
            if with_ensembles_folder:
                os.makedirs(os.path.join(results, 'Dataset004_X', 'ensembles'))

            output_file = os.path.join(tmp, 'export.zip')
            with mock.patch.object(file_path_utilities, 'nnUNet_results', results), \
                    mock.patch.object(model_export_module, 'nnUNet_results', results):
                model_export_module.export_pretrained_model('Dataset004_X', output_file,
                                                            configurations=('3d_fullres',), folds=(0,))
            with zipfile.ZipFile(output_file) as z:
                return z.namelist()

    def test_inference_information_is_exported(self):
        for with_ensembles_folder in (False, True):
            with self.subTest(with_ensembles_folder=with_ensembles_folder):
                names = self._export(with_ensembles_folder)
                self.assertIn('Dataset004_X/inference_information.json', names)
                self.assertIn('Dataset004_X/inference_instructions.txt', names)


if __name__ == '__main__':
    unittest.main()
