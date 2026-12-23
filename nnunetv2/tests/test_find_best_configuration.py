import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import load_json, save_json

from nnunetv2.evaluation.find_best_configuration import find_best_configuration, generate_inference_command


def _write_cascade_plans(base_dir: Path, configs=('3d_lowres', '3d_fullres', '3d_cascade_fullres')):
    plans = {
        'dataset_name': 'Dataset001_Test',
        'plans_name': 'nnUNetPlans',
        'configurations': {
            '3d_lowres': {'data_identifier': 'nnUNetPlans_3d_lowres', 'architecture': {}},
            '3d_fullres': {'data_identifier': 'nnUNetPlans_3d_fullres', 'architecture': {}},
            '3d_cascade_fullres': {
                'data_identifier': 'nnUNetPlans_3d_fullres',
                'previous_stage': '3d_lowres',
                'architecture': {},
            },
        },
    }
    for cfg in configs:
        folder = base_dir / f'nnUNetTrainer__nnUNetPlans__{cfg}'
        folder.mkdir(parents=True, exist_ok=True)
        save_json(plans, str(folder / 'plans.json'))


class TestGenerateInferenceCommand(unittest.TestCase):
    def test_cascade_generates_previous_stage_and_flag(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            _write_cascade_plans(base)
            with patch(
                'nnunetv2.evaluation.find_best_configuration.get_output_folder',
                side_effect=lambda ds, tr, pl, cfg, fold=None: str(base / f'{tr}__{pl}__{cfg}'),
            ):
                cmd = generate_inference_command(
                    'Dataset001_Test',
                    '3d_cascade_fullres',
                    input_folder='MY_INPUT',
                    output_folder='MY_OUTPUT',
                    save_npz=True,
                )

            lines = cmd.splitlines()
            self.assertEqual(len(lines), 2, f'Expected 2 commands for cascade, got:\n{cmd}')
            self.assertIn('-c 3d_lowres', lines[0])
            self.assertIn('-i MY_INPUT', lines[0])
            self.assertIn('-o OUTPUT_FOLDER_PREV_STAGE', lines[0])
            self.assertNotIn('--save_probabilities', lines[0])
            self.assertIn('-c 3d_cascade_fullres', lines[1])
            self.assertIn('-i MY_INPUT', lines[1])
            self.assertIn('-o MY_OUTPUT', lines[1])
            self.assertIn('-prev_stage_predictions OUTPUT_FOLDER_PREV_STAGE', lines[1])
            self.assertIn('--save_probabilities', lines[1])

    def test_cascade_respects_explicit_prev_stage_folder(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            _write_cascade_plans(base)
            with patch(
                'nnunetv2.evaluation.find_best_configuration.get_output_folder',
                side_effect=lambda ds, tr, pl, cfg, fold=None: str(base / f'{tr}__{pl}__{cfg}'),
            ):
                cmd = generate_inference_command(
                    'Dataset001_Test',
                    '3d_cascade_fullres',
                    folder_with_segs_from_prev_stage='EXISTING_PREV',
                )

            lines = cmd.splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('-c 3d_cascade_fullres', lines[0])
            self.assertIn('-prev_stage_predictions EXISTING_PREV', lines[0])

    def test_non_cascade_generates_single_command(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            _write_cascade_plans(base)
            with patch(
                'nnunetv2.evaluation.find_best_configuration.get_output_folder',
                side_effect=lambda ds, tr, pl, cfg, fold=None: str(base / f'{tr}__{pl}__{cfg}'),
            ):
                cmd = generate_inference_command('Dataset001_Test', '3d_fullres')

            lines = cmd.splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('-c 3d_fullres', lines[0])
            self.assertNotIn('-prev_stage_predictions', lines[0])


class _InlinePool:
    """stand-in for the spawn pools (they dominate the runtime of these tiny cases)"""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def starmap(self, fn, iterable):
        return list(itertools.starmap(fn, iterable))


class _InlineContext:
    @staticmethod
    def Pool(*args, **kwargs):
        return _InlinePool()


class TestLabelMissingFromTheData(unittest.TestCase):
    """
    Label 3 is declared in dataset.json but occurs in no training case, so its mean Dice is NaN, or 0 if a model
    predicts it somewhere. Neither may influence which model or postprocessing is selected.
    """
    DATASET = 'Dataset001_Test'
    LABELS = {'background': 0, 'a': 1, 'b': 2, 'missing': 3}

    @staticmethod
    def _reference():
        seg = np.zeros((12, 12, 12), dtype=np.uint8)
        seg[1:6, 1:6, 1:6] = 1
        seg[1:6, 1:6, 6:10] = 2
        return seg

    def _prediction(self, num_wrong_slices=0, predict_missing=False, false_positive=False):
        seg = self._reference()
        seg[1:1 + num_wrong_slices] = 0
        if predict_missing:
            seg[5, 5, 9] = 3
        if false_positive:
            seg[9:11, 9:11, 9:11] = 1
        return seg

    def _run(self, predictions: dict, reference=None, **kwargs):
        reference = self._reference() if reference is None else reference
        with TemporaryDirectory() as tmp:
            raw, preprocessed, results = (Path(tmp) / i for i in ('raw', 'preprocessed', 'results'))
            dataset_json = {'labels': self.LABELS, 'channel_names': {'0': 'x'}, 'file_ending': '.nii.gz',
                            'numTraining': 2}
            plans = {'dataset_name': self.DATASET, 'plans_name': 'nnUNetPlans', 'image_reader_writer': 'SimpleITKIO',
                     'transpose_forward': [0, 1, 2], 'transpose_backward': [0, 1, 2], 'label_manager': 'LabelManager',
                     'configurations': {c: {'data_identifier': c, 'architecture': {}} for c in predictions}}
            gt_folder = preprocessed / self.DATASET / 'gt_segmentations'
            gt_folder.mkdir(parents=True)
            save_json(plans, str(preprocessed / self.DATASET / 'nnUNetPlans.json'))
            model_folders = {c: results / self.DATASET / f'nnUNetTrainer__nnUNetPlans__{c}' for c in predictions}
            for c, folder in model_folders.items():
                (folder / 'fold_0' / 'validation').mkdir(parents=True)
                save_json(plans, str(folder / 'plans.json'))
                save_json(dataset_json, str(folder / 'dataset.json'))
            for case in ('case0.nii.gz', 'case1.nii.gz'):
                sitk.WriteImage(sitk.GetImageFromArray(reference), str(gt_folder / case))
                for c, seg in predictions.items():
                    sitk.WriteImage(sitk.GetImageFromArray(seg),
                                    str(model_folders[c] / 'fold_0' / 'validation' / case))
            module = 'nnunetv2.evaluation.find_best_configuration'
            with patch(f'{module}.nnUNet_preprocessed', str(preprocessed)), \
                    patch(f'{module}.nnUNet_results', str(results)), \
                    patch(f'{module}.maybe_convert_to_dataset_name', side_effect=lambda x: x), \
                    patch(f'{module}.get_output_folder',
                          side_effect=lambda d, tr, pl, c, fold=None: str(model_folders[c])), \
                    patch('nnunetv2.evaluation.accumulate_cv_results.nnUNet_raw', str(raw)), \
                    patch('nnunetv2.evaluation.accumulate_cv_results.nnUNet_preprocessed', str(preprocessed)), \
                    patch('multiprocessing.get_context', return_value=_InlineContext()):
                result = find_best_configuration(
                    self.DATASET, [{'plans': 'nnUNetPlans', 'trainer': 'nnUNetTrainer', 'configuration': c}
                                   for c in predictions], allow_ensembling=False, folds=(0,), num_processes=1)
            best = result['best_model_or_ensemble']
            return result, best['selected_model_or_models'][0]['configuration'], load_json(best['postprocessing_file'])

    def test_best_model_is_selected(self):
        # no model predicts the missing label, its Dice is NaN for all of them
        result, selected, _ = self._run({'2d': self._prediction(2), '3d_fullres': self._prediction(1)})
        self.assertEqual(selected, '3d_fullres')
        dice = result['all_results']
        self.assertAlmostEqual(dice['nnUNetTrainer__nnUNetPlans__2d'], 2 * 3 / (3 + 5))
        self.assertAlmostEqual(dice['nnUNetTrainer__nnUNetPlans__3d_fullres'], 2 * 4 / (4 + 5))

    def test_predicting_the_missing_label_does_not_decide(self):
        # one model predicts the missing label, so its Dice is 0 there and NaN for the other model
        for order in (('2d', '3d_fullres'), ('3d_fullres', '2d')):
            with self.subTest(order=order):
                predictions = {'2d': self._prediction(3), '3d_fullres': self._prediction(0, predict_missing=True)}
                self.assertEqual(self._run({c: predictions[c] for c in order})[1], '3d_fullres')
                predictions = {'2d': self._prediction(3, predict_missing=True), '3d_fullres': self._prediction()}
                self.assertEqual(self._run({c: predictions[c] for c in order})[1], '3d_fullres')

    def test_postprocessing_of_the_whole_foreground_is_found(self):
        result, _, pp = self._run({'2d': self._prediction(false_positive=True)})
        self.assertEqual(pp['postprocessing_kwargs'], [{'labels_or_regions': [1, 2, 3]}])
        best = result['best_model_or_ensemble']
        self.assertLess(best['result_on_crossval_pre_pp'], 1)
        self.assertEqual(best['result_on_crossval_post_pp'], 1)

    def test_no_label_in_the_data(self):
        empty = np.zeros((12, 12, 12), dtype=np.uint8)
        with self.assertRaisesRegex(RuntimeError, 'foreground'):
            self._run({'2d': self._prediction()}, reference=empty)


if __name__ == '__main__':
    unittest.main()
