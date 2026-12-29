import unittest
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as trainer_module
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class TestValidationNextStage(unittest.TestCase):
    def test_next_stage_not_preprocessed(self):
        # 3d_lowres of a cascade, but the folder with the preprocessed 3d_fullres cases does not exist
        cases = ['case_000', 'case_001']
        with TemporaryDirectory() as tmp:
            trainer = mock.MagicMock(is_ddp=False, is_cascaded=False, global_rank=0, local_world_size=1,
                                     output_folder=tmp, output_folder_base=tmp, preprocessed_dataset_folder_base=tmp)
            trainer.do_split.return_value = [], cases
            trainer.dataset_class.return_value.identifiers = cases
            trainer.dataset_class.return_value.load_case.return_value = np.zeros((1, 4, 4, 4), np.float32), None, None
            trainer.configuration_manager.next_stage_names = ['3d_cascade_fullres']
            trainer.plans_manager.dataset_name = 'Dataset001_Test'
            trainer.plans_manager.get_configuration.return_value.data_identifier = 'nnUNetPlans_3d_fullres'
            with mock.patch.object(trainer_module, 'nnUNet_preprocessed', tmp), \
                    mock.patch.object(trainer_module, 'nnUNetPredictor'), \
                    mock.patch.object(trainer_module, 'multiprocessing'), \
                    mock.patch.object(trainer_module, 'compute_metrics_on_folder') as compute_metrics:
                nnUNetTrainer.perform_actual_validation(trainer)
        messages = [call.args[0] for call in trainer.print_to_log_file.call_args_list]
        self.assertEqual(sum('the preprocessed file is missing' in m for m in messages), len(cases))
        compute_metrics.assert_called_once()


if __name__ == '__main__':
    unittest.main()
