import os
import unittest
from tempfile import TemporaryDirectory
from unittest import mock

import torch

import nnunetv2.training.logging.nnunet_logger as nnunet_logger
import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as trainer_module
from nnunetv2.training.logging.nnunet_logger import MetaLogger
from nnunetv2.utilities.ddp import DDPTopology

PLANS = {'dataset_name': 'Dataset001_Test', 'plans_name': 'nnUNetPlans',
         'original_median_spacing_after_transp': [1, 1, 1], 'original_median_shape_after_transp': [8, 8, 8],
         'image_reader_writer': 'SimpleITKIO',
         'transpose_forward': [0, 1, 2], 'transpose_backward': [0, 1, 2],
         'configurations': {'3d_fullres': {'data_identifier': 'x', 'preprocessor_name': 'DefaultPreprocessor',
                                           'batch_size': 2, 'patch_size': [8, 8, 8], 'spacing': [1, 1, 1],
                                           'architecture': {'network_class_name': 'x', 'arch_kwargs': {},
                                                            '_kw_requires_import': []}}}}
DATASET_JSON = {'labels': {'background': 0, 'a': 1}, 'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz',
                'numTraining': 1}


class TestExternalLoggersUnderDDP(unittest.TestCase):
    """With W&B enabled, only global rank 0 may create the W&B logger: every WandbLogger calls wandb.init (one run
    per GPU otherwise) and, when not resuming, deletes <fold>/wandb, possibly while another rank's run writes there."""

    def test_meta_logger_flag(self):
        with mock.patch.dict(os.environ, {'nnUNet_wandb_enabled': '1'}), \
                mock.patch.object(nnunet_logger, 'WandbLogger') as wandb_logger:
            self.assertEqual(len(MetaLogger(None, False).loggers), 1)
            self.assertEqual(len(MetaLogger(None, False, external_loggers=False).loggers), 0)
            self.assertEqual(wandb_logger.call_count, 1)

    def test_trainer_creates_them_on_global_rank_0_only(self):
        # (local_rank, global_rank): two ranks on the first node and the first rank of a second node, which has
        # local_rank 0 but must not log either
        created = {}
        with TemporaryDirectory() as tmp:
            env = {k: os.path.join(tmp, k) for k in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results')}
            env['nnUNet_wandb_enabled'] = '1'
            for local_rank, global_rank in ((0, 0), (1, 1), (0, 2)):
                topology = DDPTopology(local_rank=local_rank, global_rank=global_rank, world_size=4,
                                       local_world_size=2)
                with mock.patch.dict(os.environ, env), \
                        mock.patch.object(nnunet_logger, 'WandbLogger') as wandb_logger, \
                        mock.patch.object(trainer_module.dist, 'is_initialized', return_value=True), \
                        mock.patch.object(trainer_module, 'get_ddp_topology', return_value=topology), \
                        mock.patch.object(torch.cuda, 'set_device'), \
                        mock.patch('builtins.print'):
                    plans = dict(PLANS, continue_training=False)
                    t = trainer_module.nnUNetTrainer(plans, '3d_fullres', 0, DATASET_JSON, device=torch.device('cuda'))
                    created[global_rank] = (wandb_logger.call_count, len(t.logger.loggers))
        self.assertEqual(created, {0: (1, 1), 1: (0, 0), 2: (0, 0)})


if __name__ == '__main__':
    unittest.main()
