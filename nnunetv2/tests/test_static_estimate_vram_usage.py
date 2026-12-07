import os
import unittest
from unittest import mock

import torch

from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import ExperimentPlanner


def _estimate():
    arch_kwargs = {
        'n_stages': 2, 'features_per_stage': (4, 8), 'conv_op': 'torch.nn.modules.conv.Conv2d',
        'kernel_sizes': ((3, 3), (3, 3)), 'strides': ((1, 1), (2, 2)), 'n_conv_per_stage': (1, 1),
        'n_conv_per_stage_decoder': (1,), 'conv_bias': True,
        'norm_op': 'torch.nn.modules.instancenorm.InstanceNorm2d', 'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
        'dropout_op': None, 'dropout_op_kwargs': None, 'nonlin': 'torch.nn.LeakyReLU',
        'nonlin_kwargs': {'inplace': True},
    }
    return ExperimentPlanner.static_estimate_VRAM_usage(
        (32, 32), 1, 2, 'dynamic_network_architectures.architectures.unet.PlainConvUNet', arch_kwargs,
        ('conv_op', 'norm_op', 'dropout_op', 'nonlin'))


class TestStaticEstimateVRAMUsage(unittest.TestCase):
    def test_no_augmentation_workers(self):
        # nnUNet_n_proc_DA=0 means no augmentation worker processes (SingleThreadedAugmenter). Planning must still
        # work: torch.set_num_threads(0) raises
        threads_before = torch.get_num_threads()
        with mock.patch.dict(os.environ, {'nnUNet_n_proc_DA': '1'}):
            expected = _estimate()
        with mock.patch.dict(os.environ, {'nnUNet_n_proc_DA': '0'}):
            self.assertEqual(_estimate(), expected)
        self.assertEqual(torch.get_num_threads(), threads_before)


if __name__ == '__main__':
    unittest.main()
