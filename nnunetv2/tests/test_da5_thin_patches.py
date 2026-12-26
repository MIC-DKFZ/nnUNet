import numpy as np
import pytest
import torch

from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5 import (
    nnUNetTrainerDA5, nnUNetTrainerDA5ord0, nnUNetTrainerDA5Segord0
)


@pytest.mark.parametrize('trainer', [nnUNetTrainerDA5, nnUNetTrainerDA5ord0, nnUNetTrainerDA5Segord0])
@pytest.mark.parametrize('num_slices', [1, 3, 5, 6])
def test_da5_transforms_with_few_slices(trainer, num_slices):
    """The transforms used to raise for patches with less than 6 voxels along an axis."""
    np.random.seed(0)
    torch.manual_seed(0)
    transforms = trainer.get_training_transforms(
        patch_size=(num_slices, 20, 20), rotation_for_DA=(-np.pi, np.pi), deep_supervision_scales=None,
        mirror_axes=(0, 1, 2), do_dummy_2d_data_aug=True, foreground_labels=(1,)
    )
    # each transform is only applied to some of the samples
    for _ in range(30):
        ret = transforms(
            image=torch.randn(1, num_slices, 28, 28),
            segmentation=torch.randint(0, 2, (1, num_slices, 28, 28), dtype=torch.int16)
        )
        assert ret['image'].shape == (1, num_slices, 20, 20)
        assert ret['segmentation'].shape == (1, num_slices, 20, 20)
        assert torch.isfinite(ret['image']).all()
