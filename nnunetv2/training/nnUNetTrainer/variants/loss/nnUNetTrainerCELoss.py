import torch
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
import numpy as np


class _AnnotatedVoxelsCrossEntropyLoss(RobustCrossEntropyLoss):
    """
    RobustCrossEntropyLoss, but 0 instead of NaN (the mean over no voxels) if all voxels are ignored. With sparse
    annotations this happens to the targets of the low resolution deep supervision outputs.
    """
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if (target == self.ignore_index).all():
            # nothing annotated: no loss, but keep the graph connected
            return input.sum() * 0
        return super().forward(input, target)


class nnUNetTrainerCELoss(nnUNetTrainer):
    def _build_loss(self):
        assert not self.label_manager.has_regions, "regions not supported by this trainer"
        if self.label_manager.has_ignore_label:
            loss = _AnnotatedVoxelsCrossEntropyLoss(weight=None, ignore_index=self.label_manager.ignore_label)
        else:
            loss = RobustCrossEntropyLoss(weight=None)

        # we give each output a weight which decreases exponentially (division by 2) as the resolution decreases
        # this gives higher resolution outputs more weight in the loss
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2**i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0

            # we don't use the lowest 2 outputs. Normalize weights so that they sum to 1
            weights = weights / weights.sum()
            # now wrap the loss
            loss = DeepSupervisionWrapper(loss, weights)
        return loss


class nnUNetTrainerCELoss_5epochs(nnUNetTrainerCELoss):
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        """used for debugging plans etc"""
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 5
