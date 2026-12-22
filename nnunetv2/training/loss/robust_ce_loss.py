import torch
from torch import nn, Tensor


class RobustCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    this is just a compatibility layer because my target tensor is float and has an extra dimension

    input must be logits, not probabilities!
    """
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if target.ndim == input.ndim:
            assert target.shape[1] == 1
            target = target[:, 0]
        return super().forward(input, target.long())


class TopKLoss(RobustCrossEntropyLoss):
    """
    input must be logits, not probabilities!
    """
    def __init__(self, weight=None, ignore_index: int = -100, k: float = 10, label_smoothing: float = 0):
        self.k = k
        super(TopKLoss, self).__init__(weight, False, ignore_index, reduce=False, label_smoothing=label_smoothing)

    def forward(self, inp, target):
        target = target[:, 0].long()
        res = super(TopKLoss, self).forward(inp, target).view((-1, ))
        if (target == self.ignore_index).any():
            # voxels with the ignore label have a loss of exactly 0. The top k percent are taken from the voxels that
            # are not ignored, otherwise sparse annotations turn this into a mean over mostly zeros
            res = res[(target != self.ignore_index).view((-1, ))]
        num_voxels = res.numel()
        if num_voxels == 0:
            # nothing annotated: no loss, but keep the graph connected
            return res.sum()
        # at least one voxel, so that a few annotated voxels still give a loss
        res, _ = torch.topk(res, max(1, int(num_voxels * self.k / 100)), sorted=False)
        return res.mean()
