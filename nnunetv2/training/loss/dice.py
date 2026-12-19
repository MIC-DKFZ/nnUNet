from typing import Callable

import torch
from torch import nn
from torch._dynamo import disable

from nnunetv2.utilities.ddp import AllReduceGrad


@disable  # collectives do not belong in a compiled graph
def global_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum x across all DDP ranks, differentiably. Every rank gets the same result."""
    return AllReduceGrad.apply(x)


class SoftDiceLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, clip_tp: float = None):
        """
        """
        super(SoftDiceLoss, self).__init__()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.clip_tp = clip_tp
        self.ddp = ddp

    def forward(self, x, y, loss_mask=None):
        shp_x = x.shape

        if self.batch_dice:
            axes = [0] + list(range(2, len(shp_x)))
        else:
            axes = list(range(2, len(shp_x)))

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        tp, fp, fn, _ = get_tp_fp_fn_tn(x, y, axes, loss_mask, False)

        if self.ddp and self.batch_dice:
            tp = global_sum(tp)
            fp = global_sum(fp)
            fn = global_sum(fn)

        if self.clip_tp is not None:
            tp = torch.clip(tp, min=self.clip_tp , max=None)

        nominator = 2 * tp
        denominator = 2 * tp + fp + fn

        dc = (nominator + self.smooth) / (torch.clip(denominator + self.smooth, 1e-8))

        if not self.do_bg:
            if self.batch_dice:
                dc = dc[1:]
            else:
                dc = dc[:, 1:]
        dc = dc.mean()

        return -dc


class MemoryEfficientSoftDiceLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True):
        """
        saves 1.6 GB on Dataset017 3d_lowres
        """
        super(MemoryEfficientSoftDiceLoss, self).__init__()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.ddp = ddp

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        # make everything shape (b, c)
        axes = tuple(range(2, x.ndim))

        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))

            if x.shape == y.shape:
                # if this is the case then gt is probably already a one hot encoding
                y_onehot = y.to(torch.float32)
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
                y_onehot.scatter_(1, y.long(), 1)

            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]

            sum_gt = y_onehot.sum(axes, dtype=torch.float32) if loss_mask is None else (y_onehot * loss_mask).sum(axes, dtype=torch.float32)

        # this one MUST be outside the with torch.no_grad(): context. Otherwise no gradients for you
        if not self.do_bg:
            x = x[:, 1:]

        if loss_mask is None:
            intersect = (x * y_onehot).sum(axes, dtype=torch.float32)
            sum_pred = x.sum(axes, dtype=torch.float32)
        else:
            intersect = (x * y_onehot * loss_mask).sum(axes, dtype=torch.float32)
            sum_pred = (x * loss_mask).sum(axes, dtype=torch.float32)

        if self.batch_dice:
            # sum over this rank's samples first: ranks can hold different numbers of samples (a global batch that
            # does not divide by the number of GPUs), and an all-reduce of (b, c) tensors whose b differs across
            # ranks does not complete
            intersect = intersect.sum(0, dtype=torch.float32)
            sum_pred = sum_pred.sum(0, dtype=torch.float32)
            sum_gt = sum_gt.sum(0, dtype=torch.float32)

            if self.ddp:
                intersect = global_sum(intersect)
                sum_pred = global_sum(sum_pred)
                sum_gt = global_sum(sum_gt)

        dc = (2 * intersect + self.smooth) / (sum_gt + sum_pred + float(self.smooth)).clamp_min(1e-8)

        dc = dc.mean()
        return -dc


def get_tp_fp_fn_from_argmax(pred_seg: torch.Tensor, gt: torch.Tensor, num_classes: int,
                             mask: torch.Tensor = None):
    """
    tp, fp and fn per class from an argmax'ed prediction, summed over the batch and all spatial axes.

    Equivalent to get_tp_fp_fn_tn(one_hot(pred_seg), gt, axes=[0] + spatial, mask=mask), but without ever
    building the (b, num_classes, *spatial) one hot - it accumulates the (num_classes, num_classes)
    confusion matrix over (prediction, target) instead, in a single pass. That matters for the online
    evaluation on datasets with many classes: at 118 classes / 192^3 / bs2 the one hot alone is ~3.3 GB,
    while the confusion matrix is 133 KB at 129 classes.

    Only for softmax training (a single label map). Region based training predicts overlapping foreground
    per head and has no confusion matrix; use get_tp_fp_fn_tn there.

    :param pred_seg: (b, 1, x, y(, z)) integer label map, values in [0, num_classes)
    :param gt: (b, 1, x, y(, z)) integer label map, values in [0, num_classes)
    :param num_classes: number of segmentation heads, i.e. len(label_manager.all_labels)
    :param mask: (b, 1, x, y(, z)), 1 for valid voxels and 0 for invalid (ignore label) ones
    :return: tp, fp, fn - each an int64 tensor of shape (num_classes, )

    On a CUDA device the confusion matrix is a float32 histogram (torch.histc over a fixed range) instead of
    torch.bincount. bincount reads the largest index back to the host to size its output, so every validation step
    waited for the GPU to finish the step's forward pass (twice), which serializes the host's work (loading the
    next batch, launching kernels) with the GPU's. The histogram needs no host round trip, gives exactly the same
    counts, and is faster and needs less memory than bincount for 2 to 129 classes. Exactness: the bins are centred
    on the integer indices (range -0.5 .. num_classes**2 - 0.5), so float32 rounding cannot move an index into a
    neighbouring bin (indices < 2**23), and since a float32 count stops increasing at 2**24, the histogram is taken
    over chunks of at most 2**24 voxels whose counts are added as int64. Ignored voxels get the index -1, outside the
    range, so they are not counted and no boolean indexing (which would also wait for the GPU) is needed.
    With torch.use_deterministic_algorithms(True), torch.histc on CUDA raises, so bincount is used then.
    """
    with torch.no_grad():
        nb = num_classes * num_classes
        if pred_seg.is_cuda and nb < 2 ** 23 and not torch.are_deterministic_algorithms_enabled():
            idx = pred_seg.flatten().to(torch.float32).mul_(num_classes).add_(gt.flatten())
            if mask is not None:
                idx.masked_fill_(~mask.flatten().bool(), -1)
            cm = sum(torch.histc(c, bins=nb, min=-0.5, max=nb - 0.5).to(torch.int64) for c in idx.split(2 ** 24))
        else:
            valid = mask.flatten().bool() if mask is not None else slice(None)
            idx = (pred_seg.flatten() * num_classes + gt.flatten().long())[valid]
            cm = torch.bincount(idx, minlength=nb)
        cm = cm.view(num_classes, num_classes)
        tp = cm.diagonal()
        return tp, cm.sum(1) - tp, cm.sum(0) - tp  # cm[predicted, target], so sum(1) is the prediction


def get_tp_fp_fn_tn(net_output, gt, axes=None, mask=None, square=False):
    """
    net_output must be (b, c, x, y(, z)))
    gt must be a label map (shape (b, 1, x, y(, z)) OR shape (b, x, y(, z))) or one hot encoding (b, c, x, y(, z))
    if mask is provided it must have shape (b, 1, x, y(, z)))
    :param net_output:
    :param gt:
    :param axes: can be (, ) = no summation
    :param mask: mask must be 1 for valid pixels and 0 for invalid pixels
    :param square: if True then fp, tp and fn will be squared before summation
    :return:
    """
    if axes is None:
        axes = tuple(range(2, net_output.ndim))

    with torch.no_grad():
        if net_output.ndim != gt.ndim:
            gt = gt.view((gt.shape[0], 1, *gt.shape[1:]))

        if net_output.shape == gt.shape:
            # if this is the case then gt is probably already a one hot encoding
            y_onehot = gt.to(torch.float32)
        else:
            y_onehot = torch.zeros(net_output.shape, device=net_output.device, dtype=torch.float32)
            y_onehot.scatter_(1, gt.long(), 1)

    tp = net_output * y_onehot
    fp = net_output * (1 - y_onehot)
    fn = (1 - net_output) * y_onehot
    tn = (1 - net_output) * (1 - y_onehot)

    if mask is not None:
        with torch.no_grad():
            mask_here = torch.tile(mask, (1, tp.shape[1], *[1 for _ in range(2, tp.ndim)]))
        tp *= mask_here
        fp *= mask_here
        fn *= mask_here
        tn *= mask_here
        # benchmark whether tiling the mask would be faster (torch.tile). It probably is for large batch sizes
        # OK it barely makes a difference but the implementation above is a tiny bit faster + uses less vram
        # (using nnUNetv2_train 998 3d_fullres 0)
        # tp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tp, dim=1)), dim=1)
        # fp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fp, dim=1)), dim=1)
        # fn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fn, dim=1)), dim=1)
        # tn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tn, dim=1)), dim=1)

    if square:
        tp = tp ** 2
        fp = fp ** 2
        fn = fn ** 2
        tn = tn ** 2

    if len(axes) > 0:
        tp = tp.sum(dim=axes, keepdim=False, dtype=torch.float32)
        fp = fp.sum(dim=axes, keepdim=False, dtype=torch.float32)
        fn = fn.sum(dim=axes, keepdim=False, dtype=torch.float32)
        tn = tn.sum(dim=axes, keepdim=False, dtype=torch.float32)

    return tp, fp, fn, tn


if __name__ == '__main__':
    from nnunetv2.utilities.helpers import softmax_helper_dim1
    pred = torch.rand((2, 3, 32, 32, 32))
    ref = torch.randint(0, 3, (2, 32, 32, 32))

    dl_old = SoftDiceLoss(apply_nonlin=softmax_helper_dim1, batch_dice=True, do_bg=False, smooth=0, ddp=False)
    dl_new = MemoryEfficientSoftDiceLoss(apply_nonlin=softmax_helper_dim1, batch_dice=True, do_bg=False, smooth=0, ddp=False)
    res_old = dl_old(pred, ref)
    res_new = dl_new(pred, ref)
    print(res_old, res_new)
