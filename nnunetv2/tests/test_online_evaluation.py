"""
The online (green line) evaluation in nnUNetTrainer.validation_step.

For softmax training that step no longer builds a (b, num_classes, *patch_size) one hot to hand to
get_tp_fp_fn_tn - at 118 classes / 192^3 / bs2 the one hot alone is ~3.3 GB and it was the VRAM ceiling of
the whole validation step on the many-class datasets. It accumulates a (num_classes, num_classes) confusion
matrix over (prediction, target) instead.

These tests pin that get_tp_fp_fn_from_argmax is EXACTLY the old computation, because "equivalent" is the entire
justification for the swap. The reference is always the one hot path the trainer used before, run on the
same argmax. On a CUDA device the function builds the confusion matrix without a host sync (a float32 histogram
instead of torch.bincount); TestOnlineEvaluationCUDA runs every case there too.
"""
import unittest

import numpy as np
import torch

from nnunetv2.training.loss.dice import get_tp_fp_fn_from_argmax, get_tp_fp_fn_tn


def reference_tp_fp_fn(output_seg: torch.Tensor, target: torch.Tensor, num_classes: int,
                       mask: torch.Tensor = None):
    """The one hot + get_tp_fp_fn_tn path, i.e. what nnUNetTrainer.validation_step used to do."""
    onehot = torch.zeros((output_seg.shape[0], num_classes, *output_seg.shape[2:]), dtype=torch.float16)
    onehot.scatter_(1, output_seg, 1)
    axes = [0] + list(range(2, onehot.ndim))
    tp, fp, fn, _ = get_tp_fp_fn_tn(onehot, target, axes=axes, mask=mask)
    return tp, fp, fn


class TestOnlineEvaluation(unittest.TestCase):
    device = 'cpu'

    def counts(self, output_seg, target, num_classes, mask=None):
        """get_tp_fp_fn_from_argmax on self.device, results on the CPU."""
        d = self.device
        r = get_tp_fp_fn_from_argmax(output_seg.to(d), target.to(d), num_classes,
                                     mask=None if mask is None else mask.to(d))
        return tuple(i.cpu() for i in r)

    def assert_same(self, output_seg, target, num_classes, mask=None):
        tp_r, fp_r, fn_r = reference_tp_fp_fn(output_seg, target, num_classes, mask)
        tp_c, fp_c, fn_c = self.counts(output_seg, target, num_classes, mask=mask)
        # the reference returns float, the confusion matrix returns int64 - the counts must match exactly
        self.assertTrue(torch.equal(tp_r.long(), tp_c), f'tp: {tp_r.tolist()} vs {tp_c.tolist()}')
        self.assertTrue(torch.equal(fp_r.long(), fp_c), f'fp: {fp_r.tolist()} vs {fp_c.tolist()}')
        self.assertTrue(torch.equal(fn_r.long(), fn_c), f'fn: {fn_r.tolist()} vs {fn_c.tolist()}')
        return tp_c, fp_c, fn_c

    def test_random_agrees_with_one_hot(self):
        torch.manual_seed(1234)
        for num_classes in (2, 5, 37):
            for shape in ((2, 1, 8, 9, 10), (1, 1, 16, 16, 16), (3, 1, 12, 5, 7)):
                output_seg = torch.randint(0, num_classes, shape)
                target = torch.randint(0, num_classes, shape)
                with self.subTest(num_classes=num_classes, shape=shape):
                    self.assert_same(output_seg, target, num_classes)

    def test_2d(self):
        torch.manual_seed(0)
        output_seg = torch.randint(0, 6, (4, 1, 24, 24))
        target = torch.randint(0, 6, (4, 1, 24, 24))
        self.assert_same(output_seg, target, 6)

    def test_fp_and_fn_are_not_swapped(self):
        """
        Dice is symmetric in fp and fn, so swapping them is invisible in the green line and only shows up
        when anyone reads the raw counts. Pin the orientation with an asymmetric case.
        """
        # everything is target class 1; the network says class 2 everywhere. So for class 1: only fn,
        # for class 2: only fp.
        target = torch.ones((1, 1, 4, 4, 4), dtype=torch.long)
        output_seg = torch.full((1, 1, 4, 4, 4), 2, dtype=torch.long)
        tp, fp, fn = self.assert_same(output_seg, target, 3)
        self.assertEqual(fn[1].item(), 64)
        self.assertEqual(fp[1].item(), 0)
        self.assertEqual(fp[2].item(), 64)
        self.assertEqual(fn[2].item(), 0)

    def test_label_present_in_target_but_never_predicted(self):
        """
        A class the network missed entirely must get fn > 0. Counting only over torch.unique(output_seg) would
        give it fn = 0, and because on_validation_epoch_end sums tp/fp/fn over the whole epoch before forming the
        Dice, that would inflate the green line for any class that was missed in some batches and hit in others.
        """
        target = torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)
        target[..., :2] = 3  # 32 voxels of class 3 in the target
        output_seg = torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)  # class 3 never predicted
        tp, fp, fn = self.assert_same(output_seg, target, 4)
        self.assertEqual(tp[3].item(), 0)
        self.assertEqual(fp[3].item(), 0)
        self.assertEqual(fn[3].item(), 32)

    def test_class_absent_from_both_stays_absent(self):
        """A class in neither prediction nor target must give tp = fp = fn = 0, so the Dice is 0/0 = nan
        and np.nanmean drops it. Adding an epsilon to the denominator instead would score it 0."""
        target = torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)
        output_seg = torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)
        tp, fp, fn = self.assert_same(output_seg, target, 5)
        for label in (1, 2, 3, 4):
            self.assertEqual((tp[label].item(), fp[label].item(), fn[label].item()), (0, 0, 0))
        with np.errstate(invalid='ignore', divide='ignore'):
            dice = [2 * i / (2 * i + j + k) for i, j, k in zip(tp.numpy(), fp.numpy(), fn.numpy())]
        self.assertTrue(all(np.isnan(dice[label]) for label in (1, 2, 3, 4)))

    def test_ignore_label_is_respected(self):
        """
        Ignored voxels must not be counted. Without the mask they would count as background, since
        validation_step zeroes them in the target first. Here the ignored region is deliberately filled with a
        wrong prediction - if the mask is dropped it shows up as fp.
        """
        num_classes = 3
        ignore_label = num_classes  # this is how nnU-Net numbers it
        target = torch.ones((1, 1, 4, 4, 4), dtype=torch.long)
        target[..., :2] = ignore_label
        output_seg = torch.full((1, 1, 4, 4, 4), 2, dtype=torch.long)  # wrong everywhere, incl. the ignored half

        # exactly what validation_step does before the counting
        mask = (target != ignore_label).float()
        target = target.clone()
        target[target == ignore_label] = 0

        tp, fp, fn = self.assert_same(output_seg, target, num_classes, mask=mask)
        # only the 32 annotated voxels may be counted
        self.assertEqual(int(tp.sum() + fp.sum()), 32)
        self.assertEqual(fp[2].item(), 32)
        self.assertEqual(fn[1].item(), 32)

        # and the mask must actually be doing the work
        tp_unmasked, fp_unmasked, _ = self.counts(output_seg, target, num_classes, mask=None)
        self.assertEqual(fp_unmasked[2].item(), 64)



@unittest.skipUnless(torch.cuda.is_available(), 'needs a CUDA GPU')
class TestOnlineEvaluationCUDA(TestOnlineEvaluation):
    """The same cases on a CUDA device, where get_tp_fp_fn_from_argmax builds the confusion matrix as a float32
    histogram (no host sync) instead of with torch.bincount, plus what only that path can get wrong."""
    device = 'cuda'

    @staticmethod
    def label_maps(num_classes, shape, seed):
        """A target and a prediction that agrees with it on ~90 % of the voxels, and a mask with ~5 % ignored."""
        g = torch.Generator().manual_seed(seed)
        target = torch.randint(0, num_classes, shape, generator=g, dtype=torch.int16)
        output_seg = target.long().clone()
        flip = torch.rand(shape, generator=g) < 0.1
        output_seg[flip] = torch.randint(0, num_classes, (int(flip.sum()),), generator=g)
        mask = (torch.rand(shape, generator=g) > 0.05).float()
        return output_seg, target, mask

    def test_many_classes_agree_with_bincount(self):
        """Large inputs up to 129 classes, with and without ignore mask: identical to the CPU (bincount) path."""
        for num_classes in (2, 3, 14, 118, 129):
            output_seg, target, mask = self.label_maps(num_classes, (2, 1, 48, 56, 40), num_classes)
            for m in (None, mask):
                with self.subTest(num_classes=num_classes, mask=m is not None):
                    ref = get_tp_fp_fn_from_argmax(output_seg, target, num_classes, mask=m)
                    got = self.counts(output_seg, target, num_classes, mask=m)
                    for a, b in zip(ref, got):
                        self.assertTrue(torch.equal(a, b))

    def test_no_host_sync(self):
        """The point of the histogram: the validation step must not wait for the GPU here."""
        output_seg, target, mask = (i.cuda() for i in self.label_maps(5, (2, 1, 32, 32, 32), 0))
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode('error')
        try:
            get_tp_fp_fn_from_argmax(output_seg, target, 5)
            get_tp_fp_fn_from_argmax(output_seg, target, 5, mask=mask)
        finally:
            torch.cuda.set_sync_debug_mode(0)

    def test_counts_beyond_float32_integer_range(self):
        """A float32 count stops increasing at 2**24, so one class covering more voxels than that is only exact
        because the histogram is taken per chunk of <= 2**24 voxels. 4097**2 is odd and > 2**24."""
        n = 4097 * 4097
        output_seg = torch.zeros((1, 1, 4097, 4097), dtype=torch.long, device='cuda')
        target = torch.zeros((1, 1, 4097, 4097), dtype=torch.int16, device='cuda')
        tp, fp, fn = get_tp_fp_fn_from_argmax(output_seg, target, 2)
        self.assertEqual(tp.tolist(), [n, 0])
        self.assertEqual(fp.tolist(), [0, 0])
        self.assertEqual(fn.tolist(), [0, 0])

    def test_deterministic_algorithms(self):
        """torch.histc on CUDA raises under torch.use_deterministic_algorithms(True); bincount is used then."""
        output_seg, target, mask = self.label_maps(4, (2, 1, 16, 16, 16), 1)
        ref = get_tp_fp_fn_from_argmax(output_seg, target, 4, mask=mask)
        was = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            got = self.counts(output_seg, target, 4, mask=mask)
        finally:
            torch.use_deterministic_algorithms(was)
        for a, b in zip(ref, got):
            self.assertTrue(torch.equal(a, b))


if __name__ == '__main__':
    unittest.main()
