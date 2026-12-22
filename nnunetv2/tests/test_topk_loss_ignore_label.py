"""
TopKLoss with an ignore label: the top k percent are taken from the voxels that are not ignored. Ignored voxels have a
cross entropy of exactly 0 and must not take up places in the top k percent.
"""
import unittest

import torch

from nnunetv2.training.loss.robust_ce_loss import TopKLoss

IGNORE = 3


def make_batch(ignored_fraction, seed=0, shape=(32, 32)):
    torch.manual_seed(seed)
    logits = torch.randn(2, 3, *shape)
    target = torch.randint(0, 3, (2, 1, *shape)).float()
    target[torch.rand(2, 1, *shape) < ignored_fraction] = IGNORE
    return logits, target


def reference(logits, target, k=10):
    ce = torch.nn.functional.cross_entropy(logits, target[:, 0].long(), ignore_index=IGNORE, reduction='none')
    valid = ce[target[:, 0] != IGNORE]
    return valid.topk(int(valid.numel() * k / 100)).values.mean()


class TestTopKLossIgnoreLabel(unittest.TestCase):
    def test_nothing_ignored_matches_no_ignore_label(self):
        logits, target = make_batch(0.)
        torch.testing.assert_close(TopKLoss(ignore_index=IGNORE, k=10)(logits, target),
                                   TopKLoss(k=10)(logits, target))

    def test_top_k_percent_of_annotated_voxels(self):
        for ignored_fraction in (0.5, 0.9, 0.97):
            logits, target = make_batch(ignored_fraction)
            torch.testing.assert_close(TopKLoss(ignore_index=IGNORE, k=10)(logits, target), reference(logits, target),
                                       msg=f'ignored fraction {ignored_fraction}')

    def test_everything_ignored_is_zero_and_differentiable(self):
        logits, target = make_batch(1.)
        logits.requires_grad_(True)
        loss = TopKLoss(ignore_index=IGNORE, k=10)(logits, target)
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(logits.grad.abs().sum().item(), 0.)


if __name__ == '__main__':
    unittest.main()
