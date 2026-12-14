"""
DC_and_BCE_loss with an ignore label (region-based training on partially annotated data).

The BCE term with an ignore label must be the mean over the voxels and regions that are not ignored, so that it
weighs the same against the Dice term as without an ignore label (GitHub issue #3106).
"""
import unittest

import torch

from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss

DICE_KWARGS = {'batch_dice': False, 'do_bg': True, 'smooth': 1e-5, 'ddp': False}


def make_batch(num_regions, seed=0, shape=(16, 16, 16)):
    torch.manual_seed(seed)
    logits = torch.randn(2, num_regions, *shape)
    regions = torch.rand(2, num_regions, *shape) > 0.5
    return logits, regions


class TestDCAndBCEIgnoreLabel(unittest.TestCase):
    def test_nothing_ignored_matches_no_ignore_label(self):
        for num_regions in (1, 3):
            for weight_dice in (0, 1):
                logits, regions = make_batch(num_regions)
                nothing_ignored = torch.zeros_like(regions[:, :1])
                without = DC_and_BCE_loss({}, dict(DICE_KWARGS), weight_dice=weight_dice)(logits, regions)
                with_ignore = DC_and_BCE_loss({}, dict(DICE_KWARGS), weight_dice=weight_dice, use_ignore_label=True)(
                    logits, torch.cat((regions, nothing_ignored), 1))
                torch.testing.assert_close(with_ignore, without, msg=f'{num_regions} regions, weight_dice {weight_dice}')

    def test_bce_is_mean_over_unmasked_elements(self):
        logits, regions = make_batch(3)
        ignored = torch.zeros_like(regions[:, :1])
        ignored[..., :5] = True
        loss = DC_and_BCE_loss({}, dict(DICE_KWARGS), weight_dice=0, use_ignore_label=True)(
            logits, torch.cat((regions, ignored), 1))
        per_element = torch.nn.functional.binary_cross_entropy_with_logits(logits, regions.float(), reduction='none')
        expected = per_element[(~ignored).expand_as(per_element)].mean()
        torch.testing.assert_close(loss, expected)


if __name__ == '__main__':
    unittest.main()
