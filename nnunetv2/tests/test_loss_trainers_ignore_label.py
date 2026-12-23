"""
nnUNetTrainerDiceLoss and nnUNetTrainerCELoss with an ignore label. Voxels with the ignore label must not contribute to
the loss, and a deep supervision output without any annotated voxel must not turn the loss into NaN.
"""
import unittest
from types import SimpleNamespace

import torch
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform

from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerCELoss import nnUNetTrainerCELoss
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerDiceLoss import nnUNetTrainerDiceLoss
from nnunetv2.utilities.helpers import softmax_helper_dim1
from nnunetv2.utilities.label_handling.label_handling import LabelManager

IGNORE = 3
LABELS = {'background': 0, 'a': 1, 'b': 2}
REGIONS = {'background': 0, 'whole': (1, 2), 'core': (2,)}


def build_loss(trainer_class, labels, regions_class_order=None, deep_supervision_scales=None):
    """The loss of trainer_class, without the plans, folders and network that __init__ and initialize need."""
    trainer = object.__new__(trainer_class)
    trainer.label_manager = LabelManager(labels, regions_class_order)
    trainer.configuration_manager = SimpleNamespace(batch_dice=False)
    trainer.is_ddp = False
    trainer.enable_deep_supervision = deep_supervision_scales is not None
    trainer._get_deep_supervision_scales = lambda: deep_supervision_scales
    return trainer._build_loss()


def make_seg(ignored_fraction, seed=0):
    torch.manual_seed(seed)
    seg = torch.randint(0, 3, (2, 1, 32, 32)).float()
    ignored = torch.rand(2, 1, 32, 32) < ignored_fraction
    return seg, torch.where(ignored, float(IGNORE), seg), ignored


def to_regions(seg, regions):
    convert = ConvertSegmentationToRegionsTransform(regions=regions, channel_in_seg=0)
    return torch.stack([convert(segmentation=s)['segmentation'] for s in seg])


class TestDiceLossTrainer(unittest.TestCase):
    def check_ignored_voxels_do_not_matter(self, loss, logits, target, ignored):
        logits.requires_grad_(True)
        value = loss(logits, target)
        value.backward()
        self.assertEqual(logits.grad[ignored.expand_as(logits)].abs().sum().item(), 0.)
        self.assertGreater(logits.grad.abs().sum().item(), 0.)
        changed = torch.where(ignored, torch.randn_like(logits), logits.detach())
        torch.testing.assert_close(loss(changed, target), value.detach())

    def test_labels(self):
        _, target, ignored = make_seg(0.7)
        loss = build_loss(nnUNetTrainerDiceLoss, {**LABELS, 'ignore': IGNORE})
        self.check_ignored_voxels_do_not_matter(loss, torch.randn(2, 3, 32, 32), target, ignored)

    def test_regions(self):
        _, seg, ignored = make_seg(0.7)
        loss = build_loss(nnUNetTrainerDiceLoss, {**REGIONS, 'ignore': IGNORE}, [1, 2])
        self.check_ignored_voxels_do_not_matter(loss, torch.randn(2, 2, 32, 32),
                                                to_regions(seg, [(1, 2), (2,), IGNORE]), ignored)

    def test_regions_best_loss_is_the_correct_segmentation(self):
        _, seg, _ = make_seg(0.7)
        target = to_regions(seg, [(1, 2), (2,), IGNORE])
        loss = build_loss(nnUNetTrainerDiceLoss, {**REGIONS, 'ignore': IGNORE}, [1, 2])
        correct = loss(target[:, :2].float() * 40 - 20, target).item()
        self.assertAlmostEqual(correct, -1, places=4)
        self.assertLess(correct, loss(torch.full((2, 2, 32, 32), 20.), target).item())

    def test_without_ignore_label_equals_dice_loss(self):
        seg, _, _ = make_seg(0.)
        kwargs = {'batch_dice': False, 'smooth': 1e-5, 'ddp': False}
        logits = torch.randn(2, 3, 32, 32)
        expected = MemoryEfficientSoftDiceLoss(softmax_helper_dim1, do_bg=False, **kwargs)(logits, seg)
        self.assertEqual(build_loss(nnUNetTrainerDiceLoss, LABELS)(logits, seg).item(), expected.item())

        logits, target = torch.randn(2, 2, 32, 32), to_regions(seg, [(1, 2), (2,)])
        expected = MemoryEfficientSoftDiceLoss(torch.sigmoid, do_bg=True, **kwargs)(logits, target)
        self.assertEqual(build_loss(nnUNetTrainerDiceLoss, REGIONS, [1, 2])(logits, target).item(), expected.item())


class TestCELossTrainer(unittest.TestCase):
    scales = [[1, 1], [0.5, 0.5], [0.25, 0.25]]

    def run_loss(self, targets):
        loss = build_loss(nnUNetTrainerCELoss, {**LABELS, 'ignore': IGNORE}, deep_supervision_scales=self.scales)
        torch.manual_seed(0)
        outputs = [torch.randn(2, 3, *t.shape[2:], requires_grad=True) for t in targets]
        value = loss(outputs, targets)
        value.backward()
        return value, outputs

    def test_low_resolution_output_without_annotated_voxels(self):
        targets = [torch.full((2, 1, s, s), float(IGNORE)) for s in (32, 16, 8)]
        targets[0][0, 0, 5, 7:9] = torch.tensor([0., 1.])
        value, outputs = self.run_loss(targets)
        ce = torch.nn.functional.cross_entropy(outputs[0][:1, :, 5, 7:9], torch.tensor([[0, 1]]))
        # the outputs are weighted with 2/3, 1/3 and 0
        torch.testing.assert_close(value, ce * 2 / 3)
        for o in outputs[:2]:
            self.assertTrue(torch.isfinite(o.grad).all())

    def test_nothing_annotated(self):
        value, outputs = self.run_loss([torch.full((2, 1, s, s), float(IGNORE)) for s in (32, 16, 8)])
        self.assertEqual(value.item(), 0.)
        for o in outputs[:2]:
            self.assertEqual(o.grad.abs().sum().item(), 0.)


if __name__ == '__main__':
    unittest.main()
