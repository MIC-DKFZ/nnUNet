"""
nnUNetPredictor looks for infs in the finished logits. The check must find them, but must not need a copy of the logits:
they are usually the largest array on the GPU.
"""
import unittest
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from nnunetv2.tests.test_predictor_reuse import _fold_weights, _predictor_from_folder

IMAGE_SHAPE = (1, 40, 40, 40)


class _RecordLargeAllocations(TorchDispatchMode):
    """names of the operators that returned a new tensor with at least min_numel elements"""

    def __init__(self, min_numel):
        super().__init__()
        self.min_numel = min_numel
        self.storages = {}  # keeps the storages alive, so that an address is not used twice
        self.operators = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.numel() >= self.min_numel:
                storage = t.untyped_storage()
                if storage.data_ptr() not in self.storages:
                    self.storages[storage.data_ptr()] = storage
                    self.operators.append(str(func))
        return out


class TestInfCheck(unittest.TestCase):
    def setUp(self):
        self.predictor = _predictor_from_folder(_fold_weights(1))
        self.data = torch.randn(IMAGE_SHAPE)

    def test_no_second_array_of_the_size_of_the_logits(self):
        n_classes = self.predictor.label_manager.num_segmentation_heads
        with _RecordLargeAllocations(n_classes * self.data[0].numel()) as recorder:
            self.predictor.predict_sliding_window_return_logits(self.data)
        self.assertEqual(len(recorder.operators), 1, recorder.operators)  # the logits themselves

    def test_inf_raises(self):
        forward = self.predictor.network.forward
        for value in (float('inf'), float('-inf')):
            def forward_with_inf(x):
                out = forward(x)
                out[0, 1, 2, 3, 4] = value
                return out
            with self.subTest(value=value), mock.patch.object(self.predictor.network, 'forward', forward_with_inf):
                with self.assertRaisesRegex(RuntimeError, 'Encountered inf'):
                    self.predictor.predict_sliding_window_return_logits(self.data)


if __name__ == '__main__':
    unittest.main()
