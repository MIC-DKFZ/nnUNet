import numpy as np
import pytest
import torch

from nnunetv2.utilities.label_handling.label_handling import convert_labelmap_to_one_hot


@pytest.mark.parametrize('labels', [(0, 1, 2), (1, 2, 3), (1, 3), (2, 0, 1)])
def test_torch_matches_numpy(labels):
    # channel i must hold all_labels[i] for numpy and torch input alike, e.g. foreground_labels (1, 2, 3)
    seg = np.random.RandomState(0).randint(0, max(labels) + 1, size=(5, 6, 7))
    expected = np.stack([seg == lb for lb in labels]).astype(np.uint8)
    np.testing.assert_array_equal(convert_labelmap_to_one_hot(seg, labels), expected)
    np.testing.assert_array_equal(convert_labelmap_to_one_hot(torch.from_numpy(seg), labels).numpy(), expected)
