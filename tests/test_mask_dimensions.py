import numpy as np

from nnunetv2.evaluation.evaluate_predictions import compute_tp_fp_fn_tn


def test_mask_dimensions():
    mask = np.ones((2, 1), dtype=bool)
    with np.testing.assert_raises(ValueError):
        compute_tp_fp_fn_tn(mask, mask.T)
    with np.testing.assert_raises(ValueError):
        compute_tp_fp_fn_tn(mask, mask, mask.T)
    assert compute_tp_fp_fn_tn(mask, mask) == (2, 0, 0, 0)
