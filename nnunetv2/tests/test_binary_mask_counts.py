import numpy as np

from nnunetv2.evaluation.evaluate_predictions import compute_tp_fp_fn_tn


def test_binary_mask_counts():
    for dtype in (np.uint8, bool):
        ref = np.array([1, 0, 1, 0, 0], dtype=dtype)
        pred = np.array([1, 1, 0, 0, 0], dtype=dtype)
        ignore = np.array([0, 0, 0, 0, 1], dtype=dtype)
        assert compute_tp_fp_fn_tn(ref, pred, ignore) == (1, 1, 1, 1)
        assert compute_tp_fp_fn_tn(ref, pred) == (1, 1, 1, 2)
