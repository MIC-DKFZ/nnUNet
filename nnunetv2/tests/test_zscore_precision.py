import numpy as np

from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization


def test_half_precision_zscore_with_and_without_mask():
    image = np.tile(np.array([50, 250], dtype=np.float16), (128, 64))
    seg = np.zeros_like(image)
    seg[:16] = -1
    for masked in (False, True):
        normalize = ZScoreNormalization(masked, {}, target_dtype=np.float16)
        result = normalize.run(image.copy(), seg)
        expected = (image.astype(np.float32) - 150) / 100
        if masked:
            expected[seg < 0] = image[seg < 0]
        assert result.dtype == np.float16
        np.testing.assert_array_equal(result, expected)
