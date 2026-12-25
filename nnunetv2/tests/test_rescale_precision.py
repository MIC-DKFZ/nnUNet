import numpy as np

from nnunetv2.preprocessing.normalization.default_normalization_schemes import RescaleTo01Normalization


def test_rescale_uint16_to_half_precision():
    normalizer = RescaleTo01Normalization(intensityproperties={}, target_dtype=np.float16)
    image = np.array([0, 32768, 65535], dtype=np.uint16)
    result = normalizer.run(image)
    assert result.dtype == np.float16
    np.testing.assert_array_equal(result, [0, 0.5, 1])
