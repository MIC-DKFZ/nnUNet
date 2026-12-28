from abc import ABC, abstractmethod
from typing import Type

import numpy as np
from numpy import number


class ImageNormalization(ABC):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = None
    # True if run() looks at seg only when use_mask_for_norm is set: inference preprocessing then skips building the
    # nonzero mask for channels without use_mask_for_norm. Only counts where a class sets it itself; subclasses do not
    # inherit it (see DefaultPreprocessor._normalization_needs_nonzero_mask)
    uses_seg_only_if_use_mask_for_norm = False

    def __init__(self, use_mask_for_norm: bool = None, intensityproperties: dict = None,
                 target_dtype: Type[number] = np.float32):
        assert use_mask_for_norm is None or isinstance(use_mask_for_norm, bool)
        self.use_mask_for_norm = use_mask_for_norm
        assert isinstance(intensityproperties, dict)
        self.intensityproperties = intensityproperties
        self.target_dtype = target_dtype

    @abstractmethod
    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        """
        Image and seg must have the same shape. Seg is not always used
        """
        pass


class ZScoreNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = True
    uses_seg_only_if_use_mask_for_norm = True

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        """
        here seg is used to store the zero valued region. The value for that region in the segmentation is -1 by
        default.
        """
        eps = 1e-8 if not self.target_dtype == np.float16 else 1e-4
        # Half precision can overflow even when only the sum of squared
        # deviations exceeds its range. Cast back after normalization.
        work_dtype = np.float32 if self.target_dtype == np.float16 else self.target_dtype
        image = image.astype(work_dtype, copy=work_dtype != self.target_dtype)
        if self.use_mask_for_norm:
            assert seg is not None, ("use_mask_for_norm is set, please provide a mask for the nonzero areas of the "
                                     "image via seg. The mask will be computed as `mask = seg >= 0`. You can use "
                                     "create_nonzero_mask from nnunetv2/preprocessing/cropping")
        if seg is not None and self.use_mask_for_norm:
            # negative values in the segmentation encode the 'outside' region (think zero values around the brain as
            # in BraTS). We want to run the normalization only in the brain region, so we need to mask the image.
            # The default nnU-net sets use_mask_for_norm to True if cropping to the nonzero region substantially
            # reduced the image size.
            mask = seg >= 0
            mean = image[mask].mean()
            std = image[mask].std()
            image[mask] = (image[mask] - mean) / (max(std, eps))
        else:
            mean = image.mean()
            std = image.std()
            image -= mean
            image /= (max(std, eps))
        return image.astype(self.target_dtype, copy=False)


class CTNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False
    uses_seg_only_if_use_mask_for_norm = True

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert self.intensityproperties is not None, "CTNormalization requires intensity properties"
        eps = 1e-8 if not self.target_dtype == np.float16 else 1e-4
        mean_intensity = self.intensityproperties['mean']
        std_intensity = self.intensityproperties['std']
        lower_bound = self.intensityproperties['percentile_00_5']
        upper_bound = self.intensityproperties['percentile_99_5']

        image = image.astype(self.target_dtype, copy=False)
        np.clip(image, lower_bound, upper_bound, out=image)
        image -= mean_intensity
        image /= max(std_intensity, eps)
        return image


class NoNormalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False
    uses_seg_only_if_use_mask_for_norm = True

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        return image.astype(self.target_dtype, copy=False)


class RescaleTo01Normalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False
    uses_seg_only_if_use_mask_for_norm = True

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        eps = 1e-8 if not self.target_dtype == np.float16 else 1e-4
        work_dtype = np.float32 if self.target_dtype == np.float16 else self.target_dtype
        image = image.astype(work_dtype, copy=False)
        image -= image.min()
        image /= np.clip(image.max(), a_min=eps, a_max=None)
        return image.astype(self.target_dtype, copy=False)


class RGBTo01Normalization(ImageNormalization):
    leaves_pixels_outside_mask_at_zero_if_use_mask_for_norm_is_true = False
    uses_seg_only_if_use_mask_for_norm = True

    def run(self, image: np.ndarray, seg: np.ndarray = None) -> np.ndarray:
        assert image.min() >= 0, "RGB images are uint 8, for whatever reason I found pixel values smaller than 0. " \
                                 "Your images do not seem to be RGB images"
        assert image.max() <= 255, "RGB images are uint 8, for whatever reason I found pixel values greater than 255" \
                                   ". Your images do not seem to be RGB images"
        image = image.astype(self.target_dtype, copy=False)
        image /= 255.
        return image
