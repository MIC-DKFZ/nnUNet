import unittest
import warnings
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, save_json
from skimage import io

from nnunetv2.utilities.overlay_plots import color_cycle, generate_overlay, generate_overlays_from_raw, hex_to_rgb, \
    select_slice_to_plot2


class TestGenerateOverlay(unittest.TestCase):
    def test_more_labels_than_colors(self):
        # background and more foreground labels than there are colors in one slice
        num_labels = len(color_cycle) + 5
        seg = np.repeat(np.arange(num_labels), 3).reshape(num_labels, 3)
        image = np.linspace(0, 1, seg.size).reshape(seg.shape)
        overlay = generate_overlay(image, seg)
        self.assertEqual(overlay.shape, (*seg.shape, 3))
        self.assertEqual(overlay.dtype, np.uint8)

    def test_colors_wrap_around_without_background_color(self):
        n = len(color_cycle)
        # label: index in color_cycle. Labels 3 and 4 are beyond the end of the cycle
        mapping = {0: 0, 1: 1, 2: 2, 3: n, 4: n + 1, 5: n - 1}
        seg = np.array([[0, 1, 2, 3, 4, 5, 0]])
        # same intensity everywhere except for the last (background) pixel, so equal colors give equal pixels
        image = np.array([[0, 0, 0, 0, 0, 0, 1.]])
        overlay = generate_overlay(image, seg, mapping=mapping)
        # the background is not colored
        np.testing.assert_array_equal(overlay[0, 0], 0)
        # beyond the end of the cycle the colors continue with the first non-background one
        np.testing.assert_array_equal(overlay[0, 3], overlay[0, 1])
        np.testing.assert_array_equal(overlay[0, 4], overlay[0, 2])
        self.assertFalse(np.array_equal(overlay[0, 3], overlay[0, 0]))
        self.assertFalse(np.array_equal(overlay[0, 5], overlay[0, 1]))

    def test_constant_image_keeps_label_colors(self):
        # a slice of constant intensity (e.g. all zero) used to be rescaled with 0 / 0 = NaN, which turned the whole
        # overlay, labels included, into garbage (black after the uint8 cast)
        seg = np.zeros((4, 5), dtype=np.uint8)
        seg[1:3, 1:3] = 1
        for value in (0., 3.):
            with np.errstate(all='raise'):
                overlay = generate_overlay(np.full(seg.shape, value, dtype=np.float32), seg)
            np.testing.assert_array_equal(overlay[seg == 0], 0)
            # the only color in the overlay is rescaled to full intensity
            expected = np.array(hex_to_rgb(color_cycle[1]), dtype=float)
            np.testing.assert_array_equal(overlay[1, 1], (expected / expected.max() * 255).astype(np.uint8))

    def test_constant_image_without_labels(self):
        with np.errstate(all='raise'):
            overlay = generate_overlay(np.zeros((4, 5), dtype=np.int16), np.zeros((4, 5), dtype=np.uint8))
        np.testing.assert_array_equal(overlay, 0)

    def test_rgb_image(self):
        # the docstring promises 2d RGB input with the color channels in the last dimension
        rng = np.random.default_rng(0)
        image = rng.random((4, 5, 3))
        seg = np.zeros((4, 5), dtype=np.uint8)
        seg[0, 0] = 1
        overlay = generate_overlay(image, seg)
        self.assertEqual(overlay.shape, (4, 5, 3))
        # unlabeled pixels keep their colors (up to the rescaling to [0, 255])
        background = seg == 0
        expected = (image - image.min()) / (image - image.min()).max() * 255
        expected[0, 0] += 0.6 * np.array(hex_to_rgb(color_cycle[1]))
        expected = (expected / expected.max() * 255).astype(np.uint8)
        np.testing.assert_array_equal(overlay[background], expected[background])

    def test_image_with_wrong_number_of_color_channels(self):
        with self.assertRaises(RuntimeError):
            generate_overlay(np.zeros((4, 5, 2)), np.zeros((4, 5), dtype=np.uint8))


class TestSelectSliceToPlot2(unittest.TestCase):
    def test_small_class_is_not_underweighted(self):
        # class 1 has 60 % of its voxels in slice 0 and 40 % in slice 1. Class 2 is a single voxel in slice 2. Slice 2
        # holds 100 % of class 2, which beats the 60 % of class 1 in slice 0 (mean over classes 0.5 vs 0.3)
        seg = np.zeros((3, 10, 10), dtype=np.uint8)
        seg[0].flat[:60] = 1
        seg[1].flat[:40] = 1
        seg[2, 0, 0] = 2
        self.assertEqual(select_slice_to_plot2(np.zeros(seg.shape), seg), 2)

    def test_matches_per_class_fractions(self):
        rng = np.random.RandomState(1)
        seg = rng.choice(4, size=(12, 6, 6), p=(0.85, 0.1, 0.04, 0.01))
        classes = [c for c in np.unique(seg) if c > 0]
        expected = np.mean([(seg == c).sum((1, 2)) / (seg == c).sum() for c in classes], 0)
        self.assertEqual(select_slice_to_plot2(np.zeros(seg.shape), seg), int(np.argmax(expected)))

    @staticmethod
    def _one_pass_per_class(image, segmentation):
        # the previous implementation (one comparison of the whole volume per class), kept as the reference
        classes = [i for i in np.sort(pd.unique(segmentation.ravel())) if i > 0]
        fg_per_slice = np.zeros((image.shape[0], len(classes)))
        for i, c in enumerate(classes):
            fg_per_slice[:, i] = (segmentation == c).sum((1, 2))
            fg_per_slice[:, i] /= fg_per_slice[:, i].sum()
        return int(np.argmax(fg_per_slice.mean(1)))

    def test_same_slice_as_one_pass_per_class(self):
        rng = np.random.RandomState(0)
        for trial in range(20):
            shape = (int(rng.randint(1, 30)), int(rng.randint(1, 20)), int(rng.randint(1, 20)))
            num_labels = int(rng.choice([1, 3, 300]))
            # instance-like labels: few large values, many small ones, mostly background
            seg = np.where(rng.rand(*shape) < 0.7, 0, rng.randint(1, num_labels + 1, size=shape))
            if trial % 4 == 1:
                seg = seg.astype(np.float32)  # what the readers return
            elif trial % 4 == 2:
                seg = seg.astype(np.int16)
                seg[rng.rand(*shape) < 0.1] = -1  # ignore label of preprocessed data: not a class
            elif trial % 4 == 3:
                seg = seg.astype(np.uint16) * 7  # labels that are not consecutive
            image = np.zeros(shape)
            self.assertEqual(select_slice_to_plot2(image, seg), self._one_pass_per_class(image, seg), trial)

    def test_no_foreground(self):
        seg = np.zeros((4, 5, 5), dtype=np.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # mean of no classes
            self.assertEqual(select_slice_to_plot2(np.zeros(seg.shape), seg), 0)
            self.assertEqual(self._one_pass_per_class(np.zeros(seg.shape), seg), 0)


class TestOverlaysFromRaw(unittest.TestCase):
    def _check(self, rgb_in_one_file: bool):
        # channel_idx must select the same channel no matter whether the channels are in one file (RGB) or in several
        dataset_name = 'Dataset997_OverlayTest'
        image = np.random.default_rng(0).integers(0, 256, size=(8, 9, 3), dtype=np.uint8)
        seg = np.zeros(image.shape[:2], dtype=np.uint8)
        seg[2:5, 3:6] = 1
        with TemporaryDirectory() as raw, TemporaryDirectory() as out:
            folder = join(raw, dataset_name)
            maybe_mkdir_p(join(folder, 'imagesTr'))
            maybe_mkdir_p(join(folder, 'labelsTr'))
            if rgb_in_one_file:
                io.imsave(join(folder, 'imagesTr', 'case_0000.png'), image, check_contrast=False)
            else:
                for c in range(3):
                    io.imsave(join(folder, 'imagesTr', f'case_{c:04d}.png'), image[..., c], check_contrast=False)
            io.imsave(join(folder, 'labelsTr', 'case.png'), seg, check_contrast=False)
            save_json({'channel_names': {'0': 'R', '1': 'G', '2': 'B'}, 'labels': {'background': 0, 'fg': 1},
                       'numTraining': 1, 'file_ending': '.png'}, join(folder, 'dataset.json'))
            with patch('nnunetv2.utilities.overlay_plots.nnUNet_raw', raw):
                for c in range(3):
                    generate_overlays_from_raw(dataset_name, out, num_processes=1, channel_idx=c)
                    np.testing.assert_array_equal(io.imread(join(out, 'case.png'))[..., :3],
                                                  generate_overlay(image[..., c].astype(np.float32), seg))

    def test_rgb_in_one_file(self):
        self._check(True)

    def test_one_file_per_channel(self):
        self._check(False)


if __name__ == '__main__':
    unittest.main()
