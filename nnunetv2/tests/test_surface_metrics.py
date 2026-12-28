import itertools
import os
import unittest
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import find_objects, gaussian_filter
from scipy.spatial.distance import cdist

from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder, \
    compute_surface_metrics_for_labels_or_regions
from nnunetv2.evaluation.surface_metrics import compute_hd95_and_nsd, get_bounding_boxes, _size_per_pattern
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

try:
    import surface_distance  # pip install surface-distance-based-measures
except ImportError:
    surface_distance = None

SPACINGS = [(1., 1., 1.), (1.5, 0.8, 0.8), (5., 0.7, 0.7), (0.5, 0.5, 0.5), (0.8, 1.2, 2.5)]


def surface_elements(mask, spacing):
    """
    Position (mm) and size of all surface elements, written down as directly as possible
    """
    size_per_pattern = _size_per_pattern(spacing)
    padded = np.pad(mask, 1)
    positions, sizes = [], []
    for corner in itertools.product(*[range(s + 1) for s in mask.shape]):
        neighborhood = padded[tuple(slice(c, c + 2) for c in corner)].ravel(order='F')
        if neighborhood.any() and not neighborhood.all():
            positions.append(np.array(corner) * spacing)
            sizes.append(size_per_pattern[np.sum(neighborhood << np.arange(neighborhood.size))])
    return np.array(positions), np.array(sizes)


def reference_hd95_and_nsd(mask_ref, mask_pred, spacing, tolerance):
    """
    All distances between all surface elements. Serves as the oracle.
    """
    (pos_ref, size_ref), (pos_pred, size_pred) = [surface_elements(m, spacing) for m in (mask_ref, mask_pred)]
    distances = cdist(pos_ref, pos_pred)
    hd95, within = [], 0
    for d, size in ((distances.min(1), size_ref), (distances.min(0), size_pred)):
        order = np.argsort(d)
        hd95.append(d[order][np.searchsorted(np.cumsum(size[order]), 0.95 * size.sum() * (1 - 1e-9))])
        within += size[d <= tolerance + 1e-9].sum()
    return max(hd95), within / (size_ref.sum() + size_pred.sum())


def random_mask_pair(rng, shape):
    """
    Prediction = reference with a shifted boundary, or something unrelated. Neither is empty.
    """
    smooth = [gaussian_filter(rng.standard_normal(shape), rng.uniform(0.5, 2)) for _ in range(2)]
    other = smooth[1] if rng.random() < 0.3 else smooth[0] + rng.uniform(0, 0.8) * smooth[1]
    return [m > np.quantile(m, rng.uniform(0.3, 0.95)) for m in (smooth[0], other)]


class TestHD95AndNSD(unittest.TestCase):
    def test_against_all_distances(self):
        rng = np.random.default_rng(0)
        for i in range(60):
            shape, spacing = tuple(rng.integers(2, 11, 3)), SPACINGS[i % len(SPACINGS)]
            tolerance = rng.choice([0.45, 1.05, 2.05, 6.05])
            ref, pred = random_mask_pair(rng, shape)
            np.testing.assert_allclose(compute_hd95_and_nsd(ref, pred, spacing, tolerance),
                                       reference_hd95_and_nsd(ref, pred, spacing, tolerance), rtol=1e-9)

    def test_2d_against_all_distances(self):
        rng = np.random.default_rng(1)
        for i in range(60):
            ref, pred = random_mask_pair(rng, tuple(rng.integers(2, 25, 2)))
            spacing = SPACINGS[i % len(SPACINGS)][1:]
            # nnU-Net stores 2D images as a single slice with a spacing of 999
            np.testing.assert_allclose(compute_hd95_and_nsd(ref[None], pred[None], (999., *spacing), 1.05),
                                       reference_hd95_and_nsd(ref, pred, spacing, 1.05), rtol=1e-9)

    @unittest.skipIf(surface_distance is None, 'surface-distance is not installed')
    def test_against_surface_distance(self):
        rng = np.random.default_rng(2)
        for i in range(300):
            shape = tuple(rng.integers(2, 60, 3 if i % 3 else 2))
            spacing, tolerance = SPACINGS[i % len(SPACINGS)][-len(shape):], rng.choice([0.45, 1.05, 2.05, 6.05])
            ref, pred = random_mask_pair(rng, shape)
            d = surface_distance.compute_surface_distances(ref, pred, spacing)
            expected = (surface_distance.compute_robust_hausdorff(d, 95),
                        surface_distance.compute_surface_dice_at_tolerance(d, tolerance))
            if len(shape) == 2:
                ref, pred, spacing = ref[None], pred[None], (999., *spacing)
            np.testing.assert_allclose(compute_hd95_and_nsd(ref, pred, spacing, tolerance), expected, rtol=1e-9)

    def test_known_values(self):
        # a cube that is shifted by two voxels. The values are those of surface-distance
        ref, pred = np.zeros((2, 20, 20, 20), dtype=bool)
        ref[5:15, 5:15, 5:15] = True
        pred[7:17, 5:15, 5:15] = True
        for tolerance, nsd in ((1, 0.7055260198), (2, 0.8146838196), (3, 1)):
            np.testing.assert_allclose(compute_hd95_and_nsd(ref, pred, (1.5, 1., 1.), tolerance), (3, nsd))
        self.assertEqual(compute_hd95_and_nsd(ref, ref, (1.5, 1., 1.)), (0, 1))

    def test_distance_equals_tolerance(self):
        # two parallel sheets that are k voxels apart. 3 * 0.7 and 0.7 * 3 / 0.7 are not exact in floating point
        for size in (0.7, 0.6, 1., 0.3):
            for k in range(1, 7):
                ref, pred = np.zeros((2, 12, 9, 9), dtype=bool)
                ref[2], pred[2 + k] = True, True
                hd95, nsd = compute_hd95_and_nsd(ref, pred, (size, size, size), round(k * size, 1) + 1e-9)
                self.assertAlmostEqual(hd95, k * size)
                self.assertAlmostEqual(nsd, 1)
                self.assertLess(compute_hd95_and_nsd(ref, pred, (size, size, size), k * size - 1e-3)[1], 1)

    def test_missing_structures(self):
        empty, something = np.zeros((2, 6, 6, 6), dtype=bool)
        something[2:4, 2:4, 2:4] = True
        np.testing.assert_equal(compute_hd95_and_nsd(empty, empty, (1., 1., 1.)), (np.nan, np.nan))
        self.assertEqual(compute_hd95_and_nsd(empty, something, (1., 1., 1.)), (np.inf, 0))
        self.assertEqual(compute_hd95_and_nsd(something, empty, (1., 1., 1.)), (np.inf, 0))


class TestLabelsRegionsAndIgnoreLabel(unittest.TestCase):
    def test_bounding_boxes(self):
        rng = np.random.default_rng(5)
        for shape in ((7, 8, 9), (1, 12, 5), (6, 1, 1), (3, 3, 40)):
            for fraction in (0, 0.05, 0.5, 1):
                seg = np.where(rng.random(shape) < fraction, rng.integers(0, 300, shape), 0)
                expected = {i + 1: box for i, box in enumerate(find_objects(seg)) if box is not None}
                for dtype in (np.float32, np.uint16):
                    self.assertEqual(get_bounding_boxes(seg.astype(dtype)), expected)

    def test_same_as_on_the_whole_image(self):
        # cropping to the structures must not change anything, also if they touch the border of the image
        rng = np.random.default_rng(3)
        ref, pred = rng.integers(0, 4, (2, 4, 5, 6)).repeat(3, 1).repeat(3, 2).repeat(3, 3)
        result = compute_surface_metrics_for_labels_or_regions(ref, pred, (1.5, 0.8, 0.8), [0, 1, 3, 7, (1, 2), (2, 9)])
        for r, metrics in result.items():
            self.assertEqual(list(metrics.keys()), ['HD95', 'NSD@1mm'])
            expected = compute_hd95_and_nsd(np.isin(ref, r), np.isin(pred, r), (1.5, 0.8, 0.8))
            np.testing.assert_allclose(list(metrics.values()), expected, rtol=1e-9)
        self.assertTrue(np.isnan(result[7]['HD95']))

    def test_memory_layout_does_not_matter(self):
        rng = np.random.default_rng(6)
        ref, pred = rng.integers(0, 3, (2, 5, 6, 7)).repeat(3, 1).repeat(2, 2).repeat(4, 3).astype(np.uint8)
        expected = compute_surface_metrics_for_labels_or_regions(ref, pred, (1.5, 0.8, 0.7), [1, 2], 2)
        for a, b in ((np.asfortranarray(ref), np.asfortranarray(pred)), (np.asfortranarray(ref), pred),
                     (ref.repeat(2, 2)[:, :, ::2], pred[::-1][::-1])):
            result = compute_surface_metrics_for_labels_or_regions(a, b, (1.5, 0.8, 0.7), [1, 2], 2)
            np.testing.assert_equal(result, expected)

    def test_ignored_voxels_do_not_count(self):
        # the prediction is wrong only where the reference is ignored
        ref = np.zeros((12, 12, 12), dtype=np.uint8)
        ref[2:10, 2:10, 2:10] = 1
        pred = ref.copy()
        pred[2:10, 2:10, 5:12] = 0
        self.assertLess(compute_surface_metrics_for_labels_or_regions(ref, pred, (1, 1, 1), [1])[1]['NSD@1mm'], 1)
        ref[:, :, 5:] = 2
        self.assertEqual(compute_surface_metrics_for_labels_or_regions(ref, pred, (1, 1, 1), [1], 2)[1],
                         {'HD95': 0, 'NSD@1mm': 1})
        # nothing is left to evaluate
        ref[:] = 2
        np.testing.assert_equal(compute_surface_metrics_for_labels_or_regions(ref, pred, (1, 1, 1), [1], 2)[1],
                                {'HD95': np.nan, 'NSD@1mm': np.nan})


class TestComputeMetricsOnFolder(unittest.TestCase):
    def test_opt_in(self):
        rng = np.random.default_rng(4)
        spacing = (2.5, 0.7, 0.9)
        with TemporaryDirectory() as folder_ref, TemporaryDirectory() as folder_pred:
            segs = []
            for i in range(3):
                segs.append(rng.integers(0, 3, (2, 4, 5, 6)).repeat(3, 1).repeat(3, 2).repeat(3, 3).astype(np.uint8))
                for folder, seg in zip((folder_ref, folder_pred), segs[-1]):
                    image = sitk.GetImageFromArray(seg)
                    image.SetSpacing(spacing[::-1])
                    sitk.WriteImage(image, os.path.join(folder, f'case_{i}.nii.gz'))
            args = (folder_ref, folder_pred, None, SimpleITKIO(), '.nii.gz', [1, (1, 2)])
            default = compute_metrics_on_folder(*args, num_processes=2)
            result = compute_metrics_on_folder(*args, num_processes=2, surface_metrics=True, nsd_tolerance=2)

        for r in (1, (1, 2)):
            expected = [compute_hd95_and_nsd(np.isin(ref, r), np.isin(pred, r), spacing, 2) for ref, pred in segs]
            for case, e in zip(result['metric_per_case'], expected):
                np.testing.assert_allclose([case['metrics'][r]['HD95'], case['metrics'][r]['NSD@2mm']], e, rtol=1e-6)
            np.testing.assert_allclose(result['mean'][r]['HD95'], np.mean([e[0] for e in expected]), rtol=1e-6)
        # nobody gets the new metrics without asking for them, and the others stay the same
        for old, new in zip(default['metric_per_case'], result['metric_per_case']):
            for r in old['metrics']:
                self.assertNotIn('HD95', old['metrics'][r])
                self.assertEqual(old['metrics'][r],
                                 {k: v for k, v in new['metrics'][r].items() if k in old['metrics'][r]})


if __name__ == '__main__':
    unittest.main()
