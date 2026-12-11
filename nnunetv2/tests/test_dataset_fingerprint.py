import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import join, load_json, maybe_mkdir_p, save_json

from nnunetv2.experiment_planning.dataset_fingerprint import fingerprint_extractor
from nnunetv2.experiment_planning.dataset_fingerprint.fingerprint_extractor import DatasetFingerprintExtractor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIOWithReorient


class TestDatasetFingerprintExtractor(unittest.TestCase):
    def test_collect_foreground_intensities_excludes_ignore_label(self):
        # issue #3055: voxels carrying the ignore label are not foreground and must not
        # be part of the foreground intensity statistics
        rng = np.random.RandomState(0)
        images = rng.uniform(0, 1, size=(1, 16, 16, 16)).astype(np.float32)
        segmentation = np.zeros((1, 16, 16, 16), dtype=np.uint8)
        segmentation[0, :8] = 1  # foreground
        segmentation[0, 8:] = 2  # ignore label, with very different intensities
        images[0, 8:] = 1000.0

        _, stats_with_ignore = DatasetFingerprintExtractor.collect_foreground_intensities(
            segmentation, images, num_samples=1000, ignore_label=2)
        _, stats_without_ignore = DatasetFingerprintExtractor.collect_foreground_intensities(
            segmentation, images, num_samples=1000)

        expected_mean = float(np.mean(images[0][segmentation[0] == 1]))
        # with the ignore label excluded, only the true foreground contributes
        self.assertAlmostEqual(stats_with_ignore[0]['mean'], expected_mean, places=2)
        self.assertLess(stats_with_ignore[0]['max'], 2.0)
        self.assertLess(stats_with_ignore[0]['percentile_99_5'], 2.0)

        # without passing an ignore label the previous (buggy) behavior is retained:
        # the ignore voxels are part of the foreground mask
        self.assertAlmostEqual(stats_without_ignore[0]['mean'],
                               float(np.mean(images[0][segmentation[0] > 0])), places=2)
        self.assertAlmostEqual(stats_without_ignore[0]['max'], 1000.0, places=4)

    def test_collect_foreground_intensities_without_ignore_label_in_segmentation(self):
        # passing an ignore label that is not present in the segmentation changes nothing
        rng = np.random.RandomState(42)
        images = rng.uniform(0, 1, size=(1, 8, 8, 8)).astype(np.float32)
        segmentation = np.zeros((1, 8, 8, 8), dtype=np.uint8)
        segmentation[0, :4] = 1

        _, stats_a = DatasetFingerprintExtractor.collect_foreground_intensities(
            segmentation, images, num_samples=100, ignore_label=5)
        _, stats_b = DatasetFingerprintExtractor.collect_foreground_intensities(
            segmentation, images, num_samples=100)

        self.assertAlmostEqual(stats_a[0]['mean'], stats_b[0]['mean'], places=6)
        self.assertEqual(stats_a[0]['min'], stats_b[0]['min'])
        self.assertEqual(stats_a[0]['max'], stats_b[0]['max'])


class TestDatasetFingerprintExtractorRun(unittest.TestCase):
    """run() on a small dataset whose cases all differ in shape and spacing."""
    DATASET = 'Dataset999_FingerprintTest'
    NUM_CASES = 9

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.raw = join(self._tmp.name, 'raw')
        self.preprocessed = join(self._tmp.name, 'preprocessed')
        folder = join(self.raw, self.DATASET)
        maybe_mkdir_p(join(folder, 'imagesTr'))
        maybe_mkdir_p(join(folder, 'labelsTr'))
        rng = np.random.RandomState(0)
        for i in range(self.NUM_CASES):
            shape = (6 + i, 12 + 2 * i, 10 + i)  # z, y, x
            image = rng.uniform(1, 2, size=shape).astype(np.float32)  # no zeros: nothing is cropped away
            seg = np.zeros(shape, dtype=np.uint8)
            seg[2:5, 3:9, 2:8] = 1
            for array, file in ((image, join(folder, 'imagesTr', f'case_{i}_0000.nii.gz')),
                                (seg, join(folder, 'labelsTr', f'case_{i}.nii.gz'))):
                itk = sitk.GetImageFromArray(array)
                itk.SetSpacing((1.0, 1.0 + 0.125 * i, 2.0 + 0.25 * i))  # x, y, z
                sitk.WriteImage(itk, file)
        save_json({'channel_names': {'0': 'MRI'}, 'labels': {'background': 0, 'foreground': 1},
                   'numTraining': self.NUM_CASES, 'file_ending': '.nii.gz'}, join(folder, 'dataset.json'))
        patches = [mock.patch.object(fingerprint_extractor, 'nnUNet_raw', self.raw),
                   mock.patch.object(fingerprint_extractor, 'nnUNet_preprocessed', self.preprocessed)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self._tmp.cleanup)

    def _extractor(self) -> DatasetFingerprintExtractor:
        extractor = DatasetFingerprintExtractor(self.DATASET, num_processes=3)
        extractor.show_progress_bar = False
        return extractor

    def test_fingerprint_lists_the_cases_in_dataset_order(self):
        # the cases are analyzed in shuffled order and finish in any order. The fingerprint must not show that
        extractor = self._extractor()
        fingerprint = extractor.run()
        # the default reader for .nii.gz since nnU-Net 2.9.0, recorded so that the planner uses the same one
        self.assertEqual(fingerprint['image_reader_writer'], 'SimpleITKIOWithReorient')
        num_samples = int(extractor.num_foreground_voxels_for_intensitystats // self.NUM_CASES)
        expected = [DatasetFingerprintExtractor.analyze_case(extractor.dataset[k]['images'],
                                                             extractor.dataset[k]['label'], SimpleITKIOWithReorient,
                                                             num_samples)
                    for k in extractor.dataset.keys()]
        self.assertEqual(len({tuple(e[0]) for e in expected}), self.NUM_CASES)  # the test needs distinct cases
        self.assertEqual([tuple(i) for i in fingerprint['shapes_after_crop']], [tuple(e[0]) for e in expected])
        self.assertEqual([tuple(i) for i in fingerprint['spacings']], [tuple(e[1]) for e in expected])
        intensities = np.concatenate([e[2][0] for e in expected])
        stats = fingerprint['foreground_intensity_properties_per_channel'][0]
        self.assertEqual(stats['mean'], float(np.mean(intensities)))
        self.assertEqual(stats['median'], float(np.median(intensities)))
        saved = load_json(join(self.preprocessed, self.DATASET, 'dataset_fingerprint.json'))
        self.assertEqual([tuple(i) for i in saved['shapes_after_crop']], [tuple(e[0]) for e in expected])
        self.assertEqual([tuple(i) for i in saved['spacings']], [tuple(e[1]) for e in expected])

    def test_error_names_the_case_that_failed(self):
        broken = join(self.raw, self.DATASET, 'labelsTr', 'case_4.nii.gz')
        with open(broken, 'wb') as f:
            f.write(b'this is not a nifti file')
        with self.assertRaises(RuntimeError) as cm:
            self._extractor().run()
        message = str(cm.exception)
        self.assertIn(broken, message)
        self.assertIn(join(self.raw, self.DATASET, 'imagesTr', 'case_4_0000.nii.gz'), message)
        self.assertNotIn('case_3', message)
        self.assertFalse(os.path.isfile(join(self.preprocessed, self.DATASET, 'dataset_fingerprint.json')))


if __name__ == '__main__':
    unittest.main()
