"""
Since nnU-Net 2.9.0 the default reader for the formats SimpleITK reads is SimpleITKIOWithReorient: all cases of a
dataset get the same array orientation, however they are stored. The dataset fingerprint names the reader it was
extracted with, the planner uses that reader, and plans from older fingerprints keep SimpleITKIO.
"""
import tempfile
import unittest
from unittest import mock

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import join, load_json, maybe_mkdir_p, save_json

from nnunetv2.ensembling.ensemble import _check_same_image_reader_writer
from nnunetv2.experiment_planning.dataset_fingerprint import fingerprint_extractor
from nnunetv2.experiment_planning.dataset_fingerprint.fingerprint_extractor import DatasetFingerprintExtractor
from nnunetv2.experiment_planning.experiment_planners import default_experiment_planner
from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import ExperimentPlanner
from nnunetv2.imageio.natural_image_reader_writer import NaturalImage2DIO
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.imageio.reader_writer_registry import LIST_OF_IO_CLASSES_BEFORE_2_9, \
    determine_reader_writer_from_dataset_json, determine_reader_writer_from_file_ending
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO, SimpleITKIOWithReorient

SPACING = (0.8, 0.9, 2.5)  # x, y, z


def _write(array: np.ndarray, spacing, direction, origin, file: str) -> None:
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetDirection(direction)
    image.SetOrigin(origin)
    sitk.WriteImage(image, file)


def _write_one_volume_in_three_orientations(array: np.ndarray, folder: str):
    """
    The same volume (array in numpy order z, y, x) stored three ways: with the identity direction (LPS), with x and y
    flipped (RAS) and with the x and z axes swapped. All three put every voxel at the same physical position.
    """
    nz, ny, nx = array.shape
    sx, sy, sz = SPACING
    files = [join(folder, f'{name}.nii.gz') for name in ('lps', 'ras', 'swapped')]
    _write(array, SPACING, (1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0), files[0])
    _write(np.ascontiguousarray(array[:, ::-1, ::-1]), SPACING, (-1, 0, 0, 0, -1, 0, 0, 0, 1),
           ((nx - 1) * sx, (ny - 1) * sy, 0), files[1])
    _write(np.ascontiguousarray(array.transpose(2, 1, 0)), (sz, sy, sx), (0, 0, 1, 0, 1, 0, 1, 0, 0), (0, 0, 0),
           files[2])
    return files


class TestDefaultReader(unittest.TestCase):
    def test_simpleitk_formats_default_to_the_reorienting_reader(self):
        for ending in ('.nii.gz', '.nrrd', '.mha'):
            self.assertIs(determine_reader_writer_from_file_ending(ending, verbose=False), SimpleITKIOWithReorient)
            self.assertIs(determine_reader_writer_from_file_ending(ending, verbose=False,
                                                                   io_classes=LIST_OF_IO_CLASSES_BEFORE_2_9),
                          SimpleITKIO)
        self.assertIs(determine_reader_writer_from_file_ending('.png', verbose=False), NaturalImage2DIO)

    def test_reader_named_in_dataset_json_wins(self):
        dataset_json = {'file_ending': '.nii.gz', 'overwrite_image_reader_writer': 'SimpleITKIO'}
        self.assertIs(determine_reader_writer_from_dataset_json(dataset_json, verbose=False), SimpleITKIO)

    def test_a_volume_stored_in_different_orientations_is_read_alike(self):
        array = np.random.RandomState(0).uniform(0, 1, size=(5, 7, 9)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            files = _write_one_volume_in_three_orientations(array, tmp)
            data = [SimpleITKIOWithReorient().read_images((f,)) for f in files]
            for d, p in data[1:]:
                np.testing.assert_array_equal(d, data[0][0])
                self.assertEqual(p['spacing'], data[0][1]['spacing'])
            # in stored array order the three differ
            stored = [SimpleITKIO().read_images((f,))[0] for f in files]
            self.assertFalse(np.array_equal(stored[0], stored[1]))
            self.assertNotEqual(stored[0].shape, stored[2].shape)

    def test_segmentations_are_written_in_the_stored_orientation(self):
        array = np.random.RandomState(1).uniform(0, 1, size=(5, 7, 9)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            for f in _write_one_volume_in_three_orientations(array, tmp):
                data, properties = SimpleITKIOWithReorient().read_images((f,))
                out = f.replace('.nii.gz', '_seg.nii.gz')
                SimpleITKIOWithReorient().write_seg((data[0] > 0.5).astype(np.uint8), out, properties)
                stored, written = sitk.ReadImage(f), sitk.ReadImage(out)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(written),
                                              (sitk.GetArrayFromImage(stored) > 0.5).astype(np.uint8))
                np.testing.assert_allclose(written.GetDirection(), stored.GetDirection())
                np.testing.assert_allclose(written.GetOrigin(), stored.GetOrigin())

    def test_2d_and_4d_images_are_read_as_stored(self):
        # orientation is only defined for 3d images. Others read (and 2d segmentations write) as with SimpleITKIO
        rng = np.random.RandomState(2)
        with tempfile.TemporaryDirectory() as tmp:
            for name, array in (('2d', rng.uniform(size=(20, 30))), ('4d', rng.uniform(size=(2, 5, 6, 7)))):
                f = join(tmp, f'{name}.nii.gz')
                # isVector=False: SimpleITK would otherwise store the 4d array as a 3d image with 7 components
                sitk.WriteImage(sitk.GetImageFromArray(array.astype(np.float32), isVector=False), f)
                expected, expected_properties = SimpleITKIO().read_images((f,))
                data, properties = SimpleITKIOWithReorient().read_images((f,))
                np.testing.assert_array_equal(data, expected)
                self.assertEqual(properties['spacing'], expected_properties['spacing'])
            seg = (rng.uniform(size=(1, 20, 30)) > 0.5).astype(np.uint8)
            _, properties = SimpleITKIOWithReorient().read_images((join(tmp, '2d.nii.gz'),))
            SimpleITKIOWithReorient().write_seg(seg, join(tmp, '2d_seg.nii.gz'), properties)
            np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(join(tmp, '2d_seg.nii.gz'))), seg[0])


class TestPlannerUsesTheFingerprintsReader(unittest.TestCase):
    DATASET = 'Dataset998_ReaderTest'

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        raw = join(self._tmp.name, 'raw')
        self.preprocessed = join(self._tmp.name, 'preprocessed')
        self.raw_folder = join(raw, self.DATASET)
        maybe_mkdir_p(join(self.raw_folder, 'imagesTr'))
        maybe_mkdir_p(join(self.raw_folder, 'labelsTr'))
        rng = np.random.RandomState(3)
        for i in range(3):
            image = rng.uniform(1, 2, size=(6, 10, 12)).astype(np.float32)
            seg = np.zeros(image.shape, dtype=np.uint8)
            seg[2:4, 3:7, 2:8] = 1
            _write(image, SPACING, (1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0),
                   join(self.raw_folder, 'imagesTr', f'case_{i}_0000.nii.gz'))
            _write(seg, SPACING, (1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0),
                   join(self.raw_folder, 'labelsTr', f'case_{i}.nii.gz'))
        self.dataset_json = {'channel_names': {'0': 'MRI'}, 'labels': {'background': 0, 'foreground': 1},
                             'numTraining': 3, 'file_ending': '.nii.gz'}
        save_json(self.dataset_json, join(self.raw_folder, 'dataset.json'))
        for module in (fingerprint_extractor, default_experiment_planner):
            for name, value in (('nnUNet_raw', raw), ('nnUNet_preprocessed', self.preprocessed)):
                patch = mock.patch.object(module, name, value)
                patch.start()
                self.addCleanup(patch.stop)
        extractor = DatasetFingerprintExtractor(self.DATASET, num_processes=1)
        extractor.show_progress_bar = False
        extractor.run()
        self.fingerprint_file = join(self.preprocessed, self.DATASET, 'dataset_fingerprint.json')

    def _edit_fingerprint(self, **kwargs):
        fingerprint = load_json(self.fingerprint_file)
        for k, v in kwargs.items():
            if v is None:
                del fingerprint[k]
            else:
                fingerprint[k] = v
        save_json(fingerprint, self.fingerprint_file)

    def _set_reader_in_dataset_json(self, reader: str):
        save_json({**self.dataset_json, 'overwrite_image_reader_writer': reader},
                  join(self.raw_folder, 'dataset.json'))

    def test_new_fingerprint(self):
        self.assertEqual(load_json(self.fingerprint_file)['image_reader_writer'], 'SimpleITKIOWithReorient')
        self.assertIs(ExperimentPlanner(self.DATASET).determine_reader_writer(), SimpleITKIOWithReorient)

    def test_fingerprint_from_before_2_9_keeps_simpleitkio(self):
        self._edit_fingerprint(image_reader_writer=None)
        self.assertIs(ExperimentPlanner(self.DATASET).determine_reader_writer(), SimpleITKIO)

    def test_fingerprint_from_before_2_9_with_reader_in_dataset_json(self):
        self._edit_fingerprint(image_reader_writer=None)
        self._set_reader_in_dataset_json('NibabelIOWithReorient')
        self.assertIs(ExperimentPlanner(self.DATASET).determine_reader_writer(), NibabelIOWithReorient)

    def test_reader_changed_after_the_fingerprint_is_an_error(self):
        self._set_reader_in_dataset_json('SimpleITKIO')
        with self.assertRaises(RuntimeError) as cm:
            ExperimentPlanner(self.DATASET).determine_reader_writer()
        self.assertIn('nnUNetv2_extract_fingerprint -d 998 --clean', str(cm.exception))


class TestEnsemblingNeedsOneReader(unittest.TestCase):
    def test_different_readers_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [join(tmp, f'plans_{i}.json') for i in range(3)]
            for f, reader in zip(files, ('SimpleITKIO', 'SimpleITKIO', 'SimpleITKIOWithReorient')):
                save_json({'image_reader_writer': reader}, f)
            _check_same_image_reader_writer(files[:2] + [join(tmp, 'missing.json')])
            with self.assertRaises(RuntimeError):
                _check_same_image_reader_writer(files)


if __name__ == '__main__':
    unittest.main()
