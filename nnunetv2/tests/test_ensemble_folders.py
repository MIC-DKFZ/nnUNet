"""
nnUNetv2_ensemble averages the .npz files that nnUNetv2_predict writes with --save_probabilities. Folders without them
must be refused. They used to give an output folder with nothing but the dataset.json, and no error.
"""
import unittest
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import isdir, join, maybe_mkdir_p, save_json, subfiles

from nnunetv2.ensembling.ensemble import ensemble_folders
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from nnunetv2.utilities.serialization import save_properties

CASES = ['case_000', 'case_001']
SHAPE = (4, 5, 6)
DATASET_JSON = {'channel_names': {'0': 'CT'}, 'labels': {'background': 0, 'organ': 1}, 'file_ending': '.nii.gz'}
PLANS = {'image_reader_writer': 'SimpleITKIO', 'label_manager': 'LabelManager', 'configurations': {}}


def _write_prediction(folder: str, foreground_probability: float, probabilities: str = '.npz'):
    """The output of nnUNetv2_predict (.npz), of nnUNetv2_predict_streaming (.b2nd), or without probabilities ('')."""
    maybe_mkdir_p(folder)
    save_json(DATASET_JSON, join(folder, 'dataset.json'))
    save_json(PLANS, join(folder, 'plans.json'))
    p = np.stack([np.full(SHAPE, 1 - foreground_probability), np.full(SHAPE, foreground_probability)])
    for c in CASES:
        seg_file = join(folder, c + '.nii.gz')
        sitk.WriteImage(sitk.GetImageFromArray(p.argmax(0).astype(np.uint8)), seg_file)
        if probabilities == '.npz':
            np.savez_compressed(join(folder, c + '.npz'), probabilities=p.astype(np.float32))
        elif probabilities:
            open(join(folder, c + probabilities), 'w').close()
        if probabilities:
            save_properties(SimpleITKIO().read_seg(seg_file)[1], join(folder, c))


class TestEnsembleFolders(unittest.TestCase):
    def test_probabilities_are_averaged(self):
        with TemporaryDirectory() as tmp:
            a, b, out = (join(tmp, i) for i in ('a', 'b', 'out'))
            _write_prediction(a, 0.4)
            _write_prediction(b, 0.9)
            ensemble_folders([a, b], out, num_processes=1)
            self.assertEqual(subfiles(out, suffix='.nii.gz', join=False), [c + '.nii.gz' for c in CASES])
            for c in CASES:
                # a alone predicts background, the mean of both (0.65) is foreground
                seg = SimpleITKIO().read_seg(join(out, c + '.nii.gz'))[0]
                np.testing.assert_array_equal(seg, np.ones((1, *SHAPE)))

    def test_folder_without_npz_is_refused(self):
        for in_a, in_b, missing in (('', '', 'a'), ('.npz', '', 'b'), ('.b2nd', '.b2nd', 'a')):
            with self.subTest(a=in_a, b=in_b), TemporaryDirectory() as tmp:
                a, b, out = (join(tmp, i) for i in ('a', 'b', 'out'))
                _write_prediction(a, 0.4, in_a)
                _write_prediction(b, 0.9, in_b)
                with self.assertRaises(RuntimeError) as e:
                    ensemble_folders([a, b], out, num_processes=1)
                self.assertIn(f'No .npz files found in folder {join(tmp, missing)}.', str(e.exception))
                self.assertIn('--save_probabilities', str(e.exception))
                self.assertFalse(isdir(out))


if __name__ == '__main__':
    unittest.main()
