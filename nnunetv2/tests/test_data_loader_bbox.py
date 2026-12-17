import unittest
from types import SimpleNamespace

import numpy as np

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.utilities.label_handling.label_handling import LabelManager


class _OneVoxelLocations:
    """Foreground locations of a single case whose only foreground voxel is self.voxel."""
    class_keys = [1]

    def __init__(self, annotated_classes_key):
        self.annotated_classes_key = annotated_classes_key
        self.voxel = None

    def eligible_classes(self, identifier):
        return [1]

    def count(self, identifier, class_key):
        return 1

    def sample(self, identifier, class_key):
        assert class_key in (1, self.annotated_classes_key)
        return self.voxel


class TestPatchPlacement(unittest.TestCase):
    """
    Random patches: the final patch lies inside the case, and a case smaller than the patch is centered in it.
    Foreground patches: centered on the foreground voxel, wherever it is. They reach past the border of the case on
    both sides.
    """
    final_patch_size = (16, 16, 16)
    # the initial patch is larger so that rotations do not pull in padding; the final patch is its center. Even
    # margins, so that the center is exact
    patch_size = (24, 20, 28)
    # larger than the patch, smaller, one voxel larger / exactly the patch, smaller by an odd number, a bit larger
    case_shapes = ((40, 10, 17), (16, 11, 20))

    def _loader(self, labels, patch_size=None, final_patch_size=None):
        lm = LabelManager(labels, None)
        locations = _OneVoxelLocations(lm.annotated_classes_key)
        data = SimpleNamespace(identifiers=['case'], foreground_locations=locations)
        dl = nnUNetDataLoader(data, 1, patch_size or self.patch_size, final_patch_size or self.final_patch_size, lm, 1.0)
        return dl, locations

    def _final_patch_starts(self, dl, case_shape, force_fg):
        bbox_lbs, bbox_ubs = dl.get_bbox('case', np.array(case_shape), force_fg)
        for d in range(len(case_shape)):
            self.assertEqual(bbox_ubs[d] - bbox_lbs[d], dl.patch_size[d])
        return [bbox_lbs[d] + (dl.patch_size[d] - dl.final_patch_size[d]) // 2 for d in range(len(case_shape))]

    @staticmethod
    def _random_range(s, f):
        """-> lowest and highest start of the final patch of a random patch along an axis of case size s"""
        if s >= f:
            return 0, s - f
        return -((f - s + 1) // 2), -((f - s) // 2)  # centered (one voxel either way if odd)

    def test_random_patches_stay_inside(self):
        np.random.seed(1)
        dl, _ = self._loader({'background': 0, 'a': 1})
        for case_shape in self.case_shapes:
            starts = np.array([self._final_patch_starts(dl, case_shape, False) for _ in range(2000)])
            for d in range(3):
                with self.subTest(case_size=case_shape[d]):
                    self.assertEqual((starts[:, d].min(), starts[:, d].max()),
                                     self._random_range(case_shape[d], self.final_patch_size[d]))

    def _check_centered(self, labels, force_fg):
        dl, locations = self._loader(labels)
        for case_shape in self.case_shapes:
            for d in range(3):
                # every position along the axis, including the first and the last voxel of the case
                for v in range(case_shape[d]):
                    voxel = [s // 2 for s in case_shape]
                    voxel[d] = v
                    locations.voxel = tuple(voxel)
                    with self.subTest(case_shape=case_shape, axis=d, voxel=v):
                        self.assertEqual(self._final_patch_starts(dl, case_shape, force_fg),
                                         [x - f // 2 for x, f in zip(voxel, self.final_patch_size)])

    def test_foreground_patches_are_centered(self):
        self._check_centered({'background': 0, 'a': 1}, force_fg=True)

    def test_annotated_voxels_with_ignore_label(self):
        # with an ignore label, patches that are not oversampled are centered on an annotated voxel instead
        self._check_centered({'background': 0, 'a': 1, 'ignore': 2}, force_fg=False)

    def test_2d(self):
        # 2D configurations run as pseudo 3D with a patch of 1 along the slice axis: a foreground patch is the slice of
        # the foreground voxel, a random patch any slice
        np.random.seed(2)
        dl, locations = self._loader({'background': 0, 'a': 1}, patch_size=(20, 28), final_patch_size=(16, 16))
        case_shape = (5, 10, 40)
        starts = np.array([self._final_patch_starts(dl, case_shape, False) for _ in range(2000)])
        for d, f in enumerate((1, 16, 16)):
            self.assertEqual((starts[:, d].min(), starts[:, d].max()), self._random_range(case_shape[d], f))
        for voxel in ((0, 0, 0), (4, 9, 39)):
            locations.voxel = voxel
            self.assertEqual(self._final_patch_starts(dl, case_shape, True), [voxel[0], voxel[1] - 8, voxel[2] - 8])


if __name__ == '__main__':
    unittest.main()
