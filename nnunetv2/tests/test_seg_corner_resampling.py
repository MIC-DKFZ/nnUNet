import unittest
from unittest import mock

import numpy as np
import torch
from scipy.ndimage import zoom
from torch.nn import functional as F

from nnunetv2.preprocessing.resampling import resample_torch as rt
from nnunetv2.preprocessing.resampling import seg_corner_resampling as scr


def _label_map(rng, shape, n_labels, thin=0.01):
    """smooth random regions (argmax of upsampled noise) plus scattered single voxels, label ranks 0..n_labels-1"""
    coarse = rng.random((n_labels, *[max(2, s // 3) for s in shape]))
    fields = np.stack([zoom(f, [s / t for s, t in zip(shape, f.shape)], order=1) for f in coarse])
    lab = fields.argmax(0)
    speckle = rng.random(shape) < thin
    lab[speckle] = rng.integers(0, n_labels, int(speckle.sum()))
    return lab


def _reference(data, new_shape, tiebreak):
    """the running argmax; over all channels at once, which is what the corner path matches with several channels"""
    u = rt.unique_labels(data)
    result_dtype = torch.int8 if max(u) < 127 else torch.int16
    mode = 'trilinear' if data.ndim == 4 else 'bilinear'
    ref = rt._resample_seg_running_argmax(data, new_shape, mode, tiebreak, u, result_dtype, torch.device('cpu'),
                                          restrict_channels=False)
    return ref, u, result_dtype, mode


class TestSegCornerResamplingMatchesRunningArgmax(unittest.TestCase):
    """
    The corner path must return exactly what the per-label running argmax returns, voxel for voxel and in the same
    dtype, for every tie-break: it replaces it in preprocessing from MIN_LABELS labels on.
    """

    def _check(self, data, new_shape, msg=''):
        for tiebreak in ('nearest', 'lowest', 'highest'):
            ref, u, result_dtype, mode = _reference(data, new_shape, tiebreak)
            # small random maps have far more boundary than real ones: keep them on the corner path
            with mock.patch.object(scr, 'MAX_BOUNDARY_BYTES_PER_VOXEL', float('inf')):
                out = scr.resample_seg_corners(data, new_shape, mode, tiebreak, u, result_dtype,
                                               rt.SEG_SCALE_FACTOR)
            self.assertEqual(out.dtype, ref.dtype)
            self.assertTrue(torch.equal(out, ref),
                            f'{msg} {tuple(data.shape)} -> {new_shape} {tiebreak}: '
                            f'{int((out != ref).sum())} of {ref.numel()} voxels differ')

    def test_random_configurations(self):
        rng = np.random.default_rng(0)
        for it in range(40):
            nd = int(rng.choice([2, 3]))
            c = int(rng.choice([1, 1, 3]))
            shape = tuple(int(i) for i in rng.integers(5, 30, nd))
            kind = ['any', 'integer_up', 'integer_down', 'one_axis_unchanged'][it % 4]
            if kind == 'any':
                new_shape = [int(i) for i in rng.integers(4, 45, nd)]
            elif kind == 'integer_up':  # exact ties on every boundary voxel
                new_shape = [s * int(rng.integers(1, 4)) for s in shape]
            elif kind == 'integer_down':  # 3x down puts every source coordinate on an integer
                shape = tuple(s - s % 3 + 3 for s in shape)
                new_shape = [s // int(rng.choice([1, 3])) for s in shape]
            else:
                new_shape = [shape[0]] + [int(i) for i in rng.integers(4, 45, nd - 1)]
            n_labels = int(rng.choice([8, 12, 30]))
            values = np.sort(rng.choice(np.arange(-3, 200), n_labels, replace=False)) if it % 3 == 0 \
                else np.arange(n_labels)
            dtype = np.float32 if values.min() < 0 or it % 2 else (np.int16 if it % 4 == 0 else np.uint8)
            data = torch.from_numpy(np.stack([values[_label_map(rng, shape, n_labels)] for _ in range(c)])
                                    .astype(dtype))
            self._check(data, new_shape, kind)

    def test_label_values_beyond_int8(self):
        rng = np.random.default_rng(1)
        values = np.array([0, 3, 5, 100, 126, 127, 300, 1000, 20000])
        data = torch.from_numpy(values[_label_map(rng, (12, 14, 9), len(values))][None].astype(np.float32))
        self._check(data, [17, 9, 13])

    def test_non_contiguous_input(self):
        rng = np.random.default_rng(2)
        vol = torch.from_numpy(_label_map(rng, (11, 13, 7), 10).astype(np.float32))
        data = vol.permute(2, 0, 1)[None]
        self.assertFalse(data.is_contiguous())
        self._check(data, [10, 19, 8])
        # what separate z hands over: a rearranged view with the z slices in the channel dim
        self._check(vol.permute(2, 0, 1), [19, 8])

    def test_labels_that_all_touch_need_many_colours(self):
        """salt and pepper: most labels meet most others, so the colouring cannot save much, but must stay exact"""
        rng = np.random.default_rng(3)
        data = torch.from_numpy(rng.integers(0, 12, (1, 10, 11, 9)).astype(np.float32))
        with mock.patch.object(scr, 'MAX_BOUNDARY_BYTES_PER_VOXEL', float('inf')), \
                mock.patch.object(rt, '_resample_seg_running_argmax', wraps=rt._resample_seg_running_argmax) as ref:
            out = scr.resample_seg_corners(data, [15, 7, 13], 'trilinear', 'nearest', rt.unique_labels(data),
                                           torch.int8, rt.SEG_SCALE_FACTOR)
            self.assertFalse(ref.called)
        self.assertTrue(torch.equal(out, _reference(data, [15, 7, 13], 'nearest')[0]))
        self._check(data, [15, 7, 13])

    def test_noise_like_maps_fall_back_to_the_reference(self):
        """too many boundary voxels for the per-corner bookkeeping: the running argmax does it"""
        rng = np.random.default_rng(7)
        data = torch.from_numpy(rng.integers(0, 12, (1, 10, 11, 9)).astype(np.float32))
        with mock.patch.object(rt, '_resample_seg_running_argmax', wraps=rt._resample_seg_running_argmax) as ref:
            out = scr.resample_seg_corners(data, [15, 7, 13], 'trilinear', 'lowest', rt.unique_labels(data),
                                           torch.int8, rt.SEG_SCALE_FACTOR)
            self.assertTrue(ref.called)
        self.assertTrue(torch.equal(out, _reference(data, [15, 7, 13], 'lowest')[0]))

    def test_nearest_neighbour_at_an_exact_half(self):
        """
        2 -> 55 puts output 27 exactly between the two inputs; torch's nearest-exact kernel picks a different side for
        a (6, 2) input than for a (1, 2) one, so the nearest neighbour must come from the reference's own call
        """
        data = torch.tensor([[[-116, -111], [-111, -95], [-95, -94], [-94, -76], [-76, -68], [-68, -67]]],
                            dtype=torch.int8)
        self._check(data, [74, 55])

    def test_coordinates_near_integers_get_three_candidates(self):
        # 3x downsampling puts every source coordinate exactly on an integer, where torch's float32 rounding may
        # land on either side of it
        t = scr._axis_candidates(30, 10)
        self.assertEqual(t.shape, (10, 3))
        self.assertTrue(torch.equal(scr._axis_candidates(30, 30), torch.arange(30)[:, None]))
        self.assertEqual(scr._axis_candidates(20, 31).shape[1], 2)


class TestCornerCandidatesCoverWhatTorchReads(unittest.TestCase):
    def test_torch_reads_only_the_candidates(self):
        """
        F.interpolate of a one-hot input along one axis is non-zero only at output indices that read that input
        index, which must be among their candidates.
        """
        # 2 -> 50, 3 -> 141, 5 -> 155: an output whose coordinate is n_in - 1 in float64 and just below it in float32
        for n_in, n_out in ((7, 3), (30, 10), (13, 29), (20, 31), (64, 100), (365, 608), (512, 295), (2, 50),
                            (3, 141), (5, 155)):
            t = scr._axis_candidates(n_in, n_out)
            eye = torch.eye(n_in, dtype=torch.float32)[None]  # (1, n_in channels, n_in)
            w = F.interpolate(eye, size=n_out, mode='linear', align_corners=False)[0]  # (source, output)
            for o in range(n_out):
                read = set(torch.nonzero(w[:, o]).flatten().tolist())
                self.assertTrue(read <= set(t[o].tolist()), f'{n_in}->{n_out} output {o}: {read} vs {t[o]}')


class TestSegCornerResamplingDispatch(unittest.TestCase):
    def test_supported(self):
        many = torch.arange(10, dtype=torch.float32)
        data = torch.zeros((1, 5, 5, 5))
        self.assertTrue(scr.supported(data, many, (6, 6, 6)))
        self.assertFalse(scr.supported(data, many[:scr.MIN_LABELS - 1], (6, 6, 6)))
        self.assertFalse(scr.supported(data, many + 0.5, (6, 6, 6)))
        self.assertFalse(scr.supported(data, many + 40000, (6, 6, 6)))
        self.assertFalse(scr.supported(data, many, (6, 6, scr.MAX_EXTENT + 1)))
        self.assertFalse(scr.supported(data.bool(), many, (6, 6, 6)))
        self.assertTrue(scr.supported(torch.zeros((3, 5, 5, 5)), many, (6, 6, 6)))
        # labels must fit the result dtype the caller derives from the largest label
        self.assertFalse(scr.supported(data, torch.cat((torch.tensor([-200.]), many)), (6, 6, 6)))
        self.assertTrue(scr.supported(data, torch.cat((torch.tensor([-200.]), many, torch.tensor([300.]))), (6, 6, 6)))

    def test_resample_torch_simple_takes_the_corner_path_from_min_labels_on(self):
        rng = np.random.default_rng(5)
        for n_labels in (scr.MIN_LABELS - 1, scr.MIN_LABELS, 20):
            data = _label_map(rng, (10, 12, 9), n_labels).astype(np.float32)[None]
            with mock.patch.object(rt, 'resample_seg_corners', wraps=rt.resample_seg_corners) as spy:
                out = rt.resample_torch_simple(data.copy(), [14, 7, 12], is_seg=True)
            used = len(np.unique(data)) >= scr.MIN_LABELS
            self.assertEqual(spy.called, used, f'{n_labels} labels')
            ref, *_ = _reference(torch.from_numpy(data), [14, 7, 12], 'nearest')
            self.assertTrue(np.array_equal(out, ref.numpy()))

    def test_separate_z_matches_the_running_argmax_over_all_slices(self):
        """the in-plane step of separate z has the z slices as channels and takes the corner path"""
        rng = np.random.default_rng(6)
        data = _label_map(rng, (14, 16, 5), 15).astype(np.float32)[None]
        args = ([20, 9, 11], [1., 1., 3.], [0.7, 1.8, 1.4])
        kw = dict(is_seg=True, force_separate_z=True)
        with mock.patch.object(rt, 'resample_seg_corners', wraps=rt.resample_seg_corners) as spy:
            out = rt.resample_torch_fornnunet(data.copy(), *args, **kw)
        self.assertTrue(spy.called)
        original = rt._resample_seg_running_argmax
        with mock.patch.object(scr, 'MIN_LABELS', 10 ** 9), mock.patch.object(
                rt, '_resample_seg_running_argmax', lambda *a, **k: original(*a, **k, restrict_channels=False)):
            ref = rt.resample_torch_fornnunet(data.copy(), *args, **kw)
        self.assertTrue(np.array_equal(out, ref))
        self.assertEqual(out.dtype, ref.dtype)


if __name__ == '__main__':
    unittest.main()
