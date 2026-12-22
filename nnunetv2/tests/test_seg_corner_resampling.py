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

    def test_long_axis(self):
        """beyond 4096 voxels the tolerance for corners that rounding can move grows with the extent"""
        rng = np.random.default_rng(14)
        lab = np.repeat(rng.integers(0, 10, 700), 9)[:6000]  # runs of 9 voxels, 10 labels
        data = torch.from_numpy(np.stack([lab, np.roll(lab, 4)]).astype(np.float32))[None]  # (1, 2, 6000)
        for n_out in (6001, 5000, 2000, 12001):
            self._check(data, [3, n_out])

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


class TestLegacyBranch(unittest.TestCase):
    """memefficient_seg_resampling=False: the corner path reproduces the score-stack branch, also with channels"""

    def test_matches_the_score_stack_branch(self):
        rng = np.random.default_rng(9)
        for it in range(24):
            nd = int(rng.choice([2, 3]))
            c = int(rng.choice([1, 3, 5]))
            shape = tuple(int(i) for i in rng.integers(4, 24, nd))
            new_shape = [int(i) for i in rng.integers(3, 36, nd)] if it % 2 else [s * 2 for s in shape]
            vol = np.stack([_label_map(rng, shape, 12) for _ in range(c)]).astype(np.float32)
            data = torch.from_numpy(vol)
            if it % 3 == 0 and nd == 3 and c == 1:
                data = data[0].permute(2, 0, 1)[None]  # non-contiguous
                new_shape = [new_shape[2], new_shape[0], new_shape[1]]
            elif it % 3 == 0:
                data = torch.from_numpy(np.ascontiguousarray(np.moveaxis(vol, 0, -1))).movedim(-1, 0)
            mode = 'trilinear' if nd == 3 else 'bilinear'
            u = rt.unique_labels(data)
            for tb in ('nearest', 'lowest', 'highest'):
                ref = rt._resample_seg_score_stack(data, new_shape, mode, tb, u, torch.int8, torch.device('cpu'))
                with mock.patch.object(scr, 'MAX_BOUNDARY_BYTES_PER_VOXEL', float('inf')):
                    out = scr.resample_seg_corners(data, new_shape, mode, tb, u, torch.int8, rt.SEG_SCALE_FACTOR,
                                                   fallback=lambda: None, legacy=True)
                self.assertTrue(torch.equal(out, ref), f'{tuple(data.shape)} -> {new_shape} {tb}')

    def test_dispatch(self):
        rng = np.random.default_rng(10)
        data = _label_map(rng, (10, 12, 9), 12).astype(np.float32)[None]
        with mock.patch.object(rt, 'resample_seg_corners', wraps=rt.resample_seg_corners) as spy:
            out = rt.resample_torch_simple(data.copy(), [14, 7, 12], is_seg=True, memefficient_seg_resampling=False)
        self.assertTrue(spy.called)
        self.assertTrue(spy.call_args.kwargs['legacy'])
        ref = rt._resample_seg_score_stack(torch.from_numpy(data), [14, 7, 12], 'trilinear', 'nearest',
                                           rt.unique_labels(torch.from_numpy(data)), torch.int8, torch.device('cpu'))
        self.assertTrue(np.array_equal(out, ref.numpy()))


class TestResizeSegmentationCorners(unittest.TestCase):
    """
    The default (skimage) resampling: resize_segmentation_corners must return exactly what batchgenerators'
    resize_segmentation returns at order 1, which resample_data_or_seg uses for segmentations.
    """

    def _check(self, seg, new_shape, msg=''):
        from batchgenerators.augmentations.utils import resize_segmentation
        for tb in ('nearest', 'lowest', 'highest'):
            ref = resize_segmentation(seg, new_shape, 1, seg_tiebreak=tb)
            with mock.patch.object(scr, 'MAX_BOUNDARY_BYTES_PER_VOXEL_RESIZE', float('inf')):
                out = scr.resize_segmentation_corners(seg, new_shape, tb)
            self.assertEqual(out.dtype, ref.dtype)
            self.assertTrue(np.array_equal(out, ref), f'{msg} {seg.shape} -> {new_shape} {tb}: '
                                                      f'{int((out != ref).sum())} of {ref.size} voxels differ')

    def test_random_configurations(self):
        rng = np.random.default_rng(11)
        for it in range(40):
            nd = int(rng.choice([2, 3]))
            shape = tuple(int(i) for i in rng.integers(1, 26, nd))
            kind = it % 4
            if kind == 0:
                new_shape = [int(i) for i in rng.integers(1, 40, nd)]
            elif kind == 1:
                new_shape = [s * int(rng.integers(1, 4)) for s in shape]
            elif kind == 2:
                shape = tuple(s - s % 3 + 3 for s in shape)
                new_shape = [s // int(rng.choice([1, 3])) for s in shape]
            else:
                new_shape = [shape[0]] + [int(i) for i in rng.integers(1, 40, nd - 1)]
            if list(new_shape) == list(shape):
                continue
            n_labels = int(rng.choice([3, 8, 30]))
            values = np.sort(rng.choice(np.arange(-3, 300), n_labels, replace=False)) if it % 3 == 0 \
                else np.arange(n_labels)
            dtype = np.float32 if it % 2 else (np.float64 if values.min() < 0 else np.int16)
            self._check(values[_label_map(rng, shape, n_labels)].astype(dtype), new_shape, f'it {it}')

    def test_resample_data_or_seg_takes_it_and_stays_identical(self):
        from nnunetv2.preprocessing.resampling import default_resampling as dr
        rng = np.random.default_rng(12)
        data = _label_map(rng, (16, 18, 6), 12).astype(np.float32)[None]
        args = ([12, 25, 14], [1., 1., 3.], [1.3, 0.7, 1.3])
        for sepz in (False, True):
            kw = dict(is_seg=True, order=1, order_z=0, force_separate_z=sepz)
            with mock.patch.object(dr, 'resize_segmentation_corners', wraps=dr.resize_segmentation_corners) as spy:
                out = dr.resample_data_or_seg_to_shape(data.copy(), *args, **kw)
            self.assertTrue(spy.called)
            with mock.patch.object(scr, 'MIN_LABELS_RESIZE', 10 ** 9):
                ref = dr.resample_data_or_seg_to_shape(data.copy(), *args, **kw)
            self.assertEqual(out.dtype, ref.dtype)
            self.assertTrue(np.array_equal(out, ref), f'separate z {sepz}')

    def test_supported(self):
        seg = np.zeros((5, 5, 5), np.float32)
        self.assertTrue(scr.resize_segmentation_supported(seg, np.arange(3, dtype=np.float32), (6, 6, 6)))
        self.assertFalse(scr.resize_segmentation_supported(seg, np.arange(2, dtype=np.float32), (6, 6, 6)))
        self.assertFalse(scr.resize_segmentation_supported(seg, np.arange(5) + 0.5, (6, 6, 6)))
        self.assertFalse(scr.resize_segmentation_supported(seg, np.arange(5) + 40000., (6, 6, 6)))
        self.assertTrue(scr.resize_segmentation_supported(seg, np.arange(5.), (6, 6, 10000)))

    def test_boundary_chunks_and_many_labels(self):
        """the boundary voxels are processed in chunks, and ranks need int16 beyond 255 labels"""
        rng = np.random.default_rng(15)
        for n_labels, chunk in ((12, 50), (300, 1000)):
            seg = rng.integers(0, n_labels, (9, 10, 11)).astype(np.float32)
            with mock.patch.object(scr, '_BOUNDARY_CHUNK', chunk):
                self._check(seg, [14, 20, 7], f'{n_labels} labels')

    def test_thin_and_scattered_labels_stay_on_the_corner_path(self):
        """about 10 % boundary voxels, as in low resolution CT with 100 labels: must not fall back"""
        from batchgenerators.augmentations.utils import resize_segmentation
        rng = np.random.default_rng(16)
        seg = np.zeros((40, 40, 40), np.float32)
        for i in range(1, 30):
            a, b = rng.integers(0, 36, 2)
            seg[a:a + 2, b:b + 2] = i
        with mock.patch('batchgenerators.augmentations.utils.resize_segmentation', wraps=resize_segmentation) as bg:
            out = scr.resize_segmentation_corners(seg, [31, 31, 31], 'nearest')
            self.assertFalse(bg.called)
        self.assertTrue(np.array_equal(out, resize_segmentation(seg, [31, 31, 31], 1, seg_tiebreak='nearest')))

    def test_noise_like_maps_fall_back(self):
        from batchgenerators.augmentations.utils import resize_segmentation
        rng = np.random.default_rng(13)
        seg = rng.integers(0, 12, (10, 11, 9)).astype(np.float32)
        with mock.patch('batchgenerators.augmentations.utils.resize_segmentation', wraps=resize_segmentation) as bg:
            out = scr.resize_segmentation_corners(seg, [15, 7, 13], 'nearest')
            self.assertTrue(bg.called)
        self.assertTrue(np.array_equal(out, resize_segmentation(seg, [15, 7, 13], 1, seg_tiebreak='nearest')))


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


class TestCornerCandidatesOnLongAxes(unittest.TestCase):
    def test_torch_reads_only_the_candidates(self):
        """as TestCornerCandidatesCoverWhatTorchReads, for extents beyond 4096, probing blocks of input voxels"""
        for n_in, n_out in ((6000, 6001), (8192, 3001), (20000, 20003), (5000, 15000)):
            t = scr._axis_candidates(n_in, n_out)
            reads = [set() for _ in range(n_out)]
            for start in range(0, n_in, 512):
                idx = torch.arange(start, min(start + 512, n_in))
                eye = torch.zeros((1, len(idx), n_in))
                eye[0, torch.arange(len(idx)), idx] = 1
                w = F.interpolate(eye, size=n_out, mode='linear', align_corners=False)[0]  # (block, output)
                for j, o in torch.nonzero(w).tolist():
                    reads[o].add(int(idx[j]))
            for o in range(n_out):
                self.assertTrue(reads[o] <= set(t[o].tolist()), f'{n_in}->{n_out} output {o}: {reads[o]} vs {t[o]}')


class TestSegCornerResamplingDispatch(unittest.TestCase):
    def test_supported(self):
        many = torch.arange(10, dtype=torch.float32)
        data = torch.zeros((1, 5, 5, 5))
        self.assertTrue(scr.supported(data, many, (6, 6, 6)))
        self.assertFalse(scr.supported(data, many[:scr.MIN_LABELS - 1], (6, 6, 6)))
        self.assertFalse(scr.supported(data, many + 0.5, (6, 6, 6)))
        self.assertFalse(scr.supported(data, many + 40000, (6, 6, 6)))
        self.assertTrue(scr.supported(data, many, (6, 6, 10000)))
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
