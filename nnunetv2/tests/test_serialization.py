"""
nnU-Net writes no pickles and reads the pickles of older versions only restricted (nnunetv2/utilities/serialization.py).
"""
import codecs
import contextlib
import json
import os
import pickle
import re
import subprocess
import sys
import unittest
import zipfile
from collections import OrderedDict
from unittest import mock

import numpy as np
import torch

import nnunetv2
from batchgenerators.utilities.file_and_folder_operations import save_json, write_pickle

from nnunetv2.postprocessing.remove_connected_components import apply_postprocessing, load_postprocessing, \
    remove_all_but_largest_component_from_segmentation
from nnunetv2.preprocessing.sampling_locations.extract_sampling_locations import extract_case
from nnunetv2.tests.test_blosc2_save_case import _case, _save_case
from nnunetv2.tests.test_checkpoints import _TmpDirTestCase, _training_checkpoint
from nnunetv2.tests.test_predictor_reuse import ARCHITECTURE
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class, nnUNetDatasetBlosc2
from nnunetv2.utilities import serialization
from nnunetv2.utilities.checkpoints import assert_checkpoints_equal, load_checkpoint_file
from nnunetv2.utilities.get_network_from_plans import PLUGIN_ENTRY_POINT_GROUP, TRUSTED_PACKAGES_ENV_VAR, \
    get_network_from_plans, locate_module_class, trusted_packages
from nnunetv2.utilities.serialization import PROPERTIES_SUFFIX, UNSAFE_PICKLE_ENV_VAR, UntrustedPickleError, \
    load_pickle_restricted, load_properties, save_properties, torch_load_restricted


def _properties():
    """What readers and preprocessing put into the case properties, types included."""
    return {
        'sitk_stuff': {'spacing': (0.86328125, 0.86328125, 2.5), 'origin': (-220.568359375, 21.568359375, -1155.5),
                       'direction': (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)},
        'nibabel_stuff': {'original_affine': np.random.default_rng(0).normal(size=(4, 4)),
                          'reoriented_affine': np.eye(4, dtype=np.float32) / 3},
        'spacing': [np.float64(2.5), np.float64(0.86328125), np.float64(0.86328125)],
        'shape_before_cropping': (365, 512, 512),
        'bbox_used_for_cropping': [[0, 365], [3, 495], [0, 512]],
        'shape_after_cropping_and_before_resampling': (365, 492, 512),
        'present_labels': [-1, 0, 1, 2],
        # what older preprocessing stored for foreground sampling: per label and per region (tuple keys, numpy ints)
        'class_locations': {1: np.array([[0, 1, 2, 3], [0, 4, 5, 6]], dtype=np.int64),
                            (np.int64(1), np.int64(2)): np.zeros((0, 4), dtype=np.int64)},
        'class_probabilities': OrderedDict([(1, 0.5), (2, np.float32(0.25))]),
        'scalar_array': np.array(3.5),
        'flags': np.array([True, False]),
        'nothing': None,
        '$type': 'a key that looks like our tag',
    }


class _Payload:
    """Unpickling this runs os.system, as a malicious file would."""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return os.system, (f'touch {self.marker}',)


class TestProperties(_TmpDirTestCase):
    def test_round_trip_keeps_types(self):
        props = _properties()
        save_properties(props, self.path('case'))
        self.assertEqual(os.listdir(self.tmp), ['case_properties.json'])
        assert_checkpoints_equal(props, load_properties(self.path('case')))
        with open(self.path('case' + PROPERTIES_SUFFIX)) as f:
            text = f.read()
        self.assertNotIn(' ', text.replace('a key that looks like our tag', ''))  # compact
        json.loads(text)  # plain JSON, readable by anything

    def test_unsupported_entries_are_named_and_nothing_is_written(self):
        with self.assertRaises(ValueError) as cm:
            save_properties({'spacing': [1, 1, 1], 'reader': {'image': object()},
                             'strings': np.array(['a', 'b'])}, self.path('case'))
        self.assertIn('reader/image: builtins.object', str(cm.exception))
        self.assertIn('strings: numpy array of <U1', str(cm.exception))
        self.assertEqual(os.listdir(self.tmp), [])

    def test_legacy_pkl_is_read_in_every_pickle_protocol(self):
        props = _properties()
        for protocol in range(3, pickle.HIGHEST_PROTOCOL + 1):
            with open(self.path('case.pkl'), 'wb') as f:
                pickle.dump(props, f, protocol=protocol)
            assert_checkpoints_equal(props, load_properties(self.path('case')))

    def test_writing_replaces_legacy_pkl(self):
        write_pickle({'from': 'pkl'}, self.path('case.pkl'))
        save_properties({'from': 'json'}, self.path('case'))
        self.assertEqual(os.listdir(self.tmp), ['case_properties.json'])
        self.assertEqual(load_properties(self.path('case')), {'from': 'json'})

    def test_newer_file_wins_when_an_older_version_wrote_into_the_folder(self):
        save_properties({'from': 'json'}, self.path('case'))
        write_pickle({'from': 'pkl'}, self.path('case.pkl'))  # an older nnU-Net version, later
        for newer, expected in (('case.pkl', 'pkl'), ('case' + PROPERTIES_SUFFIX, 'json')):
            os.utime(self.path(newer), (2e9, 2e9))
            self.assertEqual(load_properties(self.path('case')), {'from': expected})

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            load_properties(self.path('case'))

    def test_malicious_legacy_pkl_is_refused(self):
        marker = self.path('pwned')
        write_pickle({'spacing': [1, 1, 1], 'x': _Payload(marker)}, self.path('case.pkl'))
        with self.assertRaises(UntrustedPickleError) as cm:
            load_properties(self.path('case'))
        self.assertIn('system', str(cm.exception))
        self.assertIn(UNSAFE_PICKLE_ENV_VAR, str(cm.exception))
        self.assertFalse(os.path.exists(marker))
        # the user can allow it for files they trust
        with mock.patch.dict(os.environ, {UNSAFE_PICKLE_ENV_VAR: '1'}):
            load_properties(self.path('case'))
        self.assertTrue(os.path.exists(marker))

    def test_extra_globals(self):
        f = self.path('x.pkl')
        write_pickle([remove_all_but_largest_component_from_segmentation], f)
        with self.assertRaises(UntrustedPickleError):
            load_pickle_restricted(f)
        module = remove_all_but_largest_component_from_segmentation.__module__
        extra = [(module, 'remove_all_but_largest_component_from_segmentation')]
        self.assertEqual(load_pickle_restricted(f, extra), [remove_all_but_largest_component_from_segmentation])


class TestLegacyPreprocessedData(_TmpDirTestCase):
    """A configuration folder preprocessed by an older nnU-Net: <case>.pkl instead of <case>_properties.json."""

    def test_pkl_only_folder(self):
        data, seg = _case()
        # present_labels leaves out label 2 although the segmentation has it: extract_case must take it from the pkl
        props = {'spacing': [1.0, 1.0, 1.0], 'present_labels': [-1, 0, 1, 3], 'shape_before_cropping': (20, 24, 28)}
        _save_case(data, seg, self.tmp)
        os.remove(self.path('c' + PROPERTIES_SUFFIX))
        write_pickle(props, self.path('c.pkl'))
        self.assertIs(infer_dataset_class(self.tmp), nnUNetDatasetBlosc2)
        self.assertEqual(nnUNetDatasetBlosc2(self.tmp).get_properties('c'), props)
        _, locations = extract_case(self.path('c_seg.b2nd'), self.path('c'), [1, 2, 3])
        self.assertEqual(sorted(locations.keys()), [1, 3])


def _swap_numpy_core(src: str, dst: str):
    """Copies a .pth, renaming numpy._core <-> numpy.core in it: what the checkpoint of the other numpy major has."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, 'w') as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith('data.pkl'):  # protocol 2: module names are plain text
                for a, b in ((b'numpy._core.', b'numpy.core.'), (b'numpy.core.', b'numpy._core.')):
                    if a in data:
                        data = data.replace(a, b)
                        break
            zout.writestr(item, data)


class _Codec:
    """Unpickling this calls _codecs.encode with another codec than the latin1 of pickle protocol 2."""

    def __reduce__(self):
        return codecs.encode, ('abc', 'rot13')


class TestLegacyCheckpoints(_TmpDirTestCase):
    """
    .pth checkpoints of older nnU-Net versions. torch < 2.6 loads them with nnU-Net's own restricted unpickler, newer
    torch with its weights_only unpickler. The tests run with every loader the torch version has (the own one always).
    """

    def loaders(self):
        return [False, True] if serialization.TORCH_WEIGHTS_ONLY_IS_SAFE else [False]

    @contextlib.contextmanager
    def loader(self, torch_weights_only: bool, **subtest_params):
        with self.subTest(torch_weights_only=torch_weights_only, **subtest_params), \
                mock.patch.object(serialization, 'TORCH_WEIGHTS_ONLY_IS_SAFE', torch_weights_only):
            yield

    def test_legacy_checkpoint_is_loaded_exactly(self):
        current, other_numpy = self.path('checkpoint_final.pth'), self.path('other_numpy.pth')
        torch.save(dict(_training_checkpoint(), tensors={
            'half': torch.rand(3).half(), 'bfloat16': torch.rand(3).bfloat16(), 'long': torch.arange(4),
            'bool': torch.tensor([True, False]), 'parameter': torch.nn.Parameter(torch.rand(2)),
            'dtype': torch.float16, 'size': torch.Size([2, 3])}), current)
        _swap_numpy_core(current, other_numpy)
        reference = torch.load(current, weights_only=False)
        for torch_weights_only in self.loaders():
            for f in (current, other_numpy):
                for kwargs in ({}, {'map_location': 'cpu'}, {'map_location': 'cpu', 'mmap': True}):
                    with self.loader(torch_weights_only, file=os.path.basename(f), **kwargs):
                        loaded = torch_load_restricted(f, **kwargs)
                        assert_checkpoints_equal(reference, loaded)
                        self.assertIs(type(loaded['_best_ema']), np.float64)
                        self.assertIs(type(loaded['logging']['train_losses'][0]), np.float32)
                        self.assertIsInstance(loaded['tensors']['parameter'], torch.nn.Parameter)

    def test_safe_globals_in_a_fresh_interpreter(self):
        """
        With numpy 1.25 and 1.26, numpy._core.multiarray is loaded only once a checkpoint written with numpy 2 has been
        read, which the other tests here do. A fresh interpreter is what nnUNetv2_predict starts with.
        """
        child = 'from nnunetv2.utilities.serialization import _torch_safe_globals; _torch_safe_globals()'
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(
            [os.path.dirname(os.path.dirname(nnunetv2.__file__))] + env.get('PYTHONPATH', '').split(os.pathsep))
        out = subprocess.run([sys.executable, '-c', child], capture_output=True, text=True, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_shared_storage_stays_shared(self):
        base = torch.arange(10.)
        torch.save({'base': base, 'view': base[2:5]}, self.path('a.pth'))
        for torch_weights_only in self.loaders():
            with self.loader(torch_weights_only):
                loaded = torch_load_restricted(self.path('a.pth'))
                loaded['view'][0] = -1
                self.assertEqual(loaded['base'][2].item(), -1)

    def test_payload_is_refused(self):
        f, marker = self.path('checkpoint_final.pth'), self.path('pwned')
        torch.save({'network_weights': torch.nn.Conv3d(1, 2, 3).state_dict(), 'current_epoch': 3,
                    'init_args': {'x': _Payload(marker)}}, f)
        for torch_weights_only in self.loaders():
            with self.loader(torch_weights_only), self.assertRaises(UntrustedPickleError) as cm:
                load_checkpoint_file(f)
            for expected in ('system', f, UNSAFE_PICKLE_ENV_VAR):
                self.assertIn(expected, str(cm.exception))
            self.assertFalse(os.path.exists(marker))

    def test_whole_model_is_refused_unless_allowed(self):
        # torch.save(model) pickles the module classes: these could be anything
        torch.save(torch.nn.Conv3d(1, 2, 3), self.path('model.pth'))
        for torch_weights_only in self.loaders():
            with self.loader(torch_weights_only):
                with self.assertRaises(UntrustedPickleError) as cm:
                    torch_load_restricted(self.path('model.pth'))
                self.assertIn('Conv3d', str(cm.exception))
                with mock.patch.dict(os.environ, {UNSAFE_PICKLE_ENV_VAR: '1'}):
                    self.assertIsInstance(torch_load_restricted(self.path('model.pth')), torch.nn.Conv3d)

    def test_numpy_arrays_are_refused_with_every_torch_version(self):
        # torch's weights_only unpickler does not rebuild them, so nnU-Net's own does not either
        torch.save({'array': np.arange(3)}, self.path('a.pth'))
        for torch_weights_only in self.loaders():
            with self.loader(torch_weights_only), self.assertRaises(UntrustedPickleError) as cm:
                torch_load_restricted(self.path('a.pth'))
            self.assertIn('_reconstruct', str(cm.exception))

    def test_torchscript_is_refused(self):
        # torch.load hands TorchScript archives to torch.jit.load, which runs the code in them (torch < 2.6 even with
        # weights_only=True, torch >= 2.6 raises a RuntimeError). It recognizes them by the file constants.pkl. torch 2.16
        # can no longer write such archives, so we add that file to a normal checkpoint.
        torch.save({'w': torch.ones(2)}, self.path('scripted.pth'))
        with zipfile.ZipFile(self.path('scripted.pth'), 'a') as f:
            f.writestr(f.namelist()[0].split('/')[0] + '/constants.pkl', b'')
        for torch_weights_only in self.loaders():
            with self.loader(torch_weights_only), mock.patch.object(torch.jit, 'load', create=True) as jit_load:
                with self.assertRaises(RuntimeError if torch_weights_only else UntrustedPickleError) as cm:
                    torch_load_restricted(self.path('scripted.pth'))
                self.assertIn('TorchScript', str(cm.exception))
                jit_load.assert_not_called()

    def test_own_unpickler_allows_only_latin1(self):
        torch.save({'x': _Codec()}, self.path('a.pth'))
        with self.loader(False), self.assertRaises(UntrustedPickleError) as cm:
            torch_load_restricted(self.path('a.pth'))
        self.assertIn('rot13', str(cm.exception))

    def test_own_unpickler_refuses_the_pre_zip_format(self):
        torch.save({'w': torch.ones(2)}, self.path('old_format.pth'), _use_new_zipfile_serialization=False)
        with self.loader(False), self.assertRaises(UntrustedPickleError) as cm:
            torch_load_restricted(self.path('old_format.pth'))
        self.assertIn('not a zip file', str(cm.exception))


class TestPostprocessing(_TmpDirTestCase):
    # postprocessing.json as determine_postprocessing writes it (unchanged since 2022)
    PP_JSON = {'input_folder': {}, 'postprocessed': {},
               'postprocessing_fns': ['remove_all_but_largest_component_from_segmentation'] * 3,
               'postprocessing_kwargs': [{'labels_or_regions': [1, 2, 3]}, {'labels_or_regions': [1, 2]},
                                         {'labels_or_regions': 3}]}

    def test_json(self):
        save_json(self.PP_JSON, self.path('postprocessing.json'))
        fns, kwargs = load_postprocessing(self.path('postprocessing.json'))
        self.assertEqual(fns, [remove_all_but_largest_component_from_segmentation] * 3)
        self.assertEqual(kwargs, [{'labels_or_regions': [1, 2, 3]}, {'labels_or_regions': [1, 2]},
                                  {'labels_or_regions': 3}])

    def test_region_as_list_gives_the_same_result(self):
        # regions (tuples) come back from JSON as lists. Both select the same voxels
        rng = np.random.default_rng(0)
        seg = (rng.random((20, 20, 20)) > 0.6).astype(np.uint8) * rng.integers(1, 4, (20, 20, 20)).astype(np.uint8)
        fn = remove_all_but_largest_component_from_segmentation
        np.testing.assert_array_equal(apply_postprocessing(seg, [fn], [{'labels_or_regions': (1, 2)}]),
                                      apply_postprocessing(seg, [fn], [{'labels_or_regions': [1, 2]}]))

    def test_unknown_function_is_refused(self):
        save_json(dict(self.PP_JSON, postprocessing_fns=['system']), self.path('postprocessing.json'))
        with self.assertRaises(ValueError):
            load_postprocessing(self.path('postprocessing.json'))

    def test_legacy_pkl(self):
        fn = remove_all_but_largest_component_from_segmentation
        pkl = self.path('postprocessing.pkl')
        write_pickle(([fn], [{'labels_or_regions': (np.int64(1), np.int64(2))}]), pkl)
        # alone: loaded restricted
        self.assertEqual(load_postprocessing(pkl), ([fn], [{'labels_or_regions': (1, 2)}]))
        # next to a postprocessing.json (older nnU-Net versions wrote both): the json is used
        save_json(self.PP_JSON, self.path('postprocessing.json'))
        self.assertEqual(len(load_postprocessing(pkl)[0]), 3)

    def test_malicious_pkl_is_refused(self):
        marker = self.path('pwned')
        write_pickle(([_Payload(marker)], [{}]), self.path('postprocessing.pkl'))
        with self.assertRaises(UntrustedPickleError):
            load_postprocessing(self.path('postprocessing.pkl'))
        self.assertFalse(os.path.exists(marker))


class TestNetworkFromPlans(_TmpDirTestCase):
    ARCH = ARCHITECTURE['arch_kwargs']
    IMPORTS = ARCHITECTURE['_kw_requires_import']
    NET = ARCHITECTURE['network_class_name']

    def test_regular_plans(self):
        net = get_network_from_plans(self.NET, self.ARCH, self.IMPORTS, 1, 2)
        self.assertIsInstance(net, torch.nn.Module)

    def test_callables_that_are_no_modules_are_refused(self):
        marker = self.path('pwned')
        arch = dict(self.ARCH, nonlin='os.system', nonlin_kwargs={'command': f'touch {marker}'})
        with self.assertRaises(ValueError):
            get_network_from_plans(self.NET, arch, self.IMPORTS, 1, 2)
        with self.assertRaises(ValueError):
            get_network_from_plans('subprocess.Popen', dict(self.ARCH), self.IMPORTS, 1, 2)
        self.assertFalse(os.path.exists(marker))

    def test_modules_are_not_imported_from_anywhere(self):
        # importing a module runs it ("this" prints the Zen of Python, a __main__ module runs a program)
        for name in ('this.Zen', 'torch.utils.bottleneck.__main__.X', 'nnunetv2.__main__.X'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                get_network_from_plans(name, dict(self.ARCH), self.IMPORTS, 1, 2)
        self.assertNotIn('this', sys.modules)


class TestTrustedPackages(_TmpDirTestCase):
    """Architectures from other packages: registered as nnU-Net plugins or listed in nnUNet_trusted_packages."""
    PACKAGE = 'nnunet_test_custom_architectures'
    NET = PACKAGE + '.nets.MyUNet'

    def setUp(self):
        super().setUp()
        os.makedirs(self.path(self.PACKAGE))
        open(self.path(os.path.join(self.PACKAGE, '__init__.py')), 'w').close()
        with open(self.path(os.path.join(self.PACKAGE, 'nets.py')), 'w') as f:
            f.write('import os\n'
                    'from dynamic_network_architectures.architectures.unet import PlainConvUNet\n'
                    'class MyUNet(PlainConvUNet):\n'
                    '    pass\n'
                    'def not_a_module(command):\n'
                    '    os.system(command)\n')
        sys.path.insert(0, self.tmp)

    def tearDown(self):
        sys.path.remove(self.tmp)
        self.forget_package()
        super().tearDown()

    def forget_package(self):
        for m in [m for m in sys.modules if m.split('.')[0] == self.PACKAGE]:
            del sys.modules[m]

    def register_plugin(self):
        # what pip install writes for [project.entry-points."nnunetv2.plugins"] in the package's pyproject.toml
        dist_info = self.path(self.PACKAGE + '-0.1.dist-info')
        os.makedirs(dist_info)
        with open(os.path.join(dist_info, 'METADATA'), 'w') as f:
            f.write(f'Metadata-Version: 2.1\nName: {self.PACKAGE}\nVersion: 0.1\n')
        with open(os.path.join(dist_info, 'entry_points.txt'), 'w') as f:
            f.write(f'[{PLUGIN_ENTRY_POINT_GROUP}]\nmine = {self.PACKAGE}\n')

    def build(self):
        return get_network_from_plans(self.NET, dict(TestNetworkFromPlans.ARCH), TestNetworkFromPlans.IMPORTS, 1, 2)

    def test_untrusted_package_is_not_imported_and_the_error_says_what_to_do(self):
        with self.assertRaises(ValueError) as cm:
            self.build()
        self.assertNotIn(self.PACKAGE, sys.modules)
        for hint in (PLUGIN_ENTRY_POINT_GROUP, f'{TRUSTED_PACKAGES_ENV_VAR}={self.PACKAGE}'):
            self.assertIn(hint, str(cm.exception))

    def test_registered_plugin(self):
        self.register_plugin()
        self.assertIn(self.PACKAGE, trusted_packages())
        self.assertEqual(type(self.build()).__name__, 'MyUNet')

    def test_env_var(self):
        with mock.patch.dict(os.environ, {TRUSTED_PACKAGES_ENV_VAR: f'some_other_package, {self.PACKAGE}'}):
            self.assertEqual(type(self.build()).__name__, 'MyUNet')

    def test_trust_covers_what_is_below_the_named_module_only(self):
        for trusted, allowed in ((f'{self.PACKAGE}.nets', True), (f'{self.PACKAGE}.other', False),
                                 (f'{self.PACKAGE}.ne', False), (self.PACKAGE[:-1], False)):
            with self.subTest(trusted=trusted), mock.patch.dict(os.environ, {TRUSTED_PACKAGES_ENV_VAR: trusted}):
                if allowed:
                    self.assertEqual(locate_module_class(self.NET).__name__, 'MyUNet')
                    self.forget_package()  # an imported package would be allowed for that reason
                else:
                    with self.assertRaises(ValueError):
                        locate_module_class(self.NET)

    def test_trusted_packages_still_only_give_modules(self):
        self.register_plugin()
        marker = self.path('pwned')
        for name in (f'{self.PACKAGE}.nets.not_a_module', f'{self.PACKAGE}.nets.os.system'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                get_network_from_plans(name, {'command': f'touch {marker}'}, (), 1, 2)
        self.assertFalse(os.path.exists(marker))
        with self.assertRaises(ValueError):
            locate_module_class(f'{self.PACKAGE}.__main__.X')


class TestNoPickleInNnUNet(unittest.TestCase):
    """nnU-Net writes no pickles and reads them only through serialization.py."""

    FORBIDDEN = re.compile(r'pickle\.(load|loads|dump|dumps|Unpickler)\b|\b(load|save|write)_pickle\(|'
                           r'torch\.(load|save)\(|weights_only\s*=\s*False|allow_pickle\s*=\s*True')
    ALLOWED_FILES = {os.path.join('utilities', 'serialization.py')}

    def test_source(self):
        root = os.path.dirname(nnunetv2.__file__)
        offenders = []
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = os.path.relpath(dirpath, root)
            if rel_dir.split(os.sep)[0] == 'tests':
                continue
            for fn in filenames:
                if not fn.endswith('.py') or os.path.normpath(os.path.join(rel_dir, fn)) in self.ALLOWED_FILES:
                    continue
                with open(os.path.join(dirpath, fn)) as f:
                    for i, line in enumerate(f, 1):
                        if self.FORBIDDEN.search(line.split('#')[0]):
                            offenders.append(f'{os.path.join(rel_dir, fn)}:{i}: {line.strip()}')
        self.assertEqual(offenders, [], 'pickle use outside nnunetv2/utilities/serialization.py')


if __name__ == '__main__':
    unittest.main()
