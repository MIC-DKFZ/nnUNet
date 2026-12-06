import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as trainer_module
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import compile_available, is_optimized_module, set_default_inductor_cache_dir


class TestCompileHelpers(unittest.TestCase):
    def test_inductor_cache_dir(self):
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir
        base = {k: v for k, v in os.environ.items() if k not in ('TORCHINDUCTOR_CACHE_DIR', 'XDG_CACHE_HOME')}
        expected = os.path.join('/x', 'nnunetv2', 'torchinductor')
        # unset or inductor's own /tmp default -> persistent default; anything else is the user's choice and stays
        for preset, result in ((None, expected), (default_cache_dir(), expected), ('/my/cache', '/my/cache')):
            env = dict(base, XDG_CACHE_HOME='/x')
            if preset is not None:
                env['TORCHINDUCTOR_CACHE_DIR'] = preset
            with mock.patch.dict(os.environ, env, clear=True):
                set_default_inductor_cache_dir()
                self.assertEqual(os.environ['TORCHINDUCTOR_CACHE_DIR'], result, preset)

    def test_is_optimized_module(self):
        net = torch.nn.Linear(2, 2)
        self.assertFalse(is_optimized_module(net))
        self.assertTrue(is_optimized_module(torch.compile(net)))



def _trainer_do_i_compile(device: torch.device, env=None, stub=None):
    """nnUNetTrainer._do_i_compile on a stand-in trainer (it only reads self.device and logs), with nnUNet_compile
    set to env (None: unset). Returns (result, logged messages)."""
    if stub is None:
        stub = SimpleNamespace(device=device, print_to_log_file=mock.Mock(), _compile_unavailable_logged=False)
    with mock.patch.dict(os.environ, _environ_with_compile(env), clear=True):
        result = nnUNetTrainer._do_i_compile(stub)
    return result, [c.args[0] for c in stub.print_to_log_file.call_args_list]


def _environ_with_compile(env):
    environ = {k: v for k, v in os.environ.items() if k != 'nnUNet_compile'}
    if env is not None:
        environ['nnUNet_compile'] = env
    return environ


# None in sys.modules makes 'import triton' raise ImportError. On exit patch.dict restores all of sys.modules, dropping
# every module first imported inside the block, so everything the tests need is imported at module level above
def _no_triton():
    return mock.patch.dict(sys.modules, {'triton': None})


@unittest.skipIf(os.name == 'nt', 'the trainer never compiles on Windows')
class TestCompileWithoutTriton(unittest.TestCase):
    """#2115: without a working Triton, torch.compile on CUDA crashed on the first forward pass ('Cannot find a working
    triton installation'). The trainer and its final validation must then run without compile and say why."""

    def test_trainer_triton_missing_disables_compile(self):
        with _no_triton():
            for env in (None, 'true', '1', 't'):
                result, logged = _trainer_do_i_compile(torch.device('cuda:0'), env)
                self.assertFalse(result, env)
                self.assertEqual(len(logged), 1, env)
                self.assertIn('Triton is not installed', logged[0])

    def test_trainer_warns_once(self):
        # _do_i_compile is asked several times per run (network, loss, plot_network_architecture, ...)
        stub = SimpleNamespace(device=torch.device('cuda:0'), print_to_log_file=mock.Mock(),
                               _compile_unavailable_logged=False)
        with _no_triton():
            self.assertEqual([_trainer_do_i_compile(None, None, stub)[0] for _ in range(3)], [False] * 3)
        self.assertEqual(stub.print_to_log_file.call_count, 1)

    def test_trainer_explicitly_disabled_needs_no_triton(self):
        with _no_triton():
            for env in ('f', 'false', '0'):
                self.assertEqual(_trainer_do_i_compile(torch.device('cuda:0'), env), (False, []), env)

    def test_trainer_unchanged_where_available(self):
        with mock.patch.object(trainer_module, 'compile_available', return_value=(True, '')):
            self.assertEqual(_trainer_do_i_compile(torch.device('cuda:0')), (True, []))
            self.assertEqual(_trainer_do_i_compile(torch.device('cuda:0'), 'True'), (True, []))
            self.assertEqual(_trainer_do_i_compile(torch.device('cuda:0'), 'f'), (False, []))

    def test_final_validation_does_not_compile_without_triton(self):
        # perform_actual_validation hands the (uncompiled) network to manual_initialization, which compiled it whenever
        # nnUNet_compile was true: that moved the crash to the end of training
        predictor = nnUNetPredictor(device=torch.device('cpu'), allow_tqdm=False)
        predictor.device = torch.device('cuda:0')  # nothing runs through the network, so no GPU is needed
        network = torch.nn.Conv2d(1, 1, 1)
        plans_manager = SimpleNamespace(get_label_manager=lambda dataset_json: None)
        with _no_triton(), mock.patch.dict(os.environ, _environ_with_compile('t'), clear=True):
            predictor.manual_initialization(network, plans_manager, None, None, {}, 'nnUNetTrainer', None)
        self.assertIs(predictor.network, network)

    def test_compile_available(self):
        with _no_triton():
            self.assertEqual(compile_available(torch.device('cuda:0')), (False, 'Triton is not installed'))
        with mock.patch.dict(sys.modules, {'triton': ModuleType('triton')}), \
                mock.patch.object(torch.cuda, 'get_device_capability', return_value=(6, 1)):
            available, why = compile_available(torch.device('cuda:0'))
        self.assertFalse(available)
        self.assertIn('compute capability', why)


if __name__ == '__main__':
    unittest.main()
