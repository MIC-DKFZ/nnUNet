"""All prediction commands take the default of -npp and -nps from nnUNet_npp and nnUNet_nps."""
import argparse
import contextlib
import io
import os
import unittest
from unittest import mock

from nnunetv2.hub.cli import main as hub_main
from nnunetv2.inference.predict_from_raw_data import predict_entry_point, predict_entry_point_modelfolder
from nnunetv2.inference.predict_streaming import predict_entry_point_streaming

IO = ['-i', 'in', '-o', 'out']
COMMANDS = {
    'nnUNetv2_predict': (predict_entry_point, [*IO, '-d', '1', '-c', '2d']),
    'nnUNetv2_predict_from_modelfolder': (predict_entry_point_modelfolder, [*IO, '-m', 'model']),
    'nnUNetv2_predict_streaming': (predict_entry_point_streaming, [*IO, '-d', '1', '-c', '2d']),
    'nnUNetv2_hub predict': (hub_main, ['predict', 'model', *IO]),
}


class _Parsed(Exception):
    pass


def _num_processes(command: str, env: dict, extra_args=()):
    """(npp, nps) as parsed by the command, which is stopped right after that."""
    entry_point, args = COMMANDS[command]
    parse_args = argparse.ArgumentParser.parse_args

    def parse_and_stop(self, *a, **k):
        raise _Parsed(parse_args(self, *a, **k))

    clean_env = {k: v for k, v in os.environ.items() if k not in ('nnUNet_npp', 'nnUNet_nps')}
    with mock.patch.dict(os.environ, {**clean_env, **env}, clear=True), \
            mock.patch('sys.argv', [command, *args, *extra_args]), \
            mock.patch.object(argparse.ArgumentParser, 'parse_args', parse_and_stop), \
            contextlib.redirect_stdout(io.StringIO()):
        try:
            entry_point()
        except _Parsed as e:
            return e.args[0].npp, e.args[0].nps
    raise AssertionError(f'{command} did not parse its arguments')


class TestNumProcessesDefaults(unittest.TestCase):
    def test_defaults(self):
        for command in COMMANDS:
            with self.subTest(command=command):
                self.assertEqual(_num_processes(command, {}), (3, 3))
                self.assertEqual(_num_processes(command, {'nnUNet_npp': '1', 'nnUNet_nps': '0'}), (1, 0))
                self.assertEqual(_num_processes(command, {'nnUNet_npp': 'many', 'nnUNet_nps': ''}), (3, 3))

    def test_arguments_take_precedence(self):
        for command in COMMANDS:
            with self.subTest(command=command):
                self.assertEqual(_num_processes(command, {'nnUNet_npp': '1', 'nnUNet_nps': '1'}, ['-npp', '2']), (2, 1))


if __name__ == '__main__':
    unittest.main()
