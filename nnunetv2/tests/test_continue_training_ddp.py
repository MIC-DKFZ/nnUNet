"""
--c under DDP: all ranks have to continue from the same checkpoint, whatever each of them sees on (network) storage.

Two CPU processes with the gloo backend run all cases in one process group. They are joined with a timeout, so a
regression that leaves one rank waiting for the other fails instead of hanging the test suite.
"""
import multiprocessing
import os
import queue
import shutil
import tempfile
import time
import traceback
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from nnunetv2.run import run_training
from nnunetv2.utilities.checkpoints import save_checkpoint_file

TIMEOUT_S = 120
WORLD_SIZE = 2
LATEST, BEST = 'checkpoint_latest.safetensors', 'checkpoint_best.safetensors'
CASES = ('healthy', 'rank 1 cannot read checkpoint_best', 'rank 1 does not see any checkpoint',
         'only rank 1 sees a checkpoint', 'rank 0 cannot read checkpoint_best', 'ranks load different epochs')


def _continue(case: str, rank: int, folder: str) -> str:
    """What maybe_load_checkpoint(--c) does on this rank: 'epoch N', 'new training' or the error."""
    trainer = SimpleNamespace(output_folder=folder, current_epoch=None)

    def load_checkpoint(filename):
        trainer.current_epoch = original_epoch(filename) + (rank if case == 'ranks load different epochs' else 0)

    trainer.load_checkpoint = load_checkpoint
    original_epoch, original_find = run_training._stored_epoch, run_training.find_checkpoint_file

    def stored_epoch(filename):
        if filename.endswith(BEST) and case == f'rank {rank} cannot read checkpoint_best':
            raise OSError(116, 'Stale file handle')
        return original_epoch(filename)

    def find(filename):
        blind = {'rank 1 does not see any checkpoint': 1, 'only rank 1 sees a checkpoint': 0}.get(case)
        return None if rank == blind else original_find(filename)

    with mock.patch.object(run_training, '_stored_epoch', stored_epoch), \
            mock.patch.object(run_training, 'find_checkpoint_file', find), mock.patch('builtins.print'):
        try:
            run_training.maybe_load_checkpoint(trainer, continue_training=True, validation_only=False)
        except RuntimeError as e:
            return f'RuntimeError: {e}'
    return 'new training' if trainer.current_epoch is None else f'epoch {trainer.current_epoch}'


def _worker(rank: int, folder: str, results):
    import torch.distributed as dist
    try:
        # file:// rendezvous: no free port to find, so nothing another process on the machine can take
        dist.init_process_group('gloo', init_method=f'file://{folder}/init', rank=rank, world_size=WORLD_SIZE)
        for case in CASES:
            results.put((case, rank, _continue(case, rank, folder)))
        dist.destroy_process_group()
    except Exception:
        results.put((None, rank, traceback.format_exc()))


class TestContinueTrainingDDP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        for name, epoch in ((LATEST, 3), (BEST, 5)):
            save_checkpoint_file({'network_weights': {'w': torch.zeros(1)}, 'current_epoch': epoch},
                                 os.path.join(cls.tmp, name))
        ctx = multiprocessing.get_context('spawn')
        results = ctx.Queue()
        procs = [ctx.Process(target=_worker, args=(r, cls.tmp, results)) for r in range(WORLD_SIZE)]
        for p in procs:
            p.start()
        cls.results = {}
        deadline = time.time() + TIMEOUT_S
        try:
            while sum(len(v) for v in cls.results.values()) < len(CASES) * WORLD_SIZE and time.time() < deadline:
                try:
                    case, rank, result = results.get(timeout=1)
                except queue.Empty:
                    if not any(p.is_alive() for p in procs):
                        break
                    continue
                if case is None:
                    raise AssertionError(f'rank {rank} failed:\n{result}')
                cls.results.setdefault(case, {})[rank] = result
        finally:
            for p in procs:
                p.join(timeout=10)
                if p.is_alive():
                    p.kill()
                    p.join()
            shutil.rmtree(cls.tmp, ignore_errors=True)

    def outcome(self, case: str) -> str:
        """the result of a case, which has to be the same on all ranks"""
        ranks = self.results.get(case, {})
        self.assertEqual(sorted(ranks), list(range(WORLD_SIZE)), f'{case}: not all ranks finished (hang?): {ranks}')
        self.assertEqual(len(set(ranks.values())), 1, f'{case}: the ranks disagree: {ranks}')
        return ranks[0]

    def test_all_ranks_follow_rank_0(self):
        self.assertEqual(self.outcome('healthy'), 'epoch 5')
        self.assertEqual(self.outcome('rank 1 cannot read checkpoint_best'), 'epoch 5')
        self.assertEqual(self.outcome('rank 1 does not see any checkpoint'), 'epoch 5')
        self.assertEqual(self.outcome('only rank 1 sees a checkpoint'), 'new training')

    def test_an_error_on_rank_0_stops_all_ranks(self):
        self.assertIn('Stale file handle', self.outcome('rank 0 cannot read checkpoint_best'))

    def test_different_epochs_stop_all_ranks(self):
        self.assertIn('[5, 6]', self.outcome('ranks load different epochs'))


class TestContinueTrainingSingleProcess(unittest.TestCase):
    def test_an_unreadable_checkpoint_is_an_error(self):
        # not a silent restart from the older checkpoint_latest
        with tempfile.TemporaryDirectory() as tmp:
            for name in (LATEST, 'checkpoint_best.pth'):
                torch.save({'current_epoch': 1}, os.path.join(tmp, name))
            trainer = SimpleNamespace(output_folder=tmp, load_checkpoint=lambda f: self.fail(f'loaded {f}'))
            with mock.patch.object(run_training, 'torch_load_restricted', side_effect=OSError(5, 'I/O error')):
                with self.assertRaises(OSError):
                    run_training.maybe_load_checkpoint(trainer, continue_training=True, validation_only=False)

    def test_a_checkpoint_that_does_not_tell_its_epoch_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, LATEST)
            torch.save({'current_epoch': 1}, path)  # a pickle with the wrong extension, from a custom trainer
            self.assertIsNone(run_training._stored_epoch(path))


if __name__ == '__main__':
    unittest.main()
