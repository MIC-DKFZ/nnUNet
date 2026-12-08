import os
import signal
import subprocess
import sys
import time
import unittest
from os.path import dirname, isfile, join
from tempfile import TemporaryDirectory

import nnunetv2


def _worker(rank: int, folder: str, wait_s: float) -> None:
    """Stands in for a training rank: records whether SIGUSR1 was ignored when it started, then installs a handler
    that sets a flag (as nnUNetTrainer does) and waits for it."""
    ignored_at_start = signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN
    got = []
    signal.signal(signal.SIGUSR1, lambda *args: got.append(1))
    with open(join(folder, f'ready_{rank}'), 'w') as f:
        f.write(str(ignored_at_start))
    start = time.time()
    while not got and time.time() - start < wait_s:
        time.sleep(0.01)
    with open(join(folder, f'done_{rank}'), 'w') as f:
        f.write('signal' if got else 'timeout')


@unittest.skipUnless(hasattr(signal, 'SIGUSR1'), 'no SIGUSR1 on this platform')
class TestLauncherForwardsSigusr1(unittest.TestCase):
    """
    A `-num_gpus X` launcher used to die on SIGUSR1 (no handler, exit 138) and take its workers with it before they
    could write a checkpoint. It now passes the signal on, so the workers stop the way a signalled rank does.
    """
    n_workers = 2

    def _start_launcher(self, folder, new_session=False):
        code = ('from nnunetv2.run.run_training import spawn_forwarding_sigusr1\n'
                'from nnunetv2.tests.test_launcher_sigusr1 import _worker\n'
                f'spawn_forwarding_sigusr1(_worker, ({folder!r}, 60.), {self.n_workers})\n')
        env = dict(os.environ)
        repo = dirname(dirname(nnunetv2.__file__))
        env['PYTHONPATH'] = repo + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        proc = subprocess.Popen([sys.executable, '-c', code], env=env, start_new_session=new_session)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        start = time.time()
        while not all(isfile(join(folder, f'ready_{r}')) for r in range(self.n_workers)):
            self.assertIsNone(proc.poll(), 'launcher exited before its workers were ready')
            self.assertLess(time.time() - start, 120, 'workers did not start')
            time.sleep(0.05)
        return proc

    def _check_outcome(self, folder, proc):
        self.assertEqual(proc.wait(timeout=60), 0)
        for r in range(self.n_workers):
            with open(join(folder, f'ready_{r}')) as f:
                self.assertEqual(f.read(), 'True', 'workers must start with SIGUSR1 ignored')
            with open(join(folder, f'done_{r}')) as f:
                self.assertEqual(f.read(), 'signal')

    def test_signal_to_the_launcher_reaches_every_worker(self):
        with TemporaryDirectory() as folder:
            proc = self._start_launcher(folder)
            os.kill(proc.pid, signal.SIGUSR1)
            self._check_outcome(folder, proc)

    def test_signal_to_the_whole_process_group(self):
        """what a scheduler that signals every process of the job does: launcher and workers both get it"""
        with TemporaryDirectory() as folder:
            proc = self._start_launcher(folder, new_session=True)
            os.killpg(proc.pid, signal.SIGUSR1)
            self._check_outcome(folder, proc)

    def test_launcher_handler_is_restored(self):
        from nnunetv2.run.run_training import spawn_forwarding_sigusr1
        before = signal.getsignal(signal.SIGUSR1)
        with TemporaryDirectory() as folder:
            # workers that do not wait: the launcher returns as soon as they are done
            spawn_forwarding_sigusr1(_worker, (folder, 0.), 1)
            with open(join(folder, 'done_0')) as f:
                self.assertEqual(f.read(), 'timeout')
        self.assertIs(signal.getsignal(signal.SIGUSR1), before)


if __name__ == '__main__':
    unittest.main()
