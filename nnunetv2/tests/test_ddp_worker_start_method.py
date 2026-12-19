"""
The workers of a `-num_gpus X` training are started by torch.multiprocessing.spawn, which leaves 'spawn' as their default
start method; run_training.fork_data_augmentation_workers makes them fork their data augmentation workers instead, as a
single-GPU training does.
"""
import multiprocessing
import os
import sys
import tempfile
import unittest

import torch.multiprocessing as mp

from nnunetv2.run.run_training import fork_data_augmentation_workers


def _report_start_method(rank, out_file, apply_fix):
    if apply_fix:
        fork_data_augmentation_workers()
    with open(out_file, 'w') as f:
        f.write(multiprocessing.get_start_method())


@unittest.skipUnless(sys.platform.startswith('linux'), "'fork' is only the default start method on Linux")
class TestDDPWorkerStartMethod(unittest.TestCase):
    def start_method_in_spawned_worker(self, apply_fix):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'start_method.txt')
            mp.spawn(_report_start_method, args=(out, apply_fix), nprocs=1, join=True)
            with open(out) as f:
                return f.read()

    def test_spawned_worker_forks_after_the_fix(self):
        self.assertEqual(self.start_method_in_spawned_worker(True), 'fork')

    def test_spawned_worker_would_spawn_without_it(self):
        # the problem the fix is for: without it, a spawned worker's own children would be spawned too
        self.assertEqual(self.start_method_in_spawned_worker(False), 'spawn')


if __name__ == '__main__':
    unittest.main()
