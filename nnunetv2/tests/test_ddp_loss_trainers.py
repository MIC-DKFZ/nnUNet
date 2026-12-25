"""
The loss trainers in variants/loss under DDP with deep supervision and without torch.compile.

If the lowest resolution output has weight 0, its segmentation layer gets no gradient, and DDP raises "Expected to have
finished reduction in the prior iteration" in the second iteration. Two CPU processes with the gloo backend train a tiny
U-Net for two iterations with the loss of each trainer.
"""
import multiprocessing
import os
import queue
import tempfile
import time
import traceback
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerCELoss import nnUNetTrainerCELoss
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerDiceLoss import nnUNetTrainerDiceCELoss_noSmooth, \
    nnUNetTrainerDiceLoss
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerTopkLoss import nnUNetTrainerDiceTopK10Loss, \
    nnUNetTrainerTopk10Loss, nnUNetTrainerTopk10LossLS01
from nnunetv2.utilities.label_handling.label_handling import LabelManager

TIMEOUT_S = 120
WORLD_SIZE = 2
TRAINERS = [nnUNetTrainer, nnUNetTrainerCELoss, nnUNetTrainerDiceLoss, nnUNetTrainerDiceCELoss_noSmooth,
            nnUNetTrainerTopk10Loss, nnUNetTrainerTopk10LossLS01, nnUNetTrainerDiceTopK10Loss]
SCALES = [[1, 1], [0.5, 0.5], [0.25, 0.25]]


def _build_loss(trainer_class, is_ddp: bool):
    """The loss of trainer_class, without the plans, folders and network that __init__ and initialize need."""
    trainer = object.__new__(trainer_class)
    trainer.label_manager = LabelManager({'background': 0, 'a': 1, 'b': 2}, None)
    trainer.configuration_manager = SimpleNamespace(batch_dice=False)
    trainer.device = torch.device('cpu')
    trainer._do_i_compile = lambda: False  # whatever nnUNet_compile is set to
    trainer.is_ddp = is_ddp
    trainer.enable_deep_supervision = True
    trainer._get_deep_supervision_scales = lambda: SCALES
    return trainer._build_loss()


def _train(trainer_class):
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    torch.manual_seed(0)
    network = PlainConvUNet(1, 4, (4, 8, 8, 8), nn.Conv2d, 3, (1, 2, 2, 2), 1, 3, 1, conv_bias=True,
                            norm_op=nn.InstanceNorm2d, nonlin=nn.LeakyReLU, deep_supervision=True)
    network = nn.parallel.DistributedDataParallel(network)
    loss = _build_loss(trainer_class, is_ddp=True)
    for _ in range(2):
        data = torch.randn(2, 1, 32, 32)
        target = [torch.randint(0, 3, (2, 1, int(32 * s[0]), int(32 * s[1]))).float() for s in SCALES]
        loss(network(data), target).backward()


def _worker(rank: int, init_file: str, results):
    import torch.distributed as dist
    torch.set_num_threads(1)
    try:
        # file:// rendezvous: no free port to find, so nothing another process on the machine can take
        dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=WORLD_SIZE)
    except Exception:
        results.put((None, rank, traceback.format_exc()))
        return
    for i, trainer_class in enumerate(TRAINERS):
        error = None
        try:
            _train(trainer_class)
        except Exception:
            error = traceback.format_exc()
        results.put((i, rank, error))
    dist.destroy_process_group()


class TestDDPLossTrainers(unittest.TestCase):
    def test_every_parameter_gets_a_gradient(self):
        ctx = multiprocessing.get_context('spawn')
        results = ctx.Queue()
        received = {}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            init_file = os.path.join(tmp, 'init').replace(os.sep, '/')
            procs = [ctx.Process(target=_worker, args=(r, init_file, results)) for r in range(WORLD_SIZE)]
            for p in procs:
                p.start()
            try:
                deadline = time.time() + TIMEOUT_S
                while len(received) < len(TRAINERS) * WORLD_SIZE and time.time() < deadline:
                    try:
                        i, rank, error = results.get(timeout=1)
                    except queue.Empty:
                        if not any(p.is_alive() for p in procs):
                            break
                        continue
                    if i is None:
                        self.fail(f'rank {rank} could not join the process group:\n{error}')
                    received[i, rank] = error
            finally:
                for p in procs:
                    p.join(timeout=10)
                    if p.is_alive():
                        p.terminate()
                        p.join()
        for i, trainer_class in enumerate(TRAINERS):
            with self.subTest(trainer=trainer_class.__name__):
                for rank in range(WORLD_SIZE):
                    error = received.get((i, rank), 'no result (the process died or timed out)')
                    self.assertIsNone(error, f'rank {rank}:\n{error}')

    def test_weights(self):
        for trainer_class in TRAINERS:
            with self.subTest(trainer=trainer_class.__name__):
                np.testing.assert_array_equal(_build_loss(trainer_class, is_ddp=False).weight_factors,
                                              [1 / 1.5, 0.5 / 1.5, 0])
                weights = _build_loss(trainer_class, is_ddp=True).weight_factors
                self.assertGreater(weights[-1], 0)
                np.testing.assert_allclose(weights, [1 / 1.5, 0.5 / 1.5, 0], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
