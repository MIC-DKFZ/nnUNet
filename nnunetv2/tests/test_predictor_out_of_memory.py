"""
If a prediction with the results on the GPU runs out of memory, nnUNetPredictor tries again with the results on the CPU.
The first attempt must not leave anything behind: neither its thread, nor the image, nor its feature maps.
"""
import gc
import threading
import unittest
import weakref
from time import sleep
from unittest import mock

import torch

from nnunetv2.tests.test_predictor_reuse import _fold_weights, _predictor_from_folder


def _producers():
    return [t for t in threading.enumerate() if t.name.endswith('(producer)')]


class TestOutOfMemory(unittest.TestCase):
    def setUp(self):
        self.predictor = _predictor_from_folder(_fold_weights(1))
        self.data = torch.randn((1, 40, 40, 40))
        self.expected = self.predictor.predict_sliding_window_return_logits(self.data)
        # on the CPU as well, so that there is a second attempt
        self.predictor.perform_everything_on_device = True

    def _predict(self):
        """Returns the logits or the type of the error. In a thread, because an error could make this wait forever."""
        result = []

        def predict():
            try:
                result.append(self.predictor.predict_sliding_window_return_logits(self.data))
            except RuntimeError as e:
                result.append(type(e))

        thread = threading.Thread(target=predict, daemon=True)
        thread.start()
        thread.join(60)
        self.assertEqual(len(result), 1, 'the prediction did not end')
        return result[0]

    def test_results_do_not_fit(self):
        zeros, failed = torch.zeros, []

        def out_of_memory_once(*args, **kwargs):
            if not failed:
                failed.append(True)
                raise torch.cuda.OutOfMemoryError
            return zeros(*args, **kwargs)

        with mock.patch.object(torch, 'zeros', out_of_memory_once):
            logits = self._predict()
        self.assertTrue(failed)
        self.assertTrue(torch.equal(logits, self.expected))
        self.assertEqual(_producers(), [])

    def test_results_and_patch_do_not_fit(self):
        zeros, clone, failed, errors = torch.zeros, torch.clone, [], []

        def out_of_memory_once(*args, **kwargs):
            if not failed:
                failed.append(True)
                raise torch.cuda.OutOfMemoryError
            return zeros(*args, **kwargs)

        def out_of_memory_a_bit_later(*args, **kwargs):
            if threading.current_thread() in _producers() and not errors:
                sleep(0.1)
                error = torch.cuda.OutOfMemoryError()
                errors.append(weakref.ref(error))
                try:
                    raise error
                finally:
                    del error
            return clone(*args, **kwargs)

        gc.disable()
        self.addCleanup(gc.enable)
        with mock.patch.object(torch, 'zeros', out_of_memory_once), \
                mock.patch.object(torch, 'clone', out_of_memory_a_bit_later):
            logits = self._predict()
        self.assertEqual(len(errors), 1)
        self.assertIsNone(errors[0](), 'the error of the producer still exists, and with it the image')
        self.assertTrue(torch.equal(logits, self.expected))
        self.assertEqual(_producers(), [])

    def test_network_does_not_fit(self):
        forward, feature_maps, alive = self.predictor.network.forward, [], []

        def out_of_memory_once(x):
            features = x + 1
            feature_maps.append(weakref.ref(features))
            if len(feature_maps) == 3:
                raise torch.cuda.OutOfMemoryError
            alive.append(feature_maps[2]() is not None if len(feature_maps) > 3 else False)
            return forward(x)

        with mock.patch.object(self.predictor.network, 'forward', out_of_memory_once):
            logits = self._predict()
        self.assertGreater(len(feature_maps), 3)
        self.assertFalse(any(alive), 'the second attempt ran while the feature maps of the first were still in memory')
        self.assertTrue(torch.equal(logits, self.expected))
        self.assertEqual(_producers(), [])

    def test_patch_does_not_fit(self):
        clone = torch.clone

        def out_of_memory(*args, **kwargs):
            if threading.current_thread() in _producers():
                raise torch.cuda.OutOfMemoryError
            return clone(*args, **kwargs)

        with mock.patch.object(torch, 'clone', out_of_memory):
            self.assertIs(self._predict(), torch.cuda.OutOfMemoryError)


if __name__ == '__main__':
    unittest.main()
