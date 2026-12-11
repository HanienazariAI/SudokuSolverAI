import unittest
import importlib.util

import numpy as np

from src.benchmark_recognition import make_cnn, metrics


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("sklearn"),
                     "Stage 5 model tests require the isolated .venv/stage5 environment")
class RecognitionBenchmarkTests(unittest.TestCase):
    def test_board_metric_penalizes_single_cell_error(self):
        y = np.tile(np.arange(10), 17)[:162]
        pred = y.copy()
        pred[0] = 1
        measured = metrics(y, pred)
        self.assertEqual(measured["board_exact"], .5)
        self.assertEqual(measured["blank_to_digit"], 1)
        self.assertEqual(measured["digit_to_blank"], 0)
        self.assertAlmostEqual(measured["cell_accuracy"], 161 / 162)

    def test_small_cnn_output_and_checkpoint_shape(self):
        import torch
        torch.set_num_threads(2)
        model = make_cnn().eval()
        with torch.inference_mode():
            output = model(torch.zeros(81, 1, 42, 42))
        self.assertEqual(tuple(output.shape), (81, 10))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
