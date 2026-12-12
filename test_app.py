import unittest

import numpy as np
import pandas as pd

from app import compare, load_network


class ReplayTests(unittest.TestCase):
    def test_window_alignment_and_scaling(self):
        class Echo:
            def predict(self, x, verbose):
                self.windows = x
                return x[:, -1, :]

        model = Echo()
        result = compare(pd.Series(np.arange(200) + 50), model)
        self.assertEqual(model.windows.shape, (40, 100, 1))
        self.assertEqual(model.windows[0, -1, 0], 1)
        self.assertEqual(result.index[0], 160)
        np.testing.assert_allclose(result.LSTM, result.Actual - 1, atol=0.0001)

    def test_short_history(self):
        with self.assertRaises(ValueError):
            compare(pd.Series(range(124)), None)

    def test_saved_network(self):
        result = compare(pd.Series(np.linspace(50, 100, 150)), load_network())
        self.assertEqual(len(result), 30)
        self.assertTrue(np.isfinite(result.LSTM).all())
