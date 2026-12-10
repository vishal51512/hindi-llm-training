import math
import unittest

import torch

from benchmark_hindi import score, score_suffix


class BenchmarkTests(unittest.TestCase):
    @staticmethod
    def uniform(x):
        return torch.zeros(1, x.size(1), 8)

    def test_suffix_scores_every_target_once_even_with_short_context(self):
        loss, correct, count = score_suffix(self.uniform, [1, 2, 3, 0, 4, 5, 6], 3, 2)
        self.assertEqual((correct, count), (1, 5))
        self.assertAlmostEqual(loss, 5 * math.log(8), places=5)

    def test_bos_protocol_scores_first_token(self):
        loss, correct, count = score(self.uniform, [0, 1, 2, 3], 2, 7)
        self.assertEqual((correct, count), (1, 4))
        self.assertAlmostEqual(loss, 4 * math.log(8), places=5)


if __name__ == "__main__":
    unittest.main()
