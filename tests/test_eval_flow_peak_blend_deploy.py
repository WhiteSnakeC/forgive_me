import unittest

import numpy as np

from scripts.eval_flow_peak_blend_deploy import select_indices


class EvalFlowPeakBlendDeployTest(unittest.TestCase):
    def test_select_indices_uses_full_range_by_default(self) -> None:
        arrays = {"raw_real": np.zeros((4, 8))}

        self.assertEqual(select_indices(arrays, sample_indices=None, limit=None), [0, 1, 2, 3])

    def test_select_indices_applies_limit_and_range_check(self) -> None:
        arrays = {"raw_real": np.zeros((4, 8))}

        self.assertEqual(select_indices(arrays, sample_indices="2,1,0", limit=2), [2, 1])
        with self.assertRaises(IndexError):
            select_indices(arrays, sample_indices="4", limit=None)


if __name__ == "__main__":
    unittest.main()
