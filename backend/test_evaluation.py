from __future__ import annotations

import unittest

import numpy as np

from .evaluate_mfnet import metrics_from_confusion


class EvaluationMetricTests(unittest.TestCase):
    def test_metrics_report_unlabeled_and_foreground_results_separately(self) -> None:
        confusion = np.zeros((9, 9), dtype=np.int64)
        confusion[0, 0] = 100
        confusion[1, 1] = 10
        confusion[1, 2] = 5
        confusion[2, 1] = 10

        result = metrics_from_confusion(confusion)

        self.assertAlmostEqual(result["pixel_accuracy"], 110 / 125)
        self.assertAlmostEqual(result["foreground_pixel_accuracy"], 10 / 25)
        self.assertAlmostEqual(result["miou_including_unlabeled"], (1 + 0.4) / 3)
        self.assertAlmostEqual(result["miou_excluding_unlabeled"], 0.2)
        self.assertEqual(result["unlabeled_pixel_fraction"], 100 / 125)
        self.assertEqual(result["all_unlabeled_baseline_pixel_accuracy"], 100 / 125)
        self.assertIsNone(result["per_class_iou"]["person"])


if __name__ == "__main__":
    unittest.main()
