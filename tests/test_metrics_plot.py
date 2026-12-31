import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from calculus_grokking.data import Example
from calculus_grokking.experiment import (
    _parse_args,
    save_activation_trajectory,
    save_metric_plot,
)


class MetricPlotTests(unittest.TestCase):
    def test_default_training_run_uses_25k_steps(self) -> None:
        with patch.object(sys, "argv", ["calculus_grokking"]):
            self.assertEqual(_parse_args().steps, 25_000)

    def test_writes_plot_from_training_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            metrics_path = directory / "metrics.csv"
            output_path = directory / "metrics.png"
            fields = (
                "step",
                "loss",
                "train_token_accuracy",
                "train_exact_accuracy",
                "held_out_token_accuracy",
                "held_out_exact_accuracy",
            )
            with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
                writer = csv.DictWriter(metrics_file, fieldnames=fields)
                writer.writeheader()
                writer.writerow(
                    {
                        "step": 1,
                        "loss": 2.5,
                        "train_token_accuracy": 0.3,
                        "train_exact_accuracy": 0.1,
                        "held_out_token_accuracy": 0.2,
                        "held_out_exact_accuracy": 0.0,
                    }
                )
                writer.writerow(
                    {
                        "step": 10,
                        "loss": 1.2,
                        "train_token_accuracy": 0.8,
                        "train_exact_accuracy": 0.6,
                        "held_out_token_accuracy": 0.7,
                        "held_out_exact_accuracy": 0.5,
                    }
                )

            save_metric_plot(metrics_path, output_path)

            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)
            self.assertEqual(output_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_writes_shared_axis_activation_snapshots(self) -> None:
        examples = [
            Example("D:x^2", "2*x", "D", "x^2", 2, 1),
            Example("I:x^2", "1/3*x^3", "I", "x^2", 2, 1),
        ]
        snapshots = np.asarray(
            [
                [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
                [[1.0, 0.0, 1.0], [-1.0, 0.0, -1.0]],
            ]
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            save_activation_trajectory(snapshots, [0, 100], examples, directory)

            plot_path = directory / "activations_pca_over_time.png"
            data_path = directory / "activations_over_time.npz"
            self.assertEqual(plot_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            with np.load(data_path) as saved:
                self.assertEqual(saved["steps"].tolist(), [0, 100])
                self.assertEqual(saved["activations"].shape, (2, 2, 3))
                self.assertEqual(saved["pca"].shape, (2, 2, 2))


if __name__ == "__main__":
    unittest.main()
