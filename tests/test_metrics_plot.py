import csv
from pathlib import Path
import tempfile
import unittest

from calculus_grokking.experiment import save_metric_plot


class MetricPlotTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
