import csv
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from calculus_grokking.data import Example, Vocabulary, build_splits
from calculus_grokking.experiment import (
    _parse_args,
    _encoded_batch,
    _restore_rng_state,
    _save_checkpoint,
    _sample_train_probe,
    _validate_drive_output,
    evaluate,
    generate_batch,
    save_activation_trajectory,
    save_metric_plot,
)
from calculus_grokking.model import TinyCausalTransformer


class MetricPlotTests(unittest.TestCase):
    def test_experiment_defaults_match_requested_configuration(self) -> None:
        with patch.object(sys, "argv", ["calculus_grokking"]):
            args = _parse_args()
        self.assertEqual(args.steps, 25_000)
        self.assertEqual(args.num_polys, 5_000)
        self.assertEqual(args.batch_size, 512)
        self.assertEqual(args.learning_rate, 1e-3)
        self.assertEqual(args.weight_decay, 0.1)
        self.assertEqual(args.betas, (0.9, 0.98))
        self.assertEqual(args.num_layers, 1)
        self.assertEqual(args.d_model, 128)
        self.assertEqual(args.ff_width, 512)
        self.assertEqual(args.eval_every, 500)
        self.assertEqual(args.checkpoint_every, 1_000)
        self.assertEqual(args.early_stop_threshold, 0.99)
        self.assertEqual(args.early_stop_evaluations, 5)
        self.assertEqual(args.dropout, 0.0)
        self.assertTrue(args.layer_norm)
        self.assertTrue(args.equals_delimiter)
        self.assertFalse(args.require_drive)

    def test_cli_options_keep_legacy_settings_selectable(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "calculus_grokking",
                "--num_polys",
                "2000",
                "--batch_size",
                "64",
                "--learning_rate",
                "0.0003",
                "--weight_decay",
                "0.01",
                "--betas",
                "0.9",
                "0.999",
                "--num_layers",
                "2",
                "--d-model",
                "64",
                "--ff-width",
                "256",
                "--dropout",
                "0.1",
                "--no-layer-norm",
                "--no-equals-delimiter",
            ],
        ):
            args = _parse_args()
        self.assertEqual(args.num_polys, 2_000)
        self.assertEqual(args.batch_size, 64)
        self.assertEqual(args.learning_rate, 3e-4)
        self.assertEqual(args.weight_decay, 0.01)
        self.assertEqual(args.betas, [0.9, 0.999])
        self.assertEqual(args.num_layers, 2)
        self.assertEqual(args.d_model, 64)
        self.assertEqual(args.ff_width, 256)
        self.assertEqual(args.dropout, 0.1)
        self.assertFalse(args.layer_norm)
        self.assertFalse(args.equals_delimiter)

    def test_equals_position_predicts_first_target_token(self) -> None:
        training, _ = build_splits(n_polynomials=8, seed=31)
        example = next(example for example in training if example.operation == "D")
        vocabulary = Vocabulary()
        inputs, labels, _ = _encoded_batch(
            [example], vocabulary, len(vocabulary.encode(example.source))
            + len(vocabulary.encode(example.target))
            + 1, torch.device("cpu")
        )
        equals_position = len(vocabulary.encode(example.source)) - 1
        self.assertEqual(
            int(inputs[0, equals_position]),
            vocabulary.token_to_id["="],
        )
        self.assertEqual(
            int(labels[0, equals_position]),
            vocabulary.token_to_id[example.target[0]],
        )

    def test_train_probe_is_fixed_and_balanced_by_operation(self) -> None:
        training, _ = build_splits(n_polynomials=100, seed=27)
        probe = _sample_train_probe(training, size=40, seed=11)
        self.assertEqual(probe, _sample_train_probe(training, size=40, seed=11))
        self.assertEqual(len(probe), 40)
        counts = {
            operation: sum(example.operation == operation for example in probe)
            for operation in ("D", "I")
        }
        self.assertEqual(
            counts,
            {"D": 20, "I": 20},
        )

    def test_transformer_can_disable_layer_norm_with_relu(self) -> None:
        vocabulary = Vocabulary()
        model = TinyCausalTransformer(
            len(vocabulary.tokens),
            max_seq_len=4,
            d_model=8,
            n_heads=2,
            n_layers=1,
            dropout=0,
            layer_norm=False,
            activation="relu",
        )
        self.assertIsInstance(model.transformer, torch.nn.ModuleList)
        logits, _ = model(
            torch.tensor([[vocabulary.token_to_id["D"], vocabulary.token_to_id["="]]])
        )
        self.assertEqual(logits.shape, (1, 2, len(vocabulary.tokens)))

    def test_transformer_uses_configured_feed_forward_width(self) -> None:
        model = TinyCausalTransformer(
            vocab_size=len(Vocabulary().tokens),
            max_seq_len=4,
            d_model=128,
            n_heads=4,
            n_layers=1,
            ff_width=512,
            dropout=0,
        )
        self.assertEqual(model.transformer.layers[0].linear1.out_features, 512)

    def test_checkpoint_contains_model_optimizer_and_resume_state(self) -> None:
        model = TinyCausalTransformer(
            vocab_size=len(Vocabulary().tokens),
            max_seq_len=4,
            d_model=8,
            n_heads=2,
            n_layers=1,
            dropout=0,
        )
        optimizer = torch.optim.AdamW(model.parameters())
        batch_rng = random.Random(7)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            _save_checkpoint(
                output_dir,
                1_000,
                model,
                optimizer,
                {"seed": 7},
                batch_rng,
                high_accuracy_evaluations=3,
            )
            checkpoint = torch.load(
                output_dir / "checkpoints" / "step_00001000.pt",
                map_location="cpu",
                weights_only=False,
            )
        self.assertEqual(checkpoint["step"], 1_000)
        self.assertEqual(checkpoint["high_accuracy_evaluations"], 3)
        self.assertIn("optimizer_state_dict", checkpoint)
        self.assertIn("batch_rng_state", checkpoint)
        self.assertIn("rng_state", checkpoint)

    def test_cuda_rng_state_is_moved_back_to_cpu_before_restoring(self) -> None:
        cpu_state = torch.tensor([1, 2, 3], dtype=torch.uint8)
        mapped_state = type(
            "MappedState",
            (),
            {"cpu": lambda self: cpu_state},
        )()
        rng_state = {
            "python": random.getstate(),
            "torch": cpu_state,
            "cuda": [mapped_state],
        }
        with (
            patch("calculus_grokking.experiment.torch.cuda.is_available", return_value=True),
            patch("calculus_grokking.experiment.torch.set_rng_state"),
            patch("calculus_grokking.experiment.torch.cuda.set_rng_state_all") as restore_cuda,
            patch("calculus_grokking.experiment.random.setstate"),
        ):
            _restore_rng_state(rng_state)
        restore_cuda.assert_called_once_with([cpu_state])

    def test_drive_output_requires_mounted_root_and_destination_inside_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            base = Path(temporary_directory)
            drive_root = base / "drive"
            drive_root.mkdir()
            _validate_drive_output(drive_root / "runs", drive_root)
            with self.assertRaises(SystemExit):
                _validate_drive_output(base / "outside", drive_root)
            with self.assertRaises(SystemExit):
                _validate_drive_output(drive_root / "runs", base / "missing")

    def test_evaluation_reports_all_examples_by_operation(self) -> None:
        _, held_out = build_splits(n_polynomials=8, seed=17)
        vocabulary = Vocabulary()
        max_new_tokens = max(
            len(vocabulary.encode(example.target)) + 1 for example in held_out
        )
        max_sequence_length = max(
            len(vocabulary.encode(example.source)) for example in held_out
        ) + max_new_tokens
        model = TinyCausalTransformer(
            len(vocabulary.tokens),
            max_sequence_length,
            d_model=8,
            n_heads=2,
            n_layers=1,
            dropout=0,
        )
        with patch(
            "calculus_grokking.experiment.generate_batch", wraps=generate_batch
        ) as generation:
            metrics = evaluate(
                model,
                held_out,
                vocabulary,
                max_new_tokens,
                max_sequence_length,
                batch_size=3,
                device=torch.device("cpu"),
            )
        self.assertEqual(
            sum(len(call.args[1]) for call in generation.call_args_list),
            len(held_out),
        )
        self.assertEqual(set(metrics), {"D", "I"})
        self.assertTrue(all(0 <= metrics[op]["exact_accuracy"] <= 1 for op in ("D", "I")))
        self.assertTrue(all(metrics[op]["loss"] >= 0 for op in ("D", "I")))

    def test_writes_plot_from_training_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            metrics_path = directory / "metrics.csv"
            output_path = directory / "metrics.png"
            fields = ["step", "total_weight_norm"]
            for metric in ("loss", "token_accuracy", "exact_accuracy"):
                for operation in ("D", "I"):
                    fields.extend(
                        (
                            f"train_{metric}_{operation}",
                            f"held_out_{metric}_{operation}",
                        )
                    )
            with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
                writer = csv.DictWriter(metrics_file, fieldnames=fields)
                writer.writeheader()
                for step, loss, accuracy in ((1, 2.5, 0.3), (10, 1.2, 0.8)):
                    row = {"step": step, "total_weight_norm": 4.1}
                    for metric in ("loss", "token_accuracy", "exact_accuracy"):
                        for operation in ("D", "I"):
                            row[f"train_{metric}_{operation}"] = (
                                loss if metric == "loss" else accuracy
                            )
                            row[f"held_out_{metric}_{operation}"] = (
                                loss / 2 if metric == "loss" else accuracy / 2
                            )
                    writer.writerow(row)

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
