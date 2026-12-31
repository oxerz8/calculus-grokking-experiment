from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from calculus_grokking.analyze_heads import _make_example
from calculus_grokking.analyze_position_patching import (
    _cluster_bootstrap_summary,
    _first_changed_target_index,
    _patch_head_at_positions,
    _paired_operation_difference_summary,
    _validate_run_configuration,
    run_analysis,
    select_counterfactual_pairs,
)
from calculus_grokking.data import Vocabulary, build_splits, parse_polynomial
from calculus_grokking.model import TinyCausalTransformer


class PositionPatchingTests(unittest.TestCase):
    def _configuration(self, model_seed: int) -> dict[str, object]:
        vocabulary = Vocabulary()
        return {
            "seed": model_seed,
            "num_polys": 1_000,
            "max_degree": 5,
            "coefficient_bound": 3,
            "heads": 4,
            "num_layers": 1,
            "d_model": 128,
            "ff_width": 512,
            "steps": 25_000,
            "batch_size": 512,
            "eval_every": 500,
            "train_eval_size": 500,
            "activation_every": 1_000,
            "activation_size": 64,
            "checkpoint_every": 1_000,
            "early_stop_evaluations": 5,
            "term_probability": 0.55,
            "train_fraction": 0.8,
            "learning_rate": 1e-3,
            "weight_decay": 1.0,
            "dropout": 0.0,
            "early_stop_threshold": 0.99,
            "betas": [0.9, 0.98],
            "equals_delimiter": True,
            "layer_norm": True,
            "activation": "relu",
            "no_early_stopping": False,
            "resume_checkpoint": None,
            "device": "auto",
            "vocabulary": vocabulary.tokens,
            "max_sequence_length": 128,
            "max_new_tokens": 64,
        }

    def test_seed_one_uses_the_same_run_settings(self) -> None:
        self.assertEqual(_validate_run_configuration(self._configuration(0)), 0)
        self.assertEqual(_validate_run_configuration(self._configuration(1)), 1)

        lower_learning_rate = self._configuration(1)
        lower_learning_rate["learning_rate"] = 3e-4
        self.assertEqual(_validate_run_configuration(lower_learning_rate), 1)

        resumed = self._configuration(1)
        resumed["resume_checkpoint"] = "/drive/run/checkpoints/step_00001000.pt"
        self.assertEqual(_validate_run_configuration(resumed), 1)

        changed_setting = self._configuration(1)
        changed_setting["weight_decay"] = 0.1
        with self.assertRaisesRegex(ValueError, "shared seed-0/seed-1"):
            _validate_run_configuration(changed_setting)

        wrong_seed_learning_rate = self._configuration(0)
        wrong_seed_learning_rate["learning_rate"] = 3e-4
        with self.assertRaisesRegex(ValueError, "unsupported learning rate"):
            _validate_run_configuration(wrong_seed_learning_rate)

        unsupported_learning_rate = self._configuration(1)
        unsupported_learning_rate["learning_rate"] = 5e-4
        with self.assertRaisesRegex(ValueError, "unsupported learning rate"):
            _validate_run_configuration(unsupported_learning_rate)

    def test_seed_changes_generated_polynomials_and_split(self) -> None:
        split_zero = build_splits(n_polynomials=100, seed=0)
        split_one = build_splits(n_polynomials=100, seed=1)

        zero_train = {example.input_expression for example in split_zero[0]}
        one_train = {example.input_expression for example in split_one[0]}
        zero_heldout = {example.input_expression for example in split_zero[1]}
        one_heldout = {example.input_expression for example in split_one[1]}
        self.assertNotEqual(zero_train, one_train)
        self.assertNotEqual(zero_heldout, one_heldout)

    def test_under_80_percent_heldout_accuracy_stops_before_patching(self) -> None:
        vocabulary = Vocabulary()
        model = TinyCausalTransformer(
            vocab_size=len(vocabulary.tokens),
            max_seq_len=128,
            d_model=128,
            n_heads=4,
            n_layers=1,
            dropout=0,
            layer_norm=True,
            activation="relu",
            ff_width=512,
        )
        checkpoint = {
            "step": 25_000,
            "configuration": self._configuration(0),
            "model_state_dict": model.state_dict(),
        }
        mocked_metrics = {
            "D": {"exact_accuracy": 0.79, "token_accuracy": 0.8},
            "I": {"exact_accuracy": 0.91, "token_accuracy": 0.92},
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "analysis"
            with patch(
                "calculus_grokking.analyze_position_patching.evaluate",
                return_value=mocked_metrics,
            ):
                result = run_analysis(
                    checkpoint,
                    "synthetic gate fixture",
                    output_dir,
                    device="cpu",
                )

            summary = json.loads((result / "summary.json").read_text())
            patch_observations_exist = (
                result / "position_patch_observations.csv"
            ).exists()

        self.assertEqual(summary["status"], "heldout_below_80_percent")
        self.assertFalse(summary["patching_performed"])
        self.assertFalse(patch_observations_exist)

    def test_seed_one_analysis_includes_seed_zero_paired_comparisons(self) -> None:
        vocabulary = Vocabulary()
        model = TinyCausalTransformer(
            vocab_size=len(vocabulary.tokens),
            max_seq_len=128,
            d_model=128,
            n_heads=4,
            n_layers=1,
            dropout=0,
            layer_norm=True,
            activation="relu",
            ff_width=512,
        )

        def fake_observations(operation: str) -> list[dict[str, object]]:
            rows = []
            effect = -1.0 if operation == "D" else -2.0
            for pair_id in range(200):
                anchor = f"{pair_id % 159}*x+1"
                for head in range(4):
                    for direction in ("anchor_to_variant", "variant_to_anchor"):
                        change = effect * (head + 1)
                        rows.append(
                            {
                                "pair_id": pair_id,
                                "anchor_expression": anchor,
                                "variant_expression": f"{pair_id % 159 + 1}*x+1",
                                "changed_input_power": 1,
                                "operation": operation,
                                "direction": direction,
                                "head": head,
                                "target_index": 0,
                                "recipient_char": "1",
                                "donor_char": "2",
                                "base_correct_vs_donor_logit_margin": 5.0,
                                "patched_correct_vs_donor_logit_margin": 5.0
                                + change,
                                "margin_change": change,
                            }
                        )
            return rows

        seed0_rows = fake_observations("D") + fake_observations("I")
        seed1_configuration = self._configuration(1)
        seed1_configuration["learning_rate"] = 3e-4
        checkpoint = {
            "step": 25_000,
            "configuration": seed1_configuration,
            "model_state_dict": model.state_dict(),
        }
        mocked_metrics = {
            "D": {"exact_accuracy": 0.9, "token_accuracy": 0.9},
            "I": {"exact_accuracy": 0.9, "token_accuracy": 0.9},
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            seed0_path = root / "seed0_observations.csv"
            with seed0_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(seed0_rows[0]))
                writer.writeheader()
                writer.writerows(seed0_rows)
            with (
                patch(
                    "calculus_grokking.analyze_position_patching.evaluate",
                    return_value=mocked_metrics,
                ),
                patch(
                    "calculus_grokking.analyze_position_patching._evaluate_operation",
                    side_effect=lambda _model, _pairs, operation, *_args: fake_observations(
                        operation
                    ),
                ),
            ):
                output_dir = run_analysis(
                    checkpoint,
                    "synthetic seed-1 fixture",
                    root / "seed1_analysis",
                    device="cpu",
                    bootstrap_replicates=100,
                    seed0_observations=seed0_path,
                )
            summary = json.loads((output_dir / "summary.json").read_text())
            with (output_dir / "position_patch_summary.csv").open(
                newline="", encoding="utf-8"
            ) as source:
                combined_operation_rows = list(csv.DictReader(source))

        self.assertEqual(len(summary["operation_head_results"]), 16)
        self.assertEqual(len(combined_operation_rows), 16)
        self.assertEqual(len(summary["paired_i_minus_d_results"]), 8)
        self.assertEqual(summary["most_effective_heads_by_seed"]["0"]["D"], 3)
        self.assertEqual(summary["most_effective_heads_by_seed"]["1"]["I"], 3)
        self.assertFalse(summary["head_numbers_are_matched_across_seeds"])

    def test_derivative_and_integral_positions_are_aligned_independently(self) -> None:
        anchor = "2*x^4+2*x^3+x^2+x+1"
        variant = "2*x^4+2*x^3+2*x^2+x+1"

        derivative_index = _first_changed_target_index(
            _make_example(anchor, "D"), _make_example(variant, "D"), 2, "D"
        )
        integral_index = _first_changed_target_index(
            _make_example(anchor, "I"), _make_example(variant, "I"), 2, "I"
        )

        self.assertIsNotNone(derivative_index)
        self.assertIsNotNone(integral_index)
        self.assertNotEqual(derivative_index, integral_index)

    def test_selects_200_balanced_counterfactual_pairs_outside_both_splits(self) -> None:
        training, heldout = build_splits(
            n_polynomials=1_000,
            max_degree=5,
            coefficient_bound=3,
            train_fraction=0.8,
            seed=0,
            term_probability=0.55,
            equals_delimiter=True,
        )
        training_expressions = {example.input_expression for example in training}
        heldout_expressions = {example.input_expression for example in heldout}

        pairs = select_counterfactual_pairs(
            training_expressions, heldout_expressions, max_degree=5, pair_count=200
        )

        self.assertEqual(len(pairs), 200)
        self.assertEqual(
            {power: sum(pair.changed_input_power == power for pair in pairs)
             for power in range(1, 6)},
            {power: 40 for power in range(1, 6)},
        )
        for pair in pairs:
            self.assertIn(pair.anchor_expression, heldout_expressions)
            self.assertNotIn(pair.variant_expression, training_expressions)
            self.assertNotIn(pair.variant_expression, heldout_expressions)
            anchor = parse_polynomial(pair.anchor_expression)
            variant = parse_polynomial(pair.variant_expression)
            self.assertEqual(anchor.keys(), variant.keys())
            self.assertEqual(
                [
                    power
                    for power in anchor
                    if anchor[power] != variant[power]
                ],
                [pair.changed_input_power],
            )
            for operation, target_index in (
                ("D", pair.derivative_target_index),
                ("I", pair.integral_target_index),
            ):
                recipient = _make_example(pair.anchor_expression, operation)
                donor = _make_example(pair.variant_expression, operation)
                self.assertEqual(
                    recipient.target[:target_index], donor.target[:target_index]
                )
                self.assertNotEqual(
                    recipient.target[target_index], donor.target[target_index]
                )

    def test_seed_one_split_supports_the_same_200_pair_design(self) -> None:
        training, heldout = build_splits(
            n_polynomials=1_000,
            max_degree=5,
            coefficient_bound=3,
            train_fraction=0.8,
            seed=1,
            term_probability=0.55,
            equals_delimiter=True,
        )
        pairs = select_counterfactual_pairs(
            {example.input_expression for example in training},
            {example.input_expression for example in heldout},
            max_degree=5,
            pair_count=200,
            seed=2026,
        )

        self.assertEqual(len(pairs), 200)
        self.assertEqual(
            {power: sum(pair.changed_input_power == power for pair in pairs)
             for power in range(1, 6)},
            {power: 40 for power in range(1, 6)},
        )

    def test_head_patch_replaces_only_each_requested_position(self) -> None:
        recipient = torch.zeros(2, 4, 5, 3)
        donor = torch.ones(2, 4, 7, 3)
        recipient_positions = torch.tensor([2, 4])
        donor_positions = torch.tensor([3, 5])

        patched = _patch_head_at_positions(
            recipient, donor, recipient_positions, donor_positions, head=2
        )

        expected = recipient.clone()
        expected[0, 2, 2] = 1
        expected[1, 2, 4] = 1
        torch.testing.assert_close(patched, expected)

    def test_cluster_bootstrap_reports_pooled_change_and_anchor_uncertainty(self) -> None:
        rows = [
            {
                "operation": "D",
                "head": 0,
                "pair_id": 1,
                "anchor_expression": "x+1",
                "base_correct_vs_donor_logit_margin": 1.0,
                "patched_correct_vs_donor_logit_margin": 1.0,
                "margin_change": 0.0,
            },
            {
                "operation": "D",
                "head": 0,
                "pair_id": 1,
                "anchor_expression": "x+1",
                "base_correct_vs_donor_logit_margin": 1.0,
                "patched_correct_vs_donor_logit_margin": 2.0,
                "margin_change": 1.0,
            },
            {
                "operation": "D",
                "head": 0,
                "pair_id": 2,
                "anchor_expression": "2*x+1",
                "base_correct_vs_donor_logit_margin": 1.0,
                "patched_correct_vs_donor_logit_margin": 10.0,
                "margin_change": 9.0,
            },
            {
                "operation": "D",
                "head": 0,
                "pair_id": 2,
                "anchor_expression": "2*x+1",
                "base_correct_vs_donor_logit_margin": 1.0,
                "patched_correct_vs_donor_logit_margin": 10.0,
                "margin_change": 9.0,
            },
        ]

        [summary] = _cluster_bootstrap_summary(rows, replicates=1_000, seed=7)

        self.assertEqual(summary["pair_count"], 2)
        self.assertEqual(summary["directed_observation_count"], 4)
        self.assertEqual(summary["anchor_cluster_count"], 2)
        self.assertEqual(summary["mean_margin_change"], 4.75)
        self.assertLessEqual(summary["ci95_low"], 0.5)
        self.assertGreaterEqual(summary["ci95_high"], 9.0)

    def test_paired_i_minus_d_bootstrap_uses_both_directions_per_anchor(self) -> None:
        rows = []
        changes = {
            (1, "x+1"): {"D": (-1.0, -3.0), "I": (-2.0, -7.0)},
            (2, "2*x+1"): {"D": (-2.0, -2.0), "I": (-4.0, -4.0)},
        }
        directions = ("anchor_to_variant", "variant_to_anchor")
        for (pair_id, anchor), operations in changes.items():
            for operation, margins in operations.items():
                for direction, margin_change in zip(directions, margins):
                    rows.append(
                        {
                            "pair_id": pair_id,
                            "anchor_expression": anchor,
                            "head": 2,
                            "operation": operation,
                            "direction": direction,
                            "margin_change": margin_change,
                        }
                    )

        [summary] = _paired_operation_difference_summary(
            rows, replicates=1_000, seed=7, model_seed=1
        )

        self.assertEqual(summary["seed"], 1)
        self.assertEqual(summary["pair_count"], 2)
        self.assertEqual(summary["directed_pair_count"], 4)
        self.assertEqual(summary["anchor_cluster_count"], 2)
        self.assertEqual(summary["mean_i_minus_d_margin_change"], -2.25)
        self.assertLessEqual(summary["ci95_low"], -2.5)
        self.assertGreaterEqual(summary["ci95_high"], -2.0)


if __name__ == "__main__":
    unittest.main()
