from __future__ import annotations

import unittest

import torch

from calculus_grokking.analyze_heads import _make_example
from calculus_grokking.analyze_position_patching import (
    _cluster_bootstrap_summary,
    _first_changed_target_index,
    _patch_head_at_positions,
    select_counterfactual_pairs,
)
from calculus_grokking.data import build_splits, parse_polynomial


class PositionPatchingTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
