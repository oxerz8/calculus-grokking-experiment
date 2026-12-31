from __future__ import annotations

import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from calculus_grokking.analyze_heads import (
    _controlled_pairs,
    _eligible_resample_examples,
    _forward,
    _generate,
    _make_example,
    _prompt_batch,
    _teacher_forced_scores,
    _write_rows,
    collect_attention_rows,
)
from calculus_grokking.data import Vocabulary, parse_polynomial
from calculus_grokking.model import TinyCausalTransformer


class HeadAnalysisTests(unittest.TestCase):
    def _model(self) -> tuple[TinyCausalTransformer, Vocabulary]:
        vocabulary = Vocabulary()
        model = TinyCausalTransformer(
            vocab_size=len(vocabulary.tokens),
            max_seq_len=96,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0,
            layer_norm=True,
            activation="relu",
            ff_width=32,
        ).eval()
        return model, vocabulary

    def test_instrumented_forward_matches_model_and_patches_only_selected_head(self) -> None:
        model, vocabulary = self._model()
        examples = [
            _make_example("2*x+1", "D"),
            _make_example("3*x+1", "D"),
        ]
        ids, padding, positions, _ = _prompt_batch(
            examples, vocabulary, torch.device("cpu")
        )
        native_logits, _ = model(
            ids, key_padding_mask=padding, position_ids=positions
        )
        base = _forward(model, ids, padding, positions)
        torch.testing.assert_close(base.logits, native_logits, rtol=3e-5, atol=3e-5)
        default_positions = _forward(model, ids, padding)
        torch.testing.assert_close(
            default_positions.logits, native_logits, rtol=3e-5, atol=3e-5
        )

        donor = _forward(model, ids.flip(0), padding.flip(0), positions.flip(0))
        patched = _forward(
            model,
            ids,
            padding,
            positions,
            donor_outputs=donor.head_outputs[:, 0],
            donor_heads=(1,),
        )
        for head in (0, 2, 3):
            torch.testing.assert_close(
                patched.head_outputs[:, 0, head],
                base.head_outputs[:, 0, head],
            )
        torch.testing.assert_close(
            patched.head_outputs[:, 0, 1], donor.head_outputs[:, 0, 1]
        )
        self.assertFalse(torch.allclose(patched.logits, base.logits))

        log_probabilities, exact_rows = _teacher_forced_scores(
            model, examples, vocabulary, torch.device("cpu"), batch_size=1
        )
        self.assertEqual(len(log_probabilities), len(examples))
        self.assertEqual(len(exact_rows), len(examples))

    def test_generation_reads_logits_from_each_new_token_position(self) -> None:
        model, vocabulary = self._model()
        examples = [
            _make_example("x", "D"),
            _make_example("3*x^2+2*x+1", "D"),
        ]
        call_index = 0

        def deterministic_forward(
            _model: TinyCausalTransformer,
            input_ids: torch.Tensor,
            *_args: object,
            **_kwargs: object,
        ) -> SimpleNamespace:
            nonlocal call_index
            logits = torch.zeros(
                *input_ids.shape, len(vocabulary.tokens), device=input_ids.device
            )
            for row, example in enumerate(examples):
                position = (
                    len(vocabulary.encode(example.source)) - 1
                    if call_index == 0
                    else input_ids.shape[1] - 1
                )
                target = vocabulary.encode(example.target) + [vocabulary.eos_id]
                token = target[min(call_index, len(target) - 1)]
                logits[row, position, token] = 10.0
            call_index += 1
            return SimpleNamespace(logits=logits)

        with patch(
            "calculus_grokking.analyze_heads._forward",
            side_effect=deterministic_forward,
        ):
            predictions = _generate(
                model,
                examples,
                vocabulary,
                torch.device("cpu"),
                batch_size=2,
                max_new_tokens=max(
                    len(vocabulary.encode(example.target)) + 1 for example in examples
                ),
            )

        self.assertEqual(predictions, [example.target for example in examples])

    def test_attention_rows_map_answer_digits_and_input_terms(self) -> None:
        model, vocabulary = self._model()
        examples = [
            _make_example("2*x^2+3*x+1", "I"),
            _make_example("x^2+2*x+1", "I"),
            _make_example("5", "D"),
        ]
        rows = collect_attention_rows(
            model, examples, vocabulary, torch.device("cpu"), 3, "trained"
        )

        targets = {example.input_expression: example.target for example in examples}
        self.assertTrue(any(row["target_role"] == "power" for row in rows))
        self.assertTrue(
            any(
                row["input_expression"] == "5"
                and row["target_expression"] == "0"
                and row["target_char"] == "0"
                for row in rows
            )
        )
        self.assertEqual(
            {row["input_term_power"] for row in rows},
            {0, 1, 2},
        )
        self.assertTrue(all(0 <= row["attention_mass"] <= 1 for row in rows))
        self.assertTrue(
            all(
                row["input_term_character_count"] > 0
                and row["target_char"]
                == targets[row["input_expression"]][row["target_char_index"]]
                for row in rows
            )
        )

    def test_coefficient_pairs_are_only_original_heldout_polynomials(self) -> None:
        heldout = {
            "2*x^2+3*x+1",
            "-2*x^2+3*x+1",
            "2*x^2-3*x+1",
            "2*x^2+3*x+2",
        }
        pairs = _controlled_pairs(heldout, seed=13, limit=8)

        self.assertTrue(pairs)
        for pair in pairs:
            original = pair["original_expression"]
            variant = pair["variant_expression"]
            self.assertIn(original, heldout)
            self.assertIn(variant, heldout)
            self.assertEqual(len(original), len(variant))
            original_coefficients = parse_polynomial(original)
            variant_coefficients = parse_polynomial(variant)
            changed = [
                power
                for power in original_coefficients
                if original_coefficients[power] != variant_coefficients[power]
            ]
            self.assertEqual(changed, [pair["changed_power"]])
            self.assertEqual(original_coefficients.keys(), variant_coefficients.keys())

    def test_resample_donors_are_distinct_same_operation_and_same_length(self) -> None:
        examples = [
            _make_example("2*x+1", "D"),
            _make_example("3*x+1", "D"),
            _make_example("-x+1", "D"),
            _make_example("2*x^2+1", "D"),
            _make_example("2*x+1", "I"),
            _make_example("3*x+1", "I"),
        ]
        retained, donors = _eligible_resample_examples(examples, seed=7)

        self.assertTrue(retained)
        self.assertEqual(len(retained), len(donors))
        for example, donor in zip(retained, donors):
            self.assertIn(donor, examples)
            self.assertEqual(donor.operation, example.operation)
            self.assertEqual(len(donor.source), len(example.source))
            self.assertNotEqual(donor.input_expression, example.input_expression)

    def test_csv_writer_accepts_rows_with_different_fields(self) -> None:
        rows = [
            {"model": "trained", "analysis": "single_head"},
            {
                "model": "trained",
                "analysis": "cross_operation",
                "head_set_type": "random",
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "ablation.csv"
            _write_rows(path, rows)

            with path.open(newline="", encoding="utf-8") as csv_file:
                reader = csv.DictReader(csv_file)
                fieldnames = reader.fieldnames
                saved_rows = list(reader)

        self.assertIn("head_set_type", fieldnames)
        self.assertEqual(saved_rows[0]["head_set_type"], "")
        self.assertEqual(saved_rows[1]["head_set_type"], "random")


if __name__ == "__main__":
    unittest.main()
