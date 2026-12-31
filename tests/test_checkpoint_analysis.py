from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch

from calculus_grokking.analyze_checkpoint import (
    ActivationPatch,
    _analysis,
    _new_model,
    _encode_prompts,
    _select_checkpoint,
    collect_mean_ablation_values,
    instrumented_forward,
    make_label_tasks,
)
from calculus_grokking.data import Vocabulary, build_splits
from calculus_grokking.model import TinyCausalTransformer


class CheckpointAnalysisTests(unittest.TestCase):
    def _model(self) -> tuple[TinyCausalTransformer, Vocabulary]:
        vocabulary = Vocabulary()
        model = TinyCausalTransformer(
            vocab_size=len(vocabulary.tokens),
            max_seq_len=64,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0,
            layer_norm=True,
            activation="relu",
            ff_width=32,
        ).eval()
        return model, vocabulary

    def test_instrumented_forward_matches_checkpoint_forward_and_captures_stages(self) -> None:
        model, vocabulary = self._model()
        examples, _ = build_splits(n_polynomials=8, seed=5)
        batch = examples[:5]
        input_ids, padding_mask, position_ids, _ = _encode_prompts(
            batch, vocabulary, torch.device("cpu")
        )

        expected_logits, _ = model(
            input_ids,
            key_padding_mask=padding_mask,
            position_ids=position_ids,
        )
        actual_logits, stages, components = instrumented_forward(
            model,
            input_ids,
            padding_mask,
            position_ids,
            capture=True,
            capture_components=True,
        )

        torch.testing.assert_close(actual_logits, expected_logits, rtol=3e-5, atol=3e-5)
        self.assertEqual(
            set(stages),
            {"embedding", "layer0_attention", "layer0_mlp", "final_layernorm"},
        )
        self.assertEqual(components[("attention", 0)].shape, (5, 4, input_ids.shape[1], 4))
        self.assertEqual(components[("mlp", 0)].shape, (5, input_ids.shape[1], 16))

    def test_probe_labels_include_zero_coefficients_and_both_operations(self) -> None:
        training, held_out = build_splits(n_polynomials=20, seed=11)
        tasks = make_label_tasks(training + held_out, max_degree=5, coefficient_bound=3)
        by_name = {task.name: task for task in tasks}
        self.assertEqual(
            set(by_name),
            {
                "operation",
                "degree",
                "coefficient_x0",
                "coefficient_x1",
                "coefficient_x2",
                "coefficient_x3",
                "coefficient_x4",
                "coefficient_x5",
            },
        )
        constant_task = by_name["coefficient_x0"]
        self.assertIn(3, constant_task.labels.values())
        self.assertIn(0, by_name["operation"].labels.values())
        self.assertIn(1, by_name["operation"].labels.values())

    def test_mean_ablation_statistics_cover_attention_heads_and_mlp(self) -> None:
        model, vocabulary = self._model()
        examples, _ = build_splits(n_polynomials=8, seed=17)
        means = collect_mean_ablation_values(
            model, examples, vocabulary, torch.device("cpu"), batch_size=4
        )
        self.assertEqual(set(means), {("attention", 0), ("mlp", 0)})
        self.assertEqual(means[("attention", 0)].shape, (4, 4))
        self.assertEqual(means[("mlp", 0)].shape, (16,))

    def test_patch_changes_only_the_requested_equals_position_vector(self) -> None:
        model, vocabulary = self._model()
        examples, _ = build_splits(n_polynomials=8, seed=23)
        batch = examples[:2]
        input_ids, padding_mask, position_ids, lengths = _encode_prompts(
            batch, vocabulary, torch.device("cpu")
        )
        _, clean_stages, _ = instrumented_forward(
            model, input_ids, padding_mask, position_ids, capture=True
        )
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        equal_positions = torch.tensor([length - 1 for length in lengths])
        mask[torch.arange(len(batch)), equal_positions] = True
        donor = clean_stages["embedding"].flip(0)
        patch = ActivationPatch("embedding", mask, donor)
        _, patched_stages, _ = instrumented_forward(
            model,
            input_ids,
            padding_mask,
            position_ids,
            patch=patch,
            capture=True,
        )
        for row, equal_position in enumerate(equal_positions.tolist()):
            self.assertTrue(
                torch.equal(
                    patched_stages["embedding"][row, equal_position],
                    donor[row, equal_position],
                )
            )
            self.assertTrue(
                torch.equal(
                    patched_stages["embedding"][row, 0],
                    clean_stages["embedding"][row, 0],
                )
            )

    def test_checkpoint_selection_uses_highest_saved_step(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            checkpoints = run_dir / "checkpoints"
            checkpoints.mkdir()
            for step in (24_000, 25_000):
                (checkpoints / f"step_{step:08d}.pt").touch()
            selected = _select_checkpoint(run_dir, None)
        self.assertEqual(selected.name, "step_00025000.pt")

    def test_tiny_checkpoint_analysis_writes_drive_style_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory) / "tiny_run"
            checkpoint_dir = run_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True)
            train, held_out = build_splits(
                n_polynomials=10,
                max_degree=2,
                coefficient_bound=1,
                train_fraction=0.8,
                seed=29,
            )
            vocabulary = Vocabulary()
            max_new_tokens = max(
                len(vocabulary.encode(example.target)) + 1
                for example in train + held_out
            )
            max_sequence_length = max(
                len(vocabulary.encode(example.source)) for example in train + held_out
            ) + max_new_tokens
            configuration = {
                "seed": 29,
                "num_polys": 10,
                "max_degree": 2,
                "coefficient_bound": 1,
                "term_probability": 0.55,
                "train_fraction": 0.8,
                "equals_delimiter": True,
                "max_sequence_length": max_sequence_length,
                "d_model": 8,
                "heads": 2,
                "num_layers": 1,
                "dropout": 0.0,
                "layer_norm": True,
                "activation": "relu",
                "ff_width": 16,
                "vocabulary": vocabulary.tokens,
            }
            torch.manual_seed(29)
            model = _new_model(configuration)
            checkpoint_path = checkpoint_dir / "step_00000004.pt"
            torch.save(
                {
                    "step": 4,
                    "configuration": configuration,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
            output = _analysis(
                SimpleNamespace(
                    run_dir=run_dir,
                    checkpoint=None,
                    output_dir=None,
                    device="cpu",
                    batch_size=4,
                    probe_epochs=2,
                    require_drive=False,
                )
            )
            self.assertTrue((output / "summary.json").is_file())
            self.assertTrue((output / "analysis_report.md").is_file())
            self.assertTrue((output / "probes.csv").is_file())
            self.assertTrue((output / "ablation.csv").is_file())
            self.assertTrue((output / "patching.csv").is_file())
            self.assertTrue((output / "probe_accuracy.png").is_file())
            self.assertTrue((output / "ablation_accuracy_drop.png").is_file())
            self.assertTrue((output / "patching_transfer.png").is_file())


if __name__ == "__main__":
    unittest.main()
