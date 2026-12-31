from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import Example, Vocabulary, build_splits, equivalent_polynomials, parse_polynomial
from .experiment import generate_batch
from .model import TinyCausalTransformer


@dataclass(frozen=True)
class LabelTask:
    name: str
    class_count: int
    labels: dict[str, int]

    def display(self, encoded_label: int, coefficient_bound: int) -> str:
        if self.name == "operation":
            return ("D", "I")[encoded_label]
        if self.name == "degree":
            return str(encoded_label)
        if self.name.startswith("coefficient_x"):
            return str(encoded_label - coefficient_bound)
        return str(encoded_label)


@dataclass(frozen=True)
class ActivationPatch:
    stage: str
    mask: torch.Tensor
    values: torch.Tensor


def _example_key(example: Example) -> str:
    return f"{example.operation}:{example.input_expression}"


def _get_layers(model: TinyCausalTransformer) -> list[nn.Module]:
    if isinstance(model.transformer, nn.TransformerEncoder):
        return list(model.transformer.layers)
    return list(model.transformer)


def _stage_names(model: TinyCausalTransformer) -> list[str]:
    stages = ["embedding"]
    for index, _ in enumerate(_get_layers(model)):
        stages.extend((f"layer{index}_attention", f"layer{index}_mlp"))
    stages.append("final_layernorm")
    return stages


def _apply_patch(
    value: torch.Tensor, stage: str, patch: ActivationPatch | None
) -> torch.Tensor:
    if patch is None or patch.stage != stage:
        return value
    patched = value.clone()
    rows, positions = torch.where(patch.mask)
    patched[rows, positions] = patch.values[rows, positions]
    return patched


def _attention_contexts(
    layer: nn.Module,
    hidden: torch.Tensor,
    causal_mask: torch.Tensor,
    key_padding_mask: torch.Tensor | None,
    mean_ablation: tuple[torch.Tensor, int] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    attention = layer.self_attn
    if (
        not attention._qkv_same_embed_dim
        or attention.in_proj_weight is None
        or attention.bias_k is not None
        or attention.bias_v is not None
        or attention.add_zero_attn
    ):
        raise ValueError("analysis supports the project's standard self-attention layout")

    batch_size, sequence_length, embedding_width = hidden.shape
    head_count = attention.num_heads
    head_width = embedding_width // head_count
    query, key, value = F.linear(
        hidden, attention.in_proj_weight, attention.in_proj_bias
    ).chunk(3, dim=-1)

    def split_heads(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(
            batch_size, sequence_length, head_count, head_width
        ).transpose(1, 2)

    query = split_heads(query) * (head_width**-0.5)
    key = split_heads(key)
    value = split_heads(value)
    scores = torch.matmul(query, key.transpose(-2, -1))
    scores = scores.masked_fill(causal_mask[None, None, :, :], -torch.inf)
    if key_padding_mask is not None:
        scores = scores.masked_fill(
            key_padding_mask[:, None, None, :], -torch.inf
        )
    weights = torch.softmax(scores, dim=-1)
    contexts = torch.matmul(weights, value)
    if mean_ablation is not None:
        mean_values, head_index = mean_ablation
        contexts = contexts.clone()
        contexts[:, head_index, :, :] = mean_values[head_index].to(
            device=contexts.device, dtype=contexts.dtype
        )[None, None, :]
    merged = contexts.transpose(1, 2).reshape(
        batch_size, sequence_length, embedding_width
    )
    output = F.linear(merged, attention.out_proj.weight, attention.out_proj.bias)
    return output, contexts


@torch.no_grad()
def instrumented_forward(
    model: TinyCausalTransformer,
    input_ids: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    patch: ActivationPatch | None = None,
    mean_ablations: dict[
        tuple[str, int], tuple[torch.Tensor, int | None]
    ]
    | None = None,
    capture: bool = False,
    capture_components: bool = False,
) -> tuple[
    torch.Tensor,
    dict[str, torch.Tensor],
    dict[tuple[str, int], torch.Tensor],
]:
    """Run the model's pre-LN blocks explicitly so intermediate states are observable."""
    sequence_length = input_ids.shape[1]
    if sequence_length > model.max_seq_len:
        raise ValueError("input length exceeds the checkpoint's maximum sequence length")
    if position_ids is None:
        position_ids = torch.arange(
            sequence_length, device=input_ids.device
        ).unsqueeze(0)
    if position_ids.shape != input_ids.shape:
        raise ValueError("position_ids must match input_ids")

    hidden = model.token_embedding(input_ids) + model.position_embedding(position_ids)
    hidden = _apply_patch(hidden, "embedding", patch)
    stages = {"embedding": hidden} if capture else {}
    components: dict[tuple[str, int], torch.Tensor] = {}
    causal_mask = torch.triu(
        torch.ones(
            sequence_length,
            sequence_length,
            device=input_ids.device,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    for layer_index, layer in enumerate(_get_layers(model)):
        has_norms = hasattr(layer, "norm1") and hasattr(layer, "norm2")
        norm_first = has_norms and bool(getattr(layer, "norm_first", False))
        attention_input = layer.norm1(hidden) if norm_first else hidden
        attention_mean = (
            mean_ablations.get(("attention", layer_index))
            if mean_ablations
            else None
        )
        attention_output, head_contexts = _attention_contexts(
            layer,
            attention_input,
            causal_mask,
            key_padding_mask,
            attention_mean,
        )
        attention_residual = hidden + layer.dropout1(attention_output)
        if has_norms and not norm_first:
            attention_residual = layer.norm1(attention_residual)
        attention_stage = f"layer{layer_index}_attention"
        attention_residual = _apply_patch(attention_residual, attention_stage, patch)
        if capture:
            stages[attention_stage] = attention_residual
        if capture_components:
            components[("attention", layer_index)] = head_contexts

        mlp_input = layer.norm2(attention_residual) if norm_first else attention_residual
        mlp_branch = layer.linear2(
            layer.dropout(layer.activation(layer.linear1(mlp_input)))
        )
        mlp_branch = layer.dropout2(mlp_branch)
        if mean_ablations and ("mlp", layer_index) in mean_ablations:
            mlp_mean, _ = mean_ablations[("mlp", layer_index)]
            mlp_branch = mlp_mean.to(
                device=mlp_branch.device, dtype=mlp_branch.dtype
            )[None, None, :].expand_as(mlp_branch)
        if capture_components:
            components[("mlp", layer_index)] = mlp_branch

        hidden = attention_residual + mlp_branch
        if has_norms and not norm_first:
            hidden = layer.norm2(hidden)
        mlp_stage = f"layer{layer_index}_mlp"
        hidden = _apply_patch(hidden, mlp_stage, patch)
        if capture:
            stages[mlp_stage] = hidden

    hidden = model.output_norm(hidden)
    hidden = _apply_patch(hidden, "final_layernorm", patch)
    if capture:
        stages["final_layernorm"] = hidden
    return model.output(hidden), stages, components


def _encode_prompts(
    examples: list[Example], vocabulary: Vocabulary, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    encoded = [vocabulary.encode(example.source) for example in examples]
    lengths = [len(source) for source in encoded]
    width = max(lengths)
    input_ids = torch.full(
        (len(examples), width),
        vocabulary.pad_id,
        dtype=torch.long,
        device=device,
    )
    position_ids = torch.zeros_like(input_ids)
    for row, source in enumerate(encoded):
        input_ids[row, : len(source)] = torch.tensor(
            source, dtype=torch.long, device=device
        )
        position_ids[row, : len(source)] = torch.arange(
            len(source), dtype=torch.long, device=device
        )
    padding_mask = input_ids.eq(vocabulary.pad_id)
    return input_ids, padding_mask, position_ids, lengths


def collect_features(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    collected: dict[str, list[np.ndarray]] = {
        stage: [] for stage in _stage_names(model)
    }
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        input_ids, padding_mask, position_ids, lengths = _encode_prompts(
            batch, vocabulary, device
        )
        _, stages, _ = instrumented_forward(
            model,
            input_ids,
            padding_mask,
            position_ids,
            capture=True,
        )
        for stage, values in stages.items():
            selected = torch.stack(
                [values[row, lengths[row] - 1] for row in range(len(batch))]
            )
            collected[stage].append(selected.float().cpu().numpy())
    return {stage: np.concatenate(values, axis=0) for stage, values in collected.items()}


def collect_mean_ablation_values(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
) -> dict[tuple[str, int], torch.Tensor]:
    sums: dict[tuple[str, int], torch.Tensor] = {}
    valid_count = 0
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        input_ids, padding_mask, position_ids, _ = _encode_prompts(
            batch, vocabulary, device
        )
        _, _, components = instrumented_forward(
            model,
            input_ids,
            padding_mask,
            position_ids,
            capture_components=True,
        )
        valid = (~padding_mask).to(torch.float32)
        valid_count += int(valid.sum().item())
        for key, value in components.items():
            if key[0] == "attention":
                weighted = value * valid[:, None, :, None]
                total = weighted.sum(dim=(0, 2))
            else:
                total = (value * valid[:, :, None]).sum(dim=(0, 1))
            sums[key] = total if key not in sums else sums[key] + total
    return {key: value / valid_count for key, value in sums.items()}


def make_label_tasks(
    examples: list[Example], max_degree: int, coefficient_bound: int
) -> list[LabelTask]:
    task_labels: dict[str, dict[str, int]] = {
        "operation": {},
        "degree": {},
        **{f"coefficient_x{power}": {} for power in range(max_degree + 1)},
    }
    for example in examples:
        coefficients = parse_polynomial(example.input_expression)
        key = _example_key(example)
        task_labels["operation"][key] = 0 if example.operation == "D" else 1
        task_labels["degree"][key] = example.degree
        for power in range(max_degree + 1):
            coefficient = coefficients.get(power, 0)
            if coefficient.denominator != 1:
                raise ValueError("input polynomial coefficients must be integers")
            value = int(coefficient)
            if not -coefficient_bound <= value <= coefficient_bound:
                raise ValueError("input coefficient exceeds the configured bound")
            task_labels[f"coefficient_x{power}"][key] = value + coefficient_bound
    tasks: list[LabelTask] = []
    for name, labels in task_labels.items():
        class_count = (
            2
            if name == "operation"
            else max_degree + 1
            if name == "degree"
            else 2 * coefficient_bound + 1
        )
        tasks.append(
            LabelTask(name, class_count, labels)
        )
    return tasks


def _labels_for(
    task: LabelTask, examples: list[Example]
) -> np.ndarray:
    return np.asarray(
        [task.labels[_example_key(example)] for example in examples], dtype=np.int64
    )


def _shuffled_training_labels(
    task: LabelTask,
    examples: list[Example],
    labels: np.ndarray,
    seed: int,
) -> np.ndarray:
    rng = random.Random(seed)
    shuffled = labels.copy()
    if task.name == "operation":
        rng.shuffle(shuffled)
        return shuffled
    polynomial_order = list(dict.fromkeys(example.input_expression for example in examples))
    polynomial_labels: dict[str, int] = {}
    for index, example in enumerate(examples):
        polynomial_labels.setdefault(example.input_expression, int(labels[index]))
    values = list(polynomial_labels.values())
    rng.shuffle(values)
    shuffled_by_expression = dict(zip(polynomial_order, values))
    return np.asarray(
        [shuffled_by_expression[example.input_expression] for example in examples],
        dtype=np.int64,
    )


def fit_linear_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    class_count: int,
    device: torch.device,
    *,
    epochs: int = 100,
    learning_rate: float = 0.05,
    weight_decay: float = 1e-3,
) -> tuple[float, float]:
    if len(train_features) == 0 or len(test_features) == 0:
        raise ValueError("linear probes require nonempty train and test sets")
    mean = train_features.mean(axis=0, keepdims=True)
    scale = train_features.std(axis=0, keepdims=True)
    scale[scale < 1e-6] = 1.0
    train_x = torch.as_tensor(
        (train_features - mean) / scale, dtype=torch.float32, device=device
    )
    test_x = torch.as_tensor(
        (test_features - mean) / scale, dtype=torch.float32, device=device
    )
    train_y = torch.as_tensor(train_labels, dtype=torch.long, device=device)
    test_y = torch.as_tensor(test_labels, dtype=torch.long, device=device)
    probe = nn.Linear(train_x.shape[1], class_count).to(device)
    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(probe(train_x), train_y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        train_accuracy = (
            probe(train_x).argmax(dim=1).eq(train_y).float().mean().item()
        )
        test_accuracy = (
            probe(test_x).argmax(dim=1).eq(test_y).float().mean().item()
        )
    return train_accuracy, test_accuracy


def _majority_metrics(
    task: LabelTask,
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    coefficient_bound: int,
) -> tuple[int, str, float]:
    counts = np.bincount(train_labels, minlength=task.class_count)
    majority_class = int(counts.argmax())
    accuracy = float(np.mean(test_labels == majority_class))
    return (
        majority_class,
        task.display(majority_class, coefficient_bound),
        accuracy,
    )


def _probe_row(
    condition: str,
    stage: str,
    task: LabelTask,
    train_examples: list[Example],
    test_examples: list[Example],
    train_features: np.ndarray,
    test_features: np.ndarray,
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    coefficient_bound: int,
    device: torch.device,
    probe_epochs: int,
    probe_seed: int,
    train_operation: str,
    test_operation: str,
) -> dict[str, Any]:
    selected_train = np.asarray(
        [
            index
            for index, example in enumerate(train_examples)
            if train_operation == "all" or example.operation == train_operation
        ],
        dtype=np.int64,
    )
    selected_test = np.asarray(
        [
            index
            for index, example in enumerate(test_examples)
            if test_operation == "all" or example.operation == test_operation
        ],
        dtype=np.int64,
    )
    selected_train_labels = train_labels[selected_train]
    selected_test_labels = test_labels[selected_test]
    majority_class, majority_label, majority_accuracy = _majority_metrics(
        task,
        selected_train_labels,
        selected_test_labels,
        coefficient_bound,
    )
    torch.manual_seed(probe_seed)
    train_accuracy, test_accuracy = fit_linear_probe(
        train_features[selected_train],
        selected_train_labels,
        test_features[selected_test],
        selected_test_labels,
        task.class_count,
        device,
        epochs=probe_epochs,
    )
    return {
        "condition": condition,
        "stage": stage,
        "task": task.name,
        "train_operation": train_operation,
        "test_operation": test_operation,
        "train_examples": len(selected_train),
        "test_examples": len(selected_test),
        "probe_train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "majority_class": majority_label,
        "majority_baseline_accuracy": majority_accuracy,
        "probe_epochs": probe_epochs,
    }


def _make_plots(
    output_dir: Path,
    probe_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    patch_rows: list[dict[str, Any]],
    task_names: list[str],
    stage_names: list[str],
) -> None:
    conditions = ("trained", "untrained", "shuffled_labels")
    figure, axes = plt.subplots(
        1, len(conditions), figsize=(6 * len(conditions), 6), constrained_layout=True
    )
    for axis, condition in zip(axes, conditions):
        matrix = np.full((len(task_names), len(stage_names)), np.nan)
        baselines = np.full_like(matrix, np.nan)
        for row in probe_rows:
            if row["condition"] != condition or row["train_operation"] != "all":
                continue
            task_index = task_names.index(row["task"])
            stage_index = stage_names.index(row["stage"])
            matrix[task_index, stage_index] = row["test_accuracy"]
            baselines[task_index, stage_index] = row["majority_baseline_accuracy"]
        image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        for task_index in range(len(task_names)):
            for stage_index in range(len(stage_names)):
                if not np.isnan(matrix[task_index, stage_index]):
                    axis.text(
                        stage_index,
                        task_index,
                        f"{matrix[task_index, stage_index]:.2f}\n"
                        f"base {baselines[task_index, stage_index]:.2f}",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=7,
                    )
        axis.set_title(condition.replace("_", " "))
        axis.set_xticks(range(len(stage_names)), stage_names, rotation=45, ha="right")
        axis.set_yticks(range(len(task_names)), task_names)
    figure.colorbar(image, ax=axes, label="Held-out probe accuracy")
    figure.suptitle("Linear-probe readability (accuracy and majority baseline)")
    figure.savefig(output_dir / "probe_accuracy.png", dpi=150)
    plt.close(figure)

    transfer_rows = [
        row
        for row in probe_rows
        if row["condition"] == "trained" and row["train_operation"] != "all"
    ]
    figure, axes = plt.subplots(
        1, 2, figsize=(12, 6), sharey=True, constrained_layout=True
    )
    for axis, (train_operation, test_operation) in zip(
        axes, (("D", "I"), ("I", "D"))
    ):
        matrix = np.full((len(task_names), len(stage_names)), np.nan)
        for row in transfer_rows:
            if (
                row["train_operation"] == train_operation
                and row["test_operation"] == test_operation
            ):
                matrix[task_names.index(row["task"]), stage_names.index(row["stage"])] = (
                    row["test_accuracy"]
                )
        image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        for task_index in range(len(task_names)):
            for stage_index in range(len(stage_names)):
                if not np.isnan(matrix[task_index, stage_index]):
                    axis.text(
                        stage_index,
                        task_index,
                        f"{matrix[task_index, stage_index]:.2f}",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=7,
                    )
        axis.set_title(f"Train {train_operation}, test {test_operation}")
        axis.set_xticks(range(len(stage_names)), stage_names, rotation=45, ha="right")
        axis.set_yticks(range(len(task_names)), task_names)
    figure.colorbar(image, ax=axes, label="Held-out transfer accuracy")
    figure.suptitle("Cross-operation probe transfer")
    figure.savefig(output_dir / "probe_transfer.png", dpi=150)
    plt.close(figure)

    components = list(dict.fromkeys(row["component"] for row in ablation_rows))
    figure, axis = plt.subplots(figsize=(max(8, len(components) * 1.2), 5))
    width = 0.38
    positions = np.arange(len(components))
    for offset, operation in ((-width / 2, "D"), (width / 2, "I")):
        values = [
            next(
                row["exact_accuracy_drop"]
                for row in ablation_rows
                if row["component"] == component and row["operation"] == operation
            )
            for component in components
        ]
        axis.bar(positions + offset, values, width, label=operation)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(positions, components, rotation=35, ha="right")
    axis.set_ylabel("Baseline exact accuracy minus ablated accuracy")
    axis.set_title("Mean-ablation effect (positive means accuracy fell)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "ablation_accuracy_drop.png", dpi=150)
    plt.close(figure)

    patch_stages = list(dict.fromkeys(row["stage"] for row in patch_rows))
    figure, axis = plt.subplots(figsize=(max(8, len(patch_stages) * 1.2), 5))
    for offset, direction in ((-width / 2, "D recipient <- I donor"), (width / 2, "I recipient <- D donor")):
        values = [
            next(
                row["donor_first_token_rate"]
                for row in patch_rows
                if row["stage"] == stage and row["direction"] == direction
            )
            for stage in patch_stages
        ]
        axis.bar(np.arange(len(patch_stages)) + offset, values, width, label=direction)
    axis.set_xticks(np.arange(len(patch_stages)), patch_stages, rotation=35, ha="right")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Patched first token matches donor baseline")
    axis.set_title("Activation patching (only baseline-different pairs)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "patching_transfer.png", dpi=150)
    plt.close(figure)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write to {path.name}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _analysis_folder_name(step: int) -> str:
    return f"analysis_step_{step:08d}"


def _write_report(
    path: Path,
    checkpoint_path: Path,
    step: int,
    probe_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    patch_rows: list[dict[str, Any]],
    baseline_exact: dict[str, float],
) -> None:
    trained_probe_count = sum(row["condition"] == "trained" for row in probe_rows)
    untrained_probe_count = sum(row["condition"] == "untrained" for row in probe_rows)
    shuffled_probe_count = sum(
        row["condition"] == "shuffled_labels" for row in probe_rows
    )
    lines = [
        "# Checkpoint analysis",
        "",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- Training step: {step:,}",
        f"- Baseline held-out exact accuracy: "
        f"D {baseline_exact['D']:.3f}, I {baseline_exact['I']:.3f}",
        "",
        "## Information readable from activations",
        "",
        f"`probes.csv` contains {trained_probe_count} trained-model probe results, "
        f"{untrained_probe_count} untrained-copy controls, and "
        f"{shuffled_probe_count} shuffled-label controls. "
        "`probe_accuracy.png` compares held-out accuracy with the training-set "
        "majority-class baseline; `probe_transfer.png` shows D-to-I and I-to-D "
        "transfer. High probe accuracy supports linear readability on held-out "
        "polynomials, not that the model relies on the decoded feature.",
        "",
        "## Evidence from interventions",
        "",
        "`ablation.csv` reports the D/I exact-accuracy change after mean-ablating "
        "each attention head or MLP branch at every position. "
        "`patching.csv` reports how often a patched recipient's first answer "
        "token matches the donor run's unpatched first token, only for paired "
        "polynomials whose baseline first tokens differ.",
        "",
        "These interventions test causal effects on the measured outputs, but "
        "mean ablation and cross-operation patching can create out-of-distribution "
        "states. Their effects alone do not identify a complete mechanism or prove "
        "that a readable feature is the computation being used.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _select_checkpoint(run_dir: Path, checkpoint: Path | None) -> Path:
    if checkpoint is not None:
        selected = checkpoint.expanduser().resolve()
        if not selected.is_file():
            raise FileNotFoundError(f"checkpoint not found: {selected}")
        return selected
    candidates: list[tuple[int, Path]] = []
    for candidate in (run_dir / "checkpoints").glob("step_*.pt"):
        try:
            step = int(candidate.stem.removeprefix("step_"))
        except ValueError:
            continue
        candidates.append((step, candidate))
    if not candidates:
        raise FileNotFoundError(f"no step_*.pt checkpoint found under {run_dir}")
    return max(candidates, key=lambda item: item[0])[1].resolve()


def _new_model(configuration: dict[str, Any]) -> TinyCausalTransformer:
    return TinyCausalTransformer(
        vocab_size=len(Vocabulary().tokens),
        max_seq_len=int(configuration["max_sequence_length"]),
        d_model=int(configuration["d_model"]),
        n_heads=int(configuration["heads"]),
        n_layers=int(configuration["num_layers"]),
        dropout=float(configuration["dropout"]),
        layer_norm=bool(configuration["layer_norm"]),
        activation=str(configuration["activation"]),
        ff_width=int(configuration["ff_width"]),
    )


def _new_output_directory(run_dir: Path, step: int, requested: Path | None) -> Path:
    base = requested or (run_dir / _analysis_folder_name(step))
    output_dir = base.expanduser().resolve()
    suffix = 2
    while output_dir.exists():
        output_dir = output_dir.with_name(f"{output_dir.name}_run{suffix}")
        suffix += 1
    output_dir.mkdir(parents=True)
    return output_dir


def _mean_ablation_map(
    means: dict[tuple[str, int], torch.Tensor],
    component: str,
    layer_index: int,
    head_index: int | None,
) -> dict[tuple[str, int], tuple[torch.Tensor, int | None]]:
    if component == "attention":
        key = ("attention", layer_index)
        value = means[key]
        if head_index is None:
            raise ValueError("attention-head ablation requires a head index")
        return {key: (value, head_index)}
    return {("mlp", layer_index): (means[("mlp", layer_index)], None)}


def _make_input_batch(
    examples: list[Example], vocabulary: Vocabulary, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    return _encode_prompts(examples, vocabulary, device)


@torch.no_grad()
def _generate_instrumented(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    max_new_tokens: int,
    device: torch.device,
    batch_size: int,
    mean_ablations: dict[tuple[str, int], torch.Tensor] | None = None,
) -> list[str]:
    predictions: list[str] = []
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        input_ids, padding_mask, position_ids, lengths = _make_input_batch(
            batch, vocabulary, device
        )
        logits, _, _ = instrumented_forward(
            model,
            input_ids,
            padding_mask,
            position_ids,
            mean_ablations=mean_ablations,
        )
        row_positions = torch.as_tensor(lengths, device=device).sub(1)
        next_logits = logits[
            torch.arange(len(batch), device=device), row_positions
        ].clone()
        emitted: list[list[int]] = [[] for _ in batch]
        finished = torch.zeros(len(batch), dtype=torch.bool, device=device)
        generated_counts = torch.zeros(len(batch), dtype=torch.long, device=device)
        for token_index in range(max_new_tokens):
            next_logits[:, vocabulary.pad_id] = -torch.inf
            next_tokens = next_logits.argmax(dim=-1)
            active = ~finished
            for row, token in enumerate(next_tokens.tolist()):
                if active[row]:
                    emitted[row].append(token)
            finished |= active & next_tokens.eq(vocabulary.eos_id)
            if bool(finished.all()) or token_index + 1 == max_new_tokens:
                break
            generated_counts += active.long()
            input_ids = torch.cat(
                (
                    input_ids,
                    torch.where(active, next_tokens, vocabulary.pad_id).unsqueeze(1),
                ),
                dim=1,
            )
            padding_mask = torch.cat((padding_mask, (~active).unsqueeze(1)), dim=1)
            next_positions = torch.where(
                active, torch.as_tensor(lengths, device=device) + generated_counts - 1, 0
            )
            position_ids = torch.cat((position_ids, next_positions.unsqueeze(1)), dim=1)
            logits, _, _ = instrumented_forward(
                model,
                input_ids,
                padding_mask,
                position_ids,
                mean_ablations=mean_ablations,
            )
            next_logits = logits[:, -1, :].clone()
        predictions.extend([vocabulary.decode(tokens) for tokens in emitted])
    return predictions


def _exact_by_operation(
    examples: list[Example], predictions: list[str]
) -> dict[str, float]:
    result: dict[str, float] = {}
    for operation in ("D", "I"):
        indices = [
            index
            for index, example in enumerate(examples)
            if example.operation == operation
        ]
        result[operation] = float(
            np.mean(
                [
                    equivalent_polynomials(
                        predictions[index], examples[index].target
                    )
                    for index in indices
                ]
            )
        )
    return result


@torch.no_grad()
def _patching_results(
    model: TinyCausalTransformer,
    held_out_examples: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
    stage_names: list[str],
) -> list[dict[str, Any]]:
    pairs: dict[str, dict[str, Example]] = {}
    for example in held_out_examples:
        pairs.setdefault(example.input_expression, {})[example.operation] = example
    complete_pairs = [
        (values["D"], values["I"])
        for _, values in sorted(pairs.items())
        if set(values) == {"D", "I"}
    ]
    results: list[dict[str, Any]] = []
    for start in range(0, len(complete_pairs), batch_size):
        batch_pairs = complete_pairs[start : start + batch_size]
        d_examples = [pair[0] for pair in batch_pairs]
        i_examples = [pair[1] for pair in batch_pairs]
        combined = d_examples + i_examples
        input_ids, padding_mask, position_ids, lengths = _encode_prompts(
            combined, vocabulary, device
        )
        logits, stages, _ = instrumented_forward(
            model, input_ids, padding_mask, position_ids, capture=True
        )
        row_ids = torch.arange(len(combined), device=device)
        equals_positions = torch.as_tensor(lengths, device=device).sub(1)
        base_tokens = logits[row_ids, equals_positions].argmax(dim=-1)
        count = len(batch_pairs)
        d_tokens = base_tokens[:count]
        i_tokens = base_tokens[count:]
        eligible = d_tokens.ne(i_tokens)
        for stage in stage_names:
            stage_values = stages[stage]
            d_donors = stage_values[count:]
            i_donors = stage_values[:count]
            for direction, recipients, donors, donor_tokens in (
                ("D recipient <- I donor", d_examples, d_donors, i_tokens),
                ("I recipient <- D donor", i_examples, i_donors, d_tokens),
            ):
                recipient_ids, recipient_padding, recipient_positions, rec_lengths = (
                    _encode_prompts(recipients, vocabulary, device)
                )
                mask = torch.zeros_like(recipient_ids, dtype=torch.bool)
                recipient_eq_positions = torch.as_tensor(
                    rec_lengths, device=device
                ).sub(1)
                mask[torch.arange(count, device=device), recipient_eq_positions] = True
                values = torch.zeros(
                    (*recipient_ids.shape, stage_values.shape[-1]),
                    dtype=stage_values.dtype,
                    device=device,
                )
                values[torch.arange(count, device=device), recipient_eq_positions] = (
                    donors[
                        torch.arange(count, device=device),
                        equals_positions[count:] if direction.startswith("D") else equals_positions[:count],
                    ]
                )
                patched_logits, _, _ = instrumented_forward(
                    model,
                    recipient_ids,
                    recipient_padding,
                    recipient_positions,
                    patch=ActivationPatch(stage, mask, values),
                )
                patched_tokens = patched_logits[
                    torch.arange(count, device=device), recipient_eq_positions
                ].argmax(dim=-1)
                directional_eligible = eligible
                denominator = int(directional_eligible.sum().item())
                matches_donor = int(
                    (
                        patched_tokens.eq(donor_tokens)
                        & directional_eligible
                    ).sum().item()
                )
                changed = int(
                    (
                        patched_tokens.ne(
                            d_tokens if direction.startswith("D") else i_tokens
                        )
                        & directional_eligible
                    ).sum().item()
                )
                results.append(
                    {
                        "stage": stage,
                        "direction": direction,
                        "paired_polynomials": count,
                        "eligible_different_baseline_tokens": denominator,
                        "patched_tokens_matching_donor": matches_donor,
                        "donor_first_token_rate": (
                            matches_donor / denominator if denominator else math.nan
                        ),
                        "recipient_token_changed": changed,
                        "recipient_change_rate": (
                            changed / denominator if denominator else math.nan
                        ),
                    }
                )
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in results:
        key = (row["stage"], row["direction"])
        target = grouped.setdefault(
            key,
            {
                "stage": row["stage"],
                "direction": row["direction"],
                "paired_polynomials": 0,
                "eligible_different_baseline_tokens": 0,
                "patched_tokens_matching_donor": 0,
                "recipient_token_changed": 0,
            },
        )
        for column in (
            "paired_polynomials",
            "eligible_different_baseline_tokens",
            "patched_tokens_matching_donor",
            "recipient_token_changed",
        ):
            target[column] += row[column]
    combined_results = []
    for row in grouped.values():
        denominator = row["eligible_different_baseline_tokens"]
        row["donor_first_token_rate"] = (
            row["patched_tokens_matching_donor"] / denominator
            if denominator
            else math.nan
        )
        row["recipient_change_rate"] = (
            row["recipient_token_changed"] / denominator if denominator else math.nan
        )
        combined_results.append(row)
    return combined_results


def _save_probe_results(
    model: TinyCausalTransformer,
    untrained_model: TinyCausalTransformer,
    train_examples: list[Example],
    held_out_examples: list[Example],
    tasks: list[LabelTask],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
    probe_epochs: int,
    probe_seed: int,
    coefficient_bound: int,
) -> list[dict[str, Any]]:
    train_features = collect_features(
        model, train_examples, vocabulary, device, batch_size
    )
    test_features = collect_features(
        model, held_out_examples, vocabulary, device, batch_size
    )
    untrained_train_features = collect_features(
        untrained_model, train_examples, vocabulary, device, batch_size
    )
    untrained_test_features = collect_features(
        untrained_model, held_out_examples, vocabulary, device, batch_size
    )
    stage_names = _stage_names(model)
    rows: list[dict[str, Any]] = []
    for stage_index, stage in enumerate(stage_names):
        for task_index, task in enumerate(tasks):
            train_labels = _labels_for(task, train_examples)
            test_labels = _labels_for(task, held_out_examples)
            rows.append(
                _probe_row(
                    "trained",
                    stage,
                    task,
                    train_examples,
                    held_out_examples,
                    train_features[stage],
                    test_features[stage],
                    train_labels,
                    test_labels,
                    coefficient_bound,
                    device,
                    probe_epochs,
                    probe_seed + stage_index * 100 + task_index,
                    "all",
                    "all",
                )
            )
            rows.append(
                _probe_row(
                    "untrained",
                    stage,
                    task,
                    train_examples,
                    held_out_examples,
                    untrained_train_features[stage],
                    untrained_test_features[stage],
                    train_labels,
                    test_labels,
                    coefficient_bound,
                    device,
                    probe_epochs,
                    probe_seed + 10_000 + stage_index * 100 + task_index,
                    "all",
                    "all",
                )
            )
            shuffled_labels = _shuffled_training_labels(
                task,
                train_examples,
                train_labels,
                probe_seed + stage_index * 100 + task_index,
            )
            rows.append(
                _probe_row(
                    "shuffled_labels",
                    stage,
                    task,
                    train_examples,
                    held_out_examples,
                    train_features[stage],
                    test_features[stage],
                    shuffled_labels,
                    test_labels,
                    coefficient_bound,
                    device,
                    probe_epochs,
                    probe_seed + 20_000 + stage_index * 100 + task_index,
                    "all",
                    "all",
                )
            )

            for train_operation, test_operation in (("D", "I"), ("I", "D")):
                rows.append(
                    _probe_row(
                        "trained",
                        stage,
                        task,
                        train_examples,
                        held_out_examples,
                        train_features[stage],
                        test_features[stage],
                        train_labels,
                        test_labels,
                        coefficient_bound,
                        device,
                        probe_epochs,
                        probe_seed
                        + 30_000
                        + stage_index * 1_000
                        + task_index * 10
                        + (0 if train_operation == "D" else 1),
                        train_operation,
                        test_operation,
                    )
                )
    return rows


def _analysis(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    checkpoint_path = _select_checkpoint(run_dir, args.checkpoint)
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("expected a training checkpoint with model_state_dict")
    configuration = checkpoint.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("checkpoint does not contain its run configuration")
    step = int(checkpoint["step"])
    expected_path = run_dir / "checkpoints" / f"step_{step:08d}.pt"
    if checkpoint_path.resolve() != expected_path.resolve():
        raise ValueError(
            "checkpoint does not belong to the supplied run directory; "
            f"expected {expected_path}"
        )

    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    seed = int(configuration["seed"])
    max_degree = int(configuration["max_degree"])
    coefficient_bound = int(configuration["coefficient_bound"])
    if not bool(configuration.get("equals_delimiter", False)):
        raise ValueError("checkpoint was not trained with the '=' prompt delimiter")

    train_examples, held_out_examples = build_splits(
        n_polynomials=int(configuration["num_polys"]),
        max_degree=max_degree,
        coefficient_bound=coefficient_bound,
        train_fraction=float(configuration["train_fraction"]),
        seed=seed,
        term_probability=float(configuration["term_probability"]),
        equals_delimiter=True,
    )
    if any(not example.source.endswith("=") for example in train_examples + held_out_examples):
        raise ValueError("regenerated prompts do not end in '='")
    train_polynomials = {example.input_expression for example in train_examples}
    test_polynomials = {example.input_expression for example in held_out_examples}
    if train_polynomials & test_polynomials:
        raise ValueError("polynomial leakage across the regenerated train/test split")
    vocabulary = Vocabulary()
    if configuration.get("vocabulary") != vocabulary.tokens:
        raise ValueError("checkpoint vocabulary does not match the current source code")

    model = _new_model(configuration)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    torch.manual_seed(seed)
    untrained_model = _new_model(configuration).to(device).eval()

    output_base = args.output_dir or (run_dir / _analysis_folder_name(step))
    if args.require_drive:
        drive_root = Path("/content/drive/MyDrive").resolve()
        if not drive_root.is_dir():
            raise SystemExit("Google Drive is not mounted at /content/drive/MyDrive")
        if not checkpoint_path.is_relative_to(drive_root):
            raise SystemExit("the selected checkpoint is not inside mounted Google Drive")
        if not output_base.expanduser().resolve().is_relative_to(drive_root):
            raise SystemExit("analysis output must be inside mounted Google Drive")
    output_dir = _new_output_directory(run_dir, step, args.output_dir)

    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Checkpoint step: {step:,}")
    print(f"Device: {device}")
    print(f"Analysis output: {output_dir}")
    print("Model weights will only be read; no optimizer or training loop is used.")
    print("The untrained control is reinitialized using the checkpoint's saved seed.")
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "status": "running",
                "checkpoint": str(checkpoint_path),
                "checkpoint_step": step,
                "configuration": configuration,
                "model_weights_modified": False,
                "optimizer_state_restored_or_used": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    vocabulary_ids = vocabulary
    max_new_tokens = max(
        len(vocabulary_ids.encode(example.target)) + 1
        for example in train_examples + held_out_examples
    )
    test_batch = held_out_examples[: min(args.batch_size, len(held_out_examples))]
    test_inputs, test_padding, test_positions, _ = _encode_prompts(
        test_batch, vocabulary, device
    )
    native_logits, _ = model(
        test_inputs,
        key_padding_mask=test_padding,
        position_ids=test_positions,
    )
    instrumented_logits, _, _ = instrumented_forward(
        model, test_inputs, test_padding, test_positions
    )
    torch.testing.assert_close(
        instrumented_logits, native_logits, rtol=3e-5, atol=3e-5
    )
    native_predictions, _ = generate_batch(
        model,
        [example.source for example in test_batch],
        vocabulary,
        max_new_tokens,
        device,
    )
    instrumented_predictions = _generate_instrumented(
        model,
        test_batch,
        vocabulary,
        max_new_tokens,
        device,
        args.batch_size,
    )
    if native_predictions != instrumented_predictions:
        raise RuntimeError(
            "instrumented greedy outputs differ from the checkpoint model; "
            "ablation and patching were not run"
        )
    print("Instrumentation check passed: logits and greedy outputs match.")

    tasks = make_label_tasks(
        train_examples + held_out_examples, max_degree, coefficient_bound
    )
    print("Collecting activations and fitting linear probes...")
    probe_rows = _save_probe_results(
        model,
        untrained_model,
        train_examples,
        held_out_examples,
        tasks,
        vocabulary,
        device,
        args.batch_size,
        args.probe_epochs,
        seed + 5_000,
        coefficient_bound,
    )
    _write_csv(output_dir / "probes.csv", probe_rows)
    stage_names = _stage_names(model)

    mean_values = collect_mean_ablation_values(
        model, train_examples, vocabulary, device, args.batch_size
    )
    print("Running held-out baseline and mean-ablation evaluations...")
    held_out_predictions = _generate_instrumented(
        model,
        held_out_examples,
        vocabulary,
        max_new_tokens,
        device,
        args.batch_size,
    )
    baseline_exact = _exact_by_operation(held_out_examples, held_out_predictions)
    ablation_rows: list[dict[str, Any]] = []
    for layer_index, layer in enumerate(_get_layers(model)):
        for head_index in range(layer.self_attn.num_heads):
            ablations = _mean_ablation_map(
                mean_values, "attention", layer_index, head_index
            )
            predictions = _generate_instrumented(
                model,
                held_out_examples,
                vocabulary,
                max_new_tokens,
                device,
                args.batch_size,
                ablations,
            )
            accuracies = _exact_by_operation(held_out_examples, predictions)
            component = f"layer{layer_index}_head{head_index}"
            for operation in ("D", "I"):
                ablation_rows.append(
                    {
                        "component": component,
                        "operation": operation,
                        "baseline_exact_accuracy": baseline_exact[operation],
                        "ablated_exact_accuracy": accuracies[operation],
                        "exact_accuracy_drop": (
                            baseline_exact[operation] - accuracies[operation]
                        ),
                    }
                )
        predictions = _generate_instrumented(
            model,
            held_out_examples,
            vocabulary,
            max_new_tokens,
            device,
            args.batch_size,
            _mean_ablation_map(mean_values, "mlp", layer_index, None),
        )
        accuracies = _exact_by_operation(held_out_examples, predictions)
        for operation in ("D", "I"):
            ablation_rows.append(
                {
                    "component": f"layer{layer_index}_mlp",
                    "operation": operation,
                    "baseline_exact_accuracy": baseline_exact[operation],
                    "ablated_exact_accuracy": accuracies[operation],
                    "exact_accuracy_drop": (
                        baseline_exact[operation] - accuracies[operation]
                    ),
                }
            )
    _write_csv(output_dir / "ablation.csv", ablation_rows)

    print("Running paired D/I activation patching...")
    patch_rows = _patching_results(
        model,
        held_out_examples,
        vocabulary,
        device,
        args.batch_size,
        stage_names,
    )
    _write_csv(output_dir / "patching.csv", patch_rows)
    _make_plots(
        output_dir,
        probe_rows,
        ablation_rows,
        patch_rows,
        [task.name for task in tasks],
        stage_names,
    )
    summary = {
        "status": "complete",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": step,
        "configuration": configuration,
        "device": str(device),
        "run_seed": seed,
        "train_polynomial_count": len(train_polynomials),
        "held_out_polynomial_count": len(test_polynomials),
        "train_example_count": len(train_examples),
        "held_out_example_count": len(held_out_examples),
        "model_weights_modified": False,
        "optimizer_state_restored_or_used": False,
        "probe_epochs": args.probe_epochs,
        "probe_learning_rate": 0.05,
        "probe_weight_decay": 1e-3,
        "baseline_held_out_exact_accuracy": baseline_exact,
        "interpretation_notes": [
            "Probe accuracy indicates linear readability, not causal use.",
            "Ablation and patching are activation interventions; they do not alone establish a mechanism.",
            "Mean ablation values are estimated from valid token positions in training-polynomial prompts.",
            "Patching rates use only held-out polynomial pairs whose baseline first tokens differ.",
            "Patching success means the patched recipient's first token equals the donor's unpatched first token.",
        ],
        "created_unix_seconds": time.time(),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_report(
        output_dir / "analysis_report.md",
        checkpoint_path,
        step,
        probe_rows,
        ablation_rows,
        patch_rows,
        baseline_exact,
    )
    print(f"Analysis complete. Artifacts saved to {output_dir}")
    return output_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only mechanistic analysis of a saved calculus grokking checkpoint."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--probe-epochs", type=int, default=100)
    parser.add_argument("--require-drive", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.probe_epochs < 1:
        parser.error("batch-size and probe-epochs must be positive")
    return args


def main() -> None:
    _analysis(_parse_args())


if __name__ == "__main__":
    main()
