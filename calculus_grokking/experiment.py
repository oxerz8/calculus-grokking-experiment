from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import time

import matplotlib
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from .data import (
    EOS_TOKEN,
    Example,
    Vocabulary,
    build_splits,
    equivalent_polynomials,
)
from .model import TinyCausalTransformer


IGNORE_INDEX = -100


def _encoded_batch(
    examples: list[Example],
    vocabulary: Vocabulary,
    max_sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs = torch.full(
        (len(examples), max_sequence_length - 1),
        vocabulary.pad_id,
        dtype=torch.long,
        device=device,
    )
    labels = torch.full_like(inputs, IGNORE_INDEX)
    for row, example in enumerate(examples):
        source = vocabulary.encode(example.source)
        target = vocabulary.encode(example.target) + [vocabulary.eos_id]
        sequence = source + target
        inputs[row, : len(sequence) - 1] = torch.tensor(
            sequence[:-1], dtype=torch.long, device=device
        )
        label_start = len(source) - 1
        labels[row, label_start : len(sequence) - 1] = torch.tensor(
            sequence[label_start + 1 :], dtype=torch.long, device=device
        )
    return inputs, labels, inputs.eq(vocabulary.pad_id)


@torch.no_grad()
def generate(
    model: TinyCausalTransformer,
    source: str,
    vocabulary: Vocabulary,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[str, list[int]]:
    model.eval()
    generated = vocabulary.encode(source)
    emitted: list[int] = []
    for _ in range(max_new_tokens):
        input_ids = torch.tensor([generated], dtype=torch.long, device=device)
        logits, _ = model(input_ids)
        next_logits = logits[0, -1].clone()
        next_logits[vocabulary.pad_id] = -torch.inf
        next_token = int(next_logits.argmax().item())
        emitted.append(next_token)
        if next_token == vocabulary.eos_id:
            break
        generated.append(next_token)
    return vocabulary.decode(emitted), emitted


@torch.no_grad()
def evaluate(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, float]:
    token_matches = 0
    token_slots = 0
    exact_matches = 0
    for example in examples:
        prediction, predicted_tokens = generate(
            model, example.source, vocabulary, max_new_tokens, device
        )
        expected_tokens = vocabulary.encode(example.target) + [vocabulary.eos_id]
        token_slots += max(len(predicted_tokens), len(expected_tokens))
        token_matches += sum(
            predicted_tokens[index] == expected_tokens[index]
            for index in range(min(len(predicted_tokens), len(expected_tokens)))
        )
        exact_matches += equivalent_polynomials(prediction, example.target)
    count = max(1, len(examples))
    return {
        "token_accuracy": token_matches / max(1, token_slots),
        "exact_accuracy": exact_matches / count,
    }


def save_metric_plot(metrics_path: Path, output_path: Path) -> None:
    with metrics_path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    if not rows:
        raise ValueError(f"no metric rows found in {metrics_path}")

    steps = np.asarray([int(row["step"]) for row in rows])
    figure, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    axes[0].plot(
        steps,
        [float(row["loss"]) for row in rows],
        color="tab:blue",
        marker="o",
        label="Training batch loss",
    )
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend(frameon=False)

    for axis, metric, title in (
        (axes[1], "token_accuracy", "Character-token accuracy"),
        (axes[2], "exact_accuracy", "Exact-expression accuracy"),
    ):
        axis.plot(
            steps,
            [float(row[f"train_{metric}"]) for row in rows],
            color="tab:blue",
            marker="o",
            label="Train probe",
        )
        axis.plot(
            steps,
            [float(row[f"held_out_{metric}"]) for row in rows],
            color="tab:orange",
            marker="o",
            label="Held-out probe",
        )
        axis.set_ylabel(title)
        axis.set_ylim(-0.02, 1.02)
        axis.legend(frameon=False)

    for axis in axes:
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Training step")
    figure.suptitle("Training and held-out metrics")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


@torch.no_grad()
def save_activations(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    output_dir: Path,
) -> None:
    values = collect_activations(model, examples, vocabulary, device)
    centered = values - values.mean(axis=0, keepdims=True)
    left, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    coordinates = np.zeros((len(examples), 2), dtype=np.float32)
    dimensions = min(2, len(singular_values))
    coordinates[:, :dimensions] = left[:, :dimensions] * singular_values[:dimensions]
    degrees = np.asarray([example.degree for example in examples])
    operations = np.asarray([example.operation for example in examples])
    signs = np.asarray([example.leading_coefficient_sign for example in examples])

    np.savez_compressed(
        output_dir / "activations.npz",
        activations=values,
        pca=coordinates,
        degree=degrees,
        operation=operations,
        leading_coefficient_sign=signs,
        input_expression=np.asarray([example.input_expression for example in examples]),
        source=np.asarray([example.source for example in examples]),
    )

    figure, axis = plt.subplots(figsize=(8, 6))
    scatter = None
    for operation, marker, label in (("D", "o", "Differentiation"), ("I", "^", "Integration")):
        selected = operations == operation
        if selected.any():
            scatter = axis.scatter(
                coordinates[selected, 0],
                coordinates[selected, 1],
                c=degrees[selected],
                cmap="viridis",
                marker=marker,
                alpha=0.8,
                label=label,
            )
    if scatter is not None:
        figure.colorbar(scatter, ax=axis, label="Input polynomial degree")
    axis.set_xlabel("Principal component 1")
    axis.set_ylabel("Principal component 2")
    axis.set_title("Held-out input-prefix activations")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "activations_pca.png", dpi=160)
    plt.close(figure)


@torch.no_grad()
def collect_activations(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    activations: list[np.ndarray] = []
    for example in examples:
        source_ids = torch.tensor(
            [vocabulary.encode(example.source)], dtype=torch.long, device=device
        )
        _, hidden = model(source_ids)
        activations.append(hidden[0, -1].cpu().numpy())
    return np.stack(activations)


def save_activation_trajectory(
    snapshots: np.ndarray,
    snapshot_steps: list[int],
    examples: list[Example],
    output_dir: Path,
) -> None:
    if snapshots.ndim != 3 or snapshots.shape[:2] != (len(snapshot_steps), len(examples)):
        raise ValueError("activation snapshots must have shape (steps, examples, features)")

    flattened = snapshots.reshape(-1, snapshots.shape[-1])
    mean = flattened.mean(axis=0, keepdims=True)
    centered = flattened - mean
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    dimensions = min(2, components.shape[0])
    coordinates = np.zeros((*snapshots.shape[:2], 2), dtype=np.float32)
    projected = centered @ components[:dimensions].T
    coordinates[..., :dimensions] = projected.reshape(
        len(snapshot_steps), len(examples), dimensions
    )
    degrees = np.asarray([example.degree for example in examples])
    operations = np.asarray([example.operation for example in examples])

    np.savez_compressed(
        output_dir / "activations_over_time.npz",
        steps=np.asarray(snapshot_steps),
        activations=snapshots,
        pca=coordinates,
        degree=degrees,
        operation=operations,
        input_expression=np.asarray([example.input_expression for example in examples]),
        source=np.asarray([example.source for example in examples]),
    )

    columns = min(4, len(snapshot_steps))
    rows = (len(snapshot_steps) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.2 * columns, 3.5 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    minimum, maximum = int(degrees.min()), int(degrees.max())
    if minimum == maximum:
        maximum += 1
    normalization = Normalize(vmin=minimum, vmax=maximum)
    scatter = None
    for index, step in enumerate(snapshot_steps):
        axis = axes.flat[index]
        for operation, marker in (("D", "o"), ("I", "^")):
            selected = operations == operation
            if selected.any():
                scatter = axis.scatter(
                    coordinates[index, selected, 0],
                    coordinates[index, selected, 1],
                    c=degrees[selected],
                    cmap="viridis",
                    norm=normalization,
                    marker=marker,
                    alpha=0.8,
                )
        axis.set_title(f"Step {step:,}")
        axis.grid(alpha=0.2)
    for axis in axes.flat[len(snapshot_steps) :]:
        axis.set_visible(False)

    for row in range(rows):
        axes[row, 0].set_ylabel("Principal component 2")
    for column in range(columns):
        axes[rows - 1, column].set_xlabel("Principal component 1")
    figure.legend(
        handles=(
            Line2D([], [], marker="o", linestyle="none", color="gray", label="Differentiation"),
            Line2D([], [], marker="^", linestyle="none", color="gray", label="Integration"),
        ),
        loc="upper right",
    )
    if scatter is not None:
        colorbar_axis = figure.add_axes([0.91, 0.15, 0.018, 0.7])
        figure.colorbar(
            scatter,
            cax=colorbar_axis,
            label="Input polynomial degree",
        )
    figure.suptitle("Held-out activations across training (shared PCA axes)")
    figure.subplots_adjust(left=0.08, right=0.88, bottom=0.08, top=0.9, wspace=0.2, hspace=0.35)
    figure.savefig(output_dir / "activations_pca_over_time.png", dpi=160)
    plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small transformer on polynomial differentiation and integration."
    )
    parser.add_argument("--output", type=Path, default=Path("runs/calculus-grokking"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--polynomials", type=int, default=256)
    parser.add_argument("--max-degree", type=int, default=5)
    parser.add_argument("--coefficient-bound", type=int, default=3)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--steps", type=int, default=25_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-size", type=int, default=32)
    parser.add_argument("--activation-every", type=int, default=1_000)
    parser.add_argument("--activation-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if (
        args.steps < 1
        or args.batch_size < 1
        or args.eval_every < 1
        or args.eval_size < 1
        or args.activation_every < 1
        or args.activation_size < 1
    ):
        raise SystemExit(
            "steps, batch-size, eval-every, eval-size, activation-every, "
            "and activation-size must be positive"
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    train_examples, held_out_examples = build_splits(
        n_polynomials=args.polynomials,
        max_degree=args.max_degree,
        coefficient_bound=args.coefficient_bound,
        train_fraction=args.train_fraction,
        seed=args.seed,
    )
    eval_rng = random.Random(args.seed + 1)
    train_probe = eval_rng.sample(train_examples, min(args.eval_size, len(train_examples)))
    held_out_probe = eval_rng.sample(
        held_out_examples, min(args.eval_size, len(held_out_examples))
    )
    activation_rng = random.Random(args.seed + 3)
    activation_probe = activation_rng.sample(
        held_out_examples, min(args.activation_size, len(held_out_examples))
    )
    vocabulary = Vocabulary()
    max_sequence_length = max(
        len(vocabulary.encode(example.source))
        + len(vocabulary.encode(example.target))
        + 1
        for example in train_examples + held_out_examples
    )
    max_new_tokens = max(
        len(vocabulary.encode(example.target)) + 1
        for example in train_examples + held_out_examples
    )
    model = TinyCausalTransformer(
        vocab_size=len(vocabulary.tokens),
        max_seq_len=max_sequence_length,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    batch_rng = random.Random(args.seed + 2)
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    activation_snapshots = [
        collect_activations(model, activation_probe, vocabulary, device)
    ]
    activation_steps = [0]

    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(
            metrics_file,
            fieldnames=(
                "step",
                "loss",
                "train_token_accuracy",
                "train_exact_accuracy",
                "held_out_token_accuracy",
                "held_out_exact_accuracy",
                "elapsed_seconds",
            ),
        )
        writer.writeheader()
        started = time.perf_counter()
        for step in range(1, args.steps + 1):
            model.train()
            batch = batch_rng.choices(train_examples, k=args.batch_size)
            inputs, labels, padding_mask = _encoded_batch(
                batch, vocabulary, max_sequence_length, device
            )
            logits, _ = model(inputs, key_padding_mask=padding_mask)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if step % args.eval_every == 0 or step == 1 or step == args.steps:
                train_metrics = evaluate(
                    model, train_probe, vocabulary, max_new_tokens, device
                )
                held_out_metrics = evaluate(
                    model, held_out_probe, vocabulary, max_new_tokens, device
                )
                row = {
                    "step": step,
                    "loss": float(loss.item()),
                    "train_token_accuracy": train_metrics["token_accuracy"],
                    "train_exact_accuracy": train_metrics["exact_accuracy"],
                    "held_out_token_accuracy": held_out_metrics["token_accuracy"],
                    "held_out_exact_accuracy": held_out_metrics["exact_accuracy"],
                    "elapsed_seconds": round(time.perf_counter() - started, 2),
                }
                writer.writerow(row)
                metrics_file.flush()
                print(
                    f"step {step:4d} loss {row['loss']:.4f} "
                    f"exact train/held-out "
                    f"{row['train_exact_accuracy']:.3f}/{row['held_out_exact_accuracy']:.3f}"
                )
            if step % args.activation_every == 0 or step == args.steps:
                activation_snapshots.append(
                    collect_activations(model, activation_probe, vocabulary, device)
                )
                activation_steps.append(step)

    save_metric_plot(metrics_path, output_dir / "metrics.png")
    torch.save(model.state_dict(), output_dir / "model.pt")
    save_activations(model, held_out_examples, vocabulary, device, output_dir)
    save_activation_trajectory(
        np.stack(activation_snapshots), activation_steps, activation_probe, output_dir
    )
    metadata = vars(args).copy()
    metadata["output"] = str(args.output)
    metadata["device_used"] = str(device)
    metadata["training_examples"] = len(train_examples)
    metadata["held_out_examples"] = len(held_out_examples)
    metadata["vocabulary_size"] = len(vocabulary.tokens)
    metadata["eos_token"] = EOS_TOKEN
    (output_dir / "run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved experiment artifacts to {output_dir}")
