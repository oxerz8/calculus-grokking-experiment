from __future__ import annotations

import argparse
import csv
import json
import math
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
    Example,
    Vocabulary,
    build_splits,
    equivalent_polynomials,
)
from .model import TinyCausalTransformer


IGNORE_INDEX = -100


def _save_figure(figure: plt.Figure, output_path: Path) -> None:
    temporary_path = output_path.with_name(
        f"{output_path.stem}.tmp{output_path.suffix}"
    )
    figure.savefig(temporary_path, dpi=160)
    temporary_path.replace(output_path)


def _save_npz(output_path: Path, **arrays: np.ndarray) -> None:
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("wb") as output_file:
        np.savez_compressed(output_file, **arrays)
    temporary_path.replace(output_path)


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
def generate_batch(
    model: TinyCausalTransformer,
    sources: list[str],
    vocabulary: Vocabulary,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[str], list[list[int]]]:
    model.eval()
    prompts = [vocabulary.encode(source) for source in sources]
    if not prompts:
        return [], []

    prompt_lengths = torch.tensor(
        [len(prompt) for prompt in prompts], dtype=torch.long, device=device
    )
    prompt_width = int(prompt_lengths.max().item())
    input_ids = torch.full(
        (len(prompts), prompt_width),
        vocabulary.pad_id,
        dtype=torch.long,
        device=device,
    )
    position_ids = torch.zeros_like(input_ids)
    for row, prompt in enumerate(prompts):
        input_ids[row, : len(prompt)] = torch.tensor(
            prompt, dtype=torch.long, device=device
        )
        position_ids[row, : len(prompt)] = torch.arange(
            len(prompt), dtype=torch.long, device=device
        )
    padding_mask = input_ids.eq(vocabulary.pad_id)
    logits, _ = model(
        input_ids,
        key_padding_mask=padding_mask,
        position_ids=position_ids,
    )
    last_prompt_positions = (prompt_lengths - 1).view(-1, 1, 1)
    next_logits = logits.gather(
        1, last_prompt_positions.expand(-1, 1, logits.shape[-1])
    )[:, 0, :]

    emitted: list[list[int]] = [[] for _ in prompts]
    finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    generated_counts = torch.zeros_like(prompt_lengths)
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
            active, prompt_lengths + generated_counts - 1, 0
        )
        position_ids = torch.cat((position_ids, next_positions.unsqueeze(1)), dim=1)
        logits, _ = model(
            input_ids,
            key_padding_mask=padding_mask,
            position_ids=position_ids,
        )
        next_logits = logits[:, -1, :]

    return [vocabulary.decode(tokens) for tokens in emitted], emitted


@torch.no_grad()
def evaluate(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    max_new_tokens: int,
    max_sequence_length: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    model.eval()
    totals = {
        operation: {
            "loss": 0.0,
            "target_tokens": 0,
            "token_matches": 0,
            "token_slots": 0,
            "exact_matches": 0,
            "examples": 0,
        }
        for operation in ("D", "I")
    }
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        inputs, labels, padding_mask = _encoded_batch(
            batch, vocabulary, max_sequence_length, device
        )
        logits, _ = model(inputs, key_padding_mask=padding_mask)
        target_mask = labels.ne(IGNORE_INDEX)
        per_token_loss = F.cross_entropy(
            logits.transpose(1, 2),
            labels,
            ignore_index=IGNORE_INDEX,
            reduction="none",
        )
        per_example_loss = per_token_loss.sum(dim=1)
        per_example_tokens = target_mask.sum(dim=1)

        predictions, predicted_tokens = generate_batch(
            model,
            [example.source for example in batch],
            vocabulary,
            max_new_tokens,
            device,
        )
        for index, example in enumerate(batch):
            stats = totals[example.operation]
            expected_tokens = vocabulary.encode(example.target) + [vocabulary.eos_id]
            stats["loss"] += float(per_example_loss[index].item())
            stats["target_tokens"] += int(per_example_tokens[index].item())
            stats["token_matches"] += sum(
                predicted_tokens[index][token_index] == expected_tokens[token_index]
                for token_index in range(
                    min(len(predicted_tokens[index]), len(expected_tokens))
                )
            )
            stats["token_slots"] += max(len(predicted_tokens[index]), len(expected_tokens))
            stats["exact_matches"] += int(
                equivalent_polynomials(predictions[index], example.target)
            )
            stats["examples"] += 1

    return {
        operation: {
            "loss": stats["loss"] / max(1, stats["target_tokens"]),
            "token_accuracy": stats["token_matches"] / max(1, stats["token_slots"]),
            "exact_accuracy": stats["exact_matches"] / max(1, stats["examples"]),
        }
        for operation, stats in totals.items()
    }


def save_metric_plot(metrics_path: Path, output_path: Path) -> None:
    with metrics_path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    if not rows:
        raise ValueError(f"no metric rows found in {metrics_path}")

    steps = np.asarray([int(row["step"]) for row in rows])
    figure, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
    for axis, metric, title in (
        (axes[0], "loss", "Teacher-forced loss per target token"),
        (axes[1], "exact_accuracy", "Exact-expression accuracy"),
        (axes[2], "token_accuracy", "Generated character-token accuracy"),
    ):
        for operation in ("D", "I"):
            for split, split_label in (
                ("train", "train probe"),
                ("held_out", "all held-out"),
            ):
                axis.plot(
                    steps,
                    [float(row[f"{split}_{metric}_{operation}"]) for row in rows],
                    marker="o",
                    markersize=3,
                    label=f"{operation} {split_label}",
                )
        axis.set_ylabel(title)
        if metric.endswith("accuracy"):
            axis.set_ylim(-0.02, 1.02)
        axis.legend(frameon=False, ncol=2)

    axes[3].plot(
        steps,
        [float(row["total_weight_norm"]) for row in rows],
        color="tab:purple",
        marker="o",
        markersize=3,
        label="Total weight norm",
    )
    axes[3].set_ylabel("Weight norm")
    axes[3].legend(frameon=False)

    for axis in axes:
        axis.set_xscale("log")
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Training step (log scale)")
    figure.suptitle("Train and held-out metrics by operation")
    figure.tight_layout()
    _save_figure(figure, output_path)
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

    _save_npz(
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
    _save_figure(figure, output_dir / "activations_pca.png")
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

    _save_npz(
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
    _save_figure(figure, output_dir / "activations_pca_over_time.png")
    plt.close(figure)


def _sample_train_probe(
    examples: list[Example], size: int, seed: int
) -> list[Example]:
    rng = random.Random(seed)
    selected: list[Example] = []
    quotas = {"D": (size + 1) // 2, "I": size // 2}
    for operation in ("D", "I"):
        operation_examples = [
            example for example in examples if example.operation == operation
        ]
        selected.extend(
            rng.sample(
                operation_examples,
                min(quotas[operation], len(operation_examples)),
            )
        )
    if len(selected) < min(size, len(examples)):
        remaining = [example for example in examples if example not in selected]
        selected.extend(
            rng.sample(remaining, min(size - len(selected), len(remaining)))
        )
    rng.shuffle(selected)
    return selected


def _total_weight_norm(model: TinyCausalTransformer) -> float:
    squared_norm = sum(
        float(parameter.detach().float().square().sum().item())
        for parameter in model.parameters()
    )
    return math.sqrt(squared_norm)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a causal transformer on polynomial differentiation and integration."
    )
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num_polys",
        "--num-polys",
        "--polynomials",
        dest="num_polys",
        type=int,
        default=5_000,
    )
    parser.add_argument("--max-degree", type=int, default=5)
    parser.add_argument("--coefficient-bound", type=int, default=3)
    parser.add_argument("--term-probability", type=float, default=0.55)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument(
        "--equals-delimiter",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--steps", type=int, default=25_000)
    parser.add_argument(
        "--batch_size", "--batch-size", dest="batch_size", type=int, default=512
    )
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--train-eval-size", type=int, default=500)
    parser.add_argument("--activation-every", type=int, default=1_000)
    parser.add_argument("--activation-size", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=1_000)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--ff-width", type=int, default=512)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument(
        "--num_layers",
        "--num-layers",
        "--layers",
        dest="num_layers",
        type=int,
        choices=(1, 2),
        default=1,
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--layer-norm", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--activation", choices=("relu", "gelu"), default="relu")
    parser.add_argument(
        "--learning_rate",
        "--learning-rate",
        dest="learning_rate",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "--weight_decay",
        "--weight-decay",
        dest="weight_decay",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--betas",
        type=float,
        nargs=2,
        default=(0.9, 0.98),
        metavar=("BETA1", "BETA2"),
    )
    parser.add_argument("--early-stop-threshold", type=float, default=0.99)
    parser.add_argument("--early-stop-evaluations", type=int, default=5)
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument("--require-drive", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def _run_name(args: argparse.Namespace) -> str:
    beta1, beta2 = args.betas
    return (
        f"n{args.num_polys}_d{args.max_degree}_c{args.coefficient_bound}"
        f"_lr{args.learning_rate:g}_wd{args.weight_decay:g}"
        f"_b{beta1:g}-{beta2:g}_L{args.num_layers}h{args.heads}f{args.ff_width}"
        f"_ln{int(args.layer_norm)}{args.activation[0]}do{args.dropout:g}"
        f"_bs{args.batch_size}_ev{args.eval_every}_eq{int(args.equals_delimiter)}"
        f"_p{args.term_probability:g}tf{args.train_fraction:g}"
        f"_ck{args.checkpoint_every}tr{args.train_eval_size}"
        f"_es{int(not args.no_early_stopping)}-{args.early_stop_threshold:g}"
        f"x{args.early_stop_evaluations}"
        f"_s{args.seed}_t{args.steps}"
    )


def _configuration(args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    configuration = vars(args).copy()
    configuration["output"] = str(args.output)
    configuration["resume_checkpoint"] = (
        str(args.resume_checkpoint) if args.resume_checkpoint else None
    )
    configuration["betas"] = list(args.betas)
    configuration["device_used"] = str(device)
    return configuration


def _write_run_configuration(
    output_dir: Path, configuration: dict[str, object]
) -> None:
    temporary_path = output_dir / "run.json.tmp"
    temporary_path.write_text(
        json.dumps(configuration, indent=2) + "\n", encoding="utf-8"
    )
    temporary_path.replace(output_dir / "run.json")


def _validate_drive_output(output_path: Path, drive_root: Path) -> None:
    if not drive_root.is_dir():
        raise SystemExit(f"Google Drive is not mounted at {drive_root}")
    resolved_output = output_path.expanduser().resolve()
    resolved_drive = drive_root.resolve()
    if not resolved_output.is_relative_to(resolved_drive):
        raise SystemExit(f"--output must be inside the mounted Drive folder {resolved_drive}")


def _save_checkpoint(
    output_dir: Path,
    step: int,
    model: TinyCausalTransformer,
    optimizer: torch.optim.Optimizer,
    configuration: dict[str, object],
    batch_rng: random.Random,
    high_accuracy_evaluations: int,
) -> None:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"step_{step:08d}.pt"
    temporary_path = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "configuration": configuration,
            "batch_rng_state": batch_rng.getstate(),
            "high_accuracy_evaluations": high_accuracy_evaluations,
            "rng_state": {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None,
            },
        },
        temporary_path,
    )
    temporary_path.replace(checkpoint_path)


def _restore_rng_state(rng_state: dict[str, object]) -> None:
    random.setstate(rng_state["python"])
    torch.set_rng_state(rng_state["torch"].cpu())
    cuda_states = rng_state["cuda"]
    if torch.cuda.is_available() and cuda_states is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])


def main() -> None:
    args = _parse_args()
    positive_values = (
        args.steps,
        args.batch_size,
        args.eval_every,
        args.train_eval_size,
        args.activation_every,
        args.activation_size,
        args.checkpoint_every,
        args.d_model,
        args.ff_width,
        args.heads,
        args.early_stop_evaluations,
    )
    if any(value < 1 for value in positive_values):
        raise SystemExit("step, batch, interval, model, and probe sizes must be positive")
    if args.steps > 25_000:
        raise SystemExit("steps cannot exceed 25000")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise SystemExit("learning-rate must be positive and weight-decay nonnegative")
    if args.dropout < 0 or args.dropout >= 1:
        raise SystemExit("dropout must be in the interval [0, 1)")
    if any(beta < 0 or beta >= 1 for beta in args.betas):
        raise SystemExit("AdamW betas must be in the interval [0, 1)")
    if not 0 < args.early_stop_threshold <= 1:
        raise SystemExit("early-stop-threshold must be in the interval (0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    if args.require_drive:
        drive_destination = args.resume_checkpoint or args.output
        _validate_drive_output(drive_destination, Path("/content/drive/MyDrive"))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    train_examples, held_out_examples = build_splits(
        n_polynomials=args.num_polys,
        max_degree=args.max_degree,
        coefficient_bound=args.coefficient_bound,
        train_fraction=args.train_fraction,
        seed=args.seed,
        term_probability=args.term_probability,
        equals_delimiter=args.equals_delimiter,
    )
    train_probe = _sample_train_probe(
        train_examples, args.train_eval_size, args.seed + 1
    )
    activation_rng = random.Random(args.seed + 3)
    activation_probe = activation_rng.sample(
        held_out_examples, min(args.activation_size, len(held_out_examples))
    )
    vocabulary = Vocabulary()
    all_examples = train_examples + held_out_examples
    max_new_tokens = max(
        len(vocabulary.encode(example.target)) + 1 for example in all_examples
    )
    max_sequence_length = max(
        len(vocabulary.encode(example.source)) for example in all_examples
    ) + max_new_tokens
    model = TinyCausalTransformer(
        vocab_size=len(vocabulary.tokens),
        max_seq_len=max_sequence_length,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.num_layers,
        ff_width=args.ff_width,
        dropout=args.dropout,
        layer_norm=args.layer_norm,
        activation=args.activation,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=tuple(args.betas),
        weight_decay=args.weight_decay,
    )
    batch_rng = random.Random(args.seed + 2)
    if args.resume_checkpoint:
        checkpoint_path = args.resume_checkpoint.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise SystemExit(f"checkpoint not found: {checkpoint_path}")
        output_dir = checkpoint_path.parent.parent
    else:
        output_dir = args.output / _run_name(args)
        suffix = 2
        while output_dir.exists():
            output_dir = args.output / f"{_run_name(args)}_run{suffix}"
            suffix += 1
        output_dir.mkdir(parents=True)

    configuration = _configuration(args, device)
    configuration["output"] = str(output_dir.parent)
    configuration["run_directory"] = str(output_dir)
    configuration["training_examples"] = len(train_examples)
    configuration["held_out_examples"] = len(held_out_examples)
    configuration["train_probe_examples"] = len(train_probe)
    configuration["activation_probe_examples"] = len(activation_probe)
    configuration["vocabulary_size"] = len(vocabulary.tokens)
    configuration["vocabulary"] = vocabulary.tokens
    configuration["max_sequence_length"] = max_sequence_length
    configuration["max_new_tokens"] = max_new_tokens
    metrics_path = output_dir / "metrics.csv"
    activation_path = output_dir / "activations_over_time.npz"
    start_step = 1
    high_accuracy_evaluations = 0
    if args.resume_checkpoint:
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location=device, weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        saved_configuration = checkpoint.get("configuration", {})
        required_settings = (
            "seed",
            "num_polys",
            "max_degree",
            "coefficient_bound",
            "term_probability",
            "train_fraction",
            "equals_delimiter",
            "steps",
            "batch_size",
            "eval_every",
            "train_eval_size",
            "activation_every",
            "activation_size",
            "checkpoint_every",
            "d_model",
            "ff_width",
            "heads",
            "num_layers",
            "dropout",
            "layer_norm",
            "activation",
            "learning_rate",
            "weight_decay",
            "betas",
            "early_stop_threshold",
            "early_stop_evaluations",
            "no_early_stopping",
            "require_drive",
        )
        for setting in required_settings:
            if saved_configuration.get(setting) != configuration.get(setting):
                raise SystemExit(
                    f"resume setting {setting!r} does not match the checkpoint"
                )
        start_step = int(checkpoint["step"]) + 1
        if start_step > args.steps + 1:
            raise SystemExit("checkpoint step is beyond the requested final step")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        batch_rng.setstate(checkpoint["batch_rng_state"])
        high_accuracy_evaluations = int(
            checkpoint.get("high_accuracy_evaluations", 0)
        )
        _restore_rng_state(checkpoint["rng_state"])
        if not metrics_path.is_file() or not activation_path.is_file():
            raise SystemExit("resume directory is missing metrics or activation history")
        with np.load(activation_path) as saved_activations:
            saved_sources = saved_activations["source"].tolist()
            expected_sources = [example.source for example in activation_probe]
            if saved_sources != expected_sources:
                raise SystemExit("activation history does not match this run's probe")
            saved_steps = saved_activations["steps"].astype(int)
            keep_snapshots = saved_steps <= int(checkpoint["step"])
            activation_snapshots = saved_activations["activations"][keep_snapshots].copy()
            activation_steps = saved_steps[keep_snapshots].tolist()
        activation_snapshots = list(activation_snapshots)
        if not activation_steps:
            raise SystemExit("activation history does not include the initial snapshot")
        save_activation_trajectory(
            np.stack(activation_snapshots),
            activation_steps,
            activation_probe,
            output_dir,
        )
        with metrics_path.open(newline="", encoding="utf-8") as metrics_file:
            metrics_reader = csv.DictReader(metrics_file)
            if metrics_reader.fieldnames != [
                "step",
                *[
                    f"{split}_{metric}_{operation}"
                    for metric in ("loss", "token_accuracy", "exact_accuracy")
                    for operation in ("D", "I")
                    for split in ("train", "held_out")
                ],
                "held_out_exact_overall",
                "high_accuracy_evaluations",
                "total_weight_norm",
                "elapsed_seconds",
                "wall_seconds_per_step",
            ]:
                raise SystemExit("metrics.csv does not match the current run format")
            retained_rows = [
                row
                for row in metrics_reader
                if int(row["step"]) <= int(checkpoint["step"])
            ]
        with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=metrics_reader.fieldnames)
            writer.writeheader()
            writer.writerows(retained_rows)
        metric_plot_path = output_dir / "metrics.png"
        if retained_rows:
            save_metric_plot(metrics_path, metric_plot_path)
        elif metric_plot_path.exists():
            metric_plot_path.unlink()
    else:
        activation_snapshots = [
            collect_activations(model, activation_probe, vocabulary, device)
        ]
        activation_steps = [0]
        save_activation_trajectory(
            np.stack(activation_snapshots),
            activation_steps,
            activation_probe,
            output_dir,
        )

    fieldnames = ["step"]
    for metric in ("loss", "token_accuracy", "exact_accuracy"):
        for operation in ("D", "I"):
            fieldnames.extend(
                (
                    f"train_{metric}_{operation}",
                    f"held_out_{metric}_{operation}",
                )
            )
    fieldnames.extend(
        (
            "held_out_exact_overall",
            "high_accuracy_evaluations",
            "total_weight_norm",
            "elapsed_seconds",
            "wall_seconds_per_step",
        )
    )
    configuration["steps_completed"] = start_step - 1
    configuration["early_stop_streak"] = high_accuracy_evaluations
    _write_run_configuration(output_dir, configuration)

    mode = "a" if args.resume_checkpoint else "w"
    with metrics_path.open(mode, newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
        if not args.resume_checkpoint:
            writer.writeheader()
        started = time.perf_counter()
        completed_steps = start_step - 1
        stopped_early = False
        for step in range(start_step, args.steps + 1):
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

            if step % args.eval_every == 0 or step == args.steps:
                train_metrics = evaluate(
                    model,
                    train_probe,
                    vocabulary,
                    max_new_tokens,
                    max_sequence_length,
                    args.batch_size,
                    device,
                )
                held_out_metrics = evaluate(
                    model,
                    held_out_examples,
                    vocabulary,
                    max_new_tokens,
                    max_sequence_length,
                    args.batch_size,
                    device,
                )
                operation_counts = {
                    operation: sum(
                        example.operation == operation for example in held_out_examples
                    )
                    for operation in ("D", "I")
                }
                held_out_exact_overall = sum(
                    held_out_metrics[operation]["exact_accuracy"]
                    * operation_counts[operation]
                    for operation in ("D", "I")
                ) / len(held_out_examples)
                if held_out_exact_overall > args.early_stop_threshold:
                    high_accuracy_evaluations += 1
                else:
                    high_accuracy_evaluations = 0
                stopped_early = (
                    not args.no_early_stopping
                    and high_accuracy_evaluations >= args.early_stop_evaluations
                )
                completed_steps = step
                row: dict[str, float | int] = {"step": step}
                for metric in ("loss", "token_accuracy", "exact_accuracy"):
                    for operation in ("D", "I"):
                        row[f"train_{metric}_{operation}"] = train_metrics[operation][
                            metric
                        ]
                        row[f"held_out_{metric}_{operation}"] = held_out_metrics[
                            operation
                        ][metric]
                elapsed_seconds = time.perf_counter() - started
                wall_seconds_per_step = elapsed_seconds / (step - start_step + 1)
                row["held_out_exact_overall"] = held_out_exact_overall
                row["high_accuracy_evaluations"] = high_accuracy_evaluations
                weight_norm = _total_weight_norm(model)
                row["total_weight_norm"] = weight_norm
                row["elapsed_seconds"] = round(elapsed_seconds, 2)
                row["wall_seconds_per_step"] = wall_seconds_per_step
                writer.writerow(row)
                metrics_file.flush()
                save_metric_plot(metrics_path, output_dir / "metrics.png")
                configuration["steps_completed"] = step
                configuration["early_stop_streak"] = high_accuracy_evaluations
                configuration["elapsed_seconds"] = round(elapsed_seconds, 2)
                configuration["wall_seconds_per_step"] = wall_seconds_per_step
                _write_run_configuration(output_dir, configuration)
                print(
                    f"step {step:6d} norm {weight_norm:.3f} | "
                    f"D loss {train_metrics['D']['loss']:.3f}/"
                    f"{held_out_metrics['D']['loss']:.3f}, exact "
                    f"{train_metrics['D']['exact_accuracy']:.3f}/"
                    f"{held_out_metrics['D']['exact_accuracy']:.3f}, token "
                    f"{train_metrics['D']['token_accuracy']:.3f}/"
                    f"{held_out_metrics['D']['token_accuracy']:.3f} | "
                    f"I loss {train_metrics['I']['loss']:.3f}/"
                    f"{held_out_metrics['I']['loss']:.3f}, exact "
                    f"{train_metrics['I']['exact_accuracy']:.3f}/"
                    f"{held_out_metrics['I']['exact_accuracy']:.3f}, token "
                    f"{train_metrics['I']['token_accuracy']:.3f}/"
                    f"{held_out_metrics['I']['token_accuracy']:.3f} | "
                    f"all held-out exact {held_out_exact_overall:.3f} | "
                    f"{wall_seconds_per_step:.3f}s/step"
                )

            if (
                step % args.activation_every == 0
                or step == args.steps
                or stopped_early
            ):
                activation_snapshots.append(
                    collect_activations(model, activation_probe, vocabulary, device)
                )
                activation_steps.append(step)
                save_activation_trajectory(
                    np.stack(activation_snapshots),
                    activation_steps,
                    activation_probe,
                    output_dir,
                )

            if (
                step % args.checkpoint_every == 0
                or step == args.steps
                or stopped_early
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                checkpoint_elapsed = time.perf_counter() - started
                configuration["steps_completed"] = step
                configuration["early_stop_streak"] = high_accuracy_evaluations
                configuration["elapsed_seconds"] = round(checkpoint_elapsed, 2)
                configuration["wall_seconds_per_step"] = (
                    checkpoint_elapsed / (step - start_step + 1)
                )
                _write_run_configuration(output_dir, configuration)
                _save_checkpoint(
                    output_dir,
                    step,
                    model,
                    optimizer,
                    configuration,
                    batch_rng,
                    high_accuracy_evaluations,
                )
            if stopped_early:
                print(
                    "Early stopping: held-out exact accuracy exceeded "
                    f"{args.early_stop_threshold:.1%} for "
                    f"{args.early_stop_evaluations} evaluations."
                )
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_seconds = time.perf_counter() - started
    steps_this_session = max(0, completed_steps - start_step + 1)
    wall_seconds_per_step = (
        elapsed_seconds / steps_this_session if steps_this_session else 0.0
    )
    configuration["steps_completed"] = completed_steps
    configuration["stopped_early"] = stopped_early
    configuration["elapsed_seconds"] = round(elapsed_seconds, 2)
    configuration["wall_seconds_per_step"] = wall_seconds_per_step
    _write_run_configuration(output_dir, configuration)
    save_metric_plot(metrics_path, output_dir / "metrics.png")
    torch.save(model.state_dict(), output_dir / "model.pt")
    save_activations(model, held_out_examples, vocabulary, device, output_dir)
    save_activation_trajectory(
        np.stack(activation_snapshots), activation_steps, activation_probe, output_dir
    )
    if completed_steps and (
        completed_steps % args.checkpoint_every
        or not (output_dir / "checkpoints" / f"step_{completed_steps:08d}.pt").exists()
    ):
        _save_checkpoint(
            output_dir,
            completed_steps,
            model,
            optimizer,
            configuration,
            batch_rng,
            high_accuracy_evaluations,
        )
    _write_run_configuration(output_dir, configuration)
    print(
        f"Saved experiment artifacts to {output_dir} | "
        f"{wall_seconds_per_step:.3f}s/step"
    )
