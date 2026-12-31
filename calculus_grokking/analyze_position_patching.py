from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import csv
import json
import math
from pathlib import Path
import random
import re
from typing import Any

import numpy as np
import torch

from .analyze_heads import _forward, _make_example, _prompt_batch
from .data import Example, Vocabulary, build_splits, format_polynomial, parse_polynomial
from .experiment import evaluate
from .model import TinyCausalTransformer


@dataclass(frozen=True)
class CounterfactualPair:
    pair_id: int
    anchor_expression: str
    variant_expression: str
    changed_input_power: int
    derivative_target_index: int
    integral_target_index: int


@dataclass(frozen=True)
class PatchEntry:
    pair_id: int
    anchor_expression: str
    variant_expression: str
    changed_input_power: int
    operation: str
    direction: str
    target_index: int
    recipient: Example
    donor: Example


def _coefficient_lexeme(expression: str, power: int) -> tuple[str, int] | None:
    for match in re.finditer(r"[+-]?[^+-]+", expression):
        term = match.group(0)
        coefficients = parse_polynomial(term)
        if power not in coefficients:
            continue
        sign_length = int(term.startswith(("+", "-")))
        body = term[sign_length:]
        if power == 0:
            return body, match.start() + sign_length
        x_position = body.find("x")
        if x_position < 0:
            return None
        coefficient = body[:x_position]
        if not coefficient.endswith("*"):
            return None
        return coefficient[:-1], match.start() + sign_length
    return None


def _first_changed_target_index(
    left: Example, right: Example, input_power: int, operation: str
) -> int | None:
    output_power = input_power - 1 if operation == "D" else input_power + 1
    left_coefficient = _coefficient_lexeme(left.target, output_power)
    right_coefficient = _coefficient_lexeme(right.target, output_power)
    if left_coefficient is None or right_coefficient is None:
        return None
    left_text, left_start = left_coefficient
    right_text, right_start = right_coefficient
    if len(left_text) != len(right_text):
        return None
    difference = next(
        (index for index, (a, b) in enumerate(zip(left_text, right_text)) if a != b),
        None,
    )
    if difference is None:
        return None
    target_index = left_start + difference
    if right_start + difference != target_index:
        return None
    if (
        left.target[:target_index] != right.target[:target_index]
        or left.target[target_index] == right.target[target_index]
    ):
        return None
    return target_index


def _candidate_pairs(
    training_expressions: set[str],
    original_heldout_expressions: set[str],
    max_degree: int,
) -> dict[int, list[CounterfactualPair]]:
    candidates: dict[int, list[CounterfactualPair]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    for anchor in sorted(original_heldout_expressions):
        coefficients = parse_polynomial(anchor)
        for power, old_value in sorted(coefficients.items()):
            if power == 0:
                continue
            for new_value in (-3, -2, -1, 1, 2, 3):
                if new_value == old_value or (new_value > 0) != (old_value > 0):
                    continue
                changed = dict(coefficients)
                changed[power] = Fraction(new_value)
                variant = format_polynomial(changed)
                key = (anchor, variant, power)
                if (
                    key in seen
                    or variant in training_expressions
                    or variant in original_heldout_expressions
                ):
                    continue
                seen.add(key)
                derivative_anchor = _make_example(anchor, "D")
                derivative_variant = _make_example(variant, "D")
                integral_anchor = _make_example(anchor, "I")
                integral_variant = _make_example(variant, "I")
                derivative_index = _first_changed_target_index(
                    derivative_anchor, derivative_variant, power, "D"
                )
                integral_index = _first_changed_target_index(
                    integral_anchor, integral_variant, power, "I"
                )
                if derivative_index is None or integral_index is None:
                    continue
                candidates[power].append(
                    CounterfactualPair(
                        pair_id=-1,
                        anchor_expression=anchor,
                        variant_expression=variant,
                        changed_input_power=power,
                        derivative_target_index=derivative_index,
                        integral_target_index=integral_index,
                    )
                )
    for power in range(1, max_degree + 1):
        candidates.setdefault(power, [])
    return candidates


def select_counterfactual_pairs(
    training_expressions: set[str],
    original_heldout_expressions: set[str],
    max_degree: int,
    pair_count: int = 200,
    seed: int = 2026,
) -> list[CounterfactualPair]:
    if pair_count < 1:
        raise ValueError("pair_count must be positive")
    powers = list(range(1, max_degree + 1))
    if not powers:
        raise ValueError("max_degree must be at least 1")
    candidates = _candidate_pairs(
        training_expressions, original_heldout_expressions, max_degree
    )
    quotas = {
        power: pair_count // len(powers) + int(index < pair_count % len(powers))
        for index, power in enumerate(powers)
    }
    rng = random.Random(seed)
    selected: list[CounterfactualPair] = []
    selected_variants: set[str] = set()
    selected_anchors: set[str] = set()
    for power in powers:
        pool = candidates[power][:]
        rng.shuffle(pool)
        chosen: list[CounterfactualPair] = []
        for prefer_new_anchor in (True, False):
            for candidate in pool:
                if len(chosen) == quotas[power]:
                    break
                if candidate.variant_expression in selected_variants:
                    continue
                if (
                    prefer_new_anchor
                    and candidate.anchor_expression in selected_anchors
                ):
                    continue
                chosen.append(candidate)
                selected_variants.add(candidate.variant_expression)
                selected_anchors.add(candidate.anchor_expression)
            if len(chosen) == quotas[power]:
                break
        if len(chosen) != quotas[power]:
            raise ValueError(
                f"only {len(chosen)} eligible pairs for input power {power}; "
                f"{quotas[power]} required"
            )
        selected.extend(chosen)
    return [
        replace(pair, pair_id=index)
        for index, pair in enumerate(selected)
    ]


def _make_entries(
    pairs: list[CounterfactualPair], operation: str
) -> list[PatchEntry]:
    target_field = (
        "derivative_target_index" if operation == "D" else "integral_target_index"
    )
    entries: list[PatchEntry] = []
    for pair in pairs:
        left = _make_example(pair.anchor_expression, operation)
        right = _make_example(pair.variant_expression, operation)
        target_index = int(getattr(pair, target_field))
        if left.target[:target_index] != right.target[:target_index]:
            raise ValueError("paired target prefixes must match before the changed character")
        for direction, recipient, donor in (
            ("anchor_to_variant", right, left),
            ("variant_to_anchor", left, right),
        ):
            entries.append(
                PatchEntry(
                    pair_id=pair.pair_id,
                    anchor_expression=pair.anchor_expression,
                    variant_expression=pair.variant_expression,
                    changed_input_power=pair.changed_input_power,
                    operation=operation,
                    direction=direction,
                    target_index=target_index,
                    recipient=recipient,
                    donor=donor,
                )
            )
    return entries


def _patch_head_at_positions(
    recipient_outputs: torch.Tensor,
    donor_outputs: torch.Tensor,
    recipient_positions: torch.Tensor,
    donor_positions: torch.Tensor,
    head: int,
) -> torch.Tensor:
    if (
        recipient_outputs.shape[0] != donor_outputs.shape[0]
        or recipient_outputs.shape[1] != donor_outputs.shape[1]
        or recipient_outputs.shape[3] != donor_outputs.shape[3]
    ):
        raise ValueError("recipient and donor head-output dimensions must match")
    if recipient_positions.shape != donor_positions.shape:
        raise ValueError("recipient and donor query positions must match")
    patched = recipient_outputs.clone()
    rows = torch.arange(len(recipient_positions), device=recipient_outputs.device)
    patched[rows, head, recipient_positions] = donor_outputs[
        rows, head, donor_positions
    ]
    return patched


@torch.no_grad()
def _evaluate_operation(
    model: TinyCausalTransformer,
    pairs: list[CounterfactualPair],
    operation: str,
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
) -> list[dict[str, Any]]:
    entries = _make_entries(pairs, operation)
    rows: list[dict[str, Any]] = []
    head_count = model.transformer.layers[0].self_attn.num_heads
    for start in range(0, len(entries), batch_size):
        batch = entries[start : start + batch_size]
        recipients = [
            replace(
                entry.recipient,
                source=entry.recipient.source
                + entry.recipient.target[: entry.target_index],
            )
            for entry in batch
        ]
        donors = [
            replace(
                entry.donor,
                source=entry.donor.source + entry.donor.target[: entry.target_index],
            )
            for entry in batch
        ]
        recipient_ids, recipient_padding, recipient_positions, recipient_lengths = (
            _prompt_batch(recipients, vocabulary, device)
        )
        donor_ids, donor_padding, donor_positions, donor_lengths = _prompt_batch(
            donors, vocabulary, device
        )
        query_positions = torch.as_tensor(
            recipient_lengths, device=device
        ).sub(1)
        donor_query_positions = torch.as_tensor(donor_lengths, device=device).sub(1)
        row_indices = torch.arange(len(batch), device=device)
        recipient_trace = _forward(
            model, recipient_ids, recipient_padding, recipient_positions
        )
        donor_trace = _forward(model, donor_ids, donor_padding, donor_positions)
        recipient_chars = torch.tensor(
            [
                vocabulary.encode(entry.recipient.target[entry.target_index])[0]
                for entry in batch
            ],
            dtype=torch.long,
            device=device,
        )
        donor_chars = torch.tensor(
            [
                vocabulary.encode(entry.donor.target[entry.target_index])[0]
                for entry in batch
            ],
            dtype=torch.long,
            device=device,
        )
        base_logits = recipient_trace.logits[row_indices, query_positions]
        base_margins = (
            base_logits.gather(1, recipient_chars[:, None]).squeeze(1)
            - base_logits.gather(1, donor_chars[:, None]).squeeze(1)
        )
        base_outputs = recipient_trace.head_outputs[:, 0]
        donor_outputs = donor_trace.head_outputs[:, 0]
        for head in range(head_count):
            patched_outputs = _patch_head_at_positions(
                base_outputs,
                donor_outputs,
                query_positions,
                donor_query_positions,
                head,
            )
            patched_trace = _forward(
                model,
                recipient_ids,
                recipient_padding,
                recipient_positions,
                donor_outputs=patched_outputs,
                donor_heads=(head,),
            )
            patched_logits = patched_trace.logits[row_indices, query_positions]
            patched_margins = (
                patched_logits.gather(1, recipient_chars[:, None]).squeeze(1)
                - patched_logits.gather(1, donor_chars[:, None]).squeeze(1)
            )
            for index, entry in enumerate(batch):
                rows.append(
                    {
                        "pair_id": entry.pair_id,
                        "anchor_expression": entry.anchor_expression,
                        "variant_expression": entry.variant_expression,
                        "changed_input_power": entry.changed_input_power,
                        "operation": operation,
                        "direction": entry.direction,
                        "head": head,
                        "target_index": entry.target_index,
                        "recipient_char": vocabulary.tokens[
                            int(recipient_chars[index])
                        ],
                        "donor_char": vocabulary.tokens[int(donor_chars[index])],
                        "base_correct_vs_donor_logit_margin": float(
                            base_margins[index].item()
                        ),
                        "patched_correct_vs_donor_logit_margin": float(
                            patched_margins[index].item()
                        ),
                        "margin_change": float(
                            (patched_margins[index] - base_margins[index]).item()
                        ),
                    }
                )
    return rows


def _cluster_bootstrap_summary(
    rows: list[dict[str, Any]], replicates: int, seed: int
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["operation"]), int(row["head"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (operation, head), group in sorted(groups.items()):
        by_anchor: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in group:
            by_anchor[str(row["anchor_expression"])].append(row)
        anchors = sorted(by_anchor)
        cluster_sums = np.asarray(
            [
                sum(float(row["margin_change"]) for row in by_anchor[anchor])
                for anchor in anchors
            ],
            dtype=np.float64,
        )
        cluster_counts = np.asarray(
            [len(by_anchor[anchor]) for anchor in anchors], dtype=np.float64
        )
        point = float(cluster_sums.sum() / cluster_counts.sum())
        rng = np.random.default_rng(seed + (0 if operation == "D" else 1000) + head)
        sampled = rng.integers(0, len(anchors), size=(replicates, len(anchors)))
        means = cluster_sums[sampled].sum(axis=1) / cluster_counts[sampled].sum(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        summary.append(
            {
                "operation": operation,
                "head": head,
                "pair_count": len(
                    {int(row["pair_id"]) for row in group}
                ),
                "directed_observation_count": len(group),
                "anchor_cluster_count": len(anchors),
                "mean_base_margin": float(
                    np.mean(
                        [
                            float(row["base_correct_vs_donor_logit_margin"])
                            for row in group
                        ]
                    )
                ),
                "mean_patched_margin": float(
                    np.mean(
                        [
                            float(row["patched_correct_vs_donor_logit_margin"])
                            for row in group
                        ]
                    )
                ),
                "mean_margin_change": point,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "confidence_interval": (
                    f"95% percentile cluster bootstrap, {replicates} replicates; "
                    "resampled original held-out anchor polynomials"
                ),
            }
        )
    return summary


def _paired_operation_difference_summary(
    rows: list[dict[str, Any]],
    replicates: int,
    seed: int,
    model_seed: int,
) -> list[dict[str, Any]]:
    paired: dict[
        tuple[int, str, int], dict[str, dict[str, float]]
    ] = defaultdict(lambda: defaultdict(dict))
    expected_directions = {"anchor_to_variant", "variant_to_anchor"}
    for row in rows:
        operation = str(row["operation"])
        direction = str(row["direction"])
        if operation not in {"D", "I"} or direction not in expected_directions:
            raise ValueError("paired I-D analysis received an unknown operation or direction")
        key = (
            int(row["pair_id"]),
            str(row["anchor_expression"]),
            int(row["head"]),
        )
        if direction in paired[key][operation]:
            raise ValueError("duplicate direction in paired I-D observations")
        paired[key][operation][direction] = float(row["margin_change"])

    by_head_anchor: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for (_pair_id, anchor, head), operations in paired.items():
        if set(operations) != {"D", "I"}:
            raise ValueError("paired I-D observations must include both operations")
        if (
            set(operations["D"]) != expected_directions
            or set(operations["I"]) != expected_directions
        ):
            raise ValueError("paired I-D observations must include both directions")
        difference = sum(
            operations["I"][direction] - operations["D"][direction]
            for direction in sorted(expected_directions)
        ) / len(expected_directions)
        by_head_anchor[head][anchor].append(difference)

    summary: list[dict[str, Any]] = []
    for head, by_anchor in sorted(by_head_anchor.items()):
        anchors = sorted(by_anchor)
        cluster_sums = np.asarray(
            [sum(by_anchor[anchor]) for anchor in anchors], dtype=np.float64
        )
        cluster_counts = np.asarray(
            [len(by_anchor[anchor]) for anchor in anchors], dtype=np.float64
        )
        point = float(cluster_sums.sum() / cluster_counts.sum())
        rng = np.random.default_rng(seed + model_seed * 10_000 + head)
        sampled = rng.integers(0, len(anchors), size=(replicates, len(anchors)))
        means = cluster_sums[sampled].sum(axis=1) / cluster_counts[sampled].sum(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        summary.append(
            {
                "seed": model_seed,
                "head": head,
                "pair_count": int(cluster_counts.sum()),
                "directed_pair_count": int(2 * cluster_counts.sum()),
                "anchor_cluster_count": len(anchors),
                "mean_i_minus_d_margin_change": point,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "confidence_interval": (
                    f"95% paired percentile cluster bootstrap, {replicates} "
                    "replicates; resampled the same original held-out anchors "
                    "for I and D"
                ),
            }
        )
    if not summary:
        raise ValueError("no observations available for paired I-D analysis")
    return summary


def _read_observation_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"observation CSV does not exist: {path}")
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError(f"observation CSV is empty: {path}")
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write to {path.name}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _validate_run_configuration(configuration: dict[str, Any]) -> int:
    model_seed = int(configuration["seed"])
    if model_seed not in (0, 1):
        raise ValueError("checkpoint seed must be 0 or 1")
    expected_ints = {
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
    }
    if any(int(configuration[key]) != value for key, value in expected_ints.items()):
        raise ValueError("checkpoint does not match the shared seed-0/seed-1 run settings")
    expected_floats = {
        "term_probability": 0.55,
        "train_fraction": 0.8,
        "weight_decay": 1.0,
        "dropout": 0.0,
        "early_stop_threshold": 0.99,
    }
    if any(
        not math.isclose(
            float(configuration[key]), value, rel_tol=0.0, abs_tol=1e-12
        )
        for key, value in expected_floats.items()
    ):
        raise ValueError("checkpoint does not match the shared seed-0/seed-1 run settings")
    allowed_learning_rates = (1e-3,) if model_seed == 0 else (1e-3, 3e-4)
    if not any(
        math.isclose(
            float(configuration["learning_rate"]),
            learning_rate,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for learning_rate in allowed_learning_rates
    ):
        allowed = " or ".join(
            f"{learning_rate:g}" for learning_rate in allowed_learning_rates
        )
        raise ValueError(
            f"unsupported learning rate for seed {model_seed}; expected {allowed}"
        )
    if [float(value) for value in configuration["betas"]] != [0.9, 0.98]:
        raise ValueError("checkpoint AdamW betas must remain 0.9 and 0.98")
    if (
        not bool(configuration["equals_delimiter"])
        or not bool(configuration["layer_norm"])
        or str(configuration["activation"]) != "relu"
        or bool(configuration["no_early_stopping"])
        or str(configuration["device"]) != "auto"
    ):
        raise ValueError("checkpoint does not match the shared seed-0/seed-1 run settings")
    return model_seed


def _accuracy_report_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Split | Operation | Examples | Exact accuracy |",
        "|---|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['operation']} | {row['example_count']} | "
            f"{row['exact_accuracy']:.4f} |"
        )
    return lines


def _write_accuracy_only_result(
    output_dir: Path,
    checkpoint_label: str,
    checkpoint_step: int,
    model_seed: int,
    accuracy_rows: list[dict[str, Any]],
    status: str,
    explanation: str,
) -> None:
    _write_csv(output_dir / "split_exact_accuracy.csv", accuracy_rows)
    summary = {
        "status": status,
        "checkpoint": checkpoint_label,
        "checkpoint_step": checkpoint_step,
        "seed": model_seed,
        "split_exact_accuracy": accuracy_rows,
        "patching_performed": False,
        "explanation": explanation,
        "checkpoint_weights_modified": False,
        "optimizer_state_restored_or_used": False,
        "outputs": ["split_exact_accuracy.csv", "analysis_report.md", "summary.json"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Seeded-run exact accuracy",
        "",
        f"- Checkpoint: `{checkpoint_label}` (step {checkpoint_step:,}; seed {model_seed})",
        "",
        explanation,
        "",
        *_accuracy_report_lines(accuracy_rows),
        "",
        "No patching was performed.",
    ]
    (output_dir / "analysis_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_analysis(
    checkpoint: dict[str, Any],
    checkpoint_label: str,
    output_dir: Path,
    *,
    device: str = "auto",
    batch_size: int = 32,
    pair_count: int = 200,
    bootstrap_replicates: int = 2000,
    seed: int = 2026,
    seed0_observations: Path | None = None,
) -> Path:
    configuration = checkpoint.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("checkpoint does not contain its run configuration")
    model_seed = _validate_run_configuration(configuration)
    checkpoint_step = int(checkpoint.get("step", -1))
    if checkpoint_step < 0 or checkpoint_step > 25_000:
        raise ValueError("checkpoint step must be between 1 and 25,000")
    if batch_size < 1 or bootstrap_replicates < 1 or pair_count != 200:
        raise ValueError(
            "batch size and bootstrap replicates must be positive; "
            "pair_count must be exactly 200"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    selected_device = torch.device(
        "cuda"
        if device == "cuda" or (device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    training, heldout = build_splits(
        n_polynomials=int(configuration["num_polys"]),
        max_degree=int(configuration["max_degree"]),
        coefficient_bound=int(configuration["coefficient_bound"]),
        train_fraction=float(configuration["train_fraction"]),
        seed=int(configuration["seed"]),
        term_probability=float(configuration["term_probability"]),
        equals_delimiter=True,
    )
    training_expressions = {example.input_expression for example in training}
    heldout_expressions = {example.input_expression for example in heldout}
    if training_expressions & heldout_expressions:
        raise ValueError("regenerated training and held-out splits overlap")
    vocabulary = Vocabulary()
    if configuration.get("vocabulary") != vocabulary.tokens:
        raise ValueError("checkpoint vocabulary differs from the current source")
    model = TinyCausalTransformer(
        vocab_size=len(vocabulary.tokens),
        max_seq_len=int(configuration["max_sequence_length"]),
        d_model=int(configuration["d_model"]),
        n_heads=int(configuration["heads"]),
        n_layers=int(configuration["num_layers"]),
        dropout=float(configuration["dropout"]),
        layer_norm=bool(configuration["layer_norm"]),
        activation=str(configuration["activation"]),
        ff_width=int(configuration["ff_width"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(selected_device).eval()

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Checkpoint: {checkpoint_label}")
    print(f"Step: {checkpoint_step:,}; seed: {model_seed}; device: {selected_device}")
    print("Only model weights are restored; no optimizer or training loop is used.")

    evaluation_batch_size = int(configuration["batch_size"])
    split_metrics = {
        "train": evaluate(
            model,
            training,
            vocabulary,
            int(configuration["max_new_tokens"]),
            int(configuration["max_sequence_length"]),
            evaluation_batch_size,
            selected_device,
        ),
        "held_out": evaluate(
            model,
            heldout,
            vocabulary,
            int(configuration["max_new_tokens"]),
            int(configuration["max_sequence_length"]),
            evaluation_batch_size,
            selected_device,
        ),
    }
    accuracy_rows: list[dict[str, Any]] = []
    for split, examples in (("train", training), ("held_out", heldout)):
        for operation in ("D", "I"):
            accuracy_rows.append(
                {
                    "split": split,
                    "operation": operation,
                    "example_count": sum(
                        example.operation == operation for example in examples
                    ),
                    "exact_accuracy": split_metrics[split][operation][
                        "exact_accuracy"
                    ],
                    "token_accuracy": split_metrics[split][operation][
                        "token_accuracy"
                    ],
                }
            )
    _write_csv(output_dir / "split_exact_accuracy.csv", accuracy_rows)
    for row in accuracy_rows:
        print(
            f"{row['split']} {row['operation']} exact accuracy: "
            f"{row['exact_accuracy']:.4f} ({row['example_count']} examples)"
        )

    low_heldout = [
        row
        for row in accuracy_rows
        if row["split"] == "held_out" and row["exact_accuracy"] < 0.80
    ]
    if low_heldout:
        failed_operations = ", ".join(str(row["operation"]) for row in low_heldout)
        _write_accuracy_only_result(
            output_dir,
            checkpoint_label,
            checkpoint_step,
            model_seed,
            accuracy_rows,
            "heldout_below_80_percent",
            (
                f"Held-out exact accuracy is below 80% for operation(s) "
                f"{failed_operations}; stop here. No head patching was run."
            ),
        )
        print("Held-out exact accuracy below 80%; stopping before patching.")
        return output_dir

    if checkpoint_step != 25_000:
        _write_accuracy_only_result(
            output_dir,
            checkpoint_label,
            checkpoint_step,
            model_seed,
            accuracy_rows,
            "checkpoint_before_step_25000",
            (
                "The run stopped before step 25,000. Full-split exact "
                "accuracies are reported, but the requested step-25,000 "
                "patching was not run."
            ),
        )
        print("No step-25,000 checkpoint; stopping before patching.")
        return output_dir

    if model_seed == 1 and (
        seed0_observations is None or not seed0_observations.is_file()
    ):
        missing_path = (
            "--seed0-observations was not provided"
            if seed0_observations is None
            else f"seed-0 observation CSV does not exist: {seed0_observations}"
        )
        _write_accuracy_only_result(
            output_dir,
            checkpoint_label,
            checkpoint_step,
            model_seed,
            accuracy_rows,
            "missing_seed0_observations",
            (
                f"Full-split accuracies passed the 80% gate, but {missing_path}. "
                "No patching was run."
            ),
        )
        print("Missing seed-0 patch observations; stopping before patching.")
        return output_dir

    pairs = select_counterfactual_pairs(
        training_expressions,
        heldout_expressions,
        max_degree=int(configuration["max_degree"]),
        pair_count=pair_count,
        seed=seed,
    )
    print(
        f"Pairs: {len(pairs)}; original held-out anchors: "
        f"{len({pair.anchor_expression for pair in pairs})}"
    )
    rows: list[dict[str, Any]] = []
    for operation in ("D", "I"):
        print(f"Running single-position {operation} patching...")
        rows.extend(
            _evaluate_operation(
                model,
                pairs,
                operation,
                vocabulary,
                selected_device,
                batch_size,
            )
        )
    summary_rows = _cluster_bootstrap_summary(rows, bootstrap_replicates, seed)
    paired_summary_rows = _paired_operation_difference_summary(
        rows, bootstrap_replicates, seed, model_seed
    )
    operation_summary_by_seed = [
        {**row, "seed": model_seed} for row in summary_rows
    ]
    paired_summary_by_seed = paired_summary_rows[:]
    if model_seed == 1:
        if seed0_observations is None:
            raise ValueError("seed-1 patching requires seed-0 observations")
        seed0_rows = _read_observation_rows(seed0_observations)
        seed0_operation_rows = _cluster_bootstrap_summary(
            seed0_rows, bootstrap_replicates, seed
        )
        seed0_paired_rows = _paired_operation_difference_summary(
            seed0_rows, bootstrap_replicates, seed, model_seed=0
        )
        operation_summary_by_seed = [
            *({**row, "seed": 0} for row in seed0_operation_rows),
            *operation_summary_by_seed,
        ]
        paired_summary_by_seed = [*seed0_paired_rows, *paired_summary_rows]
        if (
            len(seed0_operation_rows) != 8
            or any(int(row["pair_count"]) != 200 for row in seed0_operation_rows)
            or len(seed0_paired_rows) != 4
            or any(int(row["pair_count"]) != 200 for row in seed0_paired_rows)
        ):
            raise ValueError(
                "seed-0 observations must contain all four heads, both "
                "operations, and 200 complete pairs"
            )

    most_effective_heads: dict[str, dict[str, int]] = {}
    operation_dependence: dict[str, dict[str, Any]] = {}
    for seed_value in sorted({int(row["seed"]) for row in operation_summary_by_seed}):
        most_effective_heads[str(seed_value)] = {}
        for operation in ("D", "I"):
            candidates = [
                row
                for row in operation_summary_by_seed
                if int(row["seed"]) == seed_value
                and row["operation"] == operation
            ]
            most_effective_heads[str(seed_value)][operation] = int(
                min(candidates, key=lambda row: float(row["mean_margin_change"]))[
                    "head"
                ]
            )
        paired_for_seed = [
            row
            for row in paired_summary_by_seed
            if int(row["seed"]) == seed_value
        ]
        operation_dependence[str(seed_value)] = {
            "stronger_i_effect_heads": [
                int(row["head"])
                for row in paired_for_seed
                if float(row["ci95_high"]) < 0
            ],
            "stronger_d_effect_heads": [
                int(row["head"])
                for row in paired_for_seed
                if float(row["ci95_low"]) > 0
            ],
            "no_clear_difference_heads": [
                int(row["head"])
                for row in paired_for_seed
                if float(row["ci95_low"]) <= 0 <= float(row["ci95_high"])
            ],
        }

    if model_seed == 1 and len(paired_summary_by_seed) != 8:
        raise ValueError(
            "seed comparison requires a valid four-head paired I-D summary "
            "for both seeds"
        )
    _write_csv(
        output_dir / "position_patch_pairs.csv",
        [asdict(pair) for pair in pairs],
    )
    _write_csv(output_dir / "position_patch_observations.csv", rows)
    _write_csv(
        output_dir / "position_patch_summary.csv", operation_summary_by_seed
    )
    _write_csv(
        output_dir / "position_patch_i_minus_d_summary.csv",
        paired_summary_by_seed,
    )
    summary = {
        "status": "complete",
        "checkpoint": checkpoint_label,
        "checkpoint_step": checkpoint_step,
        "seed": model_seed,
        "device": str(selected_device),
        "split_exact_accuracy": accuracy_rows,
        "pair_count": len(pairs),
        "pairs_per_input_power": dict(
            sorted(Counter(pair.changed_input_power for pair in pairs).items())
        ),
        "original_heldout_anchor_count": len(
            {pair.anchor_expression for pair in pairs}
        ),
        "variants_are_in_training_split": False,
        "variants_are_in_original_random_heldout_split": False,
        "variant_design": (
            "One coefficient changed within the original coefficient sign; "
            "preserve term support. Each anchor is from the original held-out "
            "split. Variants are excluded from both the training and original "
            "held-out sets. Recipient and donor query positions are aligned "
            "independently when prompt lengths differ."
        ),
        "intervention": (
            "For each pair and operation, feed the correct target prefix before "
            "the first differing character of the changed output coefficient. "
            "Replace one head's projected output at only that query position."
        ),
        "reported_metric": (
            "patched minus baseline (recipient-correct-token logit minus "
            "donor-correct-token logit); negative means the patch shifts "
            "preference toward the donor token"
        ),
        "confidence_interval": (
            f"95% percentile cluster bootstrap with {bootstrap_replicates} "
            "replicates, resampling original held-out anchor polynomials"
        ),
        "operation_head_results": operation_summary_by_seed,
        "paired_i_minus_d_results": paired_summary_by_seed,
        "most_effective_heads_by_seed": most_effective_heads,
        "operation_dependence_by_seed": operation_dependence,
        "head_numbers_are_matched_across_seeds": False,
        "checkpoint_weights_modified": False,
        "optimizer_state_restored_or_used": False,
        "outputs": [
            "split_exact_accuracy.csv",
            "position_patch_pairs.csv",
            "position_patch_observations.csv",
            "position_patch_summary.csv",
            "position_patch_i_minus_d_summary.csv",
            "analysis_report.md",
            "summary.json",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Single-position coefficient patching",
        "",
        f"- Checkpoint: `{checkpoint_label}` (step 25,000; seed {model_seed})",
        "",
        "## Full-split exact accuracy",
        "",
        *_accuracy_report_lines(accuracy_rows),
        "",
        "The training values evaluate every example in the regenerated training "
        "split; held-out values evaluate every held-out example.",
        "",
        "## Single-position head effects",
        "",
        f"- Held-out counterfactual pairs: {len(pairs)}",
        f"- Original held-out anchor polynomials: {summary['original_heldout_anchor_count']}",
        "- Each pair has unchanged term support and differs in one coefficient. "
        "Anchors are from the original held-out split; "
        "variants are held out from training and excluded from the original split.",
        "- Correct target characters before the first differing coefficient "
        "character are teacher-forced. The patch replaces one head output at "
        "that single query position only.",
        "",
        "The reported change is patched minus baseline for the margin "
        "`recipient-correct token logit - donor-correct token logit`; negative "
        "values indicate a shift toward the donor token. Confidence intervals "
        "are 95% percentile cluster-bootstrap intervals, resampling original "
        "held-out anchor polynomials. They quantify pair-sampling uncertainty, "
        "not model-training variability.",
        "",
        "| Seed | Operation | Head | Pairs | Anchor clusters | Baseline margin | Patched margin | Change (95% CI) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in operation_summary_by_seed:
        lines.append(
            f"| {row['seed']} | {row['operation']} | {row['head']} | "
            f"{row['pair_count']} | "
            f"{row['anchor_cluster_count']} | {row['mean_base_margin']:.3f} | "
            f"{row['mean_patched_margin']:.3f} | {row['mean_margin_change']:.3f} "
            f"[{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] |"
        )
    lines.extend(
        [
            "",
            "## Paired operation difference (I effect − D effect)",
            "",
            "Each pair's two directions are averaged within operation, then "
            "I minus D is bootstrapped using the same resampled anchor clusters. "
            "Head numbers are summarized within each seed and are not matched "
            "across seeds.",
            "",
            "| Seed | Head | Pairs | Anchor clusters | I−D effect change (95% CI) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in paired_summary_by_seed:
        lines.append(
            f"| {row['seed']} | {row['head']} | {row['pair_count']} | "
            f"{row['anchor_cluster_count']} | "
            f"{row['mean_i_minus_d_margin_change']:.3f} "
            f"[{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] |"
        )
    lines.extend(["", "## Within-seed head summaries", ""])
    for seed_value in sorted({int(row["seed"]) for row in operation_summary_by_seed}):
        dependency = operation_dependence[str(seed_value)]
        lines.append(
            f"- Seed {seed_value}: strongest D donorward shift is head "
            f"{most_effective_heads[str(seed_value)]['D']}; strongest I shift "
            f"is head {most_effective_heads[str(seed_value)]['I']}. "
            f"Paired I−D intervals are below zero for heads "
            f"{dependency['stronger_i_effect_heads']}, above zero for heads "
            f"{dependency['stronger_d_effect_heads']}, and include zero for "
            f"{dependency['no_clear_difference_heads']}."
        )
    (output_dir / "analysis_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Analysis complete. Artifacts saved to {output_dir}")
    return output_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-position, teacher-forced head patching with clustered CIs."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--seed0-observations", type=Path)
    parser.add_argument("--require-drive", action="store_true")
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or args.pairs != 200
        or args.bootstrap_replicates < 1
    ):
        parser.error(
            "batch size and bootstrap replicates must be positive; "
            "pair count must be exactly 200"
        )
    return args


def main() -> None:
    args = _parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    seed0_observations = (
        args.seed0_observations.expanduser().resolve()
        if args.seed0_observations is not None
        else None
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")
    if args.require_drive:
        drive_root = Path("/content/drive/MyDrive").resolve()
        if not drive_root.is_dir():
            raise SystemExit("Google Drive is not mounted at /content/drive/MyDrive")
        if not checkpoint_path.is_relative_to(drive_root):
            raise SystemExit("checkpoint must be inside mounted Drive")
        if not output_dir.is_relative_to(drive_root):
            raise SystemExit("output directory must be inside mounted Drive")
        if (
            seed0_observations is not None
            and not seed0_observations.is_relative_to(drive_root)
        ):
            raise SystemExit("seed-0 observations must be inside mounted Drive")
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    run_analysis(
        checkpoint,
        str(checkpoint_path),
        output_dir,
        device=args.device,
        batch_size=args.batch_size,
        pair_count=args.pairs,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        seed0_observations=seed0_observations,
    )


if __name__ == "__main__":
    main()
