from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import csv
import json
from pathlib import Path
import random
import re
from typing import Any

import numpy as np
import torch

from .analyze_heads import _forward, _make_example, _prompt_batch
from .data import Example, Vocabulary, build_splits, format_polynomial, parse_polynomial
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write to {path.name}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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
) -> Path:
    configuration = checkpoint.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("checkpoint does not contain its run configuration")
    if int(checkpoint.get("step", -1)) != 25_000:
        raise ValueError("this analysis expects the step-25,000 checkpoint")
    if (
        int(configuration["num_polys"]) != 1_000
        or int(configuration["seed"]) != 0
        or float(configuration["weight_decay"]) != 1.0
        or int(configuration["max_degree"]) != 5
        or int(configuration["coefficient_bound"]) != 3
        or int(configuration["heads"]) != 4
        or int(configuration["num_layers"]) != 1
        or not bool(configuration["layer_norm"])
    ):
        raise ValueError(
            "checkpoint does not match the 1,000-poly d5/c3 1-layer "
            "4-head pre-LayerNorm run"
        )
    if batch_size < 1 or bootstrap_replicates < 1 or pair_count < 200:
        raise ValueError(
            "batch size and bootstrap replicates must be positive and "
            "pair_count must be at least 200"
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
    pairs = select_counterfactual_pairs(
        training_expressions,
        heldout_expressions,
        max_degree=int(configuration["max_degree"]),
        pair_count=pair_count,
        seed=seed,
    )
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
    print(f"Step: 25,000; device: {selected_device}")
    print(
        f"Pairs: {len(pairs)}; original held-out anchors: "
        f"{len({pair.anchor_expression for pair in pairs})}"
    )
    print("Only model weights are restored; no optimizer or training loop is used.")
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
    _write_csv(
        output_dir / "position_patch_pairs.csv",
        [asdict(pair) for pair in pairs],
    )
    _write_csv(output_dir / "position_patch_observations.csv", rows)
    _write_csv(output_dir / "position_patch_summary.csv", summary_rows)
    summary = {
        "status": "complete",
        "checkpoint": checkpoint_label,
        "checkpoint_step": 25_000,
        "device": str(selected_device),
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
        "checkpoint_weights_modified": False,
        "optimizer_state_restored_or_used": False,
        "outputs": [
            "position_patch_pairs.csv",
            "position_patch_observations.csv",
            "position_patch_summary.csv",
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
        f"- Checkpoint: `{checkpoint_label}` (step 25,000)",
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
        "| Operation | Head | Pairs | Anchor clusters | Baseline margin | Patched margin | Change (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['operation']} | {row['head']} | {row['pair_count']} | "
            f"{row['anchor_cluster_count']} | {row['mean_base_margin']:.3f} | "
            f"{row['mean_patched_margin']:.3f} | {row['mean_margin_change']:.3f} "
            f"[{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] |"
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
    parser.add_argument("--require-drive", action="store_true")
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or args.pairs < 200
        or args.bootstrap_replicates < 1
    ):
        parser.error(
            "batch size and bootstrap replicates must be positive; "
            "pair count must be at least 200"
        )
    return args


def main() -> None:
    args = _parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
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
    )


if __name__ == "__main__":
    main()
