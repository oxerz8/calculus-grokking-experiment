from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import (
    Example,
    Vocabulary,
    build_splits,
    differentiate,
    equivalent_polynomials,
    format_polynomial,
    integrate,
    parse_polynomial,
)
from .experiment import IGNORE_INDEX
from .model import TinyCausalTransformer


@dataclass
class ForwardResult:
    logits: torch.Tensor
    attention: torch.Tensor | None
    head_outputs: torch.Tensor


def _layers(model: TinyCausalTransformer) -> list[nn.Module]:
    if isinstance(model.transformer, nn.TransformerEncoder):
        return list(model.transformer.layers)
    return list(model.transformer)


@torch.no_grad()
def _forward(
    model: TinyCausalTransformer,
    input_ids: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    donor_outputs: torch.Tensor | None = None,
    donor_heads: tuple[int, ...] = (),
    capture_attention: bool = False,
) -> ForwardResult:
    """Run this project's pre-LN block while exposing per-head output contributions."""
    sequence_length = input_ids.shape[1]
    if sequence_length > model.max_seq_len:
        raise ValueError("input length exceeds the checkpoint's maximum sequence length")
    if position_ids is None:
        position_ids = torch.arange(
            sequence_length, device=input_ids.device
        ).unsqueeze(0).expand_as(input_ids)
    elif position_ids.shape != input_ids.shape:
        raise ValueError("position_ids must match input_ids")

    hidden = model.token_embedding(input_ids) + model.position_embedding(position_ids)
    all_attention: list[torch.Tensor] = []
    all_head_outputs: list[torch.Tensor] = []
    causal_mask = torch.triu(
        torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=input_ids.device,
        ),
        diagonal=1,
    )

    for layer_index, layer in enumerate(_layers(model)):
        if not hasattr(layer, "norm1") or not bool(
            getattr(layer, "norm_first", False)
        ):
            raise ValueError("analysis expects the configured pre-LayerNorm transformer")
        attention = layer.self_attn
        if (
            not attention._qkv_same_embed_dim
            or attention.in_proj_weight is None
            or attention.bias_k is not None
            or attention.bias_v is not None
            or attention.add_zero_attn
        ):
            raise ValueError("analysis supports the project's standard self-attention")

        batch, seq, width = hidden.shape
        heads = attention.num_heads
        head_width = width // heads
        normed = layer.norm1(hidden)
        query, key, value = F.linear(
            normed, attention.in_proj_weight, attention.in_proj_bias
        ).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(batch, seq, heads, head_width).transpose(1, 2)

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
        if capture_attention:
            all_attention.append(weights)

        projected = []
        for head in range(heads):
            start = head * head_width
            stop = start + head_width
            projected.append(
                F.linear(
                    contexts[:, head],
                    attention.out_proj.weight[:, start:stop],
                    bias=None,
                )
            )
        head_outputs = torch.stack(projected, dim=1)
        if donor_outputs is not None and layer_index == 0:
            if donor_outputs.shape != head_outputs.shape:
                raise ValueError("donor and recipient head output shapes must match")
            head_outputs = head_outputs.clone()
            for head in donor_heads:
                head_outputs[:, head] = donor_outputs[:, head]
        all_head_outputs.append(head_outputs)

        attention_output = head_outputs.sum(dim=1)
        if attention.out_proj.bias is not None:
            attention_output = attention_output + attention.out_proj.bias
        hidden = hidden + layer.dropout1(attention_output)
        hidden = hidden + layer.dropout2(
            layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(hidden)))))
        )

    hidden = model.output_norm(hidden)
    return ForwardResult(
        model.output(hidden),
        torch.stack(all_attention, dim=1) if capture_attention else None,
        torch.stack(all_head_outputs, dim=1),
    )


def _prompt_batch(
    examples: list[Example], vocabulary: Vocabulary, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    encoded = [vocabulary.encode(example.source) for example in examples]
    lengths = [len(tokens) for tokens in encoded]
    width = max(lengths)
    ids = torch.full(
        (len(examples), width),
        vocabulary.pad_id,
        dtype=torch.long,
        device=device,
    )
    positions = torch.zeros_like(ids)
    for row, tokens in enumerate(encoded):
        ids[row, : len(tokens)] = torch.tensor(tokens, device=device)
        positions[row, : len(tokens)] = torch.arange(len(tokens), device=device)
    return ids, ids.eq(vocabulary.pad_id), positions, lengths


def _teacher_batch(
    examples: list[Example], vocabulary: Vocabulary, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    sources = [vocabulary.encode(example.source) for example in examples]
    targets = [
        vocabulary.encode(example.target) + [vocabulary.eos_id] for example in examples
    ]
    max_length = max(len(source) + len(target) for source, target in zip(sources, targets))
    inputs = torch.full(
        (len(examples), max_length - 1),
        vocabulary.pad_id,
        dtype=torch.long,
        device=device,
    )
    labels = torch.full_like(inputs, IGNORE_INDEX)
    source_lengths = [len(source) for source in sources]
    for row, (source, target) in enumerate(zip(sources, targets)):
        sequence = source + target
        inputs[row, : len(sequence) - 1] = torch.tensor(
            sequence[:-1], dtype=torch.long, device=device
        )
        labels[row, len(source) - 1 : len(sequence) - 1] = torch.tensor(
            sequence[len(source) :], dtype=torch.long, device=device
        )
    return inputs, labels, inputs.eq(vocabulary.pad_id), source_lengths


def _teacher_donor_inputs(
    recipient_inputs: torch.Tensor,
    recipient_padding: torch.Tensor,
    recipient_examples: list[Example],
    donor_examples: list[Example],
    vocabulary: Vocabulary,
) -> torch.Tensor:
    donor_inputs = recipient_inputs.clone()
    for row, (recipient, donor) in enumerate(
        zip(recipient_examples, donor_examples)
    ):
        if len(recipient.source) != len(donor.source):
            raise ValueError("paired prompts must have equal character lengths")
        donor_tokens = vocabulary.encode(donor.source)
        donor_inputs[row, : len(donor_tokens)] = torch.tensor(
            donor_tokens, dtype=torch.long, device=donor_inputs.device
        )
    if not torch.equal(
        donor_inputs.eq(vocabulary.pad_id), recipient_padding
    ):
        raise ValueError("paired prompts must have matching padded positions")
    return donor_inputs


def _coefficient_map(expression: str) -> dict[int, Fraction]:
    return parse_polynomial(expression)


def _terms(expression: str) -> list[dict[str, Any]]:
    parsed = _coefficient_map(expression)
    if expression == "0":
        return [
            {"start": 0, "stop": 1, "text": "0", "power": 0, "coefficient": 0.0}
        ]
    result: list[dict[str, Any]] = []
    for match in re.finditer(r"[+-]?[^+-]+", expression):
        text = match.group(0)
        term = parse_polynomial(text)
        power, coefficient = next(iter(term.items()))
        result.append(
            {
                "start": match.start(),
                "stop": match.end(),
                "text": text,
                "power": power,
                "coefficient": float(coefficient),
            }
        )
    if not parsed and expression != "0":
        raise ValueError(f"could not map polynomial terms for {expression!r}")
    return result


def _numeric_roles(expression: str) -> dict[int, tuple[str, int, float]]:
    roles: dict[int, tuple[str, int, float]] = {}
    for term in _terms(expression):
        text = term["text"]
        start = int(term["start"])
        sign_offset = 1 if text.startswith(("+", "-")) else 0
        x_position = text.find("x")
        caret_position = text.find("^")
        if caret_position >= 0:
            for local_index in range(caret_position + 1, len(text)):
                if text[local_index].isdigit():
                    roles[start + local_index] = (
                        "power",
                        int(term["power"]),
                        float(term["coefficient"]),
                    )
        coefficient_stop = x_position if x_position >= 0 else len(text)
        for local_index in range(sign_offset, coefficient_stop):
            if text[local_index].isdigit():
                roles[start + local_index] = (
                    "coefficient",
                    int(term["power"]),
                    float(term["coefficient"]),
                )
    return roles


def collect_attention_rows(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
    model_label: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        inputs, labels, padding, source_lengths = _teacher_batch(
            batch, vocabulary, device
        )
        trace = _forward(
            model,
            inputs,
            padding,
            capture_attention=True,
        )
        assert trace.attention is not None
        attention = trace.attention[:, 0]
        for row, example in enumerate(batch):
            source_terms = _terms(example.input_expression)
            target_roles = _numeric_roles(example.target)
            target_characters = example.target
            for char_index, (role, output_power, output_coefficient) in target_roles.items():
                query_position = source_lengths[row] - 1 + char_index
                if query_position >= attention.shape[-2]:
                    continue
                for input_term_index, input_term in enumerate(source_terms):
                    begin = 2 + int(input_term["start"])
                    end = 2 + int(input_term["stop"])
                    token_positions = list(range(begin, end))
                    term_mass = attention[
                        row, :, query_position, token_positions
                    ].sum(dim=-1)
                    for head, mass in enumerate(term_mass.tolist()):
                        rows.append(
                            {
                                "model": model_label,
                                "operation": example.operation,
                                "input_expression": example.input_expression,
                                "target_expression": example.target,
                                "target_char_index": char_index,
                                "target_char": target_characters[char_index],
                                "target_role": role,
                                "target_term_power": output_power,
                                "target_term_coefficient": output_coefficient,
                                "head": head,
                                "input_term_index": input_term_index,
                                "input_term_power": input_term["power"],
                                "input_term_coefficient": input_term["coefficient"],
                                "input_term_text": input_term["text"],
                                "input_term_character_count": len(token_positions),
                                "attention_mass": mass,
                                "attention_mass_per_term_character": mass
                                / len(token_positions),
                            }
                        )
    return rows


def _summarize_attention(
    rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    aggregates: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        key = (
            row["model"],
            row["operation"],
            row["head"],
            row["target_role"],
            row["target_term_power"],
            row["input_term_power"],
        )
        aggregates[key].append(float(row["attention_mass"]))
    result = []
    for key, values in sorted(aggregates.items()):
        model, operation, head, role, output_power, input_power = key
        result.append(
            {
                "model": model,
                "operation": operation,
                "head": head,
                "target_role": role,
                "target_term_power": output_power,
                "input_term_power": input_power,
                "count": len(values),
                "mean_attention_mass": float(np.mean(values)),
                "std_attention_mass": float(np.std(values)),
            }
        )
    return result


def _make_example(expression: str, operation: str) -> Example:
    coefficients = _coefficient_map(expression)
    degree = max(coefficients, default=0)
    leading_coefficient_sign = (
        1 if coefficients.get(degree, Fraction(0)) >= 0 else -1
    )
    target_coefficients = (
        differentiate(coefficients) if operation == "D" else integrate(coefficients)
    )
    return Example(
        source=f"{operation}:{expression}=",
        target=format_polynomial(target_coefficients),
        operation=operation,
        input_expression=expression,
        degree=degree,
        leading_coefficient_sign=leading_coefficient_sign,
    )


def _controlled_pairs(
    heldout_expressions: set[str],
    seed: int,
    limit: int,
) -> list[dict[str, Any]]:
    candidates: dict[int, list[tuple[str, str]]] = defaultdict(list)
    expressions = sorted(heldout_expressions)
    for original, variant in itertools.combinations(expressions, 2):
        original_coefficients = _coefficient_map(original)
        variant_coefficients = _coefficient_map(variant)
        if original_coefficients.keys() != variant_coefficients.keys():
            continue
        changed_powers = [
            power
            for power in original_coefficients
            if original_coefficients[power] != variant_coefficients[power]
        ]
        if len(changed_powers) != 1 or len(original) != len(variant):
            continue
        candidates[changed_powers[0]].append((original, variant))

    rng = random.Random(seed)
    by_power: dict[int, list[tuple[str, str]]] = {}
    for power, pairs in candidates.items():
        by_power[power] = sorted(set(pairs))
        rng.shuffle(by_power[power])

    selected: list[tuple[int, str, str]] = []
    while len(selected) < limit and any(by_power.values()):
        for power in sorted(by_power):
            if by_power[power] and len(selected) < limit:
                original, variant = by_power[power].pop()
                selected.append((power, original, variant))
    return [
        {
            "pair_id": index,
            "changed_power": power,
            "original_expression": original,
            "variant_expression": variant,
            "both_are_original_heldout": True,
        }
        for index, (power, original, variant) in enumerate(selected[:limit])
    ]


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no records to save to {path.name}")
    import csv

    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def _generate(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    *,
    donors: list[Example] | None = None,
    donor_heads: tuple[int, ...] = (),
) -> list[str]:
    predictions: list[str] = []
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        donor_batch = donors[start : start + batch_size] if donors is not None else None
        ids, padding, positions, lengths = _prompt_batch(batch, vocabulary, device)
        if donor_batch is not None:
            donor_ids, donor_padding, donor_positions, donor_lengths = _prompt_batch(
                donor_batch, vocabulary, device
            )
            if donor_lengths != lengths or not torch.equal(padding, donor_padding):
                raise ValueError("resampling requires matching prompt lengths")
        emitted: list[list[int]] = [[] for _ in batch]
        finished = torch.zeros(len(batch), dtype=torch.bool, device=device)
        generated_counts = torch.zeros(len(batch), dtype=torch.long, device=device)

        for token_index in range(max_new_tokens):
            if donor_batch is None or not donor_heads:
                trace = _forward(model, ids, padding, positions)
            else:
                donor_trace = _forward(
                    model, donor_ids, donor_padding, donor_positions
                )
                trace = _forward(
                    model,
                    ids,
                    padding,
                    positions,
                    donor_outputs=donor_trace.head_outputs[:, 0],
                    donor_heads=donor_heads,
                )
            query_positions = torch.as_tensor(lengths, device=device) - 1
            if token_index:
                query_positions.fill_(ids.shape[1] - 1)
            next_logits = trace.logits[
                torch.arange(len(batch), device=device), query_positions
            ].clone()
            next_logits[:, vocabulary.pad_id] = -torch.inf
            next_tokens = next_logits.argmax(dim=-1)
            active = ~finished
            for row, token in enumerate(next_tokens.tolist()):
                if active[row]:
                    emitted[row].append(token)
            finished |= active & next_tokens.eq(vocabulary.eos_id)
            if bool(finished.all()) or token_index + 1 == max_new_tokens:
                break

            appended = torch.where(
                active, next_tokens, vocabulary.pad_id
            ).unsqueeze(1)
            ids = torch.cat((ids, appended), dim=1)
            padding = torch.cat((padding, (~active).unsqueeze(1)), dim=1)
            generated_counts += active.long()
            next_positions = torch.where(
                active,
                torch.as_tensor(lengths, device=device) + generated_counts - 1,
                0,
            )
            positions = torch.cat((positions, next_positions.unsqueeze(1)), dim=1)
            if donor_batch is not None:
                donor_ids = torch.cat((donor_ids, appended), dim=1)
                donor_padding = torch.cat((donor_padding, (~active).unsqueeze(1)), dim=1)
                donor_positions = torch.cat(
                    (donor_positions, next_positions.unsqueeze(1)), dim=1
                )
        predictions.extend(vocabulary.decode(tokens) for tokens in emitted)
    return predictions


@torch.no_grad()
def _teacher_forced_scores(
    model: TinyCausalTransformer,
    examples: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
    *,
    donors: list[Example] | None = None,
    donor_heads: tuple[int, ...] = (),
) -> tuple[list[float], list[bool]]:
    mean_token_log_probabilities: list[float] = []
    exact_rows: list[bool] = []
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        donor_batch = donors[start : start + batch_size] if donors is not None else None
        inputs, labels, padding, _ = _teacher_batch(batch, vocabulary, device)
        position_ids = torch.arange(inputs.shape[1], device=device).unsqueeze(0).expand_as(inputs)
        donor_outputs = None
        if donor_batch is not None and donor_heads:
            donor_inputs = _teacher_donor_inputs(
                inputs, padding, batch, donor_batch, vocabulary
            )
            donor_trace = _forward(
                model, donor_inputs, padding, position_ids
            )
            donor_outputs = donor_trace.head_outputs[:, 0]
        trace = _forward(
            model,
            inputs,
            padding,
            position_ids,
            donor_outputs=donor_outputs,
            donor_heads=donor_heads,
        )
        target_mask = labels.ne(IGNORE_INDEX)
        log_probabilities = F.log_softmax(trace.logits, dim=-1)
        selected = log_probabilities.gather(
            -1, labels.clamp_min(0).unsqueeze(-1)
        ).squeeze(-1)
        correct = trace.logits.argmax(dim=-1).eq(labels) & target_mask
        for row in range(len(batch)):
            mask = target_mask[row]
            mean_token_log_probabilities.append(
                float(selected[row, mask].mean().item())
            )
            exact_rows.append(bool(correct[row, mask].all()))
    return mean_token_log_probabilities, exact_rows


def _exact_accuracy(
    examples: list[Example], predictions: list[str]
) -> float:
    if not examples:
        return math.nan
    return float(
        np.mean(
            [
                equivalent_polynomials(prediction, example.target)
                for prediction, example in zip(predictions, examples)
            ]
        )
    )


def _eligible_resample_examples(
    examples: list[Example], seed: int
) -> tuple[list[Example], list[Example]]:
    groups: dict[tuple[str, int], list[Example]] = defaultdict(list)
    for example in examples:
        groups[(example.operation, len(example.source))].append(example)
    rng = random.Random(seed)
    retained: list[Example] = []
    donors: list[Example] = []
    for example in examples:
        candidates = [
            other
            for other in groups[(example.operation, len(example.source))]
            if other.input_expression != example.input_expression
        ]
        if not candidates:
            continue
        retained.append(example)
        donors.append(rng.choice(candidates))
    return retained, donors


def _rank_and_ablate(
    model: TinyCausalTransformer,
    model_label: str,
    heldout: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, list[int]], dict[str, tuple[list[Example], list[Example]]]]:
    result_rows: list[dict[str, Any]] = []
    rankings: dict[str, list[int]] = {}
    resample_data: dict[str, tuple[list[Example], list[Example]]] = {}
    for operation in ("D", "I"):
        operation_examples = [example for example in heldout if example.operation == operation]
        retained, donors = _eligible_resample_examples(
            operation_examples, seed + (0 if operation == "D" else 1)
        )
        resample_data[operation] = (retained, donors)
        baseline = _exact_accuracy(
            retained,
            _generate(
                model, retained, vocabulary, device, batch_size, max_new_tokens
            ),
        )
        drops: list[tuple[float, int]] = []
        for head in range(_layers(model)[0].self_attn.num_heads):
            predictions = _generate(
                model,
                retained,
                vocabulary,
                device,
                batch_size,
                max_new_tokens,
                donors=donors,
                donor_heads=(head,),
            )
            accuracy = _exact_accuracy(retained, predictions)
            drop = baseline - accuracy
            drops.append((drop, head))
            result_rows.append(
                {
                    "model": model_label,
                    "analysis": "single_head",
                    "ranking_operation": operation,
                    "evaluated_operation": operation,
                    "head_set": str(head),
                    "head_count": 1,
                    "n_examples": len(retained),
                    "baseline_exact_accuracy": baseline,
                    "resampled_exact_accuracy": accuracy,
                    "exact_accuracy_drop": drop,
                }
            )
        rankings[operation] = [
            head for _, head in sorted(drops, key=lambda value: (-value[0], value[1]))
        ]
    return result_rows, rankings, resample_data


def _cross_operation_ablation(
    trained_model: TinyCausalTransformer,
    untrained_model: TinyCausalTransformer,
    trained_rankings: dict[str, list[int]],
    heldout: list[Example],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    baseline_by_model_op: dict[tuple[str, str], tuple[list[Example], list[Example], float]],
) -> list[dict[str, Any]]:
    models = {"trained": trained_model, "untrained": untrained_model}
    heads = _layers(trained_model)[0].self_attn.num_heads
    rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for ranking_operation, evaluated_operation in (("D", "I"), ("I", "D")):
        top = trained_rankings[ranking_operation]
        for size in (1, min(2, heads)):
            top_set = tuple(sorted(top[:size]))
            combinations = list(itertools.combinations(range(heads), size))
            random_sets = [combination for combination in combinations if combination != top_set]
            rng.shuffle(random_sets)
            for head_set, set_type in [(top_set, "top_ranked"), *[(s, "random") for s in random_sets]]:
                examples, donors, baseline = baseline_by_model_op[
                    ("trained", evaluated_operation)
                ]
                for model_label, model in models.items():
                    if model_label == "untrained":
                        baseline = baseline_by_model_op[
                            ("untrained", evaluated_operation)
                        ][2]
                    predictions = _generate(
                        model,
                        examples,
                        vocabulary,
                        device,
                        batch_size,
                        max_new_tokens,
                        donors=donors,
                        donor_heads=tuple(head_set),
                    )
                    accuracy = _exact_accuracy(examples, predictions)
                    rows.append(
                        {
                            "model": model_label,
                            "analysis": "cross_operation",
                            "ranking_operation": ranking_operation,
                            "evaluated_operation": evaluated_operation,
                            "head_set_type": set_type,
                            "head_set": ",".join(map(str, head_set)),
                            "head_count": size,
                            "n_examples": len(examples),
                            "baseline_exact_accuracy": baseline,
                            "resampled_exact_accuracy": accuracy,
                            "exact_accuracy_drop": baseline - accuracy,
                        }
                    )
    return rows


def _patching(
    models: dict[str, TinyCausalTransformer],
    pair_rows: list[dict[str, Any]],
    vocabulary: Vocabulary,
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    head_count = _layers(next(iter(models.values())))[0].self_attn.num_heads
    for model_label, model in models.items():
        for operation in ("D", "I"):
            for direction in ("original_to_variant", "variant_to_original"):
                recipients: list[Example] = []
                donors: list[Example] = []
                pair_meta: list[dict[str, Any]] = []
                for pair in pair_rows:
                    first = _make_example(pair["original_expression"], operation)
                    second = _make_example(pair["variant_expression"], operation)
                    if direction == "original_to_variant":
                        recipients.append(second)
                        donors.append(first)
                    else:
                        recipients.append(first)
                        donors.append(second)
                    pair_meta.append(pair)
                if not recipients:
                    continue

                base_predictions = _generate(
                    model, recipients, vocabulary, device, batch_size, max_new_tokens
                )
                base_exact = [
                    equivalent_polynomials(prediction, example.target)
                    for prediction, example in zip(base_predictions, recipients)
                ]
                donor_exact = [
                    equivalent_polynomials(prediction, example.target)
                    for prediction, example in zip(base_predictions, donors)
                ]
                baseline_logprobs, baseline_teacher_exact = _teacher_forced_scores(
                    model, recipients, vocabulary, device, batch_size
                )
                for head in range(head_count):
                    patched_predictions = _generate(
                        model,
                        recipients,
                        vocabulary,
                        device,
                        batch_size,
                        max_new_tokens,
                        donors=donors,
                        donor_heads=(head,),
                    )
                    patched_exact = [
                        equivalent_polynomials(prediction, example.target)
                        for prediction, example in zip(patched_predictions, recipients)
                    ]
                    patched_donor_exact = [
                        equivalent_polynomials(prediction, example.target)
                        for prediction, example in zip(patched_predictions, donors)
                    ]
                    patched_logprobs, patched_teacher_exact = _teacher_forced_scores(
                        model,
                        recipients,
                        vocabulary,
                        device,
                        batch_size,
                        donors=donors,
                        donor_heads=(head,),
                    )
                    for index, pair in enumerate(pair_meta):
                        rows.append(
                            {
                                "model": model_label,
                                "operation": operation,
                                "direction": direction,
                                "changed_input_power": pair["changed_power"],
                                "original_expression": pair["original_expression"],
                                "variant_expression": pair["variant_expression"],
                                "pair_id": pair["pair_id"],
                                "head": head,
                                "n_pairs": len(recipients),
                                "baseline_greedy_exact": int(base_exact[index]),
                                "patched_greedy_exact": int(patched_exact[index]),
                                "greedy_exact_change": int(patched_exact[index])
                                - int(base_exact[index]),
                                "baseline_donor_target_exact": int(donor_exact[index]),
                                "patched_donor_target_exact": int(
                                    patched_donor_exact[index]
                                ),
                                "donor_target_exact_change": int(
                                    patched_donor_exact[index]
                                )
                                - int(donor_exact[index]),
                                "baseline_mean_correct_token_logprob": baseline_logprobs[
                                    index
                                ],
                                "patched_mean_correct_token_logprob": patched_logprobs[
                                    index
                                ],
                                "correct_token_logprob_change": patched_logprobs[index]
                                - baseline_logprobs[index],
                                "baseline_teacher_forced_exact": int(
                                    baseline_teacher_exact[index]
                                ),
                                "patched_teacher_forced_exact": int(
                                    patched_teacher_exact[index]
                                ),
                            }
                        )
    return rows


def _save_plots(
    output_dir: Path,
    attention_summary: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    patch_rows: list[dict[str, Any]],
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    powers = list(range(6))
    for row_index, model_label in enumerate(("trained", "untrained")):
        for column_index, operation in enumerate(("D", "I")):
            axis = axes[row_index, column_index]
            for head in range(4):
                means = []
                for power in powers:
                    values = [
                        row["mean_attention_mass"]
                        for row in attention_summary
                        if row["model"] == model_label
                        and row["operation"] == operation
                        and row["head"] == head
                        and row["input_term_power"] == power
                    ]
                    means.append(float(np.mean(values)) if values else np.nan)
                axis.plot(powers, means, marker="o", label=f"head {head}")
            axis.set_title(f"{model_label.capitalize()} model, {operation}")
            axis.set_xlabel("Input term power")
            axis.set_ylabel("Mean attention mass to term")
            axis.set_xticks(powers)
            axis.grid(alpha=0.25)
            axis.legend()
    figure.suptitle("Attention mass to input terms at coefficient/power output positions")
    figure.savefig(output_dir / "attention_by_input_power.png", dpi=150)
    plt.close(figure)

    single = [
        row
        for row in ablation_rows
        if row["model"] == "trained" and row["analysis"] == "single_head"
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, operation in zip(axes, ("D", "I")):
        selected = [row for row in single if row["evaluated_operation"] == operation]
        axis.bar(
            [f"head {row['head_set']}" for row in selected],
            [row["exact_accuracy_drop"] for row in selected],
        )
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(f"Same-operation resampling, {operation}")
        axis.set_ylabel("Exact accuracy drop")
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output_dir / "single_head_resample_effect.png", dpi=150)
    plt.close(figure)

    patch_means: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    for row in patch_rows:
        patch_means[
            (
                row["model"],
                row["operation"],
                row["direction"],
                row["head"],
            )
        ].append(float(row["greedy_exact_change"]))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, operation in zip(axes, ("D", "I")):
        positions = np.arange(4)
        width = 0.36
        for offset, model_label in ((-width / 2, "trained"), (width / 2, "untrained")):
            values = []
            for head in range(4):
                selected = [
                    value
                    for (model, op, _direction, h), entries in patch_means.items()
                    if model == model_label and op == operation and h == head
                    for value in entries
                ]
                values.append(float(np.mean(selected)) if selected else 0.0)
            axis.bar(positions + offset, values, width, label=model_label)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(positions, [f"head {head}" for head in range(4)])
        axis.set_title(f"Coefficient-pair patching, {operation}")
        axis.set_ylabel("Mean change in greedy exact correctness")
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output_dir / "coefficient_patch_effect.png", dpi=150)
    plt.close(figure)


def _write_report(
    path: Path,
    checkpoint_path: Path,
    step: int,
    heldout_polynomials: int,
    pair_count: int,
    attention_summary: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    patch_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Held-out attention and intervention analysis",
        "",
        f"- Checkpoint: `{checkpoint_path}` (step {step:,})",
        f"- Held-out unique polynomials: {heldout_polynomials:,}",
        f"- Controlled coefficient pairs: {pair_count:,}",
        "- Model weights were loaded read-only; no optimizer or training loop was used.",
        "",
        "## Attention allocation",
        "",
        "`attention_by_output_token.csv` records the sum of each head's attention "
        "mass over every input monomial for teacher-forced answer characters "
        "classified as coefficient digits or exponent digits. `attention_summary.csv` "
        "aggregates by operation, output role, head, and input/output powers. "
        "Attention allocation is descriptive and is not by itself evidence that a "
        "head causally uses a term.",
        "",
        "## Resample ablation",
        "",
        "`resample_ablation.csv` replaces selected head output contributions "
        "throughout the autoregressive sequence with contributions computed from "
        "a different held-out polynomial of the same operation and prompt length. "
        "Cross-operation rows test D-ranked heads on I and I-ranked heads on D; "
        "random rows enumerate same-size alternative head sets. The untrained "
        "model uses the same held-out split and donor-selection rule.",
        "",
        "## Coefficient-pair patching",
        "",
        "`coefficient_patching.csv` patches a single head's projected output "
        "contribution from the paired polynomial into the recipient at every "
        "sequence position. Both directions are measured. It reports greedy "
        "exact-answer changes for both recipient and donor targets, plus "
        "teacher-forced recipient-target log-probability "
        "changes, separately for D and I and for the untrained control.",
        "",
        "These interventions show effects under the tested resampling/patching "
        "distribution; they do not alone establish a complete mechanism. Every "
        "controlled pair consists of two distinct polynomials from the original "
        "held-out split, differs in exactly one nonzero coefficient, and preserves "
        "term support and prompt length. No synthetic polynomial variants are used.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _analysis(args: argparse.Namespace) -> Path:
    started = time.perf_counter()
    run_dir = args.run_dir.expanduser().resolve()
    checkpoint_path = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint
        else run_dir / "checkpoints" / f"step_{args.checkpoint_step:08d}.pt"
    )
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run folder does not exist: {run_dir}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"required checkpoint does not exist: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    configuration = checkpoint.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("checkpoint does not contain its run configuration")
    step = int(checkpoint["step"])
    if step != args.checkpoint_step:
        raise ValueError(
            f"requested step {args.checkpoint_step}, but checkpoint contains step {step}"
        )
    if int(configuration["num_polys"]) != 1_000:
        raise ValueError("the selected checkpoint is not the 1,000-polynomial run")
    if float(configuration["weight_decay"]) != 1.0:
        raise ValueError("the selected checkpoint does not use weight decay 1.0")
    if int(configuration["seed"]) != 0:
        raise ValueError("the selected checkpoint does not use seed 0")
    if (
        int(configuration["max_degree"]) != 5
        or int(configuration["coefficient_bound"]) != 3
        or int(configuration["heads"]) != 4
        or int(configuration["num_layers"]) != 1
    ):
        raise ValueError("the selected checkpoint does not match the expected 1-layer, 4-head d5/c3 run")
    if not configuration.get("equals_delimiter"):
        raise ValueError("the selected checkpoint was not trained with '=' prompts")

    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    drive_root = Path("/content/drive/MyDrive").resolve()
    if args.require_drive:
        if not drive_root.is_dir():
            raise SystemExit("Google Drive is not mounted at /content/drive/MyDrive")
        if not checkpoint_path.is_relative_to(drive_root):
            raise SystemExit("checkpoint must be in mounted Google Drive")
        if not args.output_dir.expanduser().resolve().is_relative_to(drive_root):
            raise SystemExit("analysis output must be inside mounted Google Drive")

    training, heldout = build_splits(
        n_polynomials=int(configuration["num_polys"]),
        max_degree=int(configuration["max_degree"]),
        coefficient_bound=int(configuration["coefficient_bound"]),
        train_fraction=float(configuration["train_fraction"]),
        seed=int(configuration["seed"]),
        term_probability=float(configuration["term_probability"]),
        equals_delimiter=True,
    )
    train_expressions = {example.input_expression for example in training}
    heldout_expressions = {example.input_expression for example in heldout}
    if train_expressions & heldout_expressions:
        raise ValueError("train/held-out polynomial split is not disjoint")
    if any(not example.source.endswith("=") for example in heldout):
        raise ValueError("regenerated held-out prompts do not end in '='")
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
    model.to(device).eval()
    torch.manual_seed(int(configuration["seed"]))
    untrained_model = TinyCausalTransformer(
        vocab_size=len(vocabulary.tokens),
        max_seq_len=int(configuration["max_sequence_length"]),
        d_model=int(configuration["d_model"]),
        n_heads=int(configuration["heads"]),
        n_layers=int(configuration["num_layers"]),
        dropout=float(configuration["dropout"]),
        layer_norm=bool(configuration["layer_norm"]),
        activation=str(configuration["activation"]),
        ff_width=int(configuration["ff_width"]),
    ).to(device).eval()

    if args.output_dir is None:
        raise ValueError("specify --output-dir under the Drive run folder")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"analysis output already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    print(f"Using final checkpoint: {checkpoint_path}")
    print(f"Checkpoint step: {step:,}; device: {device}")
    print(f"Held-out polynomials: {len(heldout_expressions):,}")
    print(f"Analysis output: {output_dir}")
    print("Checkpoint weights are read-only; no training will occur.")
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "status": "running",
                "checkpoint": str(checkpoint_path),
                "checkpoint_step": step,
                "configuration": configuration,
                "device": str(device),
                "model_weights_modified": False,
                "optimizer_state_restored_or_used": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    probe_examples = heldout[: min(args.batch_size, len(heldout))]
    prompt_ids, prompt_padding, prompt_positions, _ = _prompt_batch(
        probe_examples, vocabulary, device
    )
    native_logits, _ = model(
        prompt_ids,
        key_padding_mask=prompt_padding,
        position_ids=prompt_positions,
    )
    instrumented = _forward(model, prompt_ids, prompt_padding, prompt_positions)
    torch.testing.assert_close(
        instrumented.logits, native_logits, rtol=3e-5, atol=3e-5
    )
    print("Instrumentation check passed.")

    print("Recording held-out attention by answer-token role...")
    raw_attention = collect_attention_rows(
        model, heldout, vocabulary, device, args.batch_size, "trained"
    )
    raw_attention.extend(
        collect_attention_rows(
            untrained_model, heldout, vocabulary, device, args.batch_size, "untrained"
        )
    )
    attention_summary = _summarize_attention(raw_attention)
    _write_rows(output_dir / "attention_by_output_token.csv", raw_attention)
    _write_rows(output_dir / "attention_summary.csv", attention_summary)

    max_new_tokens = max(
        len(vocabulary.encode(example.target)) + 1 for example in heldout
    )
    trained_ablation_rows: list[dict[str, Any]] = []
    trained_rankings: dict[str, list[int]] = {}
    model_resample: dict[
        tuple[str, str], tuple[list[Example], list[Example], float]
    ] = {}
    all_ablation_rows: list[dict[str, Any]] = []
    for model_label, candidate_model in (
        ("trained", model),
        ("untrained", untrained_model),
    ):
        single_rows, rankings, resample_data = _rank_and_ablate(
            candidate_model,
            model_label,
            heldout,
            vocabulary,
            device,
            args.batch_size,
            max_new_tokens,
            int(configuration["seed"]) + 71,
        )
        all_ablation_rows.extend(single_rows)
        if model_label == "trained":
            trained_ablation_rows = single_rows
            trained_rankings = rankings
        for operation in ("D", "I"):
            examples, donors = resample_data[operation]
            baseline = next(
                row["baseline_exact_accuracy"]
                for row in single_rows
                if row["evaluated_operation"] == operation
            )
            model_resample[(model_label, operation)] = (
                examples,
                donors,
                baseline,
            )
    all_ablation_rows.extend(
        _cross_operation_ablation(
            model,
            untrained_model,
            trained_rankings,
            heldout,
            vocabulary,
            device,
            args.batch_size,
            max_new_tokens,
            int(configuration["seed"]) + 97,
            model_resample,
        )
    )
    _write_rows(output_dir / "resample_ablation.csv", all_ablation_rows)

    print("Building held-out one-coefficient-change pairs...")
    pair_rows = _controlled_pairs(
        heldout_expressions, int(configuration["seed"]) + 101, args.max_pairs
    )
    if not pair_rows:
        raise ValueError("no valid held-out coefficient pairs were generated")
    print(f"Using {len(pair_rows)} controlled coefficient pairs.")
    patch_rows = _patching(
        {"trained": model, "untrained": untrained_model},
        pair_rows,
        vocabulary,
        device,
        args.batch_size,
        max_new_tokens,
    )
    _write_rows(output_dir / "coefficient_patching.csv", patch_rows)
    _save_plots(output_dir, attention_summary, all_ablation_rows, patch_rows)
    _write_report(
        output_dir / "analysis_report.md",
        checkpoint_path,
        step,
        len(heldout_expressions),
        len(pair_rows),
        attention_summary,
        all_ablation_rows,
        patch_rows,
    )
    summary = {
        "status": "complete",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": step,
        "configuration": configuration,
        "device": str(device),
        "heldout_polynomial_count": len(heldout_expressions),
        "heldout_example_count": len(heldout),
        "training_polynomial_count": len(train_expressions),
        "training_examples_used_for_analysis": 0,
        "controlled_pair_count": len(pair_rows),
        "pair_limit": args.max_pairs,
        "coefficient_pairs_use_only_original_heldout_polynomials": True,
        "resample_donor_rule": (
            "different held-out polynomial, same operation and prompt character length"
        ),
        "probe_or_model_training_performed": False,
        "checkpoint_weights_modified": False,
        "optimizer_state_restored_or_used": False,
        "outputs": [
            "attention_by_output_token.csv",
            "attention_summary.csv",
            "coefficient_patching.csv",
            "resample_ablation.csv",
            "attention_by_input_power.png",
            "single_head_resample_effect.png",
            "coefficient_patch_effect.png",
            "analysis_report.md",
        ],
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Analysis complete. Artifacts saved to {output_dir}")
    return output_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only head attention, patching, and resample-ablation analysis."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-step", type=int, default=25_000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-pairs", type=int, default=32)
    parser.add_argument("--require-drive", action="store_true")
    args = parser.parse_args()
    if args.checkpoint_step < 1 or args.batch_size < 1 or args.max_pairs < 1:
        parser.error("checkpoint step, batch size, and max pairs must be positive")
    return args


def main() -> None:
    _analysis(_parse_args())


if __name__ == "__main__":
    main()
