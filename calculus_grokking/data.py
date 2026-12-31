from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import random
import re
from typing import Mapping


Polynomial = dict[int, Fraction]
PAD_TOKEN = "<pad>"
EOS_TOKEN = "<eos>"
CHARACTERS = "0123456789DxI:+-*/^x="


def format_polynomial(coefficients: Mapping[int, Fraction | int]) -> str:
    """Format a polynomial in descending-power canonical form."""
    terms: list[str] = []
    for exponent in sorted(coefficients, reverse=True):
        if not isinstance(exponent, int) or exponent < 0:
            raise ValueError("polynomial exponents must be nonnegative integers")
        coefficient = Fraction(coefficients[exponent])
        if coefficient == 0:
            continue

        magnitude = abs(coefficient)
        coefficient_text = (
            str(magnitude.numerator)
            if magnitude.denominator == 1
            else f"{magnitude.numerator}/{magnitude.denominator}"
        )
        if exponent == 0:
            term = coefficient_text
        elif exponent == 1:
            term = "x" if magnitude == 1 else f"{coefficient_text}*x"
        else:
            term = f"x^{exponent}" if magnitude == 1 else f"{coefficient_text}*x^{exponent}"

        if not terms:
            terms.append(f"-{term}" if coefficient < 0 else term)
        else:
            terms.append(f"-{term}" if coefficient < 0 else f"+{term}")
    return "".join(terms) or "0"


_TERM = re.compile(
    r"(?:(\d+(?:/\d+)?)\*x(?:\^(\d+))?|x(?:\^(\d+))?|(\d+(?:/\d+)?))\Z"
)


def parse_polynomial(expression: str) -> Polynomial:
    """Parse the polynomial syntax emitted by format_polynomial."""
    if not expression:
        raise ValueError("polynomial expression cannot be empty")

    coefficients: Polynomial = {}
    index = 0
    while index < len(expression):
        sign = 1
        if expression[index] in "+-":
            sign = -1 if expression[index] == "-" else 1
            index += 1
        start = index
        while index < len(expression) and expression[index] not in "+-":
            index += 1
        if start == index:
            raise ValueError(f"invalid polynomial expression: {expression!r}")

        term = expression[start:index]
        match = _TERM.fullmatch(term)
        if match is None:
            raise ValueError(f"invalid polynomial term: {term!r}")
        coefficient_text, coefficient_power, unit_power, constant_text = match.groups()
        if coefficient_text is not None:
            coefficient = Fraction(coefficient_text)
            exponent = int(coefficient_power) if coefficient_power is not None else 1
        elif unit_power is not None or term == "x":
            coefficient = Fraction(1)
            exponent = int(unit_power) if unit_power is not None else 1
        else:
            coefficient = Fraction(constant_text)
            exponent = 0

        coefficients[exponent] = coefficients.get(exponent, Fraction(0)) + sign * coefficient
        if index < len(expression) and index == len(expression) - 1:
            raise ValueError(f"invalid polynomial expression: {expression!r}")

    return {exponent: value for exponent, value in coefficients.items() if value}


def differentiate(coefficients: Mapping[int, Fraction | int]) -> Polynomial:
    return {
        exponent - 1: Fraction(coefficient) * exponent
        for exponent, coefficient in coefficients.items()
        if exponent > 0 and coefficient != 0
    }


def integrate(coefficients: Mapping[int, Fraction | int]) -> Polynomial:
    """Return the zero-constant antiderivative using exact fractions."""
    return {
        exponent + 1: Fraction(coefficient, exponent + 1)
        for exponent, coefficient in coefficients.items()
        if coefficient != 0
    }


def equivalent_polynomials(left: str, right: str) -> bool:
    try:
        return parse_polynomial(left) == parse_polynomial(right)
    except (ValueError, ZeroDivisionError):
        return False


@dataclass(frozen=True)
class Example:
    source: str
    target: str
    operation: str
    input_expression: str
    degree: int
    leading_coefficient_sign: int


class Vocabulary:
    def __init__(self) -> None:
        self.tokens = [PAD_TOKEN, EOS_TOKEN, *CHARACTERS]
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.eos_id = self.token_to_id[EOS_TOKEN]

    def encode(self, text: str) -> list[int]:
        try:
            return [self.token_to_id[character] for character in text]
        except KeyError as error:
            raise ValueError(f"character is outside the polynomial vocabulary: {error.args[0]!r}") from error

    def decode(self, token_ids: list[int]) -> str:
        characters: list[str] = []
        for token_id in token_ids:
            if token_id == self.eos_id:
                break
            if token_id == self.pad_id:
                raise ValueError("cannot decode a padding token")
            characters.append(self.tokens[token_id])
        return "".join(characters)


def _sample_polynomial(
    rng: random.Random,
    max_degree: int,
    coefficient_bound: int,
    term_probability: float,
) -> Polynomial:
    coefficients: Polynomial = {}
    for exponent in range(max_degree + 1):
        if rng.random() < term_probability:
            coefficient = rng.randint(-coefficient_bound, coefficient_bound)
            if coefficient:
                coefficients[exponent] = Fraction(coefficient)
    if not coefficients:
        exponent = rng.randint(0, max_degree)
        coefficients[exponent] = Fraction(rng.choice((-1, 1)))
    return coefficients


def build_splits(
    n_polynomials: int = 256,
    max_degree: int = 5,
    coefficient_bound: int = 3,
    train_fraction: float = 0.8,
    seed: int = 0,
    term_probability: float = 0.55,
    equals_delimiter: bool = True,
) -> tuple[list[Example], list[Example]]:
    """Generate deterministic train/test examples split by whole polynomial."""
    if n_polynomials < 2:
        raise ValueError("n_polynomials must be at least 2")
    if max_degree < 0 or coefficient_bound < 1:
        raise ValueError("max_degree must be nonnegative and coefficient_bound positive")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 <= term_probability <= 1:
        raise ValueError("term_probability must be between 0 and 1")
    possible = (2 * coefficient_bound + 1) ** (max_degree + 1) - 1
    if n_polynomials > possible:
        raise ValueError(f"at most {possible} nonzero polynomials are available")

    rng = random.Random(seed)
    polynomials: dict[str, Polynomial] = {}
    while len(polynomials) < n_polynomials:
        coefficients = _sample_polynomial(
            rng, max_degree, coefficient_bound, term_probability
        )
        polynomials.setdefault(format_polynomial(coefficients), coefficients)

    expressions = list(polynomials)
    rng.shuffle(expressions)
    split_at = min(n_polynomials - 1, max(1, round(n_polynomials * train_fraction)))
    training_expressions = expressions[:split_at]
    held_out_expressions = expressions[split_at:]

    def make_examples(selected: list[str]) -> list[Example]:
        examples: list[Example] = []
        for expression in selected:
            coefficients = polynomials[expression]
            degree = max(coefficients)
            leading_sign = 1 if coefficients[degree] > 0 else -1
            for operation, derivative in (("D", True), ("I", False)):
                target_coefficients = (
                    differentiate(coefficients) if derivative else integrate(coefficients)
                )
                examples.append(
                    Example(
                        source=f"{operation}:{expression}{'=' if equals_delimiter else ''}",
                        target=format_polynomial(target_coefficients),
                        operation=operation,
                        input_expression=expression,
                        degree=degree,
                        leading_coefficient_sign=leading_sign,
                    )
                )
        rng.shuffle(examples)
        return examples

    return make_examples(training_expressions), make_examples(held_out_expressions)
