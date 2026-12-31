import unittest
from fractions import Fraction

from calculus_grokking.data import (
    CHARACTERS,
    Vocabulary,
    build_splits,
    differentiate,
    equivalent_polynomials,
    format_polynomial,
    integrate,
    parse_polynomial,
)


class PolynomialTests(unittest.TestCase):
    def test_format_and_parse_exact_rational_coefficients(self) -> None:
        polynomial = {3: Fraction(-2), 2: Fraction(1, 2), 1: Fraction(1), 0: Fraction(-3)}
        expression = "-2*x^3+1/2*x^2+x-3"
        self.assertEqual(format_polynomial(polynomial), expression)
        self.assertEqual(parse_polynomial(expression), polynomial)

    def test_derivative_and_antiderivative_are_exact(self) -> None:
        polynomial = {3: Fraction(3), 1: Fraction(-2), 0: Fraction(7)}
        self.assertEqual(
            format_polynomial(differentiate(polynomial)),
            "9*x^2-2",
        )
        antiderivative = integrate(polynomial)
        self.assertEqual(format_polynomial(antiderivative), "3/4*x^4-x^2+7*x")
        self.assertEqual(differentiate(antiderivative), {3: Fraction(3), 1: Fraction(-2), 0: Fraction(7)})
        self.assertEqual(format_polynomial(differentiate({0: Fraction(-3)})), "0")
        self.assertEqual(integrate({0: Fraction(-3)}), {1: Fraction(-3)})

    def test_equivalence_is_exact_and_rejects_invalid_expressions(self) -> None:
        self.assertTrue(equivalent_polynomials("x+x", "2*x"))
        self.assertFalse(equivalent_polynomials("x^2", "x"))
        self.assertFalse(equivalent_polynomials("x/0", "0"))
        with self.assertRaises(ValueError):
            parse_polynomial("x++1")


class DatasetTests(unittest.TestCase):
    def test_split_is_reproducible_and_holds_out_whole_polynomials(self) -> None:
        training, held_out = build_splits(n_polynomials=20, seed=31)
        training_again, held_out_again = build_splits(n_polynomials=20, seed=31)
        self.assertEqual(training, training_again)
        self.assertEqual(held_out, held_out_again)

        train_inputs = {example.input_expression for example in training}
        held_out_inputs = {example.input_expression for example in held_out}
        self.assertTrue(train_inputs.isdisjoint(held_out_inputs))
        self.assertEqual(len(training), 32)
        self.assertEqual(len(held_out), 8)
        self.assertEqual({example.operation for example in training}, {"D", "I"})
        self.assertEqual({example.operation for example in held_out}, {"D", "I"})

    def test_dataset_targets_match_exact_calculus(self) -> None:
        training, held_out = build_splits(n_polynomials=12, max_degree=4, seed=8)
        for example in training + held_out:
            source_coefficients = parse_polynomial(example.input_expression)
            target_coefficients = parse_polynomial(example.target)
            if example.operation == "D":
                self.assertEqual(differentiate(source_coefficients), target_coefficients)
            else:
                self.assertEqual(integrate(source_coefficients), target_coefficients)

    def test_equals_delimiter_is_configurable_and_in_vocabulary(self) -> None:
        with_delimiter, _ = build_splits(n_polynomials=8, seed=19)
        without_delimiter, _ = build_splits(
            n_polynomials=8, seed=19, equals_delimiter=False
        )
        self.assertIn("=", CHARACTERS)
        self.assertTrue(all(example.source.endswith("=") for example in with_delimiter))
        self.assertTrue(all(not example.source.endswith("=") for example in without_delimiter))
        self.assertEqual(with_delimiter[0].input_expression, without_delimiter[0].input_expression)
        self.assertIn("=", Vocabulary().token_to_id)


if __name__ == "__main__":
    unittest.main()
