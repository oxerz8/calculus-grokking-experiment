# calculus-grokking-experiment

A reproducible starter experiment for studying whether a small transformer learns
to differentiate and integrate canonical polynomial expressions, and what its
internal activations encode. Grokking is a hypothesis to test, not a promised
outcome.

## Setup

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

## Run

```powershell
python -m calculus_grokking --seed 0 --steps 400 --output runs\first
```

The run writes `metrics.csv` (training and held-out token and exact-expression
accuracy over time), `activations.npz`, a PCA plot, model weights, and run
configuration to the output directory. Override the seed, dataset size, model,
and training settings with `--help`. The split holds out entire input
polynomials; both differentiation and integration are included. Metric curves
use fixed, seeded probe samples of up to `--eval-size` examples per split; the
activation export covers every held-out example.

Polynomial coefficients and integration results use exact rational arithmetic.
Token accuracy measures generated character tokens and EOS termination;
exact-expression accuracy parses the generated polynomial and compares its
rational coefficients and powers, so equivalent expressions can be exact even
when their text differs. Integration omits the arbitrary constant. PCA colors
points by input degree and uses different markers for differentiation and
integration; it does not assume a circular representation.

This controlled polynomial task does not discover unknown special functions or
solve general integration. A delayed rise in held-out accuracy may or may not
occur for a given configuration.

## Tests

```powershell
python -m unittest discover -s tests -v
```
