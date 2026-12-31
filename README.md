# calculus-grokking-experiment

A reproducible experiment for studying whether a small causal transformer
learns polynomial differentiation and integration, and what its internal
activations encode. Grokking is a hypothesis to test, not a promised outcome.

## Setup

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

## Google Colab and Drive

After cloning and installing the current project revision in Colab, mount Drive
before starting a run:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Run with the output root on the mounted Drive filesystem:

```python
!python -m calculus_grokking --device auto --seed 0 --require-drive --output /content/drive/MyDrive/calculus-grokking-experiment/runs
```

Defaults are 5,000 unique polynomials split 80/20 by whole polynomial,
25,000 maximum steps, batch size 512, learning rate 1e-3, AdamW betas
(0.9, 0.98), weight decay 0.1, dropout 0, one transformer layer, d_model 128,
four attention heads, feed-forward width 512, ReLU, and LayerNorm enabled.
Every prompt ends in `=`, whose position predicts the first answer token.
These settings can be overridden with CLI options; run
`python -m calculus_grokking --help` for the complete list.

The output directory is named with the major configuration and seed. The
configuration JSON is written at startup and refreshed during training.
Every 500 steps, metrics are appended and flushed to `metrics.csv`; the
log-step-axis `metrics.png` is refreshed at the same time. Metrics include
teacher-forced train loss on a fixed seeded subset of up to 500 training
examples and held-out loss on every held-out example, plus generated token and
exact-expression accuracy for D and I separately and total weight norm.
The overall held-out exact accuracy is also recorded and drives early stopping:
training stops after it is strictly above 99% for five consecutive evaluations.
Use `--no-early-stopping` to disable this behavior.

Every 1,000 steps, optimizer/model/RNG state is saved in a resumable checkpoint
under `checkpoints/`, and the shared-axis PCA activation trajectory is refreshed.
The final run also saves the model, activations, static PCA plot, and final
metrics plot. Since output is written directly to the specified mounted Drive
path, these files persist if the Colab runtime disconnects.

To resume, pass a checkpoint from that run; the output folder is inferred from
the checkpoint path. Keep the same training configuration and total `--steps`:

```python
!python -m calculus_grokking --device auto --seed 0 --require-drive --steps 25000 --resume-checkpoint "/content/drive/MyDrive/calculus-grokking-experiment/runs/<run-folder>/checkpoints/step_00001000.pt"
```

Check that files are visible in Drive from Colab:

```python
from pathlib import Path

run_dir = Path("/content/drive/MyDrive/calculus-grokking-experiment/runs/<run-folder>")
for name in ("run.json", "metrics.csv", "metrics.png", "checkpoints"):
    print(name, (run_dir / name).exists())
```

### Reproducing the previous model/training configuration

The previous data/model/optimizer settings remain selectable:

```powershell
python -m calculus_grokking --seed 0 --num_polys 256 --steps 25000 --batch_size 64 --learning_rate 0.0003 --weight_decay 0.01 --betas 0.9 0.999 --num_layers 2 --d-model 64 --ff-width 256 --dropout 0.1 --no-equals-delimiter --eval-every 250 --train-eval-size 64 --no-early-stopping --output runs
```

The updated evaluation still uses a fixed train subset and evaluates all
held-out examples, rather than the previous small random probes.

## Analyzing a saved checkpoint

The read-only checkpoint analysis collects activations at `=`, fits linear
probes for operation, degree, and every input coefficient (including zero),
and reports untrained-model and shuffled-label controls, majority baselines,
cross-operation transfer, mean ablations, and paired D/I activation patching.
It regenerates the original polynomial split from checkpoint configuration and
seed, so probe testing uses only polynomials held out from model training.

After mounting Drive, update the Colab checkout and run the analysis against
the run folder. The script selects the highest-step checkpoint in that folder
and prints the exact checkpoint path and step; if step 25,000 is absent, it
uses the highest saved step (for example, step 24,000):

```python
%cd /content/calculus-grokking-experiment
!git pull
!python -m pip install -e .
!python -m calculus_grokking.analyze_checkpoint \
  --run-dir "/content/drive/MyDrive/calculus-grokking/runs/<run-folder>" \
  --require-drive --device auto --batch-size 128
```

Analysis artifacts are written to a new `analysis_step_<step>` folder inside
the run directory. It contains `analysis_report.md`, `summary.json`, CSV tables
for probes, ablations, and patching, and compact PNG plots. The model checkpoint
is loaded in evaluation mode; its weights are not modified and its optimizer
state is not restored or used.
Only the requested linear probes are trained. Probe accuracy indicates linear
readability, not causal use; ablation and patching are activation interventions
and do not by themselves establish a complete mechanism.

### Attention and head-intervention analysis

This read-only analysis uses the 1,000-polynomial, weight-decay-1.0, seed-0
checkpoint at step 25,000. It measures each head's attention to input terms at
teacher-forced coefficient/exponent answer positions, single-head resample
ablation (including D-to-I and I-to-D transfer, random-head controls, and an
untrained control), and one-coefficient head-output patching. The regenerated
split has 10 eligible same-length pairs for this checkpoint configuration.

In Colab, mount Drive, pull the current code, and install it:

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
%cd /content/calculus-grokking-experiment
!git pull
!python -m pip install -e .
```

Run the analysis, choosing a new output folder that does not already exist:

```python
!python -m calculus_grokking.analyze_heads \
  --run-dir "/content/drive/MyDrive/calculus-grokking/runs/n1000_d5_c3_lr0.001_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s0_t25000" \
  --checkpoint-step 25000 \
  --output-dir "/content/drive/MyDrive/calculus-grokking/runs/n1000_d5_c3_lr0.001_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s0_t25000/analysis_heads_step_00025000" \
  --require-drive --device auto --batch-size 32 --max-pairs 32
```

The script restores only the model weights; optimizer state is not restored or
used, and no training occurs. It writes attention, resample-ablation, and
coefficient-patching CSVs, plots, `analysis_report.md`, and `summary.json` to
the requested Drive folder. Attention is descriptive; intervention effects
are evidence about the tested perturbations, not a complete mechanism.

### Single-position coefficient patching

For 200 pairs, use this focused read-only analysis. It selects
counterfactual variants of original held-out anchors, changing exactly one
coefficient while preserving term support. Variants are excluded from both the
training and original held-out splits. It runs D and I separately, teacher-forces
the correct target prefix, and patches one of all four heads at only the query
position predicting the first differing coefficient character. The report
includes the change in correct-token-versus-donor-token logit margin and a 95%
cluster-bootstrap interval over original held-out anchors. It also evaluates
the full train and held-out splits and stops before patching if either held-out
operation's exact accuracy is below 80%.

In Colab, mount Drive, then fetch this branch's analysis code and install it.
Use a new output directory that does not already exist:

```python
%cd /content/calculus-grokking-experiment
!git fetch origin oxerz8-calculus-grokking-experiment
!git checkout FETCH_HEAD
!python -m pip install -e .
!python -m calculus_grokking.analyze_position_patching \
  --checkpoint "/content/drive/MyDrive/calculus-grokking/runs/n1000_d5_c3_lr0.001_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s0_t25000/checkpoints/step_00025000.pt" \
  --output-dir "/content/drive/MyDrive/calculus-grokking/runs/n1000_d5_c3_lr0.001_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s0_t25000/position_patch_step_00025000_200pairs" \
  --require-drive --device auto --pairs 200 --batch-size 32
```

The output includes full-split accuracy, pair, per-direction observation,
per-head summary, and paired I-minus-D CSVs, `analysis_report.md`, and
`summary.json`. The confidence intervals describe pair-sampling uncertainty,
not variation across independently trained models. Checkpoint weights are
read-only; no training or optimizer-state restoration occurs.

### Seed-1 replication

The training seed controls polynomial generation and the train/held-out shuffle
as well as model initialization and training randomness. Seed 1 therefore uses
a different generated dataset and split from seed 0. Keep every other run
setting unchanged and use a separate Drive output root:

```python
!python -m calculus_grokking \
  --require-drive \
  --output "/content/drive/MyDrive/calculus-grokking/runs_seed1" \
  --seed 1 --num-polys 1000 --max-degree 5 --coefficient-bound 3 \
  --term-probability 0.55 --train-fraction 0.8 \
  --steps 25000 --eval-every 500 --batch-size 512 --train-eval-size 500 \
  --d-model 128 --heads 4 --num-layers 1 --ff-width 512 \
  --activation relu --layer-norm --dropout 0 \
  --learning-rate 1e-3 --weight-decay 1.0 --betas 0.9 0.98 \
  --checkpoint-every 1000 --activation-every 1000 --activation-size 64 \
  --early-stop-threshold 0.99 --early-stop-evaluations 5 \
  --device auto
```

The run directory name records `_s1_t25000`; the actual full-train and
full-held-out exact accuracies are computed by the checkpoint analysis below.
Do not disable early stopping. If it stops before step 25,000, use its final
checkpoint to obtain accuracies; the analysis reports that no step-25,000
patching was performed. If this seed-1 output root already contains a run, the
trainer adds a `_run2` suffix; use the actual run directory it prints below.

After confirming both held-out exact accuracies are at least 80%, rerun the
position patcher with the seed-1 step-25,000 checkpoint and the existing seed-0
observations CSV. This creates a new analysis folder under the seed-1 run:

```python
!python -m calculus_grokking.analyze_position_patching \
  --checkpoint "/content/drive/MyDrive/calculus-grokking/runs_seed1/n1000_d5_c3_lr0.001_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s1_t25000/checkpoints/step_00025000.pt" \
  --output-dir "/content/drive/MyDrive/calculus-grokking/runs_seed1/n1000_d5_c3_lr0.001_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s1_t25000/position_patch_step_00025000_200pairs" \
  --seed0-observations "/content/drive/MyDrive/calculus-grokking/runs/n1000_d5_c3_lr0.001_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s0_t25000/position_patch_step_00025000_200pairs/position_patch_observations.csv" \
  --require-drive --device auto --pairs 200 --batch-size 32 \
  --bootstrap-replicates 2000
```

The paired I-minus-D intervals use the same pairs, directions, and resampled
anchor clusters within each seed. Head identities are summarized separately
within seed; head numbers are not matched across seeds.

For the seed-1 lower-learning-rate follow-up, the analyzer accepts learning
rate `0.0003` for seed 1 while retaining the seed-0 baseline at `0.001`.
All other run settings must still match. Point the checkpoint and output paths
at the `runs_seed1_lr0003` run:

```python
!python -m calculus_grokking.analyze_position_patching \
  --checkpoint "/content/drive/MyDrive/calculus-grokking/runs_seed1_lr0003/n1000_d5_c3_lr0.0003_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s1_t25000/checkpoints/step_00025000.pt" \
  --output-dir "/content/drive/MyDrive/calculus-grokking/runs_seed1_lr0003/n1000_d5_c3_lr0.0003_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s1_t25000/position_patch_step_00025000_200pairs_lr0003" \
  --seed0-observations "/content/drive/MyDrive/calculus-grokking/runs/n1000_d5_c3_lr0.001_wd1_b0.9-0.98_L1h4f512_ln1rdo0_bs512_ev500_eq1_p0.55tf0.8_ck1000tr500_es1-0.99x5_s0_t25000/position_patch_step_00025000_200pairs/position_patch_observations.csv" \
  --require-drive --device auto --pairs 200 --batch-size 32 \
  --bootstrap-replicates 2000
```

## Metrics and limits

Polynomial coefficients and integration targets use exact rational arithmetic.
Generated-token accuracy compares character sequences including EOS;
exact-expression accuracy parses generated polynomials and compares exact
rational coefficients and powers, so equivalent expressions can count as
exact. Integration omits the arbitrary constant. PCA uses activations at the
final prompt token (`=` by default), with points colored by input degree and
marked by operation; it assumes no circular geometry.

This controlled polynomial task does not discover unknown special functions or
solve general integration. Held-out generalization may or may not emerge.

## Tests

```powershell
python -m unittest discover -s tests -v
```
