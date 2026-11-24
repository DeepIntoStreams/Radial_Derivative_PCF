# Unitary Development Experiments

Reproducible two-sample experiments with path characteristic functions, radial
derivatives, and moving-frame matrix signatures. This repository contains the
Ornstein–Uhlenbeck experiment from the numerical section of *The
$L^q$-bounds for Derivatives of Unitary Developments of Random Continuous
Geometric Rough Paths*.

The default configuration is **normalized bounded**. Jet-1, Jet-2, FD-Jet-1,
MS-1, MS-2, and MS-3 use a unit-norm matrix-map direction and a trainable scale
between 0.1 and 0.9. PCFD, OPCFD, and RPCFD retain their directly learned,
unconstrained-scale baseline parameterizations. The configuration name does
not impose normalization on those three baselines.

All data are simulated locally. No account, API key, or external dataset is
required.

## Installation

Use Python 3.12. The reference runs used Python 3.12.3, NumPy 1.26.4, and
PyTorch 2.6.0 with CUDA 12.4. Run the commands below from the repository root.

Create and activate a virtual environment on Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For a CPU installation on Linux or Windows:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On macOS, use `python -m pip install -r requirements.txt`. The experiment runner
uses CPU on macOS.

For an NVIDIA GPU with a compatible driver:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The last command should print `True` for CUDA availability. Consult the
[PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v260)
if the driver or platform requires a different installation. A different
software stack may produce different fitted parameters and rejection counts.

## Quick check

First run the small configuration, which exercises all nine models:

```bash
python run_experiments.py --config configs/smoke.json
python summarize_results.py results/smoke/results.csv
```

This configuration uses smaller matrices, shorter paths, two optimization
updates, and fewer tests and permutations. It checks the workflow and is not
intended to reproduce the manuscript's rejection frequencies.

Run the mathematical and protocol checks with:

```bash
python -m unittest discover -s tests -v
```

## Reproduce the experiment

The complete experiment fits nine models in each of five repetitions:

```bash
python run_experiments.py --config configs/normalized_bounded.json --device cuda
```

The same configuration is used by default:

```bash
python run_experiments.py
```

With `--device auto`, the runner uses CUDA when available and otherwise uses
CPU. To select CPU explicitly:

```bash
python run_experiments.py --device cpu --torch-threads 4
```

A subset can be run independently:

```bash
python run_experiments.py --models PCFD MS-2 MS-3 --device cuda
```

Model selection does not change the random streams for the selected models.
To explore a different experiment, use a separate output directory:

```bash
python run_experiments.py --models Jet-1 MS-2 --repeats 1 --steps 50 --output-dir results/exploration
```

Explicit command-line options override configuration values. Use
`python run_experiments.py --help` for the available options. Changes to the
sample sizes, optimization budget, matrix order, heads, seeds, or test settings
define a different experiment.

### Experimental settings

| Setting | Default |
| --- | ---: |
| OU angular velocities | +0.2 and −0.2 |
| OU mean-reversion coefficient | 2 |
| Time horizon / physical grid intervals | 1 / 32 |
| Matrix order / heads per model | 5 / 8 |
| Distinct training paths per law | 10,000 |
| Independent validation paths per law | 1,024 |
| Independent test-pool paths per law | 10,000 |
| Adam updates / batch size per law | 500 / 1,024 |
| Adam learning rate | 0.5 for RPCFD, 0.05 otherwise |
| Adam coefficients | (0, 0.9) |
| Feature-evaluation batch size | 256 |
| Paths in each test group | 200 |
| Test trials per fitted model | 20 |
| Balanced permutations per comparison | 500 |
| Nominal significance level | 0.05 |
| Complete repetitions | 5 |
| Master seed | 0 |

Every optimization update draws a fresh batch without replacement within the
batch. Paths may be reused in later updates. The entire validation sample is
evaluated after every update, and the iterate with the largest validation
score is restored before testing. Ties retain the earlier iterate.

Each test trial compares a P sample with a Q sample to estimate power and two
disjoint Q samples to estimate type I error. Test paths may be reused across
trials from the fixed pools. A repetition regenerates the pools and refits all
models. The models share the data and testing permutations within each
repetition.

## Models

Each head applies its own linear matrix map to the path increments. A model
concatenates the feature blocks from eight heads. Write `U` for the terminal
development, `J_r = (1/r!) ∂_λ^r U` for a normalized radial derivative, and
`D_r = J_r U*` for a moving-frame matrix-signature level. Here `*` denotes the
conjugate transpose.

| Model | Matrices defining the map | Blocks per head | Map/scale parameterization |
| --- | --- | --- | --- |
| PCFD | Complex skew-Hermitian | U | Direct |
| OPCFD | Real skew-symmetric | U | Direct |
| RPCFD | Tridiagonal real skew-symmetric | U | Direct |
| Jet-1 | Complex skew-Hermitian | U, J₁ | Normalized direction, bounded scale |
| Jet-2 | Complex skew-Hermitian | U, J₁, J₂ | Normalized direction, bounded scale |
| FD-Jet-1 | Complex skew-Hermitian | U, centered finite difference | Normalized direction, bounded scale |
| MS-1 | Complex skew-Hermitian | D₁ | Normalized direction, bounded scale |
| MS-2 | Complex skew-Hermitian | D₁, D₂ | Normalized direction, bounded scale |
| MS-3 | Complex skew-Hermitian | D₁, D₂, D₃ | Normalized direction, bounded scale |

The six normalized models satisfy
`sum_i ||M_i||_HS² = 1` per head and use
`λ = 0.1 + 0.8 sigmoid(ρ)`, initialized at 0.5. Floating-point saturation can
attain a bound numerically. FD-Jet-1 uses step 0.1, evaluating the development
at `λ − 0.1` and `λ + 0.1`; the bound applies to the learned base scale.

Physical observations are sampled at `t_j = j/32`. The time coordinate given
to the models is `(j+1)/33`, and each model prepends the zero vertex. These
distinct time conventions reproduce the path representation in the
manuscript. See [the method description](docs/methods.md) for the equations.

## Outputs and restarting

The default output directory is `results/normalized_bounded/`.

| File | Contents |
| --- | --- |
| `results.csv` | One summary row per completed model and repetition |
| `config.json` | Configuration of the first invocation in the output directory |
| `invocations/` | Configuration and selected result rows for each invocation |
| `runs/<run>/config.json` | Model, process, protocol, seed streams, software, and source hashes |
| `runs/<run>/training.csv` | Training and validation metrics after every update |
| `runs/<run>/model.pt` | Selected model weights and constructor arguments |
| `runs/<run>/trials.csv` | Observed statistics, critical values, and rejection decisions |
| `runs/<run>/summary.json` | Power, type I error, selected iteration, and timings |
| `runs/<run>/completed.json` | Completion record and output checksums |

Run the same command again to skip matching completed runs. Their required
files and checksums are checked before reuse. An interrupted model run is
archived under `incomplete/` and restarted from its initial seed. Optimization
does not resume from an intermediate update. Changes to the configuration,
source code, or recorded software settings create distinct run identities.

To load a selected critic:

```python
from pathlib import Path

from environments.ou import RotationalOU
from models import load_checkpoint

checkpoint = next(Path("results/normalized_bounded/runs").glob("*/model.pt"))
model, metadata = load_checkpoint(checkpoint, device="cpu")
paths = RotationalOU().sample("p", size=4, seed=123)
features = model(paths)
print(metadata["model_name"], features.shape)
```

Feature tensors have shape `(paths, blocks, heads, matrix_size, matrix_size)`.
Loading a checkpoint restores a frozen model for evaluation.

## Reference results

The files in [reference_results/](reference_results/) contain the reported
45 fitted-run summaries. They are archived experimental outcomes, not output
from the smoke configuration. Training checkpoints and individual trial
decisions for those archived runs are not included.

This repository reorganizes the implementation of the recorded protocol.
Validation of this distribution uses numerical tests and a small end-to-end
run. The complete 45-fit experiment has not been rerun for this distribution.
Historical source hashes identify the archived runs and do not imply that
the reorganized source is byte-identical.

Summarize the supplied results or a new run with:

```bash
python summarize_results.py reference_results/per_run.csv
python summarize_results.py results/normalized_bounded/results.csv --output results/normalized_bounded/summary.csv
```

To generate the power and type I error figures, install the optional plotting
dependency and select a per-run CSV:

```bash
python -m pip install -r requirements-plot.txt
python plot_results.py reference_results/per_run.csv --output-dir results/figures
```

For newly generated results, replace the input with
`results/normalized_bounded/results.csv`. The script writes
`ou_feature_power.png`, `ou_null_calibration.png`, and PDF versions of both.
Each figure displays the individual repetition values and their mean ±
sample standard deviation. The type I error figure includes the nominal
significance level.

Entries below are percentages, reported as mean ± sample standard deviation
across the five complete repetitions. The standard deviation is neither a
standard error nor a confidence interval.

| Model | Power (%) | Type I error (%) |
| --- | ---: | ---: |
| PCFD | 36.0 ± 12.4 | 8.0 ± 4.5 |
| OPCFD | 32.0 ± 16.8 | 7.0 ± 4.5 |
| RPCFD | 33.0 ± 11.0 | 6.0 ± 6.5 |
| Jet-1 | 45.0 ± 17.0 | 5.0 ± 3.5 |
| Jet-2 | 48.0 ± 13.5 | 5.0 ± 3.5 |
| FD-Jet-1 | 44.0 ± 15.2 | 4.0 ± 4.2 |
| MS-1 | 48.0 ± 10.4 | 4.0 ± 2.2 |
| MS-2 | 60.0 ± 9.4 | 4.0 ± 2.2 |
| MS-3 | 62.0 ± 10.4 | 3.0 ± 4.5 |

The reference software environment used CUDA and 128 PyTorch CPU threads.
The runner records its actual software and device settings for every run.
With the same sampling code and NumPy version, identical seeds reproduce the
data streams. Floating-point differences across devices, library versions,
or execution settings can affect training,
checkpoint selection, and rejection counts. Reproducing the protocol does
not imply bitwise agreement across platforms.

## Code guide

| Location | Responsibility |
| --- | --- |
| `run_experiments.py` | Configuration, independent seed streams, experiment orchestration |
| `configs/normalized_bounded.json` | Full manuscript experiment |
| `configs/smoke.json` | Small workflow check |
| `environments/ou.py` | Exact stationary OU observations |
| `environments/base.py` | Law-specific seeds and time augmentation |
| `models/_projections.py` | Matrix classes, initialization, matrix exponentials |
| `models/_development.py` | Terminal-development baselines |
| `models/_derivatives.py` | Normalized maps, bounded scales, jets, and matrix signatures |
| `models/jet1.py`, etc. | The nine model classes |
| `experiments/protocol.py` | Training, validation selection, and permutation tests |
| `experiments/randomness.py` | Preserve random streams during validation |
| `experiments/results.py` | Atomic CSV/JSON and checkpoint output |
| `experiments/resume.py` | Integrity checks and completed-run reuse |
| `summarize_results.py` | Aggregation of rejection frequencies |
| `plot_results.py` | Power and type I error figures from per-run results |
| `docs/methods.md` | Mathematical definitions and protocol details |
| `tests/` | Numerical and protocol checks |

## Attribution and license

The baseline development models and their initialization follow the
[official restricted PCF implementation](https://github.com/DeepIntoStreams/UnitaryDevInversion).
See [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) and [LICENSE](LICENSE) for
the retained attribution and MIT license.

Related references:

- Li, Lyu, Ni, and Tao, [*Restricted Path Characteristic Function Determines
  the Law of Stochastic Processes*](https://arxiv.org/abs/2404.18661).
- Gretton et al., [*A Kernel Two-Sample Test*](https://www.jmlr.org/papers/v13/gretton12a.html),
  JMLR 13 (2012), 723–773.
- Kingma and Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980),
  ICLR 2015.
