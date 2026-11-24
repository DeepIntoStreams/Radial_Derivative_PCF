# Recorded reference results

This directory contains the recorded normalized-bounded OU results used in the
manuscript. These are archived experiment outcomes, not results from a new run
of this repository.

- `per_run.csv`: 45 fitted critics, with nine models and five complete
  repetitions. Rates are fractions in `[0, 1]`. Rejection counts are recovered
  exactly from the recorded rates and the 20 tests per fitted critic.
- `summary.csv`: means and sample standard deviations across the five
  repetitions, in both fractions and percentages.
- `reference_metadata.json`: shared settings, six random-seed streams per
  repetition, recorded software versions, and hashes of the original numerical
  source files.

The original export was named `normalized bounded.csv`. The tables retain its
scientific results and settings. Tracking account information, run paths, notes,
and unrelated export columns are excluded. The original file hash is recorded
to identify the source export. Scale limits `(0.1, 0.9)` and the initial scale
`0.5` follow the manuscript's fixed bounded-scale parameterization.

The normalized-bounded setting applies to Jet-1, Jet-2, FD-Jet-1, MS-1, MS-2, and
MS-3. PCFD, OPCFD, and RPCFD use their original direct map parameterizations.

Each complete repetition regenerates the training, validation, and test pools,
fits all models, selects one iterate per model, and performs 20 `P/Q` tests and
20 `Q/Q` tests per fitted critic. Models share the paths and permutations within
each repetition. Test trials reuse finite held-out pools, so the 100 tests per
model should not be treated as 100 independent repetitions of the entire
experiment.

For five rejection frequencies `p_1, ..., p_5`, the reported values are their
arithmetic mean and sample standard deviation with denominator `5 - 1`.
The reported `±` values are not standard errors or confidence intervals.

Recreate the manuscript table from the repository root without installing
PyTorch or any other third-party dependency:

```bash
python summarize_results.py reference_results/per_run.csv
python summarize_results.py reference_results/per_run.csv --output summary.csv
```

The output matches the manuscript's reported power and type I error table.
The reference export does not contain the fitted checkpoints, training paths,
or individual permutation-test decisions. A fresh run writes its own model
checkpoints and trial-level decisions to the selected output directory.
