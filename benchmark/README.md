# Reproduce the Kaike Alves experiment

This is the experiment used in the LIA conference manuscript. It validates extraction and shows how to report JJ with predictive performance and available criterion evidence.

```bash
python -m pip install ".[benchmark]"
lia-kaike-benchmark --full --out benchmark_run
```

Resolve the exact versions in [requirements-kaike.txt](../requirements-kaike.txt) with Python 3.12. To reproduce the recorded numeric results, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before invoking the command. The experiment retains all failures and returns a nonzero exit status if a run fails. On Windows, `RUN_LIA_KAIKE_FULL.bat` is an alternative launcher.

| Protocol item | Configuration |
|---|---|
| Implementations | `evolvingfuzzysystems` 0.1.5, IEFS 0.3.0a2 bridge and opt-in repair, LIA 0.1.0 |
| Models | ENFS_Uni0, ePL, ePL_plus, eMG, exTS, eTS, Simpl_eTS, ePL_KRLS_DISCO |
| Seeds | 7, 19, 42 |
| Synthetic | 120 training-stream samples with 15 warm-up samples, 45 independent held-out reference points, fixed target law |
| Real | 120 shuffled static observations including 30 warm-up samples, 45 disjoint fixed reference points |
| Features | Diabetes BMI and blood pressure for regression. Wisconsin mean radius and mean texture for classification. |
| Preprocessing | Raw diabetes features, minimum and range from warm-up only, fixed transform and input clipping |
| Chronology | Test then train one sample at a time after warm-up, captures at warm-up, 60 and 120 |
| Metrics | Prequential and reference RMSE in original target units, accuracy, rule count, raw and cohort-relative JJ |

The native prediction runs on a copy of the pre-update model. The adapter checks prediction fidelity, raw firing or distance/correlation compatibility, normalized weights when applicable, class scores and preservation of the original model state. The versions and reviewed source blobs are recorded in [the adapter notes](../docs/EXTERNAL_KAIKE.md). The IEFS repair corrects scalar-shaped expressions and the skipped first sample in `ePL_plus.evolve`. For the single-sample check, the counter went from 15 to 15 before the repair and from 15 to 16 with it. [Repair check](results/epl_plus_single_update.json).

The regression JJ cohort contains ePL, ePL_plus, eMG, eTS and exTS. Calculate JJ for each model from untruncated two-standard-deviation ellipsoids in normalized input coordinates and the stated stored local-state convention. Retain the five raw scores and divide by their maximum at the final capture of each source and seed. ENFS_Uni0 reports standalone raw JJ using its Gaussian antecedent geometry. Simpl_eTS needs a finite Cauchy volume convention. DISCO needs a measurable description of the effective winner regions. Both contribute inference evidence. The study treats the real datasets as static and the order as constructed. Performance describes the model configurations and two-feature protocols above.

## Frozen evidence

| File | Contents |
|---|---|
| [experiment.csv](results/experiment.csv) | One row per run, including task, metrics, rule count, both JJ values and Pareto membership |
| [cohorts.json](results/cohorts.json) | Raw and relative scores, five-model memberships, and denominators |
| [criterion_status.csv](results/criterion_status.csv) | Final-capture status of every criterion for each model, source and seed |
| [capabilities.csv](results/capabilities.csv) | Per-run evidence availability and actions for missing model data |
| [validation.json](results/validation.json) | Coverage and counts of native inference comparisons |
| [environment.json](results/environment.json) | Versions and compatibility repair applied during replay |
| [tradeoff.pdf](results/tradeoff.pdf) | Regression figure used in the manuscript |

Dataset references. [Diabetes](https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_diabetes.html) · [Wisconsin Diagnostic Breast Cancer](https://doi.org/10.24432/C5DW2B) · [Alves' distribution](https://pypi.org/project/evolvingfuzzysystems/0.1.5/).
