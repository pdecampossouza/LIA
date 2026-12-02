# LIA · Lughofer Interpretability Audit

LIA audits the rules of fuzzy and neuro-fuzzy models. It matches extracted rules against native inference, records which interpretability criteria can be evaluated, and reports performance alongside the balanced-volume index JJ.

**0.1.0** · Python 3.10+ · [GPL-3.0-only](LICENSE)

[Documentation](https://pdecampossouza.github.io/LIA/) · [PyPI](https://pypi.org/project/lughofer-interpretability-audit/) · [Benchmark](benchmark/README.md) · [Criterion profiles](docs/PROFILES.md) · [Software citation](CITATION.cff)

## Install

Install the published version with pip.

```bash
python -m pip install lughofer-interpretability-audit==0.1.0
```

From a checkout or unpacked source distribution, run `python -m pip install .`. The core uses the Python standard library. The `bridges`, `external` and `benchmark` extras install optional adapter and experiment dependencies.

## Audit a rule base

```python
from lia import Consequent, Rule, Snapshot, Term, audit

snapshot = Snapshot(
    model_id="two-rule example",
    rules=(
        Rule("low", (Term(0, "gaussian", (0.25, 0.18)),), Consequent("class_label", (0,)), "AND"),
        Rule("high", (Term(0, "gaussian", (0.75, 0.18)),), Consequent("class_label", (1,)), "AND"),
    ),
    domain=((0.0, 1.0),),
    coordinate_system="declared unit interval",
    task="classification",
    evolving=False,
    classes=(0, 1),
)

report = audit(snapshot)
report.export_html("audit.html")
report.export_json("audit.json")
```

Provide an `AuditInput` to add native firing, paired fidelity, rule-local parameter counts and volumes, chronological snapshots or external validation. See [adapter examples](docs/ADAPTERS.md).

## Reproduce the paper experiment

Run the published experiment on Python 3.12.

```bash
python -m pip install "lughofer-interpretability-audit[benchmark]==0.1.0"
lia-kaike-benchmark --full --out benchmark_run
```

Use the command without `--full` for the eight-case smoke test. The complete run evaluates eight models from Kaike Alves across two sources per task and three seeds. It exports [48 model–source–seed results](benchmark/results/experiment.csv), the six relative-JJ denominators, criterion status counts, capability reports and per-run evidence. The audited version agreed with native inference on **6,480 predictions** across **144 captures**. The report displays prequential RMSE for the regressors and accuracy for ENFS_Uni0.

Relative JJ is computed for each seed and data source using the maximum over the same five Gaussian regressors. The Cauchy and kernel-routed models have verified inference and explicit geometry requirements for JJ. [Protocol and limitations](benchmark/README.md).

## Evidence and sources

| Profile | Focus |
|---|---|
| `gacto_2011` | Structure and semantics of rules and partitions |
| `lughofer_2013` | Distinguishability, consistency, coverage, completeness and selected mechanisms for evolving rule bases |
| `souza_2023` | Evidence mapped to the eleven thesis criteria |
| `leite_2024` | JJ from volume balance, granule count, active features and stored local parameters |

LIA distinguishes a measured value from a threshold-based decision, missing evidence, inapplicability and evaluator errors. For JJ, supply the geometry and parameter-count convention explicitly. The [criterion registry](docs/criterion_registry.json) records source locations and applicability. Consult [interpretation and assumptions](docs/PROFILES.md) before comparing models.

- Gacto, Alcalá and Herrera (2011). [Interpretability of linguistic fuzzy rule-based systems](https://doi.org/10.1016/j.ins.2011.02.021).
- Lughofer (2013). [On-line assurance of interpretability criteria in evolving fuzzy systems](https://doi.org/10.1016/j.ins.2013.07.002).
- de Campos Souza (2023). *Evolving Fuzzy Neural Networks with Improved Interpretability and Integrating User Feedback*. Doctoral thesis, Johannes Kepler University Linz. [Catalogue and provenance](docs/criteria_catalogue.json).
- Leite, Sharma, Demir and Ngomo (2024). [Interpretability Index Based on Balanced Volumes for Transparent Models and Agnostic Explainers](https://doi.org/10.1109/FUZZ-IEEE60900.2024.10611937).

Run the core checks with `python -m unittest discover -s tests -v`. The [release verification](docs/RELEASE_VALIDATION.md) records the benchmark replay. The [software notices](NOTICE.md) identify external implementations and the data sources.
