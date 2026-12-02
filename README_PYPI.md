# LIA · Lughofer Interpretability Audit

LIA is a Python toolkit for auditing fuzzy rule-based models. An audit records the geometry, parameters and inference evidence needed for each criterion. It can compare extracted rules with native predictions and report JJ alongside predictive performance.

[Source code](https://github.com/pdecampossouza/LIA) · [Documentation and interactive results](https://pdecampossouza.github.io/LIA/) · [Benchmark protocol](https://github.com/pdecampossouza/LIA/tree/v0.1.0/benchmark)

```bash
python -m pip install lughofer-interpretability-audit
```

The core supports Python 3.10+ and uses the standard library. The audit results can be exported to JSON, CSV, LaTeX and HTML.

```python
from lia import Registry

for criterion in Registry.default().criteria.values():
    print(criterion.id, criterion.title)
```

Use Python 3.12 for the published Kaike Alves experiment:

```bash
python -m pip install "lughofer-interpretability-audit[benchmark]==0.1.0"
lia-kaike-benchmark --full --out benchmark_run
```

The benchmark runs eight models from `evolvingfuzzysystems` 0.1.5, with a synthetic source and one shuffled static dataset per task, three seeds and three captures per run. It exports performance, raw and relative JJ, capability reports and per-run evidence. In the release replay, LIA verified 6,480 predictions on held-out points across 48 runs. The five Gaussian regressors form the relative-JJ cohort for each source and seed.

The source distribution contains the criterion catalogue, experiment protocol, frozen results and software citation metadata.

License **GPL-3.0-only**. The project implements selected criteria from [Gacto et al. (2011)](https://doi.org/10.1016/j.ins.2011.02.021), [Lughofer (2013)](https://doi.org/10.1016/j.ins.2013.07.002), de Campos Souza (2023), and [Leite et al. (2024)](https://doi.org/10.1109/FUZZ-IEEE60900.2024.10611937).
