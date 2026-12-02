# Validation of LIA 0.1.0

The full benchmark was run from an installed LIA wheel outside the source directory on Python 3.12.16 and Linux. It completed every declared case. The paired-results CSV and the six cohort JSON records match the archived 0.1.0a4 experiment byte for byte.

| Verification | Observed result |
|---|---:|
| Core unit tests | 139 passed |
| Optional layout fixtures | 8 architectures in the fixture test |
| Model, source and seed combinations | 48 of 48 |
| Prequential predictions and updates | 4,680 |
| Audited captures | 144 |
| Native reference predictions compared | 6,480 |
| Firing values and normalized weights compared | 44,370 of each |
| Routing compatibility values compared | 41,580 |
| Class-score vectors compared | 810 |
| Complete five-model relative-JJ cohorts | 6 |
| Final-capture criterion records | 1,488 |

The [frozen environment](../benchmark/results/environment.json) records the version-specific IEFS repair and exact numeric dependencies. [The protocol](../benchmark/README.md) provides the data and evaluation scopes. The Windows launchers use Python 3.12 and the same pinned packages. The release replay used Linux.
