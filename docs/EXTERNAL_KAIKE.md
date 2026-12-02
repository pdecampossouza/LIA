# Adapter for Kaike Alves' evolvingfuzzysystems

LIA uses the installed `evolvingfuzzysystems` 0.1.5 distribution and the IEFS 0.3.0a2 prediction bridge. It checks the source version and two reviewed Git blob hashes before engaging the model-specific layout. The selected upstream classes come from [Kaike Alves' implementation](https://github.com/kaikerochaalves/evolvingfuzzysystems).

| File | Reviewed Git blob |
|---|---|
| `eFS.py` | `d236ca0aa4f6aafa899375a15965a4511918a54a` |
| `classification.py` | `8031d1cfa6f1effe888d2bc08e485b2fda2706c8` |

| Model | Evidence used for inference | Geometry and counts |
|---|---|---|
| ENFS_Uni0 | Gaussian antecedents, weighted mean, normalized outputs and raw class scores | A two-standard-deviation surrogate for the antecedent geometry. The global bias and coupled RLS state are tracked separately. Fixed random weights have their declared semantics. |
| ePL | Diagonal Gaussian and affine consequent | Shared configured width, local centers and RLS state |
| ePL_plus | Diagonal Gaussian and affine consequent | Local effective widths and RLS state. The slot used for support/compatibility is counted once. |
| eMG | Full-covariance Gaussian and affine consequent | SPD covariance, local RLS state and stored history |
| eTS | Diagonal Gaussian and affine consequent | Input center determines the volume. The additional product-space center belongs to the local state. |
| exTS | Diagonal Gaussian and affine consequent | The deployed radius determines the volume. The separate sigma statistic belongs to adaptation state. |
| Simpl_eTS | Product Cauchy and affine consequent | Stored state counted. JJ requires a finite Cauchy contour and a shared volume convention. |
| ePL_KRLS_DISCO | Distance/correlation winner routing and KRLS prediction | Kernel dictionary, coefficients and local matrices counted. JJ needs routed-region volumes. Consequent-level auditing needs an explicit kernel schema. |

`capture_kaike` checks the native predictions, fuzzy firing or routing compatibility on fixed probes and confirms state preservation. It exposes snapshot-local rule IDs. Chronological rule lineage needs persistent IDs and lifecycle events. Shared linguistic membership identities and independent semantic assessments need explicit domain evidence.

The benchmark's regression driver activates the IEFS compatibility repair in memory. The training fixes handle scalar-shaped expressions and process the first sample in an `ePL_plus.evolve` call. The original prediction functions provide the reference outputs. See [the benchmark protocol](../benchmark/README.md) and [the one-sample reproduction](../benchmark/results/epl_plus_single_update.json).
