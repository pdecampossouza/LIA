# Local-state inventories and Takagi–Sugeno extensions — alpha2

## Scope and scientific provenance

The published Leite et al. (2024), Eq.1–13 kernel (`lia/leite.py`) is byte-identical to alpha1. Our contribution is the inventory contract and geometry adapter, not a modification of the index. Remark 2 includes local counters and statistical parameters. For heterogeneous neuro-fuzzy architectures the choice of local counting convention is material. We use **LIA local-state-v1**, an explicitly provisional, reproducible interpretation: count stored numeric slots associated with individual rules plus effective generated parameters used by the rule; count each native coefficient once; report shared/coupled matrices and global bias separately; do not allocate them to individual rules. Not a complete memory footprint, independent-degree-of-freedom count, or uniquely authoritative count. IDs, categorical choices, configuration, logs and RNG state excluded; some shared statistics are described but not exhaustively inventoried. All encoded antecedent dimensions count as features, including zero-impact encoded terms; no display-threshold pruning is assumed.

## Exact native inventories (d inputs, K output coefficients)

| Model | Local groups counted | Count for d=3, K=2 |
|---|---|---:|
| IEFNN | center d, variance d, support 1, utility 1, V row K | 10 |
| ENFS-Uni0 revised | center d, shared-per-rule scalar sigma 1, support 1, w d, g1/g2/z 3, class counts K, W row K | 15 |
| EFNN-NullUni | SODA deployed center d, sigma d, support 1, V row K | 9 |
| ESODA-FNN | SODA deployed center d, sigma d, support 1, generated weights d, native signed coefficient 1; generated g only for UNI/NULL | 11 (AND) |
| EFNN-Act | shadow center d, M2 d, prior sigma d, deployed center d, deployed sigma d, count 1, W row K | 18 |
| EFNN-Gen / EFNC-U / EFNC-Exp | center d, sigma d, weights d, support 1, two class-count slots, uncertainty sum 1, M2 d, signed coefficient 1 | 17 |

SODA planes are not in one-to-one correspondence with deployed rules; the plane numeric pool is reported separately. The signed pair [-s,+s] is a display representation of one native scalar. The RLS matrix is a local group only when it actually belongs to a single rule (as in the reference TS learners). In the native models here, coupled matrices are excluded from local theta and their sizes are reported. Frozen generalist/expert slots remain in the local count because they are stored; duplicate fixed coefficients are not counted twice. These conventions need author review before any claim of model superiority.

```python
from lia import capture_iefs, audit, Policy
from iefs import ModelAdapter
# fitted native IEFS model, fixed normalized reference array X
ad = ModelAdapter(model)
a = capture_iefs(model, adapter=ad, with_inventory=True,
    domain=((0.,1.),)*X.shape[1], model_id='model',
    coordinate_system='warm-up normalized coordinates', reference_id='fixed probes',
    X_reference=X, native_predict=model.predict_one, version='record version')
r = audit(a, policy=Policy(epsilon=.135))
print(r.by_id('leite.index').details['count_breakdown'])
r.export_html('passport.html')
```

For HEFS use its explicit registry as described in ADAPTERS.md. `with_inventory=True` is opt-in and limited to exact inspected types and versions (IEFS a1/a2, HEFS a3). Unknown layouts are rejected, not assigned guessed counts. The bridge checks order, centers, sigma and native consequent rows against the representation. Inventory and generated evidence bind to a snapshot fingerprint (SHA-256 of canonical JSON with rules sorted by ID); a changed snapshot cannot reuse those records. The fingerprint verifies content association, not the truth of caller declarations. The direct original `GranularEvidence` contract still permits explicitly supplied unbound inputs.

## Covariance and volume

`covariance_ellipsoid_volume(Sigma, radius=2)` computes the volume of the untruncated ellipsoid (x-c)^T Sigma^-1 (x-c) <= 4. With a Cholesky factor L, the volume is pi^(d/2)/Gamma(d/2+1) times product(2 L_jj). All coordinates must be normalized in a fixed common space. This is equivalent to multiplying principal semi-axes, not coordinate marginal widths. It is the exact alpha-cut only for a unit-height multivariate Gaussian firing exp(-0.5 q) at alpha=exp(-2), not for arbitrary weights/connectors. No clipping, no claim of joint 95% mass. A full covariance must be finite, symmetric and positive definite, and the exported projected widths must agree with its diagonal. For full covariance, center-cross uses the exact Eq.8–9 in arbitrary orientation; univariate max-projections use sqrt(diag(Sigma)). Max over other axes is unbounded, and projected completeness is not a joint-domain certificate. Other diagonal-only measures remain UNKNOWN rather than substituting the diagonal. Existing rectangle and ball volume helpers remain available for explicit user inventories.

```python
from dataclasses import replace
from lia import gaussian_inventory, CountGroup, audit
# a is an AuditInput with a full-dimensional Gaussian snapshot.
# For a specific architecture, inspect and supply complete groups for every rule.
groups_by_rule = {rule.id: (CountGroup('local coefficients', 3, 'native coefficient vector'),
                           CountGroup('other local slots', 7, 'inspected illustrative local state'))
                  for rule in a.snapshot.rules}
inv = gaussian_inventory(a.snapshot, groups_by_rule,
    counting_convention='example declared local counts')
r = audit(replace(a, granules=inv.evidence(a.snapshot)))
```

The numbers in this example are illustrative, not a prescription. Custom `GranuleInventory` allows other shapes/volumes with explicit provenance and feature counts, without claiming their geometry can be inferred.

## Scalar affine consequent auditing

Lughofer (2013) Eq.27 typography includes absolute bars, while the text requires opposite-directed normals and a 180-degree angle for identical slopes. We follow the stated orientation using vectors (w1,...,wd,-1) and (-v1,...,-vd,+1), signed cosine and arccos/pi. Eq.29 additionally takes the minimum with intercept similarity. Input ranges and fixed target range rescale slopes to common normalized coordinates; intercepts are expressed at the lower feature bounds. The common output origin cancels in intercept differences. The lower clipping at zero is explicitly an operational boundary convention. Pair consistency uses Eq.31 with Eq.10(min) antecedents for diagonal Gaussian and Eq.8–9 for SPD covariance; these are adaptations, not the original Eq.15 inclusion. It does not merge rules. Eq.52 totals absolute slopes per rule over one captured post-update state per step; absent rules are not counted and sparse captures are rejected. The result describes the supplied interval, not a complete lifetime if the warm-up is absent. Coefficients are not causal effects.

## Validation and comparison boundaries

`examples/geometry_demo.py` holds marginal widths, centers and counts constant and changes a correlation to .8. The volume ratio is sqrt(1-.8^2)=.6. `examples/ts_audit.py` uses independent reference learners with novelty births, Welford moments and local weighted RLS, diagonal vs full SPD, 3 paired seeds in each of two datasets. A synthetic correlated-input stream has a target-function change at observation 171. The built-in scikit-learn Diabetes dataset uses BMI and blood pressure, shuffled, with input/target scaling fitted on warm-up only; inputs clipped to the fixed [0,1] range, held-out 60 probes reserved before updates, target values not clipped. RMSE is reported in original target units for Diabetes. No real temporal/clinical claim. The generated examples are not published external EFS benchmarks; no superiority claims.

LIA independently implements the source paper's Eq. 1–13. The [external benchmark](../benchmark/README.md) evaluates the installed Alves models under its own inventory and evaluation conventions.
