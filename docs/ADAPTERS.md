# Adapter contract

`Snapshot`, `Rule`, `Term`, and evidence types are immutable input records. An arbitrary model adapter must return `AuditInput`; it must not retrain the model or guess missing fields. `Registry` uses exact Python type matches (subclasses require explicit adapters), supports custom `CriterionSpec` evaluators and profile names. Do not run plugins from untrusted sources. User-written adapter functions are responsible for not mutating the model or reference data. LIA only reads the returned data.

## IEFS and HEFS

```python
from lia import capture_iefs, audit, Policy
from iefs import ModelAdapter
# Model must already be trained; X must be a held-out/reference array in the native feature coordinates.
adapter = ModelAdapter(model)
a = capture_iefs(model, adapter=adapter,
    domain=((0.,1.),)*X.shape[1], model_id='my experiment',
    coordinate_system='fixed normalized training-fitted coordinates',
    reference_id='held-out sample IDs or hash', X_reference=X,
    native_predict=model.predict_one, version='record model version',
    evolving=True)
r = audit(a, policy=Policy(epsilon=.135, threshold_origin='explicit experiment protocol'))
r.export_html('passport.html')
```

For HEFS, instantiate `ModelAdapter(model, registry=register_iefs_adapters())` with `from hefs.iefs_adapter import register_iefs_adapters`. Reuse the same adapter object if capturing temporal snapshots and set `persistent_ids=True` only when ID semantics are established; supply `TimedSnapshot` records ending at the audited snapshot. Do not interpret positional matches or reused cloud identifiers as continuous lineage. Adapter-provided raw firing is marked **representation**, not independently verified native firing. Prediction fidelity is a separate check. The bridge experiment also compares actual native score vectors using architecture-specific native methods. A successful fidelity check on a sample set is not a proof over all possible inputs. Native classification coefficients remain `raw_scores`, not class-confidence vectors. Fuzzy-set IDs are not invented. Full covariance is retained in the snapshot; joint center-cross similarity and projected partition coverage are supported. Diagonal-only similarity and temporal change metrics reject correlated geometry. Non-Gaussian metrics remain limited. Rule length counts encoded terms, not effectively removable features.

## Add a model-specific adapter

```python
from lia import Registry, AuditInput, audit
registry = Registry.default()
# Your function must extract a Snapshot and optional verified evidence.
registry.register_adapter(MyModel, extract_audit_input)
report = audit(trained_model, registry=registry)
```

`docs/criterion_registry.json` documents each required evidence field. The `docs/criteria_catalogue.json` mapping retains the thesis's historical criteria. `MechanismEvidence` records whether a capability is declared, inspected, tested or verified absent; its presence cannot make a failed property pass. `ExternalValidation` stores verdict, source kind, reference and notes for an individual rule, excluding simulated experts. The auditor does not independently authenticate the external reference.

For the Leite index, attach a `GranularEvidence` record with rule-aligned normalized geometry, explicit encoded feature counts and inventoried local parameter counts. Alpha2 adds `ParameterInventory`, `gaussian_inventory`, and `capture_iefs(..., with_inventory=True)` for the eight inspected native classes; see [INVENTORY_AND_TS](INVENTORY_AND_TS.md). The optional helper `gaussian_volume_evidence(snapshot, feature_counts=..., parameter_counts=..., counting_convention=...)` uses the declared 2-sigma ellipsoid surrogate. If geometry or parameter count is uncertain, omit this record. The index remains UNKNOWN rather than being estimated from the visual rule length.

For historical literature comparison, continue to use REPORTED/NOT_REPORTED rather than executable PASS/FAIL. Export the matrix with `ComparisonMatrix(tuple(reports)).export_html(...)` or CSV/JSON/LaTeX. The matrix is descriptive; differences in threshold, scope, model version, feature scale and reference set must be inspected.
