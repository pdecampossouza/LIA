# LIA Development Contract — draft 1.0

The goal is an auditable interface, not a new compulsory model architecture. A model may deliberately omit some capabilities. Missing evidence is UNKNOWN, not failure; a non-applicable criterion is NOT_APPLICABLE only with a reason. The contract is a proposal for scientific review, not a recognized standard or endorsement.

| Capability | Evidence to expose | Why |
|---|---|---|
| Model identification | Exact type, distribution version, source hash, task | Reproduce and guard adapter assumptions |
| Coordinate system | Feature names/order, transformation fitted on allowed data, domain, target scale | Compare geometry in common coordinates |
| Rule structure | Snapshot-local rule ID, antecedent feature indices, actual membership family and parameters | Count and inspect rules |
| Linguistic identity | Membership IDs, sharing relations, labels and semantics | Distinguish shared sets from coincident numbers |
| Inference | Actual operators, native raw firing, normalization/routing, zero-activation behavior | Avoid silently approximating the executed network |
| Consequents | Class label vs score vs confidence, or complete local function | Check consistency and explain outputs |
| Weight semantics | Learned relevance vs fixed/random/structural coefficient | Avoid claiming a feature-importance measure |
| Parameter inventory | Rule-local groups, shared groups, derived/cache exclusions, counting convention | Calculate reproducible JJ without claiming total memory or independent DoF |
| Granule geometry | Shape, extent/alpha level, clipping convention, justification | Compare volumes only under a common declared convention |
| Fidelity | Native/extracted prediction and activation probes, tolerances | Reject inconsistent representation |
| Evolution | Immutable steps, persistent IDs, merge/split/birth/prune events | Track genuine temporal change |
| Paired performance | Same task, samples, metric, update protocol and seed; tolerance fixed in advance | Comparative simplicity and paired JJ/performance |
| Mechanism evidence | Source locations, configuration, executable tests | Distinguish implemented mechanisms from observed properties |
| External validation | Expert/document/prior-knowledge provenance, procedure and consent where relevant | Do not call simulated feedback human validation |

## Stages

1. Identify model and inspect the source or documented public interface.
2. Implement a snapshot adapter. Snapshot IDs alone never establish temporal lineage.
3. Bind actual activation, output and local inventory evidence. Refuse unreviewed shapes and versions.
4. Check native/extracted behavior on fixed reference probes. Use non-mutating inference or an isolated clone.
5. Generate a capability report and a criterion report. Report errors, unsupported geometry, absent evidence and non-applicability separately.
6. Compare only after declaring the common evaluation protocol, coordinate system and counting/volume conventions. Preserve absolute JJ and the cohort denominator.

A minimal static adapter may provide only a `Snapshot` (rules, terms, consequents, domain, task, version). Add `AuditInput` evidence incrementally. `assess_compatibility(audit_input)` returns actionable gaps. Call `audit(audit_input)` for the four profiles; pass a `Policy` only with justified limits. The compatibility states AVAILABLE and VERIFIED_ON_PROBES do not imply that any interpretability criterion passed. Probe fidelity is empirical, not a global equivalence proof.

See `examples/kaike_audit.py` for the external adapter's native behavioral checks. The version and source guards are deliberately strict: a source change requires re-audit, not weakening the check. See [external adapter notes](EXTERNAL_KAIKE.md) for missing evidence that could be addressed via future contributions to upstream interfaces. None of these recommendations implies a defect in the original scientific model.

## Observed compatibility in the external implementation

The [runtime capability matrix](../benchmark/results/capabilities.csv) records a state, evidence and a concrete action per model, seed and final capture. Start by exposing the rule-local state and the actual inference operator. Then supply evidence as each property becomes evaluable.

| If a model supplies | LIA can check | Additional evidence for the next audit |
|---|---|---|
| Stored rule groups, local IDs and native predictions | Inventory, snapshot structure and prediction fidelity | Local/shared count convention and provenance for each group |
| Native firing and an explicit normalized aggregation | Firing and aggregation fidelity, activation-based criteria | Fixed reference set, feature order, thresholds and coordinate transform |
| Product Cauchy antecedents | Native firing and applicable projected diagnostics | A finite contour definition for a comparable volume |
| Winner routing and a local kernel predictor | Native compatibility and prediction fidelity | Effective routing regions for volume, the dictionary and kernel coefficients for consequent-level criteria |
| Stored membership geometry with local counts | JJ under a declared geometry convention | Persistent IDs and lifecycle events for rule histories, and actual semantic IDs for linguistic sets |

The external adapter exposes `local_parameter_inventory` and `leite_geometry` as distinct capabilities. Native replay uses supplied reference points and checks inference even for architectures that need further geometry evidence.
