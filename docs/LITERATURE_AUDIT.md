# LIA: foundational source audit (alpha0, retained for provenance)

**Historical document:** implementation plans and statuses in this file describe alpha0. For the alpha1 executable profile mapping, see `PROFILES.md`, `ADAPTERS.md`, and `criterion_registry.json`. The mathematical Leite conventions remain unchanged.

## 1. Historical evidence baseline

The thesis Section 2.4.3 (printed pp. 73–80) defines eleven criteria; Table 2.8 (printed p. 76, PDF page 93) records them for 44 rows, with 43 distinct bibliography labels. The row with [217] appears twice, with different entries, and is preserved pending source-level bibliographic reconciliation. The original 0/1 codes are retained exactly in the CSV; do not relabel them FAIL/PASS. There are 12 all-zero rows, maximum 9 reported criteria, and no positive C11 entries. The table is a historical selected literature review, not a representative sample of current literature, and does not establish that unreported mechanisms are absent from actual code.

The 11 entries in `criteria_catalogue.json` preserve the order and scope of the thesis. Chapter 5 provides implementation leads: 5.1 simplicity relative to another model and tolerance; 5.1 Gaussian intersection similarity, t-norm and change score; 5.2 consistency, coverage and epsilon-completeness; 5.3–5.6 antecedents, linguistic rules, feature weights and consequents; 5.7 temporal rule changes; 5.8 visual evaluation; 5.9 validation against prior/expert/documentary knowledge. Preserve C4 (coverage) versus C5 (significant activation/completeness), and do not conflate C11 with mere expert-feedback support. Thesis eq. 5.6–5.9 introduces a weighted Gaussian similarity; the printed indexing and aggregation must be audited before implementing it. The threshold 0.135 in Section 5.2 is a thesis example, not a universal obligation. The comparison of simplicity in Eq. 5.1 must be operationalized with an explicit loss tolerance and matched data; notation in the printed equation merits review.

## 2. Leite et al. (2024): implemented formula

Let n be the common normalized ambient dimension, c the number of granules, n_i the active features in granule i, theta_i the associated local parameter count and V_i the granule volume. Equation (1) is implemented as:

```
n_hat     = mean(n_i)
theta_hat = mean(theta_i)
epsilon   = 10 ** (-3*n)
s_i       = V_i / (max(V) + epsilon)
variance  = sum((s_i - mean(s))**2) / c
E         = 1 - 4*variance
II        = E * (n_hat + c + theta_hat)/(3*n_hat*c*theta_hat)
```

The equivalent sum-of-reciprocals form is used for the complexity factor. The population variance applies to max-scaled volumes, as stated in the paper. Scaling uses a log-domain denominator to avoid underflow of epsilon. Equilibrium is clamped only against floating-point rounding beyond the mathematical bounds. Inputs require c>=1, 1<=n_i<=n, theta_i>=1, finite nonnegative volumes. Counts must be explicit, not inferred from the size of the rule display. Remark 2 includes counters, thresholds and other stored local statistics where applicable, in addition to the local prediction parameters. Shared/global parameters and any excluded state must be documented. Comparison requires the same convention and comparable granule geometry and task.

The original paper treats rectangular/ball/ellipsoid volumes and suggests a finite +/-2 standard-deviation extent for Gaussian tails. Helpers implement full-dimensional box volume on [0,1]^n; n-ball and ellipsoid volumes with no hidden clipping; and a labeled 2-sigma ellipsoid surrogate from diagonal Gaussian widths. They do not automatically infer that a particular weighted fuzzy rule has ellipsoidal geometry. Variable-dimensional projections require a common ambient-space convention (e.g., full-width inactive dimensions for boxes); never compare raw volumes of different dimensionalities. Alpha2 supports explicit SPD covariance with a Cholesky determinant and preserves the 2-sigma ellipsoid convention. Nonconvex native-operator volume is still not implemented.

### Important edge cases

- Equal volumes imply E=1. All zero volumes also imply E=1 by the published expression; the API preserves the result, with a warning that coverage has not been established.
- One granule also has E=1. If n_hat=c=theta_hat=1, Eq. (1) equals 1, even though Remark 4 states the bracketed factor is in [0,1). The implementation follows Eq. (1).
- A point and unit-volume granule give E=1-(1/(1+epsilon))^2, strictly positive for epsilon>0 in exact arithmetic. The paper's extreme E=0 is the limiting idealization as epsilon approaches zero. No correction to the formula is imposed.
- Volumes measure size balance, not location/overlap, semantic consistency or joint coverage. Two configurations can receive identical II despite very different coverage. Do not optimize the index alone.
- In a high-dimensional Gaussian, +/-2 sigma is a marginal extent; joint 95% probability is not implied. For a diagonal, unweighted product of Gaussian memberships, the alpha-cut at alpha=exp(-2) is exactly the ellipsoid with semi-axes 2 sigma. For minimum aggregation it is instead a box. This is a mathematical observation by LIA, not a claim that the source equates the two criteria. Other aggregators require a separate analysis. A future adapter must record whether it uses a geometry surrogate or actual activation alpha-cut.

## 3. Executable evidence contract (implemented selectively in alpha1/alpha2)

A criterion record should bind: stable ID, source DOI/section/equation, model/version, scope (snapshot/stream/paper), geometry/semantics, applicability, required evidence, method, test configuration, threshold origin, raw results, offending rule IDs, artifact paths, limitations. Separate four evidence layers:

- **Property:** measured structural, functional or geometric behavior under explicit conditions.
- **Mechanism:** supported by inspected source or a documented and independently tested capability; mere method names are not evidence.
- **Temporal/experimental:** behavior in a chronological protocol, with fixed evaluation references or explicitly specified rolling windows. Events and stable identifiers must be distinguished from approximate snapshot matches.
- **External validation:** actual domain reference and scope (human, documentary or prior knowledge); simulated feedback is experimental evidence only.

Use PASS/FAIL only for evaluable criteria with an explicit acceptance policy. Use MEASURED for metrics without a threshold, UNKNOWN for insufficient evidence, NOT_APPLICABLE only for a documented architecture/scope mismatch, and ERROR for execution/adapter failures. Report counts for all states; percentage passed among decided criteria and evidence coverage among applicable criteria separately. No global certification or universal interpretability score. For the historical thesis comparison use REPORTED/NOT_REPORTED, not PASS/FAIL.

## 4. Original development plan (historical; see README for current progress)

1. Independently audit original Lughofer 2013 and Gacto 2011 papers; reuse IEFS implementation where fidelity and source conventions are verified, without claiming complete coverage. Add a registry and versioned profiles.
2. Implement typed rule snapshots, support/capability flags and safe model-specific geometry/parameter count contracts. First bridge IEFS and HEFS without changing their APIs; preserve unnormalized activations and test predictions and scores. No assertion that all 16 model variants support every metric.
3. Controlled perturbations: equal-volume translated duplicates; same volumes with contradictory consequents; rule removal and holes; weight/connector changes; known temporal births/deaths; rule-order invariance; all-zero and single-granule edge cases. Keep diagnostic sensitivity and specificity per criterion.
4. Real model/stream experiments with same input coordinates, parameter counting conventions, matched benchmark protocols and compute overhead. Compare with FuzzIC only after obtaining actual package/version and paper; do not claim first fuzzy interpretability checker.
5. Export report and matrix to JSON/CSV/LaTeX/HTML and generate a researcher-facing passport with qualified recommendations. Use human validation as an independent evaluation dimension, not an automatic consequence of metrics.

## 5. Review questions for Professor Daniel Leite

- Recommended local-state counting conventions for neuro-fuzzy models with global RLS covariance and per-rule stored statistics?
- Recommended full-dimensional geometry for weighted/nonconjunctive antecedents, and handling varying active dimensions?
- Should comparisons use untruncated 2-sigma ellipsoids or domain intersection volumes, with clearly distinguished variants?
- How to report the all-point equilibrium and limiting zero case in conjunction with coverage?

The original articles are cited in the project documentation. LIA implements and tests selected equations as an independent research contribution.
