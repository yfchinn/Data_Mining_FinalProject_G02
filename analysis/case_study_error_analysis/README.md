# Final Project — Case Study & Error Analysis (§8.2 and §9)

## Scope
This is a retrospective audit of the frozen original model and predictions at commit
`d30a0f3ccbdcae7eb1ff0a824ebe72ff869c3634` (Final Project main, December 16).
The task is natural 30-day repurchase ranking for existing identifiable customers, not
churn classification, promotion response, or causal uplift. Primary decision: select
the top ceil(10% × N) with score descending, customer ID ascending. The original goal is
Lift@10% ≥2.0. October scores have already been seen. No original model is refitted,
tuned, recalibrated or replaced; no alternative budget is chosen using October.

The source of truth is the committed parquet, not numbers copied from README.
The script checks each input parquet's Git blob SHA; it joins by customer ID AND
snapshot date, validates labels, checks original rankings and all five metrics,
reconstructs the 11 final features and observed future order/spend from raw-clean
invoice-level records and verifies the probability-scale SHAP additivity. All
three required largest-error cases must match the original case CSV.

## Reproduce (CPU, one command)
Colab: open the accompanying notebook, choose CPU runtime, run the setup and audit
cells. The notebook embeds this directory's source code; no missing imports or
separate downloads besides the public Git repository and pip packages. It clones
the exact base commit and does not require access to old HW3 LFS, LightFM, pickle
models, original absolute file paths, or GPU. The final upload cell is opt-in.
Locally, run from a Git checkout at the audited base (or a descendant retaining the
original source blobs):

```bash
python -m venv .venv-audit
source .venv-audit/bin/activate
pip install -r analysis/case_study_error_analysis/requirements-audit.txt
python -u analysis/case_study_error_analysis/audit.py --repo .
```

Default 2,000 paired bootstrap replicates, seed 20261219. Do not reduce the final
bootstrap count. A PASS marker is written only after the audit finishes. Original
training/result directories are not modified. A raw-transaction check is required
for the complete Colab run; script can explicitly report its absence when run in
a limited delivery environment. The provided verified results used raw transactions.

## Result inventory and evidentiary use

| File | Purpose |
|---|---|
| `validation_checks.csv`, `raw_full_test_replay.csv`, `manifest.json`, `SUCCESS` | Provenance, labels, rankings, metrics, replay and exact 11-feature parity |
| `model_metrics.csv`, `paired_bootstrap.csv`, `paired_transitions.csv` | All seven baselines/model metrics, paired October effects, list rescues/losses |
| `case_evidence.csv`, `raw_case_transaction_verification.csv`, `case_snapshot_history.csv` | Exact worst cases plus deterministic contrasts, both actual and predicted outcomes, full local SHAP, all deterministic model ranks, future orders/spend (outcome-only) |
| `subgroups_global_policy.csv`, `paired_slice_recall.csv`, `exploratory_miss_associations.csv` | Population failure by recency, frequency, 90-day activity, gap, tenure, location, spend, intersecting cohorts; fixed original global allocation, not a new top 10% per group |
| `error_taxonomy.csv`, `worst_error_concentration.csv`, `shap_by_decision_outcome.csv` | Mutually exclusive observed profiles and severity; descriptive SHAP pattern by decision outcome |
| `monthly_performance.csv`, `monthly_slices.csv` | April–August selected-CV predictions, September development holdout, October test; repeated customers are not independent across months |
| `calibration_bins.csv`, `calibration_summary.csv`, `cutoff_ties.csv`, `decision_boundary.csv` | Reliability, Brier/log loss, fixed 10-bin ECE and decision cutoff evidence |
| `budget_sensitivity.csv` | Retrospective fixed budgets 1/5/10/20/30%; observed spend capture is not incremental revenue |
| `all_customer_audit.csv` | Auditable customer-level October evidence and deterministic ranks |
| PNG figures | Score distribution by outcome, recency-recall, reliability and monthly lift |
| `summary.json`, `REPORT.md` | Verified concise figures, interpretation, grading coverage, recommendations |

## Statistical interpretation
- Customer bootstrap re-ranks a paired replicated October population at the original
  10% capacity; AP correctly handles score ties. Duplicate bootstrap copies share
  their original customer's prediction. Confidence intervals are conditional on
  observed models/time, not uncertainty across months or refits.
- CatBoost+RFM is the strongest baseline by development CV lift; XGBoost+RFM has the
  highest observed baseline test lift. Both comparisons are reported transparently.
  Random is averaged over its 30 rankings, never ranked on averaged random scores.
- Slice rates use global top-10% selection; Wilson intervals are conditional on the
  observed policy. Paired slice intervals hold the original list fixed. One-vs-rest
  Fisher tests of missed-returner rates are exploratory and Holm adjusted over the
  reported family (minimum 20 positives on both sides); dependence and the
  post-hoc nature of these slices preclude causal or confirmatory claims.
- Class labels are 0/1; signed probability errors are 100×(actual − predicted) pp.
  Top-10% exclusion is a decision miss, not a mislabeled 0.5-threshold classification.
  RFM and random scores are not probabilities and are excluded from calibration.
- "Largest error" means absolute probability error, not an arbitrary exemplar.
  Additional contrasts use deterministic sorting and can overlap (the closest
  missed positive is also an XGBoost rescue). They are not counted as extra independent cases.
- SHAP is a decomposition of the model score with a fixed background, not causation
  of customer behavior. No intention, promotion, external purchases or intervention
  outcome is available. Future transaction evidence is only used for outcomes.
- Do not claim that more than 90 days of inactivity alone *causes* failure or that
  a 0% recall segment should automatically be prioritized under the same objective.
  A reactivation objective and incremental lift need different prospective tests.

## HW3 lessons applied
Exact persisted predictions before any refit/replay; immutable source hashes;
one-to-one semantic keys and label assertions; deterministic tie/rank policy;
separate primary and supplementary estimands; complete population analysis in
addition to examples; correlated-feature attribution caveats; sample sizes and
paired CIs; frozen thresholds; no test tuning; no incomplete "success" marker.
Original code and old results remain untouched.
