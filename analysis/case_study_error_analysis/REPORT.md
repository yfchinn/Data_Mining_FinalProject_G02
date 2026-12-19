# Final Project G02 — verified error analysis and conclusion
**Audited source:** [Final Project main at d30a0f3](https://github.com/yfchinn/Data_Mining_FinalProject_G02/tree/d30a0f3ccbdcae7eb1ff0a824ebe72ff869c3634).  
**Comparator lessons:** [HW3 retrospective error-analysis branch](https://github.com/yfchinn/Data_Mining_HW3_G02/tree/analysis/case-study-error-analysis).  
**Requirement:** Final Project specification, slides 17–18 (§8.2: 8 points; §9: 5 points of paper grade, combined 9.1% of total Final Project grade). Paper body limited to six ACL-format pages. This supplement is not intended to be inserted verbatim into the paper.

## 1. Rubric audit

| Requirement | Original repository | Verified supplement |
|---|---|---|
| At least three largest-error test cases, actual/predicted/error with inputs | Present: `outputs/lightgbm/shap_proposed_no_activity_change/largest_errors.csv`, three waterfall plots | Unchanged top three reproduced; historical and actual future invoice evidence, rank, decision, all deterministic baseline ranks and local SHAP added |
| Explain each case using features/data | Present: low recency and missing cadence interpretation, SHAP | Raw transaction replay, complete signed contributions, separate input/missing-information explanation from causal speculation |
| Shared error pattern | Qualitative only: one historical purchase and long inactivity | Population of all 5,633, mutually exclusive profiles, worst-3/10/50/100/250/500 concentrations, subgroup recall/false-positive rates with counts and CIs; cross-month check |
| First fix to try | Not fully specified in results README | Distinguish reactivation from retention; prospectively test a validation-tuned reactivation feature family/queue; deployment requires independent holdout, promotion-effect assessment requires randomized outreach |
| Answer research question with key numbers | Main results present | 2.903 lift, AP .620, 427/564, target ≥2 met; precise gains, selection transitions, uncertainty |
| Which features mattered and why | SHAP table and EFA present | Most important: recency 5.061 pp mean absolute SHAP, gap 3.320 pp, 90-day spend 2.566 pp and order counts 2.222 pp. Local and population evidence; limitations of correlated features |
| One actionable recommendation for marketer | Not yet a full conclusion | Use rank as high-natural-return propensity within fixed budget; do not use as claim of campaign benefit or reactivation effectiveness |
| Data/model/metric limitations and next experiment | Plan acknowledges several limitations; no complete final synthesis | Single retailer/historical period; known IDs/warm customers only, missing anonymous orders and external activity, no treatment/response, score miscalibration, one test month, fixed budget; concrete independent next test |
| No new results introduced in conclusion | Cannot verify paper (not in repo) | Insert quantitative evidence in §7 or §8 first, then synthesize in §9. |

The default and experimental repository branches were inspected. The experimental branch differs in EFA artifacts, not final case/decision analysis. The original work was good and already satisfied the literal minimum case-count requirement; repeating SHAP or retraining models was unnecessary.

## 2. Integrity checks and exact decision-level results

All seven methods use the same October 31, 2011 eligible customer population (5,633, 1,469 positive), with 564 selected. The original five metrics were reproduced from saved scores; every stored deterministic rank matches. The three largest error case IDs match exactly. All 11 model features, future invoice counts and spend reproduce from cleaned transactions for every October customer. Maximum discrepancy in replayed numeric features is floating-point roundoff (~1.16e-10). All 5,633 probability-scale SHAP decompositions reconstruct the saved scores (maximum residual <0.000002 pp). Source hashes and software versions are recorded in the manifest.

| Model | Lift@10% | AP | Selected actual returners |
|---|---:|---:|---:|
| Random (30 seeds) | 0.975 | .260 | 143.37 |
| RFM | 2.434 | .497 | 358 |
| CatBoost raw | 1.883 | .422 | 277 |
| CatBoost RFM | 2.706 | .587 | 398 |
| XGBoost raw | 1.707 | .415 | 251 |
| XGBoost RFM | 2.754 | .586 | 405 |
| LightGBM | **2.903** | **.620** | **427** |

LightGBM selects 427 actual returners and 137 nonreturners; 1,042 of the 1,469 returners are outside its list (recall 29.07%; precision 75.71%). The latter are opportunity omissions under a fixed-budget ranking, not necessarily classification mistakes at 0.5. Selection includes scores down to .450073.

Against the strongest development-CV baseline CatBoost+RFM, LightGBM yields 83 positive rescues and 54 positive losses, net +29. Against XGBoost+RFM (highest observed test baseline), 81 rescues and 59 losses, net +22. Overlapping target sets are 433 and 434 customers respectively; users gained and lost cannot be inferred from aggregate means alone.

Paired 95% percentile bootstrap, 2,000 October-customer resamples, re-ranking within each resample at 10% capacity:
- LightGBM Lift@10%=2.903 [2.751,3.051], comfortably above the predeclared 2× target.
- vs CatBoost+RFM: ΔLift +.197 [.080,.305]; ΔAP +.0329 [.0224,.0432]; Δ selected returners +29 [12,45].
- vs XGBoost+RFM: ΔLift +.150 [.049,.277]; ΔAP +.0341 [.0236,.0445]; Δ selected returners +22 [7,40.025].
These conditional intervals do not establish that gains would occur in other calendar periods or under model retraining. XGBoost's highest test baseline status is descriptive; CatBoost was strongest by development CV Lift.

## 3. Largest-error cases (required by §8.2)

Ranking is deterministic, by descending predicted probability then ascending customer ID.
All three observed labels = 1; signed errors = actual minus predicted, in percentage points.
The tied first two are ordered by customer ID as in original code.

| Customer | Prior orders | Recency days | Past spend GBP | Pred. % | Error pp | Rank/5633 | Actual Nov. orders | Actual Nov. spend GBP | Recency SHAP pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13739 | 1 | 488.57 | 75.30 | 1.7409 | +98.2591 | 5566 | 1 | 216.90 | −9.3504 |
| 18123 | 1 | 474.47 | 92.20 | 1.7409 | +98.2591 | 5632 | 2 | 574.44 | −9.3504 |
| 16666 | 1 | 582.37 | 98.73 | 1.7488 | +98.2512 | 5546 | 1 | 118.98 | −9.7581 |

All had zero orders and spending over the preceding 30/60/90 days and missing median-gap and gap ratio (cannot estimate individual purchase cadence from one purchase day). Their last orders occurred 2010-06-30, 2010-07-14 and 2010-03-28. Observed returning purchases occurred 2011-11-21, 2011-11-08 and 2011-11-20. Historical transaction and subsequent outcome dates/counts are verified from invoice records.

These features rationally depress the model's prediction (recency is the largest absolute SHAP contributor in all three), but exceptionally delayed return behavior violates the expected short-term activity pattern. The model has no information about intervening customer intentions, other retailers, exposure to promotions or annual/seasonal motivation. We cannot assert why those individuals actually came back. Like the final model, both strong RFM baselines rank these customers very low.

### Contrast cases, not substitutes for the required top three

- Customer 15856, worst overprediction: actual 0, p=.8941, error −89.41 pp, rank 39; 46 previous invoices, last order 6.27 days ago, ten orders in preceding 90 days, median gap 13 days, past spend £29,213.91. High activity/cadence explain high model score; no qualifying purchase in the outcome window. No evidence proves churn.
- Customer 14733, closest missed positive: actual 1, p=.449743, rank 565, 14 past purchases, recency 71.50d, one order in last 90d, £541.71 observed subsequent spend. XGBoost+RFM rank 486, so it would have selected this customer. Customer 14291 (actual 0, rank 564, p=.450073) just makes the list, a difference of ~0.033 probability pp. Distinguish quota-boundary failures from extreme score failures.
- Customer 13704, strongest-score positive rescue against XGBoost+RFM: p=.8299, rank 92 versus XGBoost rank 990 and CatBoost rank 917. Seven orders in preceding 90 days and short median gap support high LightGBM score; 90-day orders have the largest absolute local SHAP. This illustrates benefits of the final feature/model combination but cannot isolate causality of individual features across different models.

## 4. Population findings: worst errors versus operational misses

The exact largest-error cases should not be generalized without counts. Among the 775 customers having one previous order and recency >365 days, 40 (5.16%) returned. All 40 are missed at the global 10% capacity by LightGBM, CatBoost+RFM, and XGBoost+RFM. LightGBM mean score is 2.75%; observed incidence is 5.16%. Recall 0/40, Wilson 95% interval [0%,8.76%]. All top-ten *absolute probability errors* are in this group; 30/50 of top-50. Yet it accounts for only 40/1,042 = 3.84% of total missed returners. Its low base rate means allocating many of the same 564 slots here could reduce the retention-oriented lift objective.

Broader patterns under the fixed **global** decision policy (not subgroup-specific top-decile ranking):

| Group | Eligible | Actual returners | Selected returners | Recall |
|---|---:|---:|---:|---:|
| Recency ≤30d | 1,361 | 616 | 304 | 49.35% |
| 30<recency≤90d | 1,093 | 436 | 123 | 28.21% |
| Recency >90d | 3,179 | 417 | 0 | 0% |
| One prior order | 1,697 | 209 | 0 | 0% |
| 2–4 orders | 1,974 | 364 | 22 | 6.04% |
| ≥5 orders | 1,962 | 896 | 405 | 45.20% |

These are overlapping groups, not additive. 525 missed returners already had repeat history and recent 90-day activity, accounting for 50.38% of all misses. Another 517 were either one-order customers or customers inactive 90 days (union, not sum). Thus the core risk is selection concentration toward frequent, recently active buyers, alongside simple capacity limits. 417/1,042 missed buyers lacked recent activity; 209/1,042 had one historical order, with overlap. This cannot be treated as proof that the features caused the misses or that those customers are more persuadable.

Overprediction is also important: 137 selected nonreturners (24.29% of selected list) are all active repeat customers. Their observed nonreturn may reflect stochastic timing or missing variables. Their selection provides no evidence a real marketing contact occurred.

In April–August and September, the one-order >365-day profile was also never selected; actual returners per month 10,10,9,8,13,23. October has 40. These sample counts establish recurring retrospective failure across available months; selected development hyperparameters and repeated customer identities mean this is not independent validation. October base rate rises to 26.08% from September 20.45%; precision rises from 61.07% to 75.71%, while normalized lift falls from 2.986 to 2.903. Do not treat lift decline as evidence of worse absolute precision or prove seasonal drift from one month.

## 5. Probability calibration and user decision

Ranking quality is different from calibration. October LightGBM mean predicted probability is 19.18% vs observed 26.08%, a 6.90-pp underprediction. Brier=.15284; log loss=.47557; fixed ten-bin ECE=.06896. Use the ranking as evaluated, not p as a calibrated purchase forecast or individualized probability guarantee. The score cutoff is a capacity consequence, not an optimized binary classification threshold.

Retrospective budgets (not a recommendation to change the predeclared 10%):
1%: 56/57 positives, 98.25% precision, 3.81% recall;
5%: 252/282, 89.36%, 17.15%;
10%: 427/564, 75.71%, 29.07%;
20%: 694/1127, 61.58%, 47.24%;
30%: 890/1690, 52.66%, 60.59%.
This demonstrates the capacity trade-off. The 10% policy captures 55.26% of observed positive invoice spend, not incremental campaign revenue, profit, or causal value.

## 6. First fix, limitations and next experiment

The user is a retail marketer with limited outreach capacity, not the customer being predicted.
- If the goal is finding likely natural returners, use LightGBM as a prioritization list at a fixed 10% budget and the 2× lift gate. It is more effective than RFM and the tested trees in this held-out month. Do not promise that mailings to these high-propensity customers cause extra purchases.
- If the goal is reactivating dormant customers, separately flag that objective. First try a reactivation-specific representation: tenure-aware long-horizon purchase/activity history, prior-year comparable calendar window, missing-cadence indicator, and available pre-cutoff marketing engagement. The current 30/60/90-day histories cannot represent all long inactivity patterns, and the cadence feature is unavailable to single-day buyers.
- Next experiment: freeze a reactivation-aware challenger on rolling earlier validation folds only (choose feature groups/quota/weights there, not October), test on newly collected untouched monthly windows; compare against the unchanged model and RFM at equal capacity. Preregister lift≥2× for retention, recall among one-order and inactive-90-day customers, AP, calibration/Brier and resource use; report the tradeoff, not just the best metric. A prospective randomized contact vs no-contact experiment is needed before optimizing incremental response/profit; natural propensity is not uplift. Neither improvement is claimed as already demonstrated.
- Data scope: UCI Online Retail II, December 2009–December 2011, one retailer, predominantly UK but multiple countries. Only known-ID existing customers with qualifying valid purchases; anonymous orders, cancellations, other merchants and marketing exposure not represented as positive orders. Test one historical snapshot covering November 2011 outcomes. The cohort and purchase environment may not extrapolate to new customers, contemporary retailers, or other seasonal windows.
- Feature/algorithm assumptions: historical frequency/recency proxy future propensity, no behavior/intent measurement beyond purchases; correlated lag-window features and missing cadence complicate attribution. SHAP describes the fitted model, not feature necessity, human motivation, or causality. October bootstrap is conditional on one population and fixed models; slices exploratory and multiple subgroup comparisons overlapping.
- Metric/decision assumptions: equal 10% resource allocation, repurchase occurrence within 30 days, natural base rate, equal utility per true return; no offer costs, treatment effect/profit or calibration-based decision model. Ranking gain and statistical significance do not imply actual campaign ROI.

## 7. Suggested short paper text (after inserting the evidence in §7–8)

### §8.2 Error analysis
Use required table of three largest cases above with actual probability error and feature context; include 1–2 sentences on population prevalence and the first fix. A compact paragraph:
"The three largest absolute errors are returning one-order customers (recency 474–582 days; predicted 1.74–1.75%, errors 98.25–98.26 pp). Raw transaction replay confirms each subsequent repurchase. All lacked recent activity and estimable purchase cadence; recency contributed −9.35 to −9.76 pp in probability SHAP. This is not isolated: all 40 returners among 775 single-order customers inactive >365 days were excluded by LightGBM and both strong RFM baselines. More broadly, none of 417 returners inactive >90 days or 209 one-order returners was selected (overlapping groups), while the 10% budget also excluded 525 active repeat returners. The first fix for a reactivation objective is a separately validated longer-horizon/cadence-aware representation, not simply expanding model size. The cases indicate a likely information limitation, not the causes of individual behavior."

### §9 Conclusion & limitations
"At a 10% outreach budget, LightGBM with purchase-cycle and recent-activity features achieved 2.903× Lift and .620 AP, identifying 427 of 564 selected customers who subsequently repurchased and meeting the 2× target. Recency, purchase intervals and 90-day activity were most influential. We recommend using the ranking to prioritize likely returning customers, but not as a reactivation or causal campaign-response model. The single historical retailer, identifiable warm customers, one test month, incomplete behavioral information and fixed-budget natural-propensity metrics limit generalization and claims of campaign benefit. Next, test a validation-tuned reactivation-aware model and prospective randomized outreach on fresh temporal data."

Keep the conclusion numbers only if they have already been reported in §7–8. The extra numbers in this supplement are not preexisting final-paper results; do not imply otherwise.

## 8. Other grading risk (outside assigned sections)
Slide 15 explicitly calls for a matched feature ablation with Sets A raw, B fold-local top-k correlated, and C proposed. The repository has fixed-parameter LightGBM RFM vs proposed and strong raw baseline comparisons, but the inspected main tree contains no clear same-model fold-local top-k Set B, and different model families do not isolate engineered-feature effects. This requires the §7.2 owner's attention; it is not needed for the literal completion of §8.2 but avoid claiming every rubric section is complete. Do not select features using the test audit. The existing full feature effect table with uncertainty is adequate evidence to anchor §9, subject to its correlational interpretation.
