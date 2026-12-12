# Churn risk and the economics of outreach

## Recommendation

Test a voluntary onboarding call for month-to-month customers early in their tenure. A fixed hypothetical policy identifies 309 churners among 669 proposed contacts. It would also contact 360 customers who stayed. Use the score to prioritize a controlled pilot. The model cannot identify which specific customers would change their minds.

## Evidence and population

One record represents an IBM sample account. Churn indicates leaving within the last month. There is no timestamped prediction origin or offer history. Treat this as retrospective classification. Forward-looking deployment requires a snapshot dated before the outcome window. See the [source and rights discussion](README.md#data-rights-and-scope).

Both the IBM and Kaggle CSVs had 7,043 rows and 21 columns and matched after normalizing CRLF to LF. The acquisition command verifies IBM SHA-256 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91 before parsing, enforces unique IDs and checks label and field domains. A checksum failure needs investigation of the upstream revision. The digest establishes identity to this snapshot only. All 11 blank totals occur at zero tenure. Assign zero accumulated charges under a no-completed-bill assumption. Reject other missing amounts, nonfinite or negative charges, invalid flags, unknown categories and incompatible internet or phone service combinations.

Seed 42 assigns 1,409 test accounts first, then 4,225 training, 704 calibration and 705 validation accounts by stratified sampling. Full-data checks are structural. No target-dependent exploration outside training informed feature design. ID uniqueness prevents account overlap. Identical profiles can describe distinct accounts. There are 15 repeated training predictor profiles, zero duplicated full records and seven blank training totals. No training numeric predictor lies beyond the 1.5 IQR fences. This does not rule out multivariate anomalies.

## Training analysis

Of 4,225 accounts, 1,121 left (26.53%). A constant negative decision already achieves 73.47% accuracy. The class mix motivates AP, stratification, a balanced logistic weight option and decision analysis. No synthetic resampling was used.

![Training distributions](reports/figures/distributions.png)

| Training segment | Left / total | Rate | 95% Wilson interval |
|---|---:|---:|---:|
| Month-to-month | 1,002 / 2,326 | 43.08% | 41.08–45.10% |
| One year | 93 / 865 | 10.75% | 8.86–12.99% |
| Two year | 26 / 1,034 | 2.51% | 1.72–3.66% |
| First six months including month zero | 473 / 904 | 52.32% | 49.06–55.56% |
| At least 49 months | 128 / 1,338 | 9.57% | 8.10–11.26% |
| Fiber optic | 780 / 1,843 | 42.32% | 40.08–44.59% |
| DSL | 275 / 1,474 | 18.66% | 16.75–20.73% |

Within monthly contracts the rate falls from 54.6% at 0–6 months to 30.4% at 49+ months. Examine billing surprises and installation support in the first cycle. Investigate product mix and service quality in fiber accounts. Long commitments may attract already loyal customers. Survivor selection makes a causal tenure interpretation particularly risky. Sparse cohort cells with zero observed events still admit positive risk.

![Cohorts](reports/figures/cohorts.png)

Spearman correlations of total charges with tenure and monthly bill are 0.896 and 0.636. Tenure and current bill correlate at 0.284. The median absolute difference between total and tenure times current bill is 28.50. Historical prices or discounts could explain discrepancies. The data do not reveal why.

![Billing](reports/figures/billing.png)

### Inference

Assume independent account observations and representative sampling for population interpretations. The latter is unverified for this sample. Wilson intervals invert a binomial score test and are pointwise. A p-value is a tail probability under the null. Apply Benjamini–Hochberg at 5% across all 26 exploratory tests. Its usual guarantee assumes independence or suitable positive dependence. Shared service categories and repeated variables make this approximate.

* Pearson chi-square tests independence against association. All expected cell frequencies exceed five. For binary churn, Cramér’s V equals sqrt(χ²/n). Contract gives χ²(2) = 743.18, p = 4.17e-162, q = 1.08e-160, V = 0.419. MultipleLines gives q = 0.0234 yet V = 0.043. Prioritize the stronger contract segmentation. Gender (q = 0.438) and phone service (q = 0.722) show insufficient evidence of marginal association.
* Shapiro–Wilk tests a normal distribution against departures. All six within-class tests reject at q below 0.001. Bounded, tied and discrete amounts or months complicate continuous normal reference assumptions. Large samples detect subtle deviations.
* Two-sided Mann–Whitney compares independent distributions via pooled ranks with tie correction. Under equality the expected U is n₁n₀/2. Rank-biserial effect 2U/(n₁n₀) − 1 uses leavers first. Tenure U = 902,945.5, q = 2.53e-125, effect −0.481, medians 10 vs 37 months. Monthly charges have effect +0.248 and medians 79.75 vs 64.375. Total charges have effect −0.303 and medians 679.30 vs 1,672.10. Both q values are below 1e-30. Interpreting a rank test as a location shift needs comparable shapes. Billing and tenure confound each other.

[Schema](reports/schema.csv) · [Summary](reports/summary.csv) · [All tests](reports/tests.csv) · [Segments](reports/segments.csv)

## Estimation and choice

Remove identifiers, target, gender and senior status from estimator inputs. Keep the latter two for subgroup checks. Add count of six internet add-ons, a tenure ≤ 6 flag and current monthly charge minus historical mean spend (zero gap at tenure zero). ColumnTransformer standardizes numeric features and one-hot encodes categories. VarianceThreshold removes constants. Every learned step is fit inside the fold via Pipeline. The same representation supports all algorithms. One-hot coding forfeits CatBoost’s native categorical handling. Full indicators can be collinear, which complicates individual coefficient interpretation.

RandomizedSearchCV evaluates four configurations per nonbaseline candidate and one prior, each on four shuffled stratified folds with AP scoring, then refits the best on training. SVM uses its decision function. Scores in the table reflect selection on these folds and can be optimistic. Wall seconds include search and refit, excluding calibration. The independent calibration partition learns a sigmoid around a FrozenEstimator. The validation Brier score measures mean squared probability error, important when multiplying probabilities by money. Choose its minimum among candidates within 0.01 absolute AP of the best CV mean. This tolerance is a practical heuristic. Validation also selects the policy, so use test for final performance.

| Model | Train AP | CV AP | CV ROC-AUC | Validation AP | Validation Brier | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Dummy | 0.2653 | 0.2653 | 0.5000 | 0.2652 | 0.19489 | 0.27 |
| Logistic | 0.6752 | 0.6668 | 0.8496 | 0.6390 | 0.13549 | 1.04 |
| KNN | 0.9999 | 0.6306 | 0.8294 | 0.6243 | 0.13768 | 2.43 |
| Tree | 0.6908 | 0.6112 | 0.8266 | 0.5926 | 0.14396 | 1.08 |
| Forest | 0.7783 | 0.6706 | 0.8479 | 0.6435 | 0.13670 | 6.80 |
| SVM | 0.6846 | 0.6584 | 0.8250 | 0.6350 | 0.13986 | 13.43 |
| GradientBoosting | 0.6916 | 0.6743 | 0.8511 | 0.6419 | 0.13586 | 9.20 |
| XGBoost | 0.7234 | 0.6752 | 0.8477 | 0.6407 | 0.13627 | 1.95 |
| LightGBM | 0.7379 | 0.6732 | 0.8481 | 0.6437 | 0.13692 | 2.27 |
| CatBoost | 0.7047 | 0.6757 | 0.8514 | 0.6502 | 0.13453 | 5.71 |

CatBoost uses 130 depth-three trees and learning rate 0.04. XGBoost trails by only 0.00053 mean AP, much less than CatBoost’s fold SD of 0.02675. Logistic regression is a faster, competitive fallback. This experiment establishes no statistically significant superiority. KNN’s near-perfect training AP reflects self-neighbors. Its validation gap and the forest gap warn about variance. The prior cannot rank accounts. A single tree may miss smooth patterns. CatBoost training AP drops from 0.802 to 0.703 as fold training size rises from 475 to 3,168. Validation AP moves from 0.651 to 0.674 and plateaus. Learning-curve subsamples differ from the search folds.

![Comparison](reports/figures/comparison.png)

### Algorithm trade-offs

Let n be rows, d predictors, T trees, h depth, m sampled predictors, k neighbors, I optimization iterations and b histogram bins. Costs are rough dense-data guides, implementation dependent.

| Estimator | Mechanism and trade-off | Approximate work |
|---|---|---|
| Prior | Empirical class frequency, transparent baseline without discrimination | O(n) fit |
| Logistic | L2-regularized Bernoulli negative log likelihood with sigmoid linear score, stable but additive | O(Ind) first-order approximation |
| KNN | Weighted local class vote, flexible and distance-sensitive | O(nd) storage and brute distance per query plus neighbor selection |
| Tree | Greedy Gini decrease, readable and unstable | O(d n log n) typical balanced fit, O(h) query |
| Forest | Average decorrelated bootstrap trees, lower variance at memory cost | O(T m n log n) typical |
| RBF SVM | Max-margin hinge loss with exp(−γ‖x−z‖²), nonlinear with costly kernel | Often quadratic to cubic in n for training, O(d × support vectors) query |
| Gradient boosting | Fit successive loss gradients, strong interactions but sequential | Roughly O(T d n log n) with balanced exact trees |
| XGBoost | Gradient and Hessian split gains with leaf regularization, sensitive to depth | Histogram pass about O(T h n d) plus bin scans |
| LightGBM | Best-first leaf expansion, efficient but small leaves can overfit | Histogram construction plus O(T × leaves × d × b) split scans |
| CatBoost | Symmetric splits and gradient boosting, fast inference with constrained tree shapes | Rough O(T h n d) split scoring, O(T h) prediction |

## Locked assessment

ROC-AUC 0.84619, AP 0.66941, trapezoidal PR-AUC 0.66886, log loss 0.42201 and Brier 0.13580. AP sums precision weighted by recall increments. Trapezoids interpolate between operating points. Raw Brier 0.13499 was slightly better. The sigmoid remains frozen to avoid post-test selection. Reassess calibration on fresh cohorts.

| Decision | Accuracy | Balanced | Precision | Recall | F1 | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---|
| 0.50 | .808 | .728 | .663 | .559 | .607 | 929 / 106 / 165 / 209 |
| 0.11 alone | .632 | .726 | .414 | .928 | .572 | 543 / 492 / 27 / 347 |
| Campaign | .698 | .739 | .462 | .826 | .593 | 675 / 360 / 65 / 309 |

![Curves](reports/figures/performance.png)
![Decisions](reports/figures/confusion.png)

### Explanations and fairness

Five permutations per raw feature reduce AP most for tenure (0.137), contract (0.076) and monthly charges (0.022). Permutations can violate service combinations or break correlated billing patterns. CatBoost’s native Tree SHAP decomposes the uncalibrated margin into a baseline and additive contributions. Mean absolute SHAP emphasizes monthly contracts, tenure and monthly charges. Magnitudes omit direction. See the signed example below. The first test account has 7.52% calibrated risk and negative expected net. No paid contact is proposed.

![Global explanations](reports/figures/importance.png)
![Local explanation](reports/figures/individual.png)

Campaign false-positive rates are 34.6% for female and 34.9% for male accounts but 62.1% for seniors versus 31.1% for others. Only 222 seniors are in test. Omission of direct attributes leaves proxies. Audit service mix, confidence intervals, consent and contact burden before use. Never use this score to deny service. Monitor subgroup rates, data drift, calibration and complaint rates on successive labeled cohorts.

## Campaign simulation

Low risk below 0.20 covers 771 accounts (8.3% observed churn). Medium from 0.20 to below 0.50 covers 323 (31.3%). High covers 315 (66.3%). Bands support communication. Priority depends on contribution.

Assume USD, one contact costing 8 including incentives, incremental rescue of 20% of would-be churners, six extra months at the same bill and 60% contribution margin. No discounting, contact limits, adverse effects or varying treatment response. Expected net per candidate equals p × monthly bill × 6 × 0.60 × 0.20 − 8. Require positive net and probability at least t. Scan 0 to 1 in 0.01 increments on validation, maximizing the sum with observed labels replacing p in the payoff only. Choose the first maximum. At 0.11, 340 contacts yield simulated validation net 6,604.83. The neighboring 0.10 gives 6,572.83, suggesting weak separation. Rank eligible accounts by expected net if capacity is limited.

Test monthly revenue exposure Σ p × bill is 28,956.22. Proposed cost is 5,352. Forecast net is 13,024.94. Substituting held-out outcomes yields a simulated 11,871.08 and 61.8 expected saves (309 × 0.20). These use different inputs. Neither measures realized lift.

| Assumed save share | All | 0.50 | Fixed campaign |
|---|---:|---:|---:|
| 5% | −6,373 | 393 | −1,046 |
| 10% | −1,475 | 3,305 | 3,260 |
| 20% | 8,323 | 9,131 | 11,871 |
| 30% | 18,120 | 14,956 | 20,483 |

No outreach yields zero by construction. The campaign breaks even near 6.2% under these labels. Randomize eligible accounts within risk and tenure strata to outreach or usual care. Predefine minimum detectable lift, sample size, outcome window and complaint guardrails. Compare intention-to-treat churn and six-month incremental contribution with confidence intervals. Collect offer exposure and timestamps for future uplift modeling and out-of-time evaluation. Repeated inspection of this test set limits its use for future tuning.
