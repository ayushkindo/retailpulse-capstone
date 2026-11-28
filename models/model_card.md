# RetailPulse Churn Model Card

## Model
- **Selected model:** Random forest
- **Task:** Predict whether a customer will make no purchase in the 6-month label window.
- **Training snapshot:** 2010-12-01
- **Out-of-time test snapshot:** 2011-06-01
- **Target:** `churn` (1 = no purchase in the future label window)

## Performance (out-of-time test)
| Metric | Value |
|---|---:|
| ROC-AUC | 0.7840 |
| PR-AUC (average precision) | 0.6969 |
| Precision @ F1 threshold | 0.5833 |
| Recall @ F1 threshold | 0.8860 |
| F1 @ F1 threshold | 0.7035 |
| Lift @ top 10% | 1.85× |
| Churner capture @ top 10% | 18.5% |

## Intended use
Prioritise retention outreach and analytics investigation. The score is a decision-support signal, not a causal claim.

## Not intended for
- Denying service, credit, or support.
- Making decisions about individuals without human review.
- Assuming the model will transfer unchanged to another retailer or time period.

## Data and features
Features come only from the 12-month observation window before the snapshot. The label comes from the
following 6-month window. `future_orders` and `future_revenue` are evaluation-only and are never model inputs.

## Limitations
- The dataset is UK-centric and contains anonymous transactions with missing Customer IDs.
- Churn is defined by a fixed time window; a different window changes the base rate.
- Campaign uplift is a scenario, not a causal estimate.
- The model should be monitored for drift before production use.

## Reproducibility
- Seed: 42
- Train rows: 4266
- Test rows: 4338
- MLflow experiment: `retailpulse-churn`
