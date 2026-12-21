# Memo: underwriting cutoff, challenger model and shock monitoring

**To:** Credit Risk Committee
**From:** Project author, risk analytics
**Date:** 21 December 2026
**Basis:** Backtest on public Kaggle data (Home Credit – Credit Risk Model Stability): 1,526,659 consumer-loan applications from January 2019 to October 2020, with the COVID-19 shock starting in week 64 (24 March 2020). This is a personal project; nothing has been deployed, and every figure is a backtest result.

## 1. Recommendations

1. **Adopt the WOE scorecard with a cutoff of 560 points.** It declines roughly the riskiest 9% of currently approved applicants, cutting the approved bad rate from 3.29% to 2.50% and the loss rate from 2.22% to 1.62%.
2. **Test LightGBM as a challenger; do not switch yet.** Give it 15% of traffic at random, at 550 points, which matches the champion's approval rate on the current applicant mix. A read-out needs about 25,000 approved loans per arm, roughly 40 weeks under a 26-week label lag.
3. **Approve the monitoring rules in section 4,** led by the input-side rules that fire in the week of application, and a governed process for management overlays during a shock.
4. **At the next rebuild, define bad as 60+ days past due within 12 months,** and plan on labels maturing about 26 weeks after the decision.

## 2. Evidence

| | Scorecard | LightGBM |
|---|---|---|
| Features | 12 | 176 |
| AUC: validation / COVID period | 0.746 / 0.785 | 0.817 / 0.827 |
| Cutoff for a 2.5% bad rate (validation) | 560: approval 91.2%, bad rate 2.50% | 544: approval 95.0%, bad rate 2.49% |
| Same cutoff in the COVID period | approval 91.4%, bad rate 1.58% | approval 93.7%, bad rate 1.50% |
| Mean predicted PD vs actual, COVID period | 3.14% vs 2.24% | 3.76% vs 2.24% |

- **The challenger ranks better, and the gain survives the shock.** At the champion's approval rate it books 15.1% fewer bad loans on validation (bad rate 2.50% to 2.12%), and in the COVID period, once approval is re-aligned, 1.58% to 1.36%.
- **It is not ready to be champion.** Its data feeds broke during development (weeks 35 and 41), which pushes its PD up; in the COVID period it overstates PD by about 68%, against about 40% for the scorecard. It also uses the interest rate, which the scorecard excludes because prices were set from the old risk view, and its SHAP-based decline reasons have not been through compliance.
- **Profit alone would approve almost everyone.** Under base assumptions the 2.5% appetite costs the scorecard 11.6% of expected profit; but if only a quarter of contractual revenue is realised, approving everyone loses money. The cutoff is a risk-appetite decision.

## 3. Risks and assumptions

- **Outcomes exist only for loans approved in the past.** "Approval 91.2%" means keeping 91.2% of the applicants current policy approves. The analysis supports tightening, not loosening.
- **PD levels move even when ranking holds.** In the COVID period, expected loss at the cutoff was 1.35 times actual for the scorecard and 1.76 times for LightGBM.
- **Labels arrive too late to correct a shock.** Under a 26-week lag, the first recalibration on post-shock labels was possible in week 92 (scorecard) or 96 (LightGBM), after every shock-period loan had been booked. Recalibrating at week 84 on the latest matured labels, all pre-shock, moved the scorecard the wrong way (expected over actual loss 1.52 to 1.84).
- **Assumptions.** LGD is 0.6 (no recovery data), exposure is the loan amount, and revenue is contractual, with no operating or collection costs. The 26-week lag and the meaning of the target are inferred. The cutoff was set while risk was rising (2.79% in 2019H1, 4.44% in 2020Q1) and may be loose if it keeps rising.

## 4. Monitoring and triggers

Each rule must hold for two consecutive weeks.

| Signal | Available | Trigger | Action |
|---|---|---|---|
| Approval rate at the fixed cutoff | Same week | ≥ 2 points from plan, \|z\| ≥ 2 | Compare with the other model. Both move: keep the cutoff. Only one moves: fix its feed, re-align the test arm. |
| Feature missing rate | Same week | Change ≥ 10 points vs training | Check the pipeline; retrain without it if the loss is permanent. |
| Feature PSI | Same week | ≥ 0.25 | Investigate; check for calendar drift. |
| Score PSI | Same week | ≥ 0.10 watch, ≥ 0.25 alert | Review cutoff and volumes. |
| Actual / expected bad rate | After the label lag | Outside 0.8–1.25, \|z\| ≥ 2 | Re-estimate the intercept. |
| Weekly Gini | After the label lag | 95% upper bound below validation | Retrain. |

In the replay, the first three rules caught the challenger's broken feeds in week 64, when its approval rate came in 4.9 points below plan (z = −17.6). The actual-over-expected rule would have confirmed the resulting PD drift only in week 91, 27 weeks later, and score PSI never reached 0.10. In a shock the committee should therefore act on the input-side rules, on a proxy label (first- or second-instalment default, about 13 weeks to mature) once validated on history, and on management overlays with a stated reason, size and expiry.

## 5. Next steps

1. Build and validate the proxy label; this dataset records only the final outcome.
2. Before the test, remove or repair the six broken features and agree the treatment of the interest rate with pricing.
3. Cap `firstclxcampaign_1125d` (days since first campaign) at 365 days; by construction it grows by seven days a week.
4. Start reject inference, or a small randomised sample below the cutoff, to make loosening measurable.
