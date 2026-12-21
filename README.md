# Consumer Credit Underwriting Strategy for an Emerging-Market Lender

An end-to-end underwriting study on 1.5 million consumer-loan applications: a WOE scorecard and a LightGBM challenger, a cutoff chosen against an explicit risk appetite, swap-set and expected-loss analysis, and weekly stability monitoring replayed through the COVID-19 shock. This is a personal project built on public Kaggle data. Every result is a backtest; nothing here was deployed.

## Where to start

- **For the conclusions:** read [`docs/MEMO_en.md`](docs/MEMO_en.md), a page-and-a-half decision memo for a credit risk committee (Chinese version: [`docs/MEMO_zh.md`](docs/MEMO_zh.md)), then the Results section below.
- **For the method:** start at `notebooks/01_data_and_definitions.ipynb` and go through the notebooks in order. They are saved with their outputs, and each calls functions in `src/`. [`docs/KEY_NUMBERS.md`](docs/KEY_NUMBERS.md) lists every headline number with the notebook section it comes from.

## The business question

A consumer lender in an emerging market receives tens of thousands of applications a week, many from people with a thin or empty credit file. For each one it has to decide whether to lend. The project answers three questions a credit committee would actually ask:

1. **Who should we approve?** How well can a model separate good from bad applicants, and is a black-box model worth what it costs in explainability and governance?
2. **Where should the cutoff be?** What approval rate and bad rate does each cutoff buy, which applicants change decision if we switch models, and what does the risk appetite cost in profit?
3. **How do we know the model still works after a shock?** Which signals show up in the week of application, and which only after the labels mature months later?

Two smaller questions follow from these: how to launch in a new market with a few weeks of data (cold start), and what the bad definition and performance window should be (vintage and roll-rate analysis on bureau data).

## Data

**Source.** Kaggle competition [Home Credit – Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability) (2024). The models use the application-level tables (`train_base`, `train_static_0_*`, `train_static_cb_0`). The vintage analysis uses the contract-level credit bureau tables (`train_credit_bureau_a_1_*`, `train_credit_bureau_a_2_*`). The data is used under the competition rules and is not included in this repository.

**Scale.** 1,526,659 applications and 47,994 bads (3.14%) over 92 weeks, from January 2019 to early October 2020. Of 219 raw features, 177 are kept; 42 are dropped (38 for more than 95% missing, 3 for dates that mostly fall after the decision date, 1 constant).

**Time split.** Splitting is by week, not at random, so that every evaluation looks forward in time.

| Split | Weeks | Applications | Bad rate | Used for |
|---|---|---|---|---|
| train | random 80% of weeks 0–63 | 1,025,682 | 3.32% | fitting |
| valid | the other 20% of weeks 0–63 | 256,400 | 3.29% | tuning, choosing cutoffs |
| OOT | weeks 64–91 | 244,577 | 2.24% | final evaluation only |
| cold-start window | weeks 0–11 (subset of train weeks) | 192,970 | 2.66% | new-lender simulation |

**Why the out-of-time window is the COVID-19 shock.** Week 64 starts on 2020-03-24. Weekly applications fell from 14,337 in week 63 to 825 in week 68, and averaged 8,735 a week over the OOT period against 20,033 before it. The bad rate fell to 2.24%. The most likely cause is a sharp tightening of approval policy, though the data carries no policy record, so this is an inference. Before the shock, risk had been rising: the bad rate went from 2.79% in 2019H1 to 3.30% in 2019H2 and 4.44% in 2020Q1. Starting the OOT window at week 64 means the final test asks the question a risk team cares about most: does the model still work through a shock it has never seen? An OOT window of the last 12 weeks would have avoided the trough, and with it the point of the exercise.

![Weekly applications and bad rate, with the week-64 break](reports/figures/01_weekly_volume_bad_rate.png)

**Two properties of the label shape every result below:**

- **Only approved loans have a target.** Every model is trained on applicants the lender approved in the past. An "approval rate" in this project therefore means the share of historically approved applicants that a cutoff would still approve, i.e. how much to tighten from current policy. Loosening cannot be evaluated.
- **Labels mature with a lag.** Kaggle does not publish the performance window. From the bureau vintage analysis (section 7), the base assumption is that a loan's label becomes known 26 weeks after the decision, with 13 weeks as an optimistic case and 39 and 52 weeks as stress cases.

## Approach

All logic lives in `src/`; the notebooks call those functions and tell the story. Scores share one scale across models: 600 points at 50:1 good:bad odds, 20 points to double the odds. Higher is safer, and an applicant is approved when the score is at or above the cutoff.

| Step | Question | Notebook | Code |
|---|---|---|---|
| Data layer | What is in the data, how is it split, which columns are unusable? | `01_data_and_definitions` | `src/data.py`, `sql/01–03` |
| Feature screening | Which features are predictive and stable inside the training weeks? | `02_feature_screening_woe` | `src/features.py` |
| Scorecard (champion) | Binning, WOE, logistic regression, points table | `03_scorecard` | `src/scorecard.py` |
| LightGBM (challenger) | How much ranking does a gradient-boosted model add, and at what cost? | `04_lightgbm_challenger` | `src/challenger.py` |
| Strategy | Cutoff, swap set, expected loss, unit economics, recalibration under label lag | `05_cutoff_and_swap_set` | `src/strategy.py` |
| Monitoring | Weekly Gini, PSI, missing rates, approval rate at a fixed cutoff, A/E, alert replay | `06_weekly_monitoring` | `src/monitoring.py`, `sql/40` |
| Cold start | Launching with 4–48 weeks of data and a label lag | `07_cold_start` | `src/monitoring.py` |
| Vintage and roll rates | Bad definition, performance window, realistic label lag | `08_vintage_roll_rate` | `src/vintage.py`, `sql/50–53` |

AUC, Gini, KS and PSI are implemented by hand in `src/metrics.py` and tested against scikit-learn and SciPy.

## Results

### 1. Ranking power: both models hold up through the shock

| Model | Features | Valid AUC | Valid KS | OOT AUC | OOT KS |
|---|---|---|---|---|---|
| Scorecard (WOE + logistic regression) | 12 | 0.7461 | 0.3684 | 0.7854 | 0.4407 |
| LightGBM | 176 | 0.8165 | 0.4791 | 0.8266 | 0.4978 |

- **Scorecard.** 177 candidates were screened inside the training weeks only: IV below 0.02 (79 dropped), correlation above 0.7 (39), PSI above 0.25 between weeks 0–31 and 32–63 (18), rising missing rate (3), and the two interest-rate columns (excluded on purpose: the rate is set from the old risk view, so feeding it back into underwriting creates a pricing loop). Forward selection kept 12 of the remaining 36. The in-training stability screen removed, without looking at OOT, every feature whose data feed later broke.
- **LightGBM.** 176 features and 878 trees, with strong regularisation on categorical splits. The region code was dropped: it ranked first by gain, but removing it raised valid AUC (0.8165 against 0.8149), so it was being memorised.
- **OOT AUC is higher than valid for both models.** This most likely reflects a different, safer population after week 64, not a better model.
- **The PD level did not hold.** On OOT, the scorecard's mean predicted PD was 3.14% and LightGBM's 3.76%, against an actual bad rate of 2.24%: overstatements of about 40% and 68%. For LightGBM, six features went 100% missing in the OOT weeks. A SHAP decomposition shows those six features push mean log-odds up by 0.200, more than the total shift of 0.185.

### 2. Cutoff: the scorecard at 560 meets a 2.5% risk appetite

The target is an approved-population bad rate of at most 2.5%, set below the 2019H1 level. Cutoffs are chosen on the valid set and only checked on OOT.

| Policy | Cutoff | Valid approval | Valid bad rate | OOT approval | OOT bad rate |
|---|---|---|---|---|---|
| Current policy (approve all) | – | 100% | 3.29% | 100% | 2.24% |
| Scorecard, 2.5% target | 560 | 91.21% | 2.50% | 91.44% | 1.58% |
| LightGBM, 2.5% target | 544 | 95.01% | 2.49% | 93.74% | 1.50% |
| LightGBM at the scorecard's approval rate | 555 | 91.12% | 2.12% | 89.31% | 1.26% |
| LightGBM test arm, re-aligned on weeks 41–63 | 550 | – | – | 91.55% | 1.36% |

At 560 the scorecard declines the riskiest 9% or so of applicants that current policy approves; the marginal approved applicant has a predicted PD of about 7.4%. On valid, the realised loss rate (loss over exposure, LGD 0.6, EAD = loan amount) falls from 2.22% to 1.62%. At the same 2.5% bad rate, LightGBM approves about four points more, because its better ranking lets it accept a riskier margin (a PD of about 12.2% at 544).

![Approval rate against bad rate, valid and OOT](reports/figures/05_tradeoff_curve.png)

**Profit does not pick the cutoff on its own.** Under contractual revenue (instalment × term − principal) and LGD 0.6, profit is maximised at a scorecard cutoff of 496, i.e. approving almost everyone, and the result is similar at LGD 0.4 and 0.8. The 2.5% target costs 11.6% of expected profit for the scorecard and 5.2% for LightGBM. At the target, LightGBM's expected profit is 6.5% higher (4,013 against 3,768 million in the data's unspecified currency); computed on actual outcomes instead of model PDs, the figures are 4,005 and 3,740 million, a 7.1% gap. But the result depends heavily on revenue assumptions: if only 25% of contractual revenue is realised, the profit-maximising approval rate is 92.0%, 79.4% and 27.1% for LGD 0.4, 0.6 and 0.8, and approving everyone loses money at LGD 0.6 and 0.8. The cutoff is therefore set by risk appetite, and the profit analysis is used to price that choice.

### 3. Swap set: the challenger is better, and part of the edge is a variable the scorecard excludes

Scorecard at 560 against LightGBM at 555 (the same approval rate on valid). The OOT columns apply the same cutoffs to weeks 64–91.

| Group | Valid applicants | Valid bads | Valid bad rate | OOT applicants | OOT bad rate |
|---|---|---|---|---|---|
| Both approve | 222,911 | 4,381 | 1.97% | 210,552 | 1.18% |
| Swap-in (only the challenger approves) | 10,731 | 570 | 5.31% | 7,886 | 3.35% |
| Swap-out (only the champion approves) | 10,956 | 1,454 | 13.27% | 13,094 | 8.00% |
| Both reject | 11,802 | 2,019 | 17.11% | 13,045 | 12.86% |

- **Net effect on valid:** the challenger takes on 570 bads and sheds 1,454, so 884 fewer bads (−15.1%); the approved bad rate falls from 2.50% to 2.12%.
- **On OOT:** with the valid cutoffs, 784 fewer bads and 1.58% to 1.26%, but the challenger approves 5,208 fewer applicants, because its scores drifted down (section 4). Re-aligned to equal approval (560 against 550), 472 fewer bads and 1.58% to 1.36%.
- **Who moves:** new-to-lender customers are 33.8% of swap-outs but 6.8% of swap-ins. Mean interest rate (`eir_270l`) is 0.327 among swap-outs against 0.298 among swap-ins. Part of the challenger's advantage comes from the interest rate, which the scorecard leaves out deliberately.

### 4. Monitoring: input-side signals fire in the week of the shock; outcome signals arrive months later

- **Ranking held.** Mean weekly Gini went from 0.487 in the development weeks to 0.558 in OOT for the scorecard, and from 0.627 to 0.638 for LightGBM. No OOT week was significantly below the valid reference.
- **Score PSI stayed quiet.** The weekly maximum in OOT was 0.0796 (scorecard) and 0.0734 (LightGBM); it never reached 0.10. A dashboard of AUC and score PSI would have reported that all was well.
- **The PD level drifted.** OOT actual-over-expected (A/E) was 0.71 for the scorecard and 0.60 for LightGBM.
- **Approval rate at a fixed cutoff exposed the broken feeds.** At LightGBM's 555 cutoff, the weekly approval rate stepped down from 93.45% (weeks 0–34) to 90.08% (weeks 35–40), 88.34% (weeks 41–63) and 89.31% (OOT), while the scorecard at 560 stayed at 91.52%, 91.06%, 90.54% and 91.44%. The steps coincide with data feeds that went fully missing inside the training period: `birthdate_574d` from week 35 (September 2019) and three payment features from week 41 (October 2019). The challenger was trained and launched with feeds that had already broken. Comparing the two models separates a population shift (both move) from an input failure (only one moves): LightGBM lost about 5 points over development, about 4 more than the scorecard. Re-aligning the test arm on weeks 41–63 gives the 550 cutoff above.

![Weekly approval rate at the fixed cutoffs, and the cross-model check](reports/figures/06_approval_at_cutoff.png)

**Alert replay from launch (week 64).** Every rule must hold for two consecutive weeks.

| Model | Input-side rules (visible the same week) | A/E rule (needs matured labels) |
|---|---|---|
| LightGBM | Approval-rate shift ≥ 2 points, feature PSI ≥ 0.25 and missing-rate change ≥ 10 points all fire in **week 64** | Deviation starts in week 65; confirmable in week 78 / **91** / 104 / 117 for lags of 13 / **26** / 39 / 52 weeks |
| Scorecard | Missing rate in week 69, feature PSI in week 83; score PSI, approval rate and Gini never fire in OOT | Deviation starts in week 66; confirmable in week 79 / **92** / 105 / 118 |

In week 64 itself, LightGBM approved 86.18% at 555 against a plan of 91.12%: 4.9 points low, z = −17.6 on 10,268 applications. The scorecard approved 89.72% against 91.21%: 1.5 points low (z = −5.4), inside the 2-point band. Under the base 26-week lag, the input-side alerts on LightGBM came 27 weeks before the A/E alert could confirm the PD drift. The data ends at week 91, so the scorecard's A/E alert would never have been seen inside the sample.

Other monitoring results:

- **Competition stability metric** on the 28 OOT weeks: 0.5262 for the scorecard and 0.6133 for LightGBM. The metric rewards ranking only; it does not see the PD-level drift above.
- **A feature that drifts by construction.** `firstclxcampaign_1125d` (days since first marketing campaign) rises by exactly 7.00 days a week at the maximum (1,072 days in week 0, 1,709 in week 91). Its raw-decile PSI of 0.5389 between the two halves of the training weeks is a mechanical false alarm. Coarse scorecard bins only postpone the problem (CSI 0.0101 within train, 0.1267 train to OOT): the feature's average contribution to the score rises from 0.76 points in the development weeks to 2.19 in OOT, about 1.4 points, or a PD roughly 5% lower. Capping it at 365 days brings the in-training PSI to 0.0008, at the cost of IV falling from 0.0753 to 0.0556.

### 5. Label lag: recalibrating on labels is too slow to respond to a shock

The demonstration stands at week 84, re-estimates only the intercept from the latest eight weeks whose labels have matured, and applies the correction to weeks 84–91.

| Label lag | Calibration window | Scorecard EL / actual | LightGBM EL / actual |
|---|---|---|---|
| No recalibration | – | 1.52 | 1.91 |
| 13 weeks (optimistic) | weeks 64–71, post-shock | 1.21 | 1.19 |
| **26 weeks (base)** | weeks 51–58, pre-shock | **1.84** (wrong direction) | **1.91** (no change) |
| 39 weeks | weeks 38–45, pre-shock | 1.66 | 1.97 |
| 52 weeks | weeks 25–32, pre-shock | 1.22 (by chance) | 1.86 |

The 52-week result for the scorecard is luck: mid-2019 happened to be a low-risk stretch unrelated to the shock, and the same window does nothing for LightGBM. Calibrating on pre-shock labels moves the PD in an essentially random direction. With a 26-week lag, the freshest matured labels at week 84 come from the run-up to the shock, when risk was higher than the model predicted, so the correction pushes the scorecard the wrong way. The earliest week with 300 matured post-shock bad loans is week 92 for the scorecard and week 96 for LightGBM (the data ends at week 91). By then 100% of the shock-period exposure has been booked on uncorrected PDs. With a 13-week lag the first post-shock recalibration is possible at week 79 or 83, after 40% and 50% of that exposure.

![Intercept recalibration at week 84 under 13- and 26-week lags](reports/figures/05_el_recalibration.png)

The conclusion is that a shock has to be handled with signals that do not wait for the formal label: the input-side alerts in section 4, a faster-maturing proxy label (first- or second-instalment default, roughly 13 weeks), and a documented management overlay with a stated size and expiry. Quarterly intercept recalibration remains necessary, but it corrects the book after the fact.

### 6. Cold start: a scorecard first, with a conservative cutoff

Setup: a lender opens at week 0 and launches a model once its first loans have matured labels. After launch it refits every 13 weeks on matured, approved loans only. The base simulation trains on weeks 0–11 (192,970 applications, 5,126 bads) and, under the 26-week lag, launches at week 37.

- **Learning curve.** With 4 weeks of data (1,386 bads) the scorecard reaches an OOT Gini of 0.571 and barely moves after that (0.571–0.579). LightGBM keeps improving, from 0.584 at 4 weeks to 0.647 at 48. The 12-week cold-start models reach an OOT Gini of 0.5744 (scorecard, against 0.5708 for the full-history model) and 0.6118 (LightGBM, against 0.6533).
- **Eight weeks of data are enough to set the cutoff.** With 4, 8 and 12 weeks of data, the Wilson-bound cutoff is 583, 573 and 572 points for the scorecard and 581, 564 and 562 for LightGBM: it barely moves after 8 weeks (2,778 bads), so the earliest sensible launch is week 33. The bottleneck is the label lag, not the sample: in the base simulation the lender runs on its initial policy for more than eight months, until week 37.
- **Point estimates are not safe with little data.** With 12 weeks of data, a cutoff from point estimates against one from the Wilson upper bound of each score band's bad rate gives 495 against 572 points for the scorecard (approved bad rate in weeks 37–49 of 3.66% against 2.72%) and 550 against 562 for LightGBM (2.94% against 2.52%). Across data sizes, the Wilson bound lowers the approved bad rate by 0.4–1.1 points, at a cost of 5–16 points of approval.
- **The Wilson bound guards against sampling error, not against a trend.** Over the whole ramp-up with a 2.5% target, approval rate, bad rate and mean Gini were 90.5%, 2.51% and 0.511 for the scorecard and 88.5%, 2.23% and 0.581 for LightGBM, with the target already breached in the first stage because the labels are at least 26 weeks old while risk is rising. Setting the cutoff at 2.0% instead (a 0.5-point buffer) kept every stage within 2.5%: 78.5% approval at 1.94% for the scorecard, 80.5% at 1.84% for LightGBM, giving up 12 and 8 points of approval.
- **Longer lags age the model.** After week 63, LightGBM's mean Gini is 0.648, 0.639, 0.623 and 0.617 for lags of 13, 26, 39 and 52 weeks; the scorecard stays at 0.571–0.574.

Recommendation: launch the scorecard as champion (flat learning curve, insensitive to the lag, explainable, and it cannot ship with a broken feed it never used) and run LightGBM as a challenger from day one.

### 7. Bad definition and performance window from bureau vintages

The Kaggle target's definition is not published, so the bureau tables were used to decide what a sensible bad definition and label lag would be. Starting from 5,653,729 bureau contracts across 918,122 training applications, filtering to instalment loans opened within 20 months before the application and removing duplicates (the same contract reappears in every later application by the same person) leaves 1,063,201 contracts from 556,186 applications. Two data issues had to be fixed first: the official field descriptions swap the month and start-date columns for active and closed contracts, and payment history is truncated at 24 months, which would silently drop long-running defaulted contracts from older vintages.

- **Monthly roll rates.** M0 to M1: 4.2%. From M1, 53.8% cure next month and 5.6% roll to M2. From M2, 38.5% roll to M3 and 17.9% cure. From M3, 60.0% roll to M4+ and 7.7% cure. M4+ stays M4+ 93.7% of the time. Technical arrears of 1–5 days are 51.9% of M1; 63.2% of them cure next month and 0.9% roll to M2.
- **Reaching 90+ within 12 months of first entry:** 5.0% from M1 (199,916 contracts), 39.8% from M2 (20,028), 74.1% from M3 (9,873).
- **Vintage maturity.** Of the 60+ bad rate seen at MOB 21, 1.5% is visible at MOB 3, 39.9% at MOB 6, 76.0% at MOB 12 and 96.0% at MOB 18.

![Monthly roll rates and progression to 90+ DPD](reports/figures/08_roll_rate_matrix.png)

![Share of the eventual bad rate visible at each month on book](reports/figures/08_maturity.png)

Decisions: define bad as **60+ days past due** (M3 rarely recovers; M2 is the turning point); use a **12-month performance window**, with 18 months nearly complete. A 13-week label lag corresponds to MOB 3–4, when only 1.5%–17.4% of eventual 60+ bads are visible, so it is optimistic; the base assumption was moved to **26 weeks** (MOB 6–7, 39.9%–47.1%). The Kaggle target looks like an early-delinquency definition. That is an inference, not a documented fact.

## Strategy recommendations

1. **Adopt the scorecard as champion at a cutoff of 560.** In backtest this declines the riskiest 9% or so of currently approved applicants and brings the approved bad rate from 3.29% to 2.50% on valid (1.58% on the shock period), with the loss rate falling from 2.22% to 1.62%.
2. **Test LightGBM as a challenger rather than switching.** Route 15% of traffic to it at random, at the 550 cutoff, re-aligned to the champion's approval rate on the current population whenever an input alert fires. Promote it only after matured labels show a significantly lower bad rate at equal approval (about 25,000 approved loans per arm and about 40 weeks under a 26-week lag), stable inputs (the six broken feeds fixed or removed), post-recalibration A/E within 0.8–1.25, compliance sign-off on reason codes, and an agreed treatment of the interest-rate input with the pricing team.
3. **Monitor the approval rate at a fixed cutoff, feature missing rates and feature PSI weekly, and always against a second model.** In this sample they were the only signals that fired when the shock hit. Score PSI and Gini stayed quiet, and A/E could confirm the drift only 27 weeks later.
4. **Do not rely on label-based recalibration in a shock.** Build and validate a proxy label that matures in about 13 weeks, and set up a governed overlay process (reason, size, expiry) that is replaced by intercept recalibration once labels mature.
5. **Fix features that drift with the calendar and standardise the bad definition.** Cap `firstclxcampaign_1125d` at 365 days at the next rebuild and adopt 60+ DPD with a 12-month window. For a new market launch, use the scorecard with a Wilson-bound cutoff and a 0.5-point buffer.

## Reproducing the results

**Environment.** Python 3.13 on Windows (PowerShell). All direct dependencies are pinned in `requirements.txt`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**Data.** You need a Kaggle account, the Kaggle CLI configured with your own API credentials, and you must accept the competition rules on the [competition page](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/rules) before downloading. The data is not redistributed here. Download into `data/raw/` and unzip into that folder:

```powershell
$files = @("train_base", "train_static_0_0", "train_static_0_1", "train_static_cb_0") + (0..3 | ForEach-Object { "train_credit_bureau_a_1_$_" }) + (0..7 | ForEach-Object { "train_credit_bureau_a_2_$_" })
foreach ($f in $files) { kaggle competitions download home-credit-credit-risk-model-stability -f "parquet_files/train/$f.parquet" -p data/raw }
kaggle competitions download home-credit-credit-risk-model-stability -f feature_definitions.csv -p data/raw
Get-ChildItem data\raw\*.zip | ForEach-Object { Expand-Archive $_ -DestinationPath data\raw -Force; Remove-Item $_ }
```

Bureau files `train_credit_bureau_a_2_8` to `_10` cover only OOT weeks and are not read by the analysis.

**Run order.** From the project root. Each step reads the previous step's output, so the order matters.

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m src.data
.venv\Scripts\python -m src.vintage
foreach ($nb in Get-ChildItem notebooks\0*.ipynb | Sort-Object Name) { .venv\Scripts\python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $nb.FullName }
```

Call Jupyter and nbconvert through `.venv\Scripts\python -m ...` so that the notebooks run in the project environment rather than a system Python.

**Run time.** In the latest clean rerun (fresh kernels, one notebook at a time): `src.data` about 30 seconds, `src.vintage` about 15 seconds, notebook 02 about 5 minutes, 04 about 4 minutes, 07 about 15 minutes, and under a minute for each of the others. On a busy machine 02, 04 and 07 take two to three times longer. Notebooks 02 and 04 peak at about 6 GB of memory each, so run them one at a time with about 12 GB of memory free. The notebooks are saved with their outputs, so they can be read without re-running.

**Checking a rerun.** All 77 tests should pass, and the numbers in `docs/KEY_NUMBERS.md` should match the new notebook outputs. LightGBM runs with `deterministic=True`, so the model file is byte-identical across reruns.

## Repository layout

```
config.py                  paths, time split, thresholds, score scale, all constants
requirements.txt           pinned dependencies (Python 3.13)
.gitattributes             LF line endings for all text files
sql/
  01–03                    weekly bad rate, application-level join, table overview (DuckDB)
  40                       weekly monitoring base table
  50–53                    bureau monthly records, contracts, transitions, column pairing check
src/
  data.py                  raw data to model table, time split, score files, SQL runner
  metrics.py               hand-written AUC, Gini, KS, PSI; score band tables
  features.py              binning, WOE, IV, in-training stability screen
  scorecard.py             logistic regression, forward selection, points table
  challenger.py            LightGBM training, scoring, calibration check, SHAP, drift check
  strategy.py              cutoff, swap set, expected loss, unit economics, recalibration, test sizing
  monitoring.py            weekly metrics, alert replay, stability metric, cold-start simulation
  vintage.py               roll rates, cumulative incidence, vintage curves, de-duplication
notebooks/
  01_data_and_definitions.ipynb
  02_feature_screening_woe.ipynb
  03_scorecard.ipynb
  04_lightgbm_challenger.ipynb
  05_cutoff_and_swap_set.ipynb
  06_weekly_monitoring.ipynb
  07_cold_start.ipynb
  08_vintage_roll_rate.ipynb
tests/                     pytest, 77 tests (metrics checked against scikit-learn and SciPy)
reports/figures/           charts saved by the notebooks, prefixed by notebook number
docs/
  MEMO_en.md, MEMO_zh.md   decision memo for a credit risk committee (English, Chinese)
  KEY_NUMBERS.md           every number with its source: parameters, results, change log, derived figures
data/                      raw and processed data, not tracked
```

## Limitations

- **Selection bias.** Only loans the lender approved have a target, and both models are trained on that population. Every approval rate here describes tightening from current policy. What happens to applicants the lender rejected is unknown; evaluating a looser policy would need reject inference or a small randomised exploration sample.
- **LGD is an assumption.** The data has no recovery information. LGD is 0.6 with sensitivity at 0.4 and 0.8, and exposure at default is approximated by the loan amount, which is conservative.
- **Revenue is approximate.** It is contractual (instalment × term − principal). It ignores prepayment, operating, acquisition and collection costs, and interest paid before default; rows without a term (2.8% of valid) are left out of the economics; and Kaggle does not state the currency. This is why the profit results are reported as sensitivities rather than as the basis for the cutoff.
- **The label lag and the target definition are inferred.** Kaggle does not publish the performance window behind `target`. The 26-week base lag comes from the bureau vintage analysis and the organisers' public comments, so results that depend on timing are shown for 13, 26, 39 and 52 weeks.
- **The bureau data is only partly representative.** The vintage analysis uses applicants' earlier bureau contracts, not the loans being scored. Only approved applicants are visible; about half the contracts are the lender's own earlier loans, whose delinquency is much lower than other lenders' (ever 60+ by MOB 12: 0.43% against 1.95%); only instalment loans are used; and history ends at MOB 21. The shape of the roll rates supports the bad definition, but the levels should not be carried over to new loans.
- **Other simplifications.** Alert thresholds are common industry values and were not tuned. The recalibration demonstration is a single point in time (week 84), not a rolling quarterly process. The proxy-label idea cannot be validated, because the data contains only the final target. The cold-start scorecard reuses variables chosen on the full training weeks, which flatters it. The competition stability metric is computed on OOT weeks, not the hidden test set, so it is not comparable with the leaderboard. The policy tightening after week 64 is inferred from volumes and bad rates.
