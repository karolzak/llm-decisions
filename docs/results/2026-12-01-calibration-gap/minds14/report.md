# Calibration gap: MInDS-14 (unseen intents)

Source: `docs/results/2026-10-23-unseen/decision1.jsonl` (filter: dataset=minds14) · **210** labelled items · **14** options · **full** mode

**Verdict: underconfident; moderate gap (ECE 0.037, within finite-sample noise); no recalibration needed: the gap is within finite-sample noise and no fix beats the raw probabilities out of fold.**

> [!WARNING]
> - only 6 wrong decisions: the confidence of errors is poorly estimated, so thresholds above ~0.9 are unreliable

## 1. The gap (raw probabilities)

| Metric | Value | 95% CI (bootstrap) |
|---|---|---|
| Accuracy | 0.971 | [0.948, 0.990] |
| Mean confidence of the decision | 0.947 | [0.929, 0.964] |
| Overconfidence (mean confidence − accuracy) | -0.025 | [-0.043, -0.005] |
| ECE (15 bins) | 0.037 | [0.029, 0.061] |
| ECE of a perfectly calibrated model, same items | 0.032 (95th pct 0.044) | |
| NLL | 0.110 | [0.062, 0.169] |
| Brier | 0.048 | |
| Classwise ECE | 0.008 | |
| Temperature T (fitted on all items) | 0.71 | [0.48, 0.87] |

T > 1 means the model is overconfident (probabilities need softening); T < 1 underconfident. Per-fold T (each fitted on 4/5 of the items): 0.78, 0.72, 0.74, 0.63, 0.67.

## 2. Fixes compared (5-fold cross-fitted)

Every number below is out of fold: each item is scored by a map fitted on the other folds, so it estimates what the fix does on new data from the same distribution.

| Method | ECE | Δ ECE vs raw [95% CI] | NLL | Δ vs raw [95% CI] | Accuracy | Notes |
|---|---|---|---|---|---|---|
| **none** (raw) | 0.037 | | 0.1104 | | 0.971 | **recommended** |
| temperature | 0.020 | -0.018 [-0.031, -0.009] | 0.0996 | -0.0108 [-0.0267, +0.0100] | 0.971 | lowest loss |
| top_temp | 0.028 | -0.010 [-0.016, -0.006] | 0.1056 | -0.0048 [-0.0167, +0.0121] | 0.971 |  |
| platt | 0.022 | -0.016 [-0.029, -0.007] | 0.1072 | -0.0032 [-0.0202, +0.0178] | 0.971 |  |
| vector | 0.027 | -0.011 [-0.020, -0.003] | 0.1059 | -0.0045 [-0.0122, +0.0052] | 0.971 | can change the decision; not eligible by default |
| histogram | 0.010 | -0.028 [-0.048, -0.012] | 0.1159 | +0.0054 [-0.0223, +0.0412] | 0.971 |  |
| isotonic | 0.021 | -0.016 [-0.036, -0.005] | 0.1455 | +0.0350 [-0.0217, +0.1136] | 0.971 |  |
| dirichlet | 0.026 | -0.011 [-0.035, -0.003] | 0.1320 | +0.0216 [-0.0504, +0.1136] | 0.971 | can change the decision; not eligible by default |

Selection rule: among methods that keep the model's decision, the simplest one whose NLL is not significantly worse than the best one (paired bootstrap). Recommended: `none`, fitted on all items → no recalibration (baseline).

## 3. Automate-or-escalate thresholds

### What a literal confidence cut-off buys

Accept the decision when confidence ≥ t. Calibrated column uses `temperature`, cross-fitted. Accuracy in brackets is the 95% Wilson lower bound.

| t | Raw confidence | temperature |
|---|---|---|
| 0.60 | 97.1% automated, acc 98.5% (≥95.8%) | 97.6% automated, acc 98.5% (≥95.8%) |
| 0.70 | 94.3% automated, acc 98.5% (≥95.6%) | 97.6% automated, acc 98.5% (≥95.8%) |
| 0.80 | 91.9% automated, acc 99.0% (≥96.3%) | 94.3% automated, acc 99.0% (≥96.4%) |
| 0.90 | 91.0% automated, acc 99.5% (≥97.1%) | 92.4% automated, acc 99.0% (≥96.3%) |
| 0.95 | 81.4% automated, acc 100.0% (≥97.8%) | 91.4% automated, acc 99.5% (≥97.1%) |

### Threshold for a target accuracy

Cut point chosen empirically on raw confidence so the automated items reach the target. *Point* requires the observed accuracy ≥ target; *assured* requires a one-sided 95% lower bound ≥ target that holds across the up to 20 cut points it searches (Bonferroni-corrected Wilson), so the chosen cut point misses the target on new data at most 5% of the time; the point rule falls short about half the time. Chosen on training folds and scored on the held-out fold (honest estimate), then re-chosen on all items for deployment. An empirically chosen cut point does not need calibration: monotone fixes only relabel it. Deploy thresholds are on the **raw** confidence scale (`apply --raw-threshold`); the value in brackets is the same cut on the recommended calibrator's scale, shown only when that map keeps the accepted set unchanged.

| Target | Rule | Held-out: automated / accuracy (LB) | Deploy: raw threshold | Deploy: in-sample automated / accuracy | Calibrated cut-off ≥ target, held out |
|---|---|---|---|---|---|
| 90% | point | 99.5% / 97.6% (≥94.5%) | 0.1422 | 100.0% / 97.1% | 92.4% automated, acc 99.0% (≥96.3%) |
| 90% | assured | 99.5% / 97.6% (≥94.5%) | 0.1422 | 100.0% / 97.1% |  |
| 95% | point | 99.5% / 97.6% (≥94.5%) | 0.1422 | 100.0% / 97.1% | 91.4% automated, acc 99.5% (≥97.1%) |
| 95% | assured | 32.9% / 100.0% (≥94.7%) | 0.9049 | 90.0% / 100.0% |  |

## 4. Gap by predicted option

Largest |gap| × count first (top 10; full table in `per_class.csv`).

| Predicted option | n | Precision | Mean confidence | Gap | Gap after temperature |
|---|---|---|---|---|---|
| card_issues | 16 | 0.938 | 0.863 | -0.074 | -0.025 |
| abroad | 14 | 1.000 | 0.929 | -0.071 | -0.031 |
| balance | 15 | 1.000 | 0.952 | -0.048 | -0.032 |
| business_loan | 14 | 1.000 | 0.957 | -0.043 | -0.022 |
| atm_limit | 15 | 1.000 | 0.962 | -0.038 | -0.020 |
| high_value_payment | 16 | 0.938 | 0.905 | -0.033 | +0.003 |
| freeze | 14 | 0.929 | 0.966 | +0.037 | +0.054 |
| latest_transactions | 16 | 0.938 | 0.969 | +0.031 | +0.052 |
| cash_deposit | 16 | 0.875 | 0.846 | -0.029 | +0.015 |
| pay_bill | 14 | 1.000 | 0.969 | -0.031 | -0.007 |

## 5. Plots

![Reliability](reliability.png)
![Coverage](coverage.png)
![Methods](methods.png)
![Per option](per_class.png)

## 6. Next steps

- The recommended calibrator is saved as `calibrator.json`. Apply it to new predictions and route on one of two scales:
  - raw confidence, with a deploy threshold from §3 (what was evaluated there): `python -m edb.calgap apply new_predictions.jsonl --calibrator calibrator.json --raw-threshold <raw cut> --out calibrated.jsonl`
  - calibrated confidence, with a literal cut-off t: `python -m edb.calgap apply new_predictions.jsonl --calibrator calibrator.json --threshold <t> --out calibrated.jsonl`
- Re-run `diagnose` on a fresh labelled sample periodically, and whenever the prompt, option set, model version or input mix changes.
- A calibrator fitted here only transfers to data like this sample. If production inputs differ, label a sample of them and re-check.
