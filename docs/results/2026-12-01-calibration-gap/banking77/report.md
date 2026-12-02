# Calibration gap: BANKING77

Source: `configs/reference/banking77__b1_decision1__short__calibration.jsonl.gz` · **2000** labelled items · **77** options · **top-label** mode

**Verdict: no significant direction; small gap (ECE 0.019, within finite-sample noise); no recalibration needed: the gap is within finite-sample noise and no fix beats the raw probabilities out of fold.**

> [!WARNING]
> - probabilities are partial (top-label mode): full-distribution methods and NLL are unavailable

## 1. The gap (raw probabilities)

| Metric | Value | 95% CI (bootstrap) |
|---|---|---|
| Accuracy | 0.847 | [0.831, 0.862] |
| Mean confidence of the decision | 0.860 | [0.852, 0.868] |
| Overconfidence (mean confidence − accuracy) | +0.013 | [-0.001, +0.027] |
| ECE (15 bins) | 0.019 | [0.015, 0.037] |
| ECE of a perfectly calibrated model, same items | 0.017 (95th pct 0.025) | |
| top-label log loss | 0.303 | [0.278, 0.330] |
| Top-label temperature T (fitted on all items) | 1.10 | [1.00, 1.20] |

On the decision's confidence T > 1 pulls it toward 0.5 and T < 1 pushes it away, which lowers or raises it depending on which side of 0.5 it sits, so the direction comes from the overconfidence row, not from T. Per-fold T (each fitted on 4/5 of the items): 1.10, 1.12, 1.09, 1.10, 1.10.

## 2. Fixes compared (5-fold cross-fitted)

Every number below is out of fold: each item is scored by a map fitted on the other folds, so it estimates what the fix does on new data from the same distribution.

| Method | ECE | Δ ECE vs raw [95% CI] | top-label log loss | Δ vs raw [95% CI] | Accuracy | Notes |
|---|---|---|---|---|---|---|
| **none** (raw) | 0.019 | | 0.3035 | | 0.847 | **recommended** |
| top_temp | 0.017 | -0.001 [-0.008, +0.009] | 0.3024 | -0.0011 [-0.0033, +0.0012] | 0.847 | lowest loss |
| platt | 0.016 | -0.002 [-0.011, +0.011] | 0.3025 | -0.0010 [-0.0035, +0.0014] | 0.847 |  |
| histogram | 0.013 | -0.006 [-0.015, +0.006] | 0.3158 | +0.0123 [+0.0075, +0.0178] | 0.847 |  |
| isotonic | 0.011 | -0.008 [-0.015, +0.007] | 0.3097 | +0.0062 [+0.0007, +0.0137] | 0.847 |  |

Selection rule: among methods that keep the model's decision, the simplest one whose top-label log loss is not significantly worse than the best one (paired bootstrap). Recommended: `none`, fitted on all items → no recalibration (baseline).

Skipped: `temperature` (needs every option's probability (data is top-label only)); `vector` (needs every option's probability (data is top-label only)); `dirichlet` (needs every option's probability (data is top-label only))

## 3. Automate-or-escalate thresholds

### What a literal confidence cut-off buys

Accept the decision when confidence ≥ t. Calibrated column uses `top_temp`, cross-fitted. Accuracy in brackets is the 95% Wilson lower bound.

| t | Raw confidence | top_temp |
|---|---|---|
| 0.60 | 87.4% automated, acc 90.6% (≥89.2%) | 86.3% automated, acc 91.0% (≥89.6%) |
| 0.70 | 80.0% automated, acc 93.3% (≥91.9%) | 78.5% automated, acc 93.8% (≥92.5%) |
| 0.80 | 73.6% automated, acc 94.8% (≥93.6%) | 72.0% automated, acc 95.0% (≥93.7%) |
| 0.90 | 62.9% automated, acc 96.4% (≥95.2%) | 61.0% automated, acc 96.8% (≥95.7%) |
| 0.95 | 54.0% automated, acc 97.4% (≥96.3%) | 49.5% automated, acc 98.1% (≥97.0%) |

### Threshold for a target accuracy

Cut point chosen empirically on raw confidence so the automated items reach the target. *Point* requires the observed accuracy ≥ target; *assured* requires a one-sided 95% lower bound ≥ target that holds across the up to 20 cut points it searches (Bonferroni-corrected Wilson), so the chosen cut point misses the target on new data at most 5% of the time; the point rule falls short about half the time. Chosen on training folds and scored on the held-out fold (honest estimate), then re-chosen on all items for deployment. An empirically chosen cut point does not need calibration: monotone fixes only relabel it. Deploy thresholds are on the **raw** confidence scale (`apply --raw-threshold`); the value in brackets is the same cut on the recommended calibrator's scale, shown only when that map keeps the accepted set unchanged.

| Target | Rule | Held-out: automated / accuracy (LB) | Deploy: raw threshold | Deploy: in-sample automated / accuracy | Calibrated cut-off ≥ target, held out |
|---|---|---|---|---|---|
| 90% | point | 89.0% / 90.0% (≥88.5%) | 0.5589 | 89.1% / 90.0% | 61.0% automated, acc 96.8% (≥95.7%) |
| 90% | assured | 78.7% / 93.7% (≥92.4%) | 0.7119 | 79.1% / 93.6% |  |
| 95% | point | 72.6% / 95.0% (≥93.8%) | 0.8219 | 71.8% / 95.1% | 49.5% automated, acc 98.1% (≥97.0%) |
| 95% | assured | 55.4% / 97.4% (≥96.3%) | 0.9302 | 58.1% / 97.1% |  |

## 4. Gap by predicted option

Largest |gap| × count first (top 10; full table in `per_class.csv`).

| Predicted option | n | Precision | Mean confidence | Gap | Gap after top_temp |
|---|---|---|---|---|---|
| declined_transfer | 37 | 0.568 | 0.802 | +0.234 | +0.226 |
| card_not_working | 29 | 0.552 | 0.816 | +0.264 | +0.256 |
| transfer_timing | 39 | 0.538 | 0.727 | +0.189 | +0.176 |
| cash_withdrawal_charge | 44 | 0.795 | 0.959 | +0.164 | +0.156 |
| pending_transfer | 44 | 0.568 | 0.731 | +0.163 | +0.156 |
| transfer_fee_charged | 40 | 0.750 | 0.912 | +0.162 | +0.151 |
| extra_charge_on_statement | 47 | 0.702 | 0.815 | +0.113 | +0.102 |
| card_payment_not_recognised | 32 | 0.875 | 0.710 | -0.165 | -0.177 |
| lost_or_stolen_card | 24 | 0.667 | 0.878 | +0.211 | +0.203 |
| verify_my_identity | 27 | 0.704 | 0.878 | +0.175 | +0.161 |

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
