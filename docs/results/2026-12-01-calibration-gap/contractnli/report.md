# Calibration gap: ContractNLI (unseen task)

Source: `docs/results/2026-10-23-unseen/decision1.jsonl` (filter: dataset=contractnli) · **201** labelled items · **3** options · **full** mode

**Verdict: overconfident; large gap (ECE 0.112); recalibrate with `temperature` (simplest method statistically tied with the best).**

## 1. The gap (raw probabilities)

| Metric | Value | 95% CI (bootstrap) |
|---|---|---|
| Accuracy | 0.776 | [0.716, 0.831] |
| Mean confidence of the decision | 0.880 | [0.860, 0.899] |
| Overconfidence (mean confidence − accuracy) | +0.104 | [+0.052, +0.159] |
| ECE (15 bins) | 0.112 | [0.074, 0.173] |
| ECE of a perfectly calibrated model, same items | 0.049 (95th pct 0.071) | |
| NLL | 0.666 | [0.498, 0.843] |
| Brier | 0.333 | |
| Classwise ECE | 0.095 | |
| Temperature T (fitted on all items) | 1.60 | [1.32, 1.96] |

T > 1 means the model is overconfident (probabilities need softening); T < 1 underconfident. Per-fold T (each fitted on 4/5 of the items): 1.56, 1.63, 1.70, 1.52, 1.61.

## 2. Fixes compared (5-fold cross-fitted)

Every number below is out of fold: each item is scored by a map fitted on the other folds, so it estimates what the fix does on new data from the same distribution.

| Method | ECE | Δ ECE vs raw [95% CI] | NLL | Δ vs raw [95% CI] | Accuracy | Notes |
|---|---|---|---|---|---|---|
| none (raw) | 0.112 | | 0.6660 | | 0.776 |  |
| **temperature** | 0.061 | -0.051 [-0.086, +0.019] | 0.5972 | -0.0688 [-0.1364, -0.0056] | 0.776 | **recommended** |
| top_temp | 0.046 | -0.066 [-0.096, +0.010] | 0.5998 | -0.0661 [-0.1282, -0.0062] | 0.776 |  |
| platt | 0.076 | -0.036 [-0.083, +0.031] | 0.6006 | -0.0654 [-0.1285, -0.0049] | 0.776 |  |
| vector | 0.076 | -0.036 [-0.071, +0.028] | 0.5755 | -0.0904 [-0.1840, -0.0122] | 0.791 | lowest loss; can change the decision; not eligible by default |
| histogram | 0.114 | +0.002 [-0.051, +0.046] | 0.6260 | -0.0399 [-0.1072, +0.0210] | 0.776 |  |
| isotonic | 0.107 | -0.005 [-0.065, +0.054] | 0.6522 | -0.0137 [-0.0945, +0.0752] | 0.776 |  |
| dirichlet | 0.059 | -0.053 [-0.087, +0.021] | 0.5824 | -0.0836 [-0.1797, -0.0019] | 0.801 | can change the decision; not eligible by default |

Selection rule: among methods that keep the model's decision, the simplest one whose NLL is not significantly worse than the best one (paired bootstrap). Recommended: `temperature`, fitted on all items → temperature T=1.605 (>1: softens an overconfident model).

## 3. Automate-or-escalate thresholds

### What a literal confidence cut-off buys

Accept the decision when confidence ≥ t. Calibrated column uses `temperature`, cross-fitted. Accuracy in brackets is the 95% Wilson lower bound.

| t | Raw confidence | temperature |
|---|---|---|
| 0.60 | 93.0% automated, acc 81.3% (≥75.1%) | 85.6% automated, acc 82.6% (≥76.2%) |
| 0.70 | 86.6% automated, acc 82.8% (≥76.5%) | 73.1% automated, acc 85.7% (≥79.1%) |
| 0.80 | 79.6% automated, acc 85.0% (≥78.7%) | 55.2% automated, acc 88.3% (≥81.0%) |
| 0.90 | 62.7% automated, acc 87.3% (≥80.4%) | 27.4% automated, acc 90.9% (≥80.4%) |
| 0.95 | 44.8% automated, acc 92.2% (≥84.8%) | 8.0% automated, acc 87.5% (≥64.0%) |

### Threshold for a target accuracy

Cut point chosen empirically on raw confidence so the automated items reach the target. *Point* requires the observed accuracy ≥ target; *assured* requires a one-sided 95% lower bound ≥ target that holds across the up to 20 cut points it searches (Bonferroni-corrected Wilson), so the chosen cut point misses the target on new data at most 5% of the time; the point rule falls short about half the time. Chosen on training folds and scored on the held-out fold (honest estimate), then re-chosen on all items for deployment. An empirically chosen cut point does not need calibration: monotone fixes only relabel it. Deploy thresholds are on the **raw** confidence scale (`apply --raw-threshold`); the value in brackets is the same cut on the recommended calibrator's scale, shown only when that map keeps the accepted set unchanged.

| Target | Rule | Held-out: automated / accuracy (LB) | Deploy: raw threshold | Deploy: in-sample automated / accuracy | Calibrated cut-off ≥ target, held out |
|---|---|---|---|---|---|
| 90% | point | 50.2% / 88.1% (≥80.4%) | 0.9457 | 47.3% / 90.5% | 27.4% automated, acc 90.9% (≥80.4%) |
| 90% | assured | not reachable | not reachable | – |  |
| 95% | point | 17.9% / 86.1% (≥71.3%) | not reachable | – | 8.0% automated, acc 87.5% (≥64.0%) |
| 95% | assured | not reachable | not reachable | – |  |

## 4. Gap by predicted option

Largest |gap| × count first (top 10; full table in `per_class.csv`).

| Predicted option | n | Precision | Mean confidence | Gap | Gap after temperature |
|---|---|---|---|---|---|
| entailment | 86 | 0.698 | 0.877 | +0.180 | +0.074 |
| neutral | 61 | 0.787 | 0.884 | +0.097 | +0.003 |
| contradiction | 54 | 0.889 | 0.881 | -0.008 | -0.101 |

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
