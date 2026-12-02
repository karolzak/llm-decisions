# Calibration gap: ACE, labels with descriptions

Source: `configs/reference/ace__b1_decision1__verbose__calibration.jsonl.gz` · **720** labelled items · **3** options · **full** mode

**Verdict: overconfident; large gap (ECE 0.098); recalibrate with `temperature` (simplest method statistically tied with the best). Decision bias detected: `dirichlet` re-learns the decision from your labels and raises accuracy from 0.792 to 0.924 out of fold.**

## 1. The gap (raw probabilities)

| Metric | Value | 95% CI (bootstrap) |
|---|---|---|
| Accuracy | 0.792 | [0.760, 0.821] |
| Mean confidence of the decision | 0.850 | [0.838, 0.861] |
| Overconfidence (mean confidence − accuracy) | +0.058 | [+0.031, +0.089] |
| ECE (15 bins) | 0.098 | [0.082, 0.133] |
| ECE of a perfectly calibrated model, same items | 0.029 (95th pct 0.041) | |
| NLL | 0.632 | [0.550, 0.720] |
| Brier | 0.330 | |
| Classwise ECE | 0.144 | |
| Temperature T (fitted on all items) | 1.65 | [1.48, 1.85] |

T > 1 means the model is overconfident (probabilities need softening); T < 1 underconfident. Per-fold T (each fitted on 4/5 of the items): 1.67, 1.62, 1.66, 1.64, 1.64.

## 2. Fixes compared (5-fold cross-fitted)

Every number below is out of fold: each item is scored by a map fitted on the other folds, so it estimates what the fix does on new data from the same distribution.

| Method | ECE | Δ ECE vs raw [95% CI] | NLL | Δ vs raw [95% CI] | Accuracy | Notes |
|---|---|---|---|---|---|---|
| none (raw) | 0.098 | | 0.6321 | | 0.792 |  |
| **temperature** | 0.106 | +0.008 [-0.024, +0.025] | 0.5690 | -0.0631 [-0.0989, -0.0316] | 0.792 | **recommended** |
| top_temp | 0.089 | -0.009 [-0.041, +0.007] | 0.5722 | -0.0599 [-0.0942, -0.0312] | 0.792 |  |
| platt | 0.075 | -0.023 [-0.050, -0.010] | 0.5679 | -0.0642 [-0.0980, -0.0356] | 0.792 |  |
| vector | 0.021 | -0.077 [-0.106, -0.049] | 0.2448 | -0.3873 [-0.4533, -0.3237] | 0.911 | can change the decision; not eligible by default |
| histogram | 0.022 | -0.076 [-0.099, -0.039] | 0.5499 | -0.0822 [-0.1235, -0.0470] | 0.792 |  |
| isotonic | 0.022 | -0.076 [-0.095, -0.041] | 0.5452 | -0.0869 [-0.1269, -0.0511] | 0.792 |  |
| dirichlet | 0.010 | -0.087 [-0.110, -0.056] | 0.2252 | -0.4069 [-0.4801, -0.3381] | 0.924 | lowest loss; can change the decision; not eligible by default |

Selection rule: among methods that keep the model's decision, the simplest one whose NLL is not significantly worse than the best one (paired bootstrap). Recommended: `temperature`, fitted on all items → temperature T=1.647 (>1: softens an overconfident model).

> [!IMPORTANT]
> **Decision bias detected.** `dirichlet` changes 126 of 720 decisions and raises accuracy 0.792 → 0.924 (Δ [+0.103, +0.161]) out of fold. The model's probabilities carry a systematic option bias that your labels can correct (e.g. one option is over-predicted, see §4). That re-learns the decision, which is more than calibration, so it is not recommended by default. Either re-run with `--allow-decision-change` to adopt it, or treat it as a signal to improve the instructions / option descriptions.

## 3. Automate-or-escalate thresholds

### What a literal confidence cut-off buys

Accept the decision when confidence ≥ t. Calibrated column uses `temperature`, cross-fitted. Accuracy in brackets is the 95% Wilson lower bound.

| t | Raw confidence | temperature |
|---|---|---|
| 0.60 | 88.2% automated, acc 82.7% (≥79.5%) | 78.3% automated, acc 83.3% (≥80.0%) |
| 0.70 | 79.4% automated, acc 83.4% (≥80.1%) | 61.3% automated, acc 84.4% (≥80.7%) |
| 0.80 | 67.6% automated, acc 84.6% (≥81.1%) | 47.4% automated, acc 88.6% (≥84.7%) |
| 0.90 | 51.5% automated, acc 86.0% (≥82.1%) | 33.1% automated, acc 95.0% (≥91.4%) |
| 0.95 | 42.9% automated, acc 90.0% (≥86.1%) | 20.3% automated, acc 99.3% (≥96.2%) |

### Threshold for a target accuracy

Cut point chosen empirically on raw confidence so the automated items reach the target. *Point* requires the observed accuracy ≥ target; *assured* requires a one-sided 95% lower bound ≥ target that holds across the up to 20 cut points it searches (Bonferroni-corrected Wilson), so the chosen cut point misses the target on new data at most 5% of the time; the point rule falls short about half the time. Chosen on training folds and scored on the held-out fold (honest estimate), then re-chosen on all items for deployment. An empirically chosen cut point does not need calibration: monotone fixes only relabel it. Deploy thresholds are on the **raw** confidence scale (`apply --raw-threshold`); the value in brackets is the same cut on the recommended calibrator's scale, shown only when that map keeps the accepted set unchanged.

| Target | Rule | Held-out: automated / accuracy (LB) | Deploy: raw threshold | Deploy: in-sample automated / accuracy | Calibrated cut-off ≥ target, held out |
|---|---|---|---|---|---|
| 90% | point | 42.4% / 89.8% (≥85.9%) | 0.9459 | 43.2% / 90.0% | 33.1% automated, acc 95.0% (≥91.4%) |
| 90% | assured | 22.6% / 98.8% (≥95.6%) | 0.9930 | 22.2% / 98.8% |  |
| 95% | point | 30.4% / 95.0% (≥91.2%) | 0.9838 | 30.8% / 95.0% | 20.3% automated, acc 99.3% (≥96.2%) |
| 95% | assured | not reachable | not reachable | – |  |

## 4. Gap by predicted option

Largest |gap| × count first (top 10; full table in `per_class.csv`).

| Predicted option | n | Precision | Mean confidence | Gap | Gap after temperature |
|---|---|---|---|---|---|
| Non-Compliant | 354 | 0.672 | 0.920 | +0.248 | +0.184 |
| Not-Applicable | 141 | 0.993 | 0.741 | -0.252 | -0.373 |
| Compliant | 225 | 0.853 | 0.807 | -0.046 | -0.145 |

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
