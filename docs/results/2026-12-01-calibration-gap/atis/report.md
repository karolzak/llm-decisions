# Calibration gap: ATIS (unseen intents)

Source: `docs/results/2026-10-23-unseen/decision1.jsonl` (filter: dataset=atis) · **238** labelled items · **14** options · **full** mode

**Verdict: underconfident; large gap (ECE 0.070); no fix reliably beats the raw probabilities out of fold at this sample size: keep the raw scores, set thresholds empirically, and label more items before recalibrating. Decision bias detected: `vector` re-learns the decision from your labels and raises accuracy from 0.929 to 0.966 out of fold.**

> [!WARNING]
> - only 17 wrong decisions: the confidence of errors is poorly estimated, so thresholds above ~0.9 are unreliable

## 1. The gap (raw probabilities)

| Metric | Value | 95% CI (bootstrap) |
|---|---|---|
| Accuracy | 0.929 | [0.895, 0.958] |
| Mean confidence of the decision | 0.902 | [0.880, 0.922] |
| Overconfidence (mean confidence − accuracy) | -0.027 | [-0.054, +0.000] |
| ECE (15 bins) | 0.070 | [0.048, 0.097] |
| ECE of a perfectly calibrated model, same items | 0.040 (95th pct 0.055) | |
| NLL | 0.191 | [0.135, 0.255] |
| Brier | 0.098 | |
| Classwise ECE | 0.015 | |
| Temperature T (fitted on all items) | 0.75 | [0.60, 0.85] |

T > 1 means the model is overconfident (probabilities need softening); T < 1 underconfident. Per-fold T (each fitted on 4/5 of the items): 0.76, 0.75, 0.70, 0.77, 0.77.

## 2. Fixes compared (5-fold cross-fitted)

Every number below is out of fold: each item is scored by a map fitted on the other folds, so it estimates what the fix does on new data from the same distribution.

| Method | ECE | Δ ECE vs raw [95% CI] | NLL | Δ vs raw [95% CI] | Accuracy | Notes |
|---|---|---|---|---|---|---|
| **none** (raw) | 0.070 | | 0.1907 | | 0.929 | **recommended** |
| temperature | 0.048 | -0.023 [-0.035, +0.006] | 0.1778 | -0.0129 [-0.0258, +0.0041] | 0.929 |  |
| top_temp | 0.063 | -0.008 [-0.019, +0.011] | 0.1838 | -0.0069 [-0.0203, +0.0141] | 0.929 |  |
| platt | 0.053 | -0.018 [-0.025, +0.000] | 0.1845 | -0.0062 [-0.0211, +0.0151] | 0.929 |  |
| vector | 0.031 | -0.039 [-0.060, -0.013] | 0.1092 | -0.0815 [-0.1198, -0.0463] | 0.966 | lowest loss; can change the decision; not eligible by default |
| histogram | 0.011 | -0.059 [-0.079, -0.024] | 0.2054 | +0.0147 [-0.0121, +0.0511] | 0.929 |  |
| isotonic | 0.019 | -0.051 [-0.067, -0.013] | 0.1798 | -0.0108 [-0.0409, +0.0321] | 0.929 |  |
| dirichlet | 0.014 | -0.056 [-0.086, -0.028] | 0.1241 | -0.0666 [-0.1841, +0.0897] | 0.987 | can change the decision; not eligible by default |

Selection rule: among methods that keep the model's decision, the simplest one whose NLL is not significantly worse than the best one (paired bootstrap). Recommended: `none`, fitted on all items → no recalibration (baseline).

> [!IMPORTANT]
> **Decision bias detected.** `vector` changes 12 of 238 decisions and raises accuracy 0.929 → 0.966 (Δ [+0.013, +0.067]) out of fold. The model's probabilities carry a systematic option bias that your labels can correct (e.g. one option is over-predicted, see §4). That re-learns the decision, which is more than calibration, so it is not recommended by default. Either re-run with `--allow-decision-change` to adopt it, or treat it as a signal to improve the instructions / option descriptions.

## 3. Automate-or-escalate thresholds

### What a literal confidence cut-off buys

Accept the decision when confidence ≥ t. Calibrated column uses `temperature`, cross-fitted. Accuracy in brackets is the 95% Wilson lower bound.

| t | Raw confidence | temperature |
|---|---|---|
| 0.60 | 90.3% automated, acc 96.3% (≥92.8%) | 91.2% automated, acc 95.9% (≥92.3%) |
| 0.70 | 87.4% automated, acc 98.6% (≥95.8%) | 89.5% automated, acc 97.2% (≥94.0%) |
| 0.80 | 85.3% automated, acc 99.5% (≥97.3%) | 87.8% automated, acc 98.6% (≥95.9%) |
| 0.90 | 76.9% automated, acc 99.5% (≥97.0%) | 84.0% automated, acc 99.5% (≥97.2%) |
| 0.95 | 66.0% automated, acc 99.4% (≥96.5%) | 79.0% automated, acc 99.5% (≥97.0%) |

### Threshold for a target accuracy

Cut point chosen empirically on raw confidence so the automated items reach the target. *Point* requires the observed accuracy ≥ target; *assured* requires a one-sided 95% lower bound ≥ target that holds across the up to 20 cut points it searches (Bonferroni-corrected Wilson), so the chosen cut point misses the target on new data at most 5% of the time; the point rule falls short about half the time. Chosen on training folds and scored on the held-out fold (honest estimate), then re-chosen on all items for deployment. An empirically chosen cut point does not need calibration: monotone fixes only relabel it. Deploy thresholds are on the **raw** confidence scale (`apply --raw-threshold`); the value in brackets is the same cut on the recommended calibrator's scale, shown only when that map keeps the accepted set unchanged.

| Target | Rule | Held-out: automated / accuracy (LB) | Deploy: raw threshold | Deploy: in-sample automated / accuracy | Calibrated cut-off ≥ target, held out |
|---|---|---|---|---|---|
| 90% | point | 99.6% / 93.2% (≥89.3%) | 0.1955 | 100.0% / 92.9% | 84.0% automated, acc 99.5% (≥97.2%) |
| 90% | assured | 87.8% / 97.6% (≥94.5%) | 0.6156 | 89.9% / 96.7% |  |
| 95% | point | 90.3% / 96.3% (≥92.8%) | 0.5387 | 91.2% / 95.4% | 79.0% automated, acc 99.5% (≥97.0%) |
| 95% | assured | 16.4% / 97.4% (≥86.8%) | 0.8077 | 84.9% / 99.5% |  |

## 4. Gap by predicted option

Largest |gap| × count first (top 10; full table in `per_class.csv`).

| Predicted option | n | Precision | Mean confidence | Gap | Gap after temperature |
|---|---|---|---|---|---|
| abbreviation | 24 | 0.958 | 0.665 | -0.294 | -0.252 |
| ground_service | 35 | 0.857 | 0.921 | +0.063 | +0.082 |
| airline | 30 | 1.000 | 0.939 | -0.061 | -0.026 |
| airfare | 33 | 0.879 | 0.930 | +0.051 | +0.071 |
| flight | 33 | 0.909 | 0.869 | -0.040 | +0.010 |
| capacity | 21 | 1.000 | 0.954 | -0.046 | -0.015 |
| aircraft | 11 | 0.818 | 0.903 | +0.085 | +0.107 |
| meal | 7 | 0.857 | 0.989 | +0.132 | +0.141 |
| quantity | 1 | 1.000 | 0.511 | -0.489 | -0.374 |
| airport | 19 | 0.947 | 0.973 | +0.026 | +0.034 |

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
