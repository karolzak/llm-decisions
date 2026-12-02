# Calibration gap: ACE, short labels

Source: `configs/reference/ace__b1_decision1__short__calibration.jsonl.gz` · **720** labelled items · **3** options · **full** mode

**Verdict: overconfident; very large gap (ECE 0.233); recalibrate with `temperature` (simplest method statistically tied with the best). Decision bias detected: `dirichlet` re-learns the decision from your labels and raises accuracy from 0.629 to 0.894 out of fold.**

## 1. The gap (raw probabilities)

| Metric | Value | 95% CI (bootstrap) |
|---|---|---|
| Accuracy | 0.629 | [0.592, 0.665] |
| Mean confidence of the decision | 0.862 | [0.851, 0.874] |
| Overconfidence (mean confidence − accuracy) | +0.233 | [+0.199, +0.266] |
| ECE (15 bins) | 0.233 | [0.201, 0.267] |
| ECE of a perfectly calibrated model, same items | 0.028 (95th pct 0.040) | |
| NLL | 1.143 | [1.024, 1.272] |
| Brier | 0.561 | |
| Classwise ECE | 0.205 | |
| Temperature T (fitted on all items) | 2.75 | [2.50, 3.05] |

T > 1 means the model is overconfident (probabilities need softening); T < 1 underconfident. Per-fold T (each fitted on 4/5 of the items): 2.83, 2.74, 2.64, 2.80, 2.74.

## 2. Fixes compared (5-fold cross-fitted)

Every number below is out of fold: each item is scored by a map fitted on the other folds, so it estimates what the fix does on new data from the same distribution.

| Method | ECE | Δ ECE vs raw [95% CI] | NLL | Δ vs raw [95% CI] | Accuracy | Notes |
|---|---|---|---|---|---|---|
| none (raw) | 0.233 | | 1.1430 | | 0.629 |  |
| **temperature** | 0.078 | -0.155 [-0.176, -0.122] | 0.8027 | -0.3404 [-0.4207, -0.2687] | 0.629 | **recommended** |
| top_temp | 0.102 | -0.130 [-0.156, -0.110] | 0.8909 | -0.2521 [-0.3175, -0.1946] | 0.629 |  |
| platt | 0.049 | -0.184 [-0.206, -0.126] | 0.8643 | -0.2787 [-0.3468, -0.2162] | 0.629 |  |
| vector | 0.018 | -0.215 [-0.237, -0.168] | 0.3264 | -0.8166 [-0.9255, -0.7163] | 0.872 | can change the decision; not eligible by default |
| histogram | 0.038 | -0.195 [-0.215, -0.146] | 0.8675 | -0.2756 [-0.3448, -0.2133] | 0.629 |  |
| isotonic | 0.044 | -0.189 [-0.209, -0.132] | 0.8748 | -0.2682 [-0.3373, -0.2032] | 0.629 |  |
| dirichlet | 0.023 | -0.210 [-0.236, -0.168] | 0.2825 | -0.8605 [-0.9745, -0.7531] | 0.894 | lowest loss; can change the decision; not eligible by default |

Selection rule: among methods that keep the model's decision, the simplest one whose NLL is not significantly worse than the best one (paired bootstrap). Recommended: `temperature`, fitted on all items → temperature T=2.751 (>1: softens an overconfident model).

> [!IMPORTANT]
> **Decision bias detected.** `dirichlet` changes 239 of 720 decisions and raises accuracy 0.629 → 0.894 (Δ [+0.226, +0.303]) out of fold. The model's probabilities carry a systematic option bias that your labels can correct (e.g. one option is over-predicted, see §4). That re-learns the decision, which is more than calibration, so it is not recommended by default. Either re-run with `--allow-decision-change` to adopt it, or treat it as a signal to improve the instructions / option descriptions.

## 3. Automate-or-escalate thresholds

### What a literal confidence cut-off buys

Accept the decision when confidence ≥ t. Calibrated column uses `temperature`, cross-fitted. Accuracy in brackets is the 95% Wilson lower bound.

| t | Raw confidence | temperature |
|---|---|---|
| 0.60 | 89.3% automated, acc 66.1% (≥62.4%) | 61.1% automated, acc 77.5% (≥73.4%) |
| 0.70 | 80.3% automated, acc 68.9% (≥65.0%) | 42.8% automated, acc 85.4% (≥81.0%) |
| 0.80 | 71.2% automated, acc 71.9% (≥67.9%) | 23.5% automated, acc 95.3% (≥90.9%) |
| 0.90 | 58.2% automated, acc 77.6% (≥73.3%) | 0.7% automated, acc 100.0% (≥56.6%) |
| 0.95 | 47.5% automated, acc 81.3% (≥76.8%) | 0% automated |

### Threshold for a target accuracy

Cut point chosen empirically on raw confidence so the automated items reach the target. *Point* requires the observed accuracy ≥ target; *assured* requires a one-sided 95% lower bound ≥ target that holds across the up to 20 cut points it searches (Bonferroni-corrected Wilson), so the chosen cut point misses the target on new data at most 5% of the time; the point rule falls short about half the time. Chosen on training folds and scored on the held-out fold (honest estimate), then re-chosen on all items for deployment. An empirically chosen cut point does not need calibration: monotone fixes only relabel it. Deploy thresholds are on the **raw** confidence scale (`apply --raw-threshold`); the value in brackets is the same cut on the recommended calibrator's scale, shown only when that map keeps the accepted set unchanged.

| Target | Rule | Held-out: automated / accuracy (LB) | Deploy: raw threshold | Deploy: in-sample automated / accuracy | Calibrated cut-off ≥ target, held out |
|---|---|---|---|---|---|
| 90% | point | 30.8% / 90.1% (≥85.5%) | 0.9831 | 31.4% / 90.3% | 0.7% automated, acc 100.0% (≥56.6%) |
| 90% | assured | not reachable | not reachable | – |  |
| 95% | point | 20.6% / 93.9% (≥88.8%) | 0.9931 | 19.9% / 95.1% | 0% automated |
| 95% | assured | not reachable | not reachable | – |  |

## 4. Gap by predicted option

Largest |gap| × count first (top 10; full table in `per_class.csv`).

| Predicted option | n | Precision | Mean confidence | Gap | Gap after temperature |
|---|---|---|---|---|---|
| Non-Compliant | 427 | 0.555 | 0.907 | +0.352 | +0.155 |
| Compliant | 271 | 0.716 | 0.811 | +0.095 | -0.125 |
| Not-Applicable | 22 | 1.000 | 0.610 | -0.390 | -0.554 |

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
