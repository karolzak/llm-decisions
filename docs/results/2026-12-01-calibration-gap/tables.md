# Generated tables

Written by `scripts/calgap_validate.py`; see `README.md` for the discussion.

## 1. Gap per dataset (calibration split, out-of-fold fixes)

| Dataset | n | K | mode | Acc | ECE [95% CI] | noise p95 | T [95% CI] | Verdict | Recommended | ECE after (OOF) | Loss raw → after (OOF) | Decision bias (OOF acc) | Published acc / ECE / T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ace_short | 720 | 3 | full | 0.629 | 0.233 [0.201, 0.267] | 0.040 | 2.75 [2.50, 3.05] | overconfident, very large | `temperature` | 0.078 | nll 1.143 → 0.803 | dirichlet (0.894) | 0.619 / 0.222 / 2.75 |
| ace_verbose | 720 | 3 | full | 0.792 | 0.098 [0.082, 0.133] | 0.041 | 1.65 [1.48, 1.85] | overconfident, large | `temperature` | 0.106 | nll 0.632 → 0.569 | dirichlet (0.924) | 0.741 / 0.106 / 1.65 |
| banking77 | 2000 | 77 | top-label | 0.847 | 0.019 [0.015, 0.037] | 0.025 | 1.10 [1.00, 1.20] | no significant direction, small (noise) | `none` | 0.019 | logloss_top 0.303 → 0.303 | – | 0.870 / 0.015 / 1.02 |
| minds14 | 210 | 14 | full | 0.971 | 0.037 [0.029, 0.061] | 0.044 | 0.71 [0.48, 0.87] | underconfident, moderate (noise) | `none` | 0.037 | nll 0.110 → 0.110 | – | 0.971 / 0.036 / 0.71 |
| atis | 238 | 14 | full | 0.929 | 0.070 [0.048, 0.097] | 0.055 | 0.75 [0.60, 0.85] | underconfident, large | `none` | 0.070 | nll 0.191 → 0.191 | vector (0.966) | 0.929 / 0.064 / 0.74 |
| contractnli | 201 | 3 | full | 0.776 | 0.112 [0.074, 0.173] | 0.071 | 1.60 [1.32, 1.96] | overconfident, large | `temperature` | 0.061 | nll 0.666 → 0.597 | – | 0.776 / 0.104 / 1.60 |

## 2. Transfer: fitted on calibration, scored on test

CV = 5-fold out-of-fold estimate on the calibration split; test = fitted on the whole calibration split, scored on the untouched test split.

| Dataset | Method | Role | Fitted | Acc CV → test | ECE CV → test | Loss CV → test |
|---|---|---|---|---|---|---|
| ace_short | `none` |  | no recalibration (baseline) | 0.629 → 0.619 | 0.233 → 0.222 | nll 1.143 → 1.154 |
| ace_short | `temperature` | recommended | temperature T=2.751 (>1: softens an overconfident model) | 0.629 → 0.619 | 0.078 → 0.039 | nll 0.803 → 0.836 |
| ace_short | `top_temp` |  | top-label temperature T=3.336 (>1: pulls confidence toward 0.5) | 0.629 → 0.619 | 0.102 → 0.055 | nll 0.891 → 0.898 |
| ace_short | `platt` |  | Platt a=0.537, b=-0.877 | 0.629 → 0.619 | 0.049 → 0.051 | nll 0.864 → 0.896 |
| ace_short | `vector` |  | vector scaling (L2 lambda=0.0001) | 0.872 → 0.769 | 0.018 → 0.058 | nll 0.326 → 0.570 |
| ace_short | `histogram` |  | histogram binning, 14 equal-mass bins | 0.629 → 0.619 | 0.038 → 0.044 | nll 0.867 → 0.899 |
| ace_short | `isotonic` |  | isotonic regression, 32 knots | 0.629 → 0.619 | 0.044 → 0.058 | nll 0.875 → 0.926 |
| ace_short | `dirichlet` | decision bias | dirichlet scaling (L2 lambda=0.0001) | 0.894 → 0.815 | 0.023 → 0.046 | nll 0.282 → 0.504 |
| ace_verbose | `none` |  | no recalibration (baseline) | 0.792 → 0.741 | 0.098 → 0.106 | nll 0.632 → 0.727 |
| ace_verbose | `temperature` | recommended | temperature T=1.647 (>1: softens an overconfident model) | 0.792 → 0.741 | 0.106 → 0.065 | nll 0.569 → 0.644 |
| ace_verbose | `top_temp` |  | top-label temperature T=1.881 (>1: pulls confidence toward 0.5) | 0.792 → 0.741 | 0.089 → 0.052 | nll 0.572 → 0.636 |
| ace_verbose | `platt` |  | Platt a=0.425, b=+0.345 | 0.792 → 0.741 | 0.075 → 0.039 | nll 0.568 → 0.635 |
| ace_verbose | `vector` |  | vector scaling (L2 lambda=0.001) | 0.911 → 0.824 | 0.021 → 0.032 | nll 0.245 → 0.433 |
| ace_verbose | `histogram` |  | histogram binning, 14 equal-mass bins | 0.792 → 0.741 | 0.022 → 0.074 | nll 0.550 → 0.645 |
| ace_verbose | `isotonic` |  | isotonic regression, 24 knots | 0.792 → 0.741 | 0.022 → 0.057 | nll 0.545 → 0.696 |
| ace_verbose | `dirichlet` | decision bias | dirichlet scaling (L2 lambda=0.0001) | 0.924 → 0.837 | 0.010 → 0.043 | nll 0.225 → 0.418 |
| banking77 | `none` | recommended | no recalibration (baseline) | 0.847 → 0.870 | 0.019 → 0.015 | logloss_top 0.303 → 0.277 |
| banking77 | `top_temp` |  | top-label temperature T=1.102 (>1: pulls confidence toward 0.5) | 0.847 → 0.870 | 0.017 → 0.019 | logloss_top 0.302 → 0.277 |
| banking77 | `platt` |  | Platt a=0.932, b=-0.068 | 0.847 → 0.870 | 0.016 → 0.019 | logloss_top 0.302 → 0.278 |
| banking77 | `histogram` |  | histogram binning, 15 equal-mass bins | 0.847 → 0.870 | 0.013 → 0.019 | logloss_top 0.316 → 0.282 |
| banking77 | `isotonic` |  | isotonic regression, 50 knots | 0.847 → 0.870 | 0.011 → 0.020 | logloss_top 0.310 → 0.278 |

## 3. Automate-or-escalate thresholds: calibration → test

Empirical cut point picked on the calibration split for the target accuracy (*point*: observed accuracy ≥ target; *assured*: a one-sided 95% Wilson lower bound ≥ target, Bonferroni-corrected over at most 20 cut points fixed from the confidences alone), then applied to test; compared with reading the confidence literally (accept when p ≥ target) before and after the recommended fix.

| Dataset | Target | Rule | Raw cut | Promised (CV): automated / acc | Test: automated / acc (95% LB) | Literal p ≥ target, raw: automated / acc | Literal, calibrated |
|---|---|---|---|---|---|---|---|
| ace_short | 90% | point | 0.9831 | 30.8% / 90.1% | 21.0% / 85.3% (80.1%) | 50.5% / 73.7% | `temperature`: 0.2% / 100.0% |
| ace_short | 90% | assured | not reachable | 0.0% / – | 0.0% / – (–) | 50.5% / 73.7% | `temperature`: 0.2% / 100.0% |
| ace_short | 95% | point | 0.9931 | 20.6% / 93.9% | 11.6% / 86.7% (79.8%) | 38.2% / 77.4% | `temperature`: 0.0% / – |
| ace_short | 95% | assured | not reachable | 0.0% / – | 0.0% / – (–) | 38.2% / 77.4% | `temperature`: 0.0% / – |
| ace_verbose | 90% | point | 0.9459 | 42.4% / 89.8% | 36.2% / 85.4% (81.6%) | 47.1% / 82.4% | `temperature`: 23.4% / 91.4% |
| ace_verbose | 90% | assured | 0.9930 | 22.6% / 98.8% | 12.2% / 96.3% (91.6%) | 47.1% / 82.4% | `temperature`: 23.4% / 91.4% |
| ace_verbose | 95% | point | 0.9838 | 30.4% / 95.0% | 20.4% / 93.8% (89.8%) | 35.5% / 85.6% | `temperature`: 11.3% / 97.6% |
| ace_verbose | 95% | assured | not reachable | 0.0% / – | 0.0% / – (–) | 35.5% / 85.6% | `temperature`: 11.3% / 97.6% |
| banking77 | 90% | point | 0.5589 | 89.0% / 90.0% | 90.9% / 90.7% (89.6%) | 65.2% / 97.3% | `none`: 65.2% / 97.3% |
| banking77 | 90% | assured | 0.7119 | 78.7% / 93.7% | 81.2% / 93.7% (92.7%) | 65.2% / 97.3% | `none`: 65.2% / 97.3% |
| banking77 | 95% | point | 0.8219 | 72.6% / 95.0% | 72.9% / 96.0% (95.1%) | 55.2% / 98.2% | `none`: 55.2% / 98.2% |
| banking77 | 95% | assured | 0.9302 | 55.4% / 97.4% | 59.7% / 97.6% (96.8%) | 55.2% / 98.2% | `none`: 55.2% / 98.2% |

## 4. Label budget

Random subsets of the calibration split; temperature (top-label temperature for BANKING77's compact outputs) fitted on the subset, scored on the full test split. 'Detected' = share of subsets whose raw ECE exceeds the noise floor.

| Dataset | n | reps | Detected | T p10 / median / p90 | Test ECE raw | Test ECE after: p10 / median / p90 | Worse than raw |
|---|---|---|---|---|---|---|---|
| ace_short | 25 | 50 | 94% | 1.97 / 2.63 / 3.59 | 0.222 | 0.037 / 0.053 / 0.103 | 0% |
| ace_short | 50 | 50 | 98% | 2.29 / 2.87 / 3.87 | 0.222 | 0.038 / 0.050 / 0.084 | 0% |
| ace_short | 100 | 50 | 100% | 2.30 / 2.73 / 3.18 | 0.222 | 0.038 / 0.041 / 0.056 | 0% |
| ace_short | 200 | 50 | 100% | 2.46 / 2.71 / 3.10 | 0.222 | 0.037 / 0.040 / 0.050 | 0% |
| ace_short | 400 | 50 | 100% | 2.58 / 2.75 / 2.90 | 0.222 | 0.036 / 0.039 / 0.042 | 0% |
| ace_short | 720 | 1 | 100% | 2.75 / 2.75 / 2.75 | 0.222 | 0.039 / 0.039 / 0.039 | 0% |
| ace_verbose | 25 | 50 | 38% | 0.54 / 1.69 / 2.26 | 0.106 | 0.064 / 0.075 / 0.172 | 22% |
| ace_verbose | 50 | 50 | 60% | 1.30 / 1.68 / 2.00 | 0.106 | 0.063 / 0.067 / 0.080 | 2% |
| ace_verbose | 100 | 50 | 80% | 1.30 / 1.59 / 1.85 | 0.106 | 0.062 / 0.065 / 0.078 | 0% |
| ace_verbose | 200 | 50 | 98% | 1.44 / 1.65 / 1.85 | 0.106 | 0.061 / 0.065 / 0.068 | 0% |
| ace_verbose | 400 | 50 | 100% | 1.53 / 1.66 / 1.76 | 0.106 | 0.063 / 0.064 / 0.067 | 0% |
| ace_verbose | 720 | 1 | 100% | 1.65 / 1.65 / 1.65 | 0.106 | 0.065 / 0.065 / 0.065 | 0% |
| banking77 | 25 | 50 | 6% | 0.32 / 0.96 / 1.39 | 0.015 | 0.017 / 0.034 / 0.082 | 92% |
| banking77 | 50 | 50 | 4% | 0.64 / 0.97 / 1.33 | 0.015 | 0.017 / 0.028 / 0.054 | 94% |
| banking77 | 100 | 50 | 10% | 0.87 / 1.10 / 1.33 | 0.015 | 0.016 / 0.023 / 0.040 | 90% |
| banking77 | 200 | 50 | 8% | 0.97 / 1.11 / 1.30 | 0.015 | 0.014 / 0.021 / 0.032 | 84% |
| banking77 | 400 | 50 | 12% | 1.01 / 1.11 / 1.27 | 0.015 | 0.014 / 0.019 / 0.030 | 78% |
| banking77 | 2000 | 1 | 0% | 1.10 / 1.10 / 1.10 | 0.015 | 0.019 / 0.019 / 0.019 | 100% |

Run time 1.2 min.
