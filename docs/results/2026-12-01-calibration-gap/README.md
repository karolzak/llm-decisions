# Calibration gap toolkit: validation on Decision-1 outputs (2026-12-01)

**Question.** The [summary](../../summary.md) found that Decision-1's probabilities are honest on
some tasks and not others, and advised teams to recalibrate on their own labelled data. We
built a reusable toolkit for that ([`edb.calgap`](../../../src/edb/calgap), guide:
[docs/calibration-gap.md](../../calibration-gap.md), agent skill:
[.github/skills/calibration-gap](../../../.github/skills/calibration-gap/SKILL.md)). Here we
check, on the repo's saved Decision-1 outputs, whether it:

1. finds the published gaps using only what a team would have (one labelled sample);
2. keeps its out-of-fold promises (fix, threshold) on an untouched test split;
3. says how many labels a team needs.

**Answer.** Yes to 1 and 2 for calibration, with one caveat for thresholds; about 200 labels
for a large gap like ACE verbose (ECE ≈ 0.1), fewer for a very large one.

- It reproduces the published numbers exactly, each on the split it was published on: the
  fitted T on the calibration split (ACE 2.75 / 1.65, §1) and the raw ECE on the test split
  (ACE 0.222 / 0.106, BANKING77 0.015, §2). The recommended fix transfers: ACE test
  ECE 0.222 → 0.039 (short labels) and 0.106 → 0.065 (with descriptions). On BANKING77 it
  says no fix is needed, and every fix is indeed slightly worse on test.
- It refines two published claims. The unseen intent sets' "underconfident, T ≈ 0.7" was
  fitted in sample: MInDS-14's gap is within the noise floor for 210 items, and on ATIS no
  fix reliably beats the raw probabilities out of fold at n = 238.
- It finds something the summary did not: on ACE, a per-option correction learned from the
  calibration labels raises *test accuracy* by 8–20 points. That is option bias, not
  calibration, so it is flagged rather than applied.
- Thresholds chosen for a target accuracy held on BANKING77 but missed by 1–8 points on
  ACE, whose test split is harder than its calibration split. The *assured* rule (95% lower
  bound ≥ target, corrected for the search) met its target on test wherever it set a
  threshold, and reported the rest as not reachable on 720 items.
- A very large gap (ACE short, ECE 0.22) shows up with 25 labels; a large one (ACE verbose,
  ECE 0.10) needs about 200. On a well-calibrated model, fitting a fix on a small sample makes
  it worse.
- These gaps are Decision-1's. Decision-1.1 and the Azure OpenAI Decisions API are well
  calibrated on ACE out of the box (see *Limits*), so the check has to be repeated whenever
  the model changes.

![Gap per dataset](overview.png)

## Setup

| Case | Data (saved Decision-1 outputs) | Labelled sample used | Held-out check |
|---|---|---|---|
| ACE short / verbose | `configs/reference/ace__b1_decision1__{short,verbose}__*.jsonl.gz` | calibration split, 720 items | test split, 1100 items |
| BANKING77 | `configs/reference/banking77__b1_decision1__short__*.jsonl.gz` (top-label only) | calibration split, 2000 items | test split, 3080 items |
| MInDS-14, ATIS, ContractNLI | `docs/results/2026-10-23-unseen/decision1.jsonl` + `items.jsonl` | all items (210 / 238 / 201) | none (out-of-fold only) |

Each case runs `diagnose` with defaults (5-fold cross-fitting, 1000 bootstrap resamples,
15-bin ECE, targets 90% and 95%), exactly as a team would. The test split is used only to
check the promises. BANKING77's saved outputs keep only the top option's probability, so it
runs in top-label mode (top-label temperature instead of full temperature).

Reproduce (1.5 min, CPU): `uv run python scripts/calgap_validate.py`. All numbers below are in
[tables.md](tables.md) and the CSVs.

## 1. The gap per dataset, and the published numbers

Every column except the last is measured on the labelled sample, as a team would: the
calibration split for ACE and BANKING77, all items for the unseen sets. Gap sizes by ECE:
small ≤ 0.02 < moderate ≤ 0.05 < large ≤ 0.15 < very large.

| Dataset | n | Accuracy | ECE [95% CI] | Noise floor (p95) | T [95% CI] | Verdict → fix | ECE after (out of fold) | Published acc / ECE / T |
|---|---|---|---|---|---|---|---|---|
| ACE short | 720 | 0.629 | 0.233 [0.201, 0.267] | 0.040 | 2.75 [2.50, 3.05] | overconfident, very large → `temperature` | 0.078 | 0.619 / 0.222 / 2.75 |
| ACE verbose | 720 | 0.792 | 0.098 [0.082, 0.133] | 0.041 | 1.65 [1.48, 1.85] | overconfident, large → `temperature` | 0.106 | 0.741 / 0.106 / 1.65 |
| BANKING77 | 2000 | 0.847 | 0.019 [0.015, 0.037] | 0.025 | 1.10 [1.00, 1.20] | within noise → `none` | – | 0.870 / 0.015 / 1.02 |
| MInDS-14 | 210 | 0.971 | 0.037 [0.029, 0.061] | 0.044 | 0.71 [0.48, 0.87] | underconfident, within noise → `none` | – | 0.971 / 0.036 / 0.71 |
| ATIS | 238 | 0.929 | 0.070 [0.048, 0.097] | 0.055 | 0.75 [0.60, 0.85] | underconfident, beyond noise → no reliable fix | – | 0.929 / 0.064 / 0.74 |
| ContractNLI | 201 | 0.776 | 0.112 [0.074, 0.173] | 0.071 | 1.60 [1.32, 1.96] | overconfident, large → `temperature` | 0.061 | 0.776 / 0.104 / 1.60 |

Published numbers: ACE and BANKING77 from
[2026-10-21-replication](../2026-10-21-replication/README.md) (accuracy and ECE on the test
split, T fitted on the calibration split); unseen sets from
[2026-10-23-unseen](../2026-10-23-unseen/README.md) (all in sample, 10-bin ECE). BANKING77's T
is the top-label temperature here (its interval includes 1), the full temperature there.

- **Same T on the same data.** ACE short 2.75 and ACE verbose 1.65 (calibration split),
  ContractNLI 1.60 and MInDS-14 0.71 (all items) match to two decimals; ATIS is 0.75 vs 0.74.
- **Same ECE on the same data.** ACE and BANKING77 accuracy and ECE above are on the
  calibration split, so they differ from the published test values (e.g. 0.233 vs 0.222) by
  design; on the test split, §2's raw ECE (0.222 / 0.106 / 0.015) matches exactly. The unseen
  sets match exactly with 10 bins (0.036 / 0.064 / 0.104); the 15 bins used here give
  0.037 / 0.070 / 0.112.
- **The noise floor matters.** ECE is positive even for a perfectly calibrated model on a
  finite sample: 0.025 for BANKING77's 2000 items, 0.044–0.071 for the 200-item unseen sets.
  BANKING77 (0.019) and MInDS-14 (0.037) are below it. The published BANKING77 "well
  calibrated" holds; the published MInDS-14 "underconfident" does not survive this check
  even though its T interval excludes 1, because no fix improves on raw probabilities out of
  fold.
- **ATIS** is the one case where the gap is beyond noise (0.070 vs 0.055) but no
  decision-preserving fix is reliably better (temperature lowers ECE to 0.048, but its NLL
  change is −0.013 [−0.026, +0.004]). The toolkit says so and advises more labels rather
  than recommending `none` as if the model were fine.
- **ACE verbose: temperature lowers NLL but not ECE out of fold** (0.098 → 0.106). The
  per-option table in its [report](ace_verbose/report.md#4-gap-by-predicted-option) shows
  why: *Non-Compliant* is overconfident (+0.25) and *Not-Applicable* underconfident (−0.25).
  One temperature cannot fix gaps of opposite sign: after it they are +0.18 and −0.37. On
  test it still helps (0.106 → 0.065).

Per-dataset reports with reliability, coverage and per-option plots:
[ACE short](ace_short/report.md), [ACE verbose](ace_verbose/report.md),
[BANKING77](banking77/report.md), [MInDS-14](minds14/report.md), [ATIS](atis/report.md),
[ContractNLI](contractnli/report.md).

## 2. Do the fixes transfer to the test split?

Each method fitted on the whole calibration split, scored on the test split
([transfer.csv](transfer.csv)):

| Dataset | Method | Test accuracy | Test ECE | Test log loss |
|---|---|---|---|---|
| ACE short | raw | 0.619 | 0.222 | NLL 1.154 |
| | **temperature** (recommended, T = 2.751) | 0.619 | **0.039** | **0.836** |
| | platt / histogram / isotonic | 0.619 | 0.051 / 0.044 / 0.058 | 0.896 / 0.899 / 0.926 |
| | vector / dirichlet (change decisions) | **0.769 / 0.815** | 0.058 / 0.046 | 0.570 / 0.504 |
| ACE verbose | raw | 0.741 | 0.106 | NLL 0.727 |
| | **temperature** (recommended, T = 1.647) | 0.741 | 0.065 | 0.644 |
| | top_temp / platt / isotonic | 0.741 | 0.052 / **0.039** / 0.057 | 0.636 / 0.635 / 0.696 |
| | vector / dirichlet (change decisions) | **0.824 / 0.837** | 0.032 / 0.043 | 0.433 / 0.418 |
| BANKING77 | **raw** (recommended) | 0.870 | **0.015** | top-label 0.277 |
| | top_temp / platt / histogram / isotonic | 0.870 | 0.019 / 0.019 / 0.019 / 0.020 | 0.277–0.282 |

- The recommended fix cuts test ECE by 82% on ACE short and 39% on ACE verbose. On
  BANKING77 every fix is slightly worse than raw, confirming `none`.
- On ACE short, temperature has the lowest log loss both out of fold and on test. On ACE
  verbose, Platt is better on test ECE (0.039 vs 0.065) and was tied on NLL out of fold
  (0.568 vs 0.569). The toolkit picks the simplest fix that is not reliably worse than the
  best, so it keeps the one-parameter temperature; switching to Platt is a defensible manual
  choice there.

### Decision bias: a bigger finding than calibration on ACE

Vector and Dirichlet scaling learn a per-option bias and can change the chosen option.
Out of fold on the calibration split they raised ACE accuracy from 0.63 to 0.89 (short) and
0.79 to 0.92 (verbose). Fitted on the calibration split and applied to test, the gain shrinks
but stays large: **+15 to +20 points** (short) and **+8 to +10** (verbose). On ATIS, vector
scaling raises out-of-fold accuracy from 0.929 to 0.966 (Δ [+0.013, +0.067]).

The per-option tables show the cause: on ACE, Decision-1 over-predicts *Non-Compliant*
(precision 0.67 at 0.92 mean confidence, with descriptions). Labelled data can learn that
correction, but it changes decisions, which is more than calibration. The toolkit therefore
reports it as *decision bias detected* and keeps it out of the default recommendation
(`--allow-decision-change` opts in). For a team, the better first step is to fix the
instructions or option descriptions and re-check.

## 3. Automate-or-escalate thresholds

Cut point on raw confidence chosen on the calibration split for the target accuracy, then
applied to test ([thresholds.csv](thresholds.csv)). *Point*: observed accuracy ≥ target.
*Assured*: a one-sided 95% Wilson lower bound ≥ target, Bonferroni-corrected over the at most
20 cut points it searches (fixed from the confidences alone), so the search itself cannot
overstate it.

| Dataset | Target | Rule | Promised (out of fold): automated / accuracy | Test: automated / accuracy |
|---|---|---|---|---|
| ACE short | 90% | point | 30.8% / 90.1% | 21.0% / 85.3% |
| | | assured | not reachable | 0% (escalate all) |
| | 95% | point | 20.6% / 93.9% | 11.6% / 86.7% |
| | | assured | not reachable | 0% (escalate all) |
| ACE verbose | 90% | point | 42.4% / 89.8% | 36.2% / 85.4% |
| | | assured | 22.6% / 98.8% | 12.2% / **96.3%** |
| | 95% | point | 30.4% / 95.0% | 20.4% / 93.8% |
| | | assured | not reachable | 0% (escalate all) |
| BANKING77 | 90% | point | 89.0% / 90.0% | 90.9% / **90.7%** |
| | | assured | 78.7% / 93.7% | 81.2% / **93.7%** |
| | 95% | point | 72.6% / 95.0% | 72.9% / **96.0%** |
| | | assured | 55.4% / 97.4% | 59.7% / **97.6%** |

- **BANKING77 holds**: both rules meet the target on test, with the automated share as
  promised.
- **ACE misses by 1–8 points with the point rule.** Its test split is harder (ACE verbose
  accuracy 0.79 on calibration vs 0.74 on test), so any threshold learned on calibration is
  optimistic. The assured rule meets the target on test wherever it sets a threshold (ACE
  verbose 90%), and says *not reachable* for the other three ACE cases rather than promise
  an accuracy the 720 calibration items cannot support. An earlier, uncorrected version of
  the rule (a plain Wilson bound at the chosen cut) set thresholds there and still missed on
  ACE short (86.7% and 93.6% on test). Neither rule protects against a shift this large: the
  guide tells teams to label production-like items and re-check when inputs change.
- **Reading the raw confidence literally is the worst option on an overconfident model.**
  Accepting ACE short decisions with p ≥ 0.9 automates 50.5% of test items at 73.7% accuracy.
  On BANKING77 the same rule is merely conservative (65.2% at 97.3%, vs 90.9% at 90.7% for
  the empirical 90% threshold).

## 4. How many labels you need

Random subsets of the calibration split (50 per size); temperature (top-label for BANKING77)
fitted on the subset and scored on the full test split. *Detected* = the subset's ECE exceeds
its noise floor ([label_budget.csv](label_budget.csv)).

![Label budget](label_budget.png)

| Labels | ACE short: detected / test ECE (raw 0.222) | ACE verbose: detected / test ECE (raw 0.106) / worse than raw | BANKING77: false alarm / worse than raw (raw 0.015) |
|---|---|---|---|
| 25 | 94% / 0.053 | 38% / 0.075 / 22% | 6% / 92% |
| 50 | 98% / 0.050 | 60% / 0.067 / 2% | 4% / 94% |
| 100 | 100% / 0.041 | 80% / 0.065 / 0% | 10% / 90% |
| 200 | 100% / 0.040 | 98% / 0.065 / 0% | 8% / 84% |
| 400 | 100% / 0.039 | 100% / 0.064 / 0% | 12% / 78% |

- A **very large** gap (ACE short) is found with 25 labels, and a temperature fitted on them
  already removes most of it.
- A **large** gap (ACE verbose, ECE ≈ 0.1) needs about **200** labels to be detected reliably;
  below 50, a fitted temperature is sometimes worse than none.
- On a **well-calibrated** model, fitting a fix makes test ECE worse in most draws at every
  size; even the fit on all 2000 items is slightly worse than raw (0.019 vs 0.015). This is
  why the toolkit checks the noise floor and the out-of-fold comparison before recommending
  anything.

## Limits

- Six datasets, one model. Decision-1 outputs only; the toolkit itself is model-agnostic.
- The gaps are specific to the model version. On the same ACE test set, Decision-1.1 has raw
  ECE 0.026 / 0.025 (short / verbose; [Decision-1.1 study](../2026-12-01-decision-1.1/README.md))
  and the Azure OpenAI Decisions API 0.026 / 0.054
  ([Azure OpenAI Decisions study](../2026-12-01-azure-openai-decisions/README.md)), against
  Decision-1's 0.222 / 0.106. The Azure API also rounds probabilities to 0.01, which
  `diagnose` now flags (see the guide's *No logits needed*).
- The unseen sets have no separate test split, so their verdicts rest on cross-fitting alone.
- Items are assumed independent. ACE rows carry no grouping key (e.g. contract), so we could
  not check how much near-duplicate items inflate the out-of-fold numbers.
- Thresholds assume the deployment inputs look like the labelled sample; section 3 shows what
  happens when they do not.

## Files

- [tables.md](tables.md): every generated table; [gap.csv](gap.csv),
  [transfer.csv](transfer.csv), [thresholds.csv](thresholds.csv),
  [label_budget.csv](label_budget.csv), [run.json](run.json) (settings, timing).
- [overview.png](overview.png), [label_budget.png](label_budget.png).
- One folder per dataset: `report.md`, `summary.json`, `calibrator.json`, `per_class.csv`,
  `reliability.png`, `coverage.png`, `methods.png`, `per_class.png`.
