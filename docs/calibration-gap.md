# Calibration gap toolkit: check a decision model on your own labels

Decision models such as Microsoft-Decision-1 return a probability for every option. Those
probabilities are only useful for automate-or-escalate rules if they are honest: of the items
where the model says 90%, about 90% should be right. Our benchmarks found that this depends on
the task (see [summary.md](summary.md), *Calibration, but only on some tasks*):

- BANKING77 routing was well calibrated (T = 1.02);
- contract tasks were overconfident (ACE T = 1.65 / 2.75, ContractNLI T = 1.60);
- unseen intent sets looked underconfident (T ≈ 0.7, fitted on the same items it was reported on).

These gaps belong to Decision-1, and they depend on the model version. On the same ACE test set,
Decision-1.1 is well calibrated out of the box (raw ECE 0.026 / 0.025 with short / verbose
labels), and so is the Azure OpenAI Decisions API with short labels (0.026; 0.054 verbose). So
re-check calibration on every model or prompt change, not just once.

So the advice is to check calibration on your own labelled data before you trust the numbers.
`edb.calgap` does that check end to end:

1. **measure** the gap on your labelled sample, with confidence intervals and the noise floor a
   perfectly calibrated model would show on the same number of items;
2. **compare fixes** (temperature scaling, Platt, histogram binning, isotonic, vector and
   Dirichlet scaling) out of fold, so the reported improvement is what you get on new items;
3. **pick an automate-or-escalate threshold** for a target accuracy, with an honest estimate of
   the share of items it will automate;
4. **save and apply** the fix to new predictions, and re-check it on fresh labels later.

It is model-agnostic: the input is one row per labelled item with the model's probabilities and
the gold label. A `collect` command gets those probabilities from Decision-1 (or any configured
decision API) if you do not have them yet.

Validation on the repo's saved Decision-1 outputs:
[results/2026-12-01-calibration-gap](results/2026-12-01-calibration-gap/README.md). An agent
skill that walks a team through the same workflow:
[.github/skills/calibration-gap/SKILL.md](../.github/skills/calibration-gap/SKILL.md).

## Quick start

```powershell
# 1. (optional) get Decision-1's probabilities for your labelled items
uv run python -m edb.calgap collect my_items.jsonl --target decision-1 `
    --options-file my_options.yaml --instructions-file my_instructions.txt `
    --out artifacts/calgap/my_preds.jsonl

# 2. measure the gap, compare fixes, pick thresholds -> report.md, plots, calibrator.json
uv run python -m edb.calgap diagnose artifacts/calgap/my_preds.jsonl --targets 0.9,0.95 `
    --out artifacts/calgap/my_task

# 3. calibrate new predictions and route them on the report's deploy threshold (raw confidence)
uv run python -m edb.calgap apply new_preds.jsonl `
    --calibrator artifacts/calgap/my_task/calibrator.json --raw-threshold 0.93 --out routed.jsonl
```

`diagnose` prints a one-line verdict, for example

> overconfident; very large gap (ECE 0.233); recalibrate with `temperature` (simplest method
> statistically tied with the best)

and writes `report.md` (worked examples: [ACE short](results/2026-12-01-calibration-gap/ace_short/report.md),
[BANKING77](results/2026-12-01-calibration-gap/banking77/report.md)). Gap sizes by ECE:
small ≤ 0.02 < moderate ≤ 0.05 < large ≤ 0.15 < very large.

## How many labels

Draw the sample from the inputs the model will see in production, and label it independently of
the model's answer. From the label-budget experiment on ACE and BANKING77
([results](results/2026-12-01-calibration-gap/README.md#4-how-many-labels-you-need)):

- a **very large** gap (ACE without descriptions, ECE 0.22) is detected in 94% of 25-item
  samples, and temperature fitted on 25 items already removes most of it;
- a **large** gap (ACE with descriptions, ECE 0.11) needs about **200** items to be detected
  reliably (38% at 25 items, 80% at 100, 98% at 200); smaller gaps need more;
- on a **well-calibrated** model (BANKING77) a small sample still shows an apparent gap in
  4–12% of draws, and fitting a fix anyway makes it worse 78–94% of the time.

So aim for **300+ labelled items** (more if accuracy is high: thresholds for 95% accuracy are
set by the few errors), and let the tool decide whether a fix is warranted. The report warns
when the sample is small or has few errors.

## Input format

One row per labelled item, as JSONL, JSON (a list or `{"rows": [...]}`), or CSV, optionally
gzipped. Fields:

| Field | Aliases | Required | Meaning |
|---|---|---|---|
| `gold` | `label`, `y_true`, `target` | yes (except for `apply`) | the correct option |
| `probabilities` | `p`, `probs` | this, or `pred` + `confidence` | `{option: probability}` for every option (full mode) |
| `pred` | `predicted`, `prediction`, `choice` | with `confidence` | the model's decision |
| `confidence` | `conf`, `p_pred` | with `pred` | the probability the model gave its decision |
| `id` | `--id-key` | no | item id (used to join a separate labels file) |
| anything else | | no | kept for `--where key=value` slicing (e.g. segment, dataset) |

```jsonl
{"id": "c-17", "gold": "high", "probabilities": {"low": 0.02, "medium": 0.11, "high": 0.87}}
{"id": "c-18", "gold": "low", "pred": "medium", "confidence": 0.64}
```

CSV: one `p:<option>` column per option (`id,gold,p:low,p:medium,p:high`), or `pred` +
`confidence` columns.

- **Full mode** (every row has a probability for every option, summing to 1 within 0.001):
  all methods apply, including the class-wise checks. With `--labels-file`, rows that cover
  every listed option are renormalised instead of checked.
- **Top-label mode** (only the decision and its probability, rows missing an option or not
  summing to 1, or `--top-label`): the gap and the automate-or-escalate thresholds are still
  measured; fixes are limited to the ones that rescale a single confidence (top-label
  temperature, Platt, histogram, isotonic). Partial rows are never renormalised into a
  distribution they do not describe.
- Probabilities must be numbers in [0, 1]; a row that breaks this, or whose probabilities are
  all 0, is rejected with its id. A stored `pred` is kept as the decision even when another
  option scores higher. With `--labels-file`, an option outside the list is an error.
- Labels kept in another file: `--gold-file labels.jsonl` joins on `id`.
- Several tasks in one file: `--where dataset=atis` (repeatable).
- List-valued probabilities need the option order: `--labels-file options.yaml`.

> [!WARNING]
> Decision-1's API also returns a `confidence` field, but it is the normalised margin
> `(p_max − 1/K) / (1 − 1/K)`, not a probability. Pass its `probabilities` instead.

**No logits needed, if the probabilities are not rounded.** Decision-1 and Decision-1.1 return
a plain softmax over their logits ([probe finding 2](results/2026-10-20-decision1-probes/README.md)),
and that is enough. `log p_k = z_k − logsumexp(z)`. Every option is shifted by the same
constant, and softmax ignores a shared constant. So `softmax(log p / T) = softmax(z / T)`
exactly. What matters is how the probabilities are stored. On ACE with Decision-1 (fit on
calibration, test ECE):

| Stored as | T (short) | Test ECE, short (raw 0.222) | Test ECE, verbose (raw 0.106) |
|---|---|---|---|
| every option, 4+ decimals | 2.75 | 0.039 | 0.065 |
| every option, 3 decimals | 2.89 | 0.035 | 0.066 |
| every option, 2 decimals (~20% become 0) | 4.52 | 0.075 | 0.076 |
| top option only, Platt | – | 0.051 | 0.039 |

Keep every option's probability at 4 or more decimals. If you log only the top option, use
top-label mode: for automate-or-escalate it works as well.

> [!WARNING]
> **The OpenAI / Azure OpenAI Decisions API rounds its probabilities to 0.01**
> ([Azure OpenAI Decisions study](results/2026-12-01-azure-openai-decisions/README.md)).
> Anything below about 0.005 comes back as exactly 0: 93% of the BANKING77 option probabilities
> and 7–31% on ACE. On BANKING77, 5.6% of items give the correct option exactly 0, and those
> items are 74% of the NLL (in that study, which floors at 1e-12; `diagnose` floors every
> probability at 1e-6, as temperature scaling does, so raw and fitted NLL are compared on the
> same terms). Temperature scaling on `log p` cannot rescue an exact zero, so a
> full-distribution fit chases them. Fit on calibration, BANKING77 test ECE is 0.088 raw, 0.075
> after temperature (T = 1.84), but 0.034 after top-label Platt and 0.028 after top-label
> isotonic. For these APIs:
>
> - use `--top-label` (Platt / isotonic on the decision's confidence) for automate-or-escalate
>   thresholds;
> - if you need the full distribution, smooth it first: add a constant below the rounding step,
>   renormalise, and apply the same smoothing in production (adding 0.001 takes BANKING77 test
>   NLL from 2.08 to 1.00);
> - `diagnose` warns when the values sit on a coarse grid or the correct option gets exactly 0.
>
> On ACE the same API is already well calibrated with short labels (ECE 0.026), and fixes
> fitted on the calibration split make the test split worse; there, keep the raw scores.

### Collecting predictions

`collect` sends each row to a decision API and writes the format above, plus `probe_target`,
`fingerprint`, `attempts` and `error` per row. It is resumable: re-running skips rows already
collected with the same request and target, and re-collects rows whose input, options,
instructions or `--target` changed (`--retry-errors` re-tries failed ones). Input rows need
`id`, `state` (or `text` / `input`) and `gold`; options and instructions are either per row
(`options` as a list, or JSON text in CSV; `instructions`) or shared (`--options-file`,
`--instructions` / `--instructions-file`). Extra
fields are copied through for `--where`. `--target` names a file in
[configs/probe_targets](../configs/probe_targets) (`decision-1` by default); it reads the
endpoint from `.env` and authenticates with Entra ID (`az login`), as described in
[setup.md](setup.md).

Use the **same instructions and option descriptions** you will use in production: on ACE the
option descriptions alone moved the fitted temperature from 2.75 to 1.65.

## Reading the report

`diagnose --out DIR` writes `report.md`, `summary.json` (every number in the report),
`calibrator.json`, `per_class.csv` and four plots.

**1. The gap.** Accuracy, mean confidence, overconfidence (mean confidence − accuracy), ECE,
NLL / Brier, and the fitted temperature T, each with a bootstrap 95% interval. In full mode
T > 1 means overconfident (probabilities need softening), T < 1 underconfident. In top-label
mode T rescales the logit of the decision's confidence, so T > 1 pulls confidence toward 0.5
(raising any below 0.5); the direction is then read from the overconfidence interval. The row *ECE of a
perfectly calibrated model, same items* is the noise floor: ECE is positive even for a perfect
model on a finite sample, so an ECE below its 95th percentile is not evidence of a gap.

**2. Fixes compared.** Every method is cross-fitted (5 folds by default): each item is scored
by a map fitted on the other folds. The recommendation is the **simplest method whose log loss
is not significantly worse than the best** (paired bootstrap), among methods that keep the
model's decision. `none` wins when no fix reliably helps. Log loss (NLL in full mode,
top-label log loss otherwise) drives the choice because it is a proper scoring rule; ECE is
shown alongside but depends on the binning.

**Decision bias.** Vector and Dirichlet scaling learn a per-option correction and can change
which option is chosen. They are reported but not recommended by default. When one of them
fits significantly better (lower log loss, paired bootstrap), the report raises *Decision bias
detected*: the model systematically over- or under-predicts some options on your data, and
your labels can correct that. The report gives the accuracy change with its 95% interval and
says the method raises accuracy only when that interval is above zero. On ACE,
fitted on the calibration split, it raised test accuracy from 0.62 to 0.77–0.82 (label names
only) and from 0.74 to 0.82–0.84 (with descriptions). That is re-learning the
decision rather than calibrating it, so treat it as a signal to fix the instructions or option
descriptions first, or opt in with `--allow-decision-change`.

**3. Automate-or-escalate thresholds.** Two tables:

- *What a literal cut-off buys*: accept when confidence ≥ t, for raw and calibrated
  confidence. On an overconfident model, raw `p ≥ 0.9` automates far more than it should (ACE:
  51% of items at 74% accuracy).
- *Threshold for a target accuracy*: the cut point on raw confidence chosen so the automated
  items reach the target, estimated out of fold. **Point** requires the observed accuracy ≥
  target; **assured** requires a 95% lower bound ≥ target that holds over the whole search:
  at most 20 candidate cut points, fixed from the confidences alone, each tested with a
  Bonferroni-corrected one-sided Wilson bound. The point rule falls short on new data about
  half the time by construction; use the assured threshold when the target is a hard
  requirement. An empirically chosen cut point does not need calibration (monotone fixes
  only relabel it), so this is the most robust way to set a threshold. The deploy threshold
  is on **raw** confidence: route with `apply --raw-threshold <cut>`. The calibrated
  equivalent is shown in brackets only when the recommended fix keeps exactly the same items
  above the cut (no fix, `top_temp`, `platt`). Fit, report and `apply` all compare
  confidences rounded to 4 decimals, so ties route the same way everywhere.

**4. Gap by predicted option.** Precision vs mean confidence for each predicted option: shows
which options carry the over- or underconfidence.

**Plots.** `reliability.png` (raw vs recommended fix, with per-bin counts),
`coverage.png` (accuracy of automated items vs share automated, with the chosen thresholds),
`methods.png` (out-of-fold ECE and log loss per method), `per_class.png`.

## Methods

| Method | Fits | Keeps the decision | Needs full probabilities |
|---|---|---|---|
| `none` | nothing | yes | no |
| `temperature` | one T on the logits (softmax(log p / T)) | yes | yes |
| `top_temp` | one T on the decision's confidence vs. the rest | yes | no |
| `platt` | logistic regression on logit(confidence) | yes | no |
| `histogram` | equal-mass bins of confidence → bin accuracy | yes | no |
| `isotonic` | monotone step map of confidence → accuracy | yes | no |
| `vector` | per-option scale and bias on the logits | no | yes |
| `dirichlet` | full K×K linear map on log-probabilities (K ≤ 20) | no | yes |

Fixes that keep the decision only change the confidence; the remaining options are rescaled to
keep their relative odds. Restrict the candidates with `--methods temperature,platt`.

## Deploying a fix

```powershell
# fit the recommended method on all labelled items, with the same input and selection flags
# as the diagnose run (or name the recommended method with --method)
uv run python -m edb.calgap fit preds.jsonl --method auto --target 0.95 --assured `
    --out calibrator.json
# calibrate new predictions; each row gets confidence, raw_confidence and decision
uv run python -m edb.calgap apply new_preds.jsonl --calibrator calibrator.json --out routed.jsonl
```

Pass `fit --method auto` every flag that shaped the diagnosis (`--top-label`, `--where`,
`--gold-file`, `--labels-file`, `--methods`, `--allow-decision-change`). Without them it can
pick a different method (temperature in full mode where a `--top-label` report picked
isotonic) or fit different rows.

`calibrator.json` is a small JSON file (method, parameters, option order, the input mode it
was fitted in and, with `--target`, the threshold on the calibrated scale). `apply` loads new
predictions the same way (same option list; top-label mode if it was fitted that way). It
routes on the stored threshold unless given `--threshold` (calibrated scale) or
`--raw-threshold` (raw confidence, as in the report's deploy table). If the target was not
reachable, `fit` records that and `apply` warns and escalates every item until you pass a
threshold. When the input to `apply` is labelled, it also prints a monitoring check (accuracy,
ECE, log loss before and after, accuracy of automated items).

From Python:

```python
from edb.calgap import DiagnoseConfig, diagnose, load_predictions

data, info = load_predictions("preds.jsonl")
diag = diagnose(data, DiagnoseConfig(targets=(0.9, 0.95)), info)
print(diag.summary["verdict"]["text"])
calibrated = diag.calibrator.transform(load_predictions("new.jsonl", require_gold=False)[0])
```

## Pitfalls

- **Do not report a gap fitted on the same items.** A temperature fitted and scored on the same
  200 items looks like a finding even when it is noise. `diagnose` scores every fix out of fold
  and compares the gap with the noise floor. On MInDS-14 it reproduces the published T = 0.71,
  but the ECE is within the noise floor and no fix beats the raw probabilities out of fold.
- **Distribution shift.** A calibrator and threshold transfer only to inputs like the labelled
  sample. On ACE the test split was harder than the calibration split, and point thresholds
  picked on calibration missed their target by about 5 points on test. Label a fresh sample
  when the input mix, prompt, options or model version changes, and re-run `diagnose`.
- **Near-duplicate items** (same customer, same document) in different folds make the
  out-of-fold numbers optimistic. Deduplicate before labelling, or hold out whole groups.
- **High-accuracy tasks have few errors.** With 97% accuracy on 200 items there are 6 errors;
  every estimate rests on them. Label more items before trusting a 95% threshold.
- **Rounded probabilities.** An API that reports 0.01 steps (the OpenAI / Azure OpenAI
  Decisions API) returns exact zeros that no temperature can rescue. `diagnose` warns about
  it; use `--top-label` (see *No logits needed* above).
- **Changing the decision** (vector / Dirichlet) is a different intervention from calibration;
  check the per-option table and fix the instructions first.
