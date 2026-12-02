---
name: calibration-gap
description: Measure and close the calibration gap of a decision model (e.g. Microsoft-Decision-1, or any classifier that returns option probabilities) on a team's own labelled data, and pick an automate-or-escalate threshold. Use when someone asks whether they can trust a decision model's confidence/probabilities, wants to recalibrate it, or wants a confidence threshold for routing items to humans.
---

# Calibration gap on your own data

Decision models return a probability per option. Whether those probabilities are honest depends
on the task and the model version: in this repo Decision-1 was well calibrated on BANKING77 but
overconfident on contract tasks (ACE, ContractNLI), while Decision-1.1 and the Azure OpenAI
Decisions API were well calibrated on ACE. This skill runs the `edb.calgap` toolkit to check a
team's own task, choose a fix, and set a threshold. Full guide: `docs/calibration-gap.md`.
Validation on the repo's data: `docs/results/2026-12-01-calibration-gap/README.md`.

Run everything from the repo root with `uv run python -m edb.calgap ...` (or
`.venv\Scripts\python.exe -m edb.calgap ...` on Windows if `uv` is unavailable).

## 1. Clarify the decision policy first

Ask (or infer from context, stating the assumption):

- **What will the probabilities drive?** Usually: automate when confident, escalate otherwise.
  Get the **target accuracy** for automated items (e.g. 0.95) and whether it is a hard
  requirement (→ use the *assured* threshold) or a goal (→ *point* threshold).
- **Which model, prompt and options** will run in production. Calibration is specific to the
  instructions and option descriptions: on ACE, adding option descriptions moved the fitted
  temperature from 2.75 to 1.65. The labelled sample must use the production prompt.
- **What labelled data exists.** Needs a gold label per item, drawn from production-like inputs
  and labelled without looking at the model's answer. Aim for 300+ items; fewer than ~200
  reliably detects only very large gaps (ECE ≈ 0.2). If items cluster (same customer /
  document), note it: CV will be optimistic.

## 2. Get predictions in the input format

One row per labelled item (JSONL / JSON / CSV, optionally .gz):

```jsonl
{"id": "x1", "gold": "high", "probabilities": {"low": 0.02, "medium": 0.11, "high": 0.87}}
```

or `pred` + `confidence` when only the decision's probability is known (top-label mode).
Labels in another file: `--gold-file labels.jsonl` (joined on `id`). Several tasks in one file:
`--where dataset=X`.

- **Never use Decision-1's `confidence` field as a probability.** It is the normalised margin
  `(p_max − 1/K)/(1 − 1/K)`. Use its `probabilities`.
- **Rounded probabilities** (the OpenAI / Azure OpenAI Decisions API reports 0.01 steps):
  exact zeros that no temperature can rescue. `diagnose` warns "probabilities look rounded";
  then re-run it with `--top-label` and use that report (on Azure BANKING77 it picks isotonic,
  out-of-fold ECE 0.088 → 0.016, where the full-mode run would pick temperature). Decision-1 /
  1.1 return unrounded probabilities; keep 4+ decimals when storing them.
- If the team has no predictions yet, collect them (needs `.env` with the endpoint and
  `az login`; see `docs/setup.md`):

  ```powershell
  uv run python -m edb.calgap collect items.jsonl --target decision-1 `
      --options-file options.yaml --instructions-file instructions.txt `
      --out artifacts/calgap/preds.jsonl
  ```

  `items.jsonl` rows: `id`, `state` (or `text`), `gold`, optional per-row `options` (a JSON
  list; in CSV, JSON text) / `instructions`; other fields are copied through. Re-running
  resumes, and re-collects rows whose request or `--target` changed (each record stores a
  `fingerprint` and the `probe_target`); add `--retry-errors` to redo failures. Check the
  printed `errors` count is 0.

## 3. Diagnose

```powershell
uv run python -m edb.calgap diagnose artifacts/calgap/preds.jsonl --targets 0.9,0.95 `
    --out artifacts/calgap/<task> --title "<task name>"
```

Read `artifacts/calgap/<task>/report.md` and relay, in plain language:

1. **Verdict line** (direction, size, action). Size is by ECE: small ≤ 0.02 < moderate ≤ 0.05
   < large ≤ 0.15 < very large. Interpret it:
   - *within finite-sample noise* + no recalibration → probabilities are fine for this sample
     size; do not fit a fix (on a well-calibrated model, fitting one anyway made test ECE
     worse in most small-sample draws).
   - *recalibrate with X* → the gap is real and X removes it out of fold.
   - *no fix reliably beats the raw probabilities … label more items* → the gap is beyond
     noise but too small to fix at this n. Keep raw scores, set thresholds empirically.
2. **§1**: overconfidence and T with intervals. In full mode, T > 1 overconfident: reading
   `p ≥ 0.9` literally automates too much. T < 1 underconfident: literal thresholds are
   conservative (automate less than they could). In top-label mode T rescales the logit of
   the decision's confidence (T > 1 pulls it toward 0.5), so take the direction from the
   overconfidence interval, as the verdict does.
3. **Decision bias callout** (if present): vector/Dirichlet scaling changes decisions and fits
   the labels significantly better (lower log loss), meaning the model systematically favours
   some options on this data. Say it raises accuracy only if the report calls the accuracy
   gain significant; otherwise quote the accuracy change and its interval. Point to §4 (gap by
   predicted option) and suggest fixing the instructions / option descriptions before opting
   in with `--allow-decision-change`. Do not opt in silently.
4. **§3 thresholds**: report the held-out automated share and accuracy for the target, for
   both *point* and *assured* rules, and the deploy threshold. The deploy threshold is on the
   **raw** confidence (route with `apply --raw-threshold`); the assured rule corrects its
   95% bound for the cut points it searched. Emphasise the empirical threshold over reading
   calibrated probabilities literally.
5. **Warnings** block (rounded probabilities, small n, few errors, partial probabilities,
   unmatched labels).

Show `reliability.png` and `coverage.png` from the output folder.

## 4. Fit and apply (only if the verdict recommends a fix or the user wants a threshold)

Fit with the **same input and selection flags** as the `diagnose` run you are acting on
(`--top-label`, `--where`, `--gold-file`, `--labels-file`, `--methods`,
`--allow-decision-change`), or name the recommended method with `--method`; otherwise `auto`
can choose a different method (e.g. temperature in full mode after a `--top-label` report picked
isotonic) or fit different rows.

```powershell
uv run python -m edb.calgap fit artifacts/calgap/preds.jsonl --method auto --target 0.95 `
    --assured <same flags as diagnose> --out artifacts/calgap/<task>/calibrator.json
uv run python -m edb.calgap apply new_preds.jsonl `
    --calibrator artifacts/calgap/<task>/calibrator.json --out routed.jsonl
```

`apply` restores the fitting input (option list, and top-label mode after `--top-label`) and
adds `confidence` (calibrated), `raw_confidence` and `decision` (automate / escalate) to each
row. Thresholds: `fit --target` stores one on the calibrated scale, which `apply` uses by
default; `--threshold` overrides it on the calibrated scale, `--raw-threshold` on raw
confidence (the report's deploy threshold). If the target was not reachable, `apply` warns
and escalates every item until a threshold is given. On labelled input it prints a monitoring
check: use it on a fresh labelled sample to confirm the fix still holds.

## 5. Hand over

Summarise for the team: verdict, the gap numbers with intervals, the recommended fix and what
it changes, the threshold with expected automated share and accuracy, and these caveats:

- results hold only for inputs like the labelled sample; re-check after any change to the
  prompt, options, model version or input mix (on ACE, thresholds picked on one split missed
  their target by ~5 points on a harder split);
- the *point* threshold misses its target on new data about half the time; the *assured* one
  is built to hold;
- re-run `diagnose` periodically on newly labelled production items.

## Pitfalls to avoid

- Fitting a temperature and reporting the gap on the same items (in-sample). Use `diagnose`,
  which scores fixes out of fold and compares with the noise floor.
- Recalibrating a model whose gap is within noise.
- Treating vector/Dirichlet gains as calibration: they change decisions.
- Mixing tasks or prompts in one sample: diagnose each with `--where`.
