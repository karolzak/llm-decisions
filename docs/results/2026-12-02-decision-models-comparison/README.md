# Decision-1 vs Decision-1.1 vs Azure OpenAI Decisions: like-for-like comparison

**Date:** 2026-12-02. **Models:**
- **D1:** Microsoft Decision-1 (`b1_decision1`).
- **D1.1:** Microsoft Decision-1.1 (`b1_decision11`).
- **A2az:** the Azure OpenAI Decisions API on GPT-6 Luna (`a2az_azure_openai_decisions`).

**Reference rows** (outside the statistical test family):
- **A1 / A1v:** GPT-6 Luna, generate / verbalized.
- **S1:** embeddings of the state + logistic regression (supervised).

This folder merges two studies, [Decision-1.1](../2026-12-01-decision-1.1/README.md) and
[Azure OpenAI Decisions](../2026-12-01-azure-openai-decisions/README.md), and fills the gaps
between them. Every model is scored on identical items with one method, and latency comes from a
single same-session A/B. Full tables: [comparison.md](comparison.md) (also
[comparison.csv](comparison.csv) and [metrics.json](metrics.json)).

## TL;DR

| test set (n) | D1 | D1.1 | A2az | references |
|---|---|---|---|---|
| ACE short (1,100) | 0.619 | **0.866** | **0.862** | A1 0.701, A1v 0.707, S1 0.800 |
| ACE verbose (1,100) | 0.741 | **0.837** | **0.848** | A1 0.690, A1v 0.685 |
| BANKING77 (3,080) | **0.870** | 0.839 | 0.779 | A1 0.829, A1v 0.829, S1 0.943 |
| MInDS-14, unseen (210) | 0.971 | 0.981 | 0.957 | - |
| ATIS, unseen (238) | 0.929 | 0.924 | 0.903 | - |
| ContractNLI, unseen (201) | 0.776 | 0.786 | 0.761 | - |
| ECE: ACE short / BANKING77 | 0.222 / **0.015** | **0.026** / 0.024 | **0.026** / 0.088 | |
| latency p50 / p95, ms (ACE, same session) | 347 / 464 | **278 / 318** | 686 / 7,527 | A1 3,261 |
| list $ per 1k requests: ACE short / BANKING77 | **0.034 / 0.034** | **0.034** / 0.047 | 0.086 / 0.066 (unverified) | A1 0.19 on ACE |
| hidden prompt template, billed tokens | 21 | 20 | 99 | |

Bold marks the best value in a row. In accuracy rows it also marks models statistically tied
with the best; the unseen rows have no significant difference, so none is bold.

- **ACE (compliance, 3 options): D1.1 and A2az tie, and both beat D1 by a wide margin.**
  - Short catalog: A2az − D1.1 = −0.005, McNemar p = 0.71.
  - Verbose catalog: A2az − D1.1 = +0.011, p = 0.37.
  - Both are 0.10–0.25 above D1, significant after Holm correction across all 18 tests.
- **BANKING77 (77 intents): D1 is still best.** D1 > D1.1 > A2az, and every pair is
  significant (Δ −0.031, −0.060, −0.091).
- **Unseen sets (649 items): no pair is significant.** A2az is nominally 1.4–2.6 points below
  both Decision models.
- **Calibration.** ECE sizes follow the calibration-gap toolkit's scale: small ≤ 0.02 <
  moderate ≤ 0.05 < large ≤ 0.15 < very large. No model is well calibrated everywhere.
  - D1.1 is moderate on ACE and BANKING77 (0.024–0.026) and on MInDS-14 (0.045), and large on
    ATIS (0.068) and ContractNLI (0.079). On ACE and BANKING77, a single temperature fitted on
    test (5-fold CV) does not lower it.
  - A2az is moderate on ACE short (0.026), and large on ACE verbose (0.054) and BANKING77
    (0.088, overconfident, T = 1.8). Its probabilities sit on a 0.01 grid with many exact zeros:
    on BANKING77, 171 gold labels get P = 0.
  - D1 has the only small ECE in the comparison (BANKING77, 0.015). It is very large on ACE
    short (0.222, overconfident, T ≈ 2.7) and large on ACE verbose (0.106).
  - On the unseen sets, no model is uniformly better calibrated. A2az is lowest on MInDS-14 and
    ATIS (0.025, 0.049) but highest on ContractNLI (0.125), where D1.1 is lowest (0.079). With
    201–238 items per set, these ECEs are noisy.
- **Latency: D1.1 is fastest.**
  - D1.1 vs D1: 1.3–1.4× faster (paired median ratio 0.78 on ACE, 0.70 on BANKING77).
  - A2az vs D1.1: 2.6–3.0× slower, with a p95 of about 7.5 s on both datasets.
- **Cost at list price.**
  - D1 and D1.1 share a price ($0.042 per 1M tokens) and cost the same on ACE.
  - On BANKING77, D1.1 costs 1.35× as much as D1, because its tokenizer bills natural-language
    label names at more tokens.
  - A2az costs 1.4–3.8× as much as D1.1, under an unverified price assumption.
- **Mechanics.**
  - Each extra short yes/no question ("Does the message mention topic i?") bills about 21
    tokens on D1 and D1.1, and about 146 on A2az. With the standard probe's longer money
    question, the second question bills 25 / 28 / 158.
  - A2az refused half or more of the requests with 16, 77 or 255 meaningless option names
    (22 of 33); D1 and D1.1 never refused.
  - D1.1 is bit-identical across repeats.
  - D1.1 loses deciding text that is both the last text in an option description and more than
    ~1,000 tokens from the option's id. On 48 items it scores 0.50, vs 0.96 for D1 (the probe's
    16 items: 0.375 vs 0.938). The cause is not truncation: the cliff matches Gemma 4's
    1,024-token sliding attention window, and a short closing line fixes it
    ([root cause](long-options-root-cause.md)).

## Which model when

| use case | pick | why |
|---|---|---|
| Few-option decisions that need reasoning (ACE-like compliance) | **D1.1** (A2az ties on accuracy) | Same accuracy as A2az at about 2.5× lower list cost, 2.3–2.5× lower p50 and 20–24× lower p95. Also deterministic, never refuses, and returns full-resolution probabilities. |
| Many-option intent routing (BANKING77-like) | **D1** | Highest accuracy (0.870), best calibration (ECE 0.015, the only small ECE in the comparison) and lowest AURC (0.031). Its tokenizer is also cheaper than D1.1's on label names. |
| Simple routing on new domains (MInDS-14, ATIS, ContractNLI) | **D1 or D1.1** | All three tie on accuracy, and no model is uniformly better calibrated. A2az costs 3–4× more and has worse smoothed NLL on ATIS. |
| Option descriptions over ~1,000 tokens whose deciding text comes last | **D1**, or restructure the descriptions for D1.1 | D1.1 scores 0.50 on 48 items vs 0.96 for D1 (A2az: 0.875 on the probe's 16). Any of these restores D1.1 to 0.92–0.98: the deciding text in the first ~900 tokens, a short closing line after it, or the option id restated next to it ([root cause](long-options-root-cause.md)). This repo's catalogs use at most 21 tokens per description. |
| Many questions per request | **D1 or D1.1** | Each extra short yes/no question bills about 21 tokens (A2az about 146). 100 questions take 1.6–1.7× the latency of 1 question (A2az 4.5×). Note the limits: 255 questions for D1/D1.1, 400 for A2az. |
| Abstention, selective prediction | **D1.1** on ACE, **D1** on BANKING77 | acc@90% coverage: ACE short 0.903 (D1.1) vs 0.894 (A2az) vs 0.639 (D1); BANKING77 0.910 (D1) vs 0.892 vs 0.826. |
| Azure OpenAI platform features (prompt caching, message arrays, empty instructions, more than 255 questions) | **A2az** | Only A2az supports them. Budget for refusals, order sensitivity (5% of ACE choices flip when the options are reordered) and the latency tail. |
| Labelled data is available | **S1** (supervised) | 0.943 on BANKING77 beats every zero-shot model. On ACE it reaches 0.800 with state embeddings (0.844 per field), below D1.1 and A2az. |

## Charts

| | |
|---|---|
| ![Accuracy with 95% CIs](accuracy.png) | ![Accuracy vs cost and latency](accuracy_vs_cost_latency.png) |
| ![Reliability diagrams](reliability.png) | ![Risk-coverage curves](risk_coverage.png) |

## What was added in this comparison

The two studies left these gaps. Each was filled with one method for all three models.

1. **A2az on the unseen sets.** The A2az study skipped them, so this comparison ran
   MInDS-14, ATIS and ContractNLI on the same 649 items that D1 and D1.1 answered:
   `compare_models.py unseen --target azure-openai-decisions`. The item ids match exactly.
   There were 3 refusals (MInDS-14 1, ATIS 2), which count as wrong.
2. **Three-way paired statistics.** 6 datasets × 3 pairs = 18 tests, each with:
   - a paired-bootstrap 95% CI;
   - an exact McNemar test;
   - Holm correction across all 18;
   - Δ smoothed NLL.

   The A2az vs D1.1 McNemar p-values reproduce the Azure study's `vs-decision-1.1.json`
   (0.71 / 0.37).
3. **Unified calibration.** For every model and dataset:
   - 15-bin ECE;
   - NLL, raw and smoothed with ε = 0.01;
   - Brier score;
   - T fitted on the calibration split;
   - 5-fold CV T fitted on test;
   - the calibration→test accuracy gap;
   - A2az's probability resolution (share on the 0.01 grid, exact zeros, P(gold) = 0).
4. **Selective prediction.** acc@80/90, AURC and risk-coverage curves, three-way, on every
   set.
5. **Cost and tokens.**
   - List $ per 1k requests from billed tokens.
   - Logged $ per 1k requests; for A2az this includes prompt caching.
   - Tokens per option and per question.
   - The hidden template, estimated with one method for all three models: the billed tokens
     minus the state's count under the best-fitting tokenizer is a constant offset; from it,
     subtract the probe's 18-token question. The fits:
     - D1: Qwen3.5, 67% of states fit exactly.
     - D1.1: Gemma 4, 100%.
     - A2az: o200k_base, 100%.

     This reproduces the Azure study's ≈99 for A2az, as well as the D1.1 study's ≈21 / ≈20.
6. **Mechanics.**
   - One table puts the 12 standard probes side by side.
   - The model-agnostic extended probes from the Azure study are ported to
     `scripts/decision_extended_probes.py` and run on D1.1 (full profile) and D1 (small
     profile, within the 100-request cap):
     - refusals vs option count with `option_NNN` names;
     - token and latency slopes vs options, questions and input length;
     - the score-question confidence formula;
     - API limits (D1.1).
7. **Latency.** The single source is the Azure study's same-session, interleaved A/B
   ([latency-ab.json](../2026-12-01-azure-openai-decisions/latency-ab.json), 2026-12-02,
   n = 60 on ACE and 36 on BANKING77).
   - The October numbers and the D1.1 study's own 2026-12-01 A/B are not mixed in.
   - That earlier A/B measured D1.1 at 2.7× faster than D1; this session measured 1.3–1.4×.
     The ratio varies between sessions, but the ranking D1.1 < D1 < A2az holds in both.

## Caveats

- **ACE calibration → test gap.** D1.1 and A2az both score about 11 points lower on the sealed
  ACE test set than on the train-derived calibration split (D1: 1–5 points).
  - Two explanations fit, and this data can't separate them:
    - the train-derived split is easier, so strong models saturate on it;
    - public ACE training data appears in both models' training data.
  - Trust the sealed-test numbers.
  - For the same reason, a temperature fitted on that split hurts D1.1 and A2az on test. On
    ACE short, it moves D1.1's ECE from 0.026 to 0.065.
- **A2az pricing is an assumption, unverified on Azure billing.** It assumes the gpt-6-luna
  input meter ($0.10 per 1M tokens) with output tokens free.
- **Small mechanics samples.**
  - Long options: n = 16 per condition in the standard probe. The D1.1 drop was re-tested on 48
    items with 21 variants ([root cause](long-options-root-cause.md)).
  - Extended-probe refusal counts: 3–12 calls per option count.
  - Treat these as directional.
- **A2az probe comparability.** The A2az extended probes come from the Azure study. They use
  the same request shapes, but predicate questions instead of yes/no choice questions.
- **D1 limits were not re-probed.** The table cites the [October probes](../2026-10-20-decision1-probes/README.md)
  instead: 2–255 options and 2–10 levels (HTTP 400 outside), and up to 255 questions (HTTP 422
  at 256).
- **S1 is the state-embedding variant (0.800 on ACE).** The root README's 0.844 is the
  per-field variant, which has no saved predictions in this format.
- **No new reference runs.** A1, A1v and S1 have no unseen-set runs, since none were planned.

## Spend of the new runs

| run | requests | USD (list) |
|---|---|---|
| A2az on the unseen sets | 649 | 0.014 |
| D1 extended probes (small profile) | 63 | 0.004 |
| D1.1 extended probes (full profile) | 129 | 0.009 |
| D1.1 long-options diagnosis | 1,008 | 0.270 |
| D1 long-options controls | 96 | 0.027 |
| **total** | 1,945 | **0.324** |

Each extended-probe run also sent one warm-up request, not counted above (well under $0.001).

## Reproduce

```powershell
# live runs (already done; resumable, paced below each target's max_rpm)
uv run python scripts/compare_models.py unseen --target azure-openai-decisions
uv run python scripts/decision_extended_probes.py --target decision-1.1
uv run python scripts/decision_extended_probes.py --target decision-1 --profile small
uv run python scripts/long_options_diagnosis.py --target decision-1.1 --rpm 60
uv run python scripts/long_options_diagnosis.py --target decision-1 --rpm 9 --variants end_150 none_150

# regenerate the comparison tables, metrics.json and charts in this folder (offline)
uv run python scripts/compare_models.py
# regenerate long-options-diagnosis.json and .png from the git-ignored probe records
uv run python scripts/long_options_diagnosis.py --analyze-only
```

**Regeneration inputs.** Regeneration reads these committed files:
- the unseen answers (`unseen-azure-openai-decisions.jsonl`, plus the D1 and D1.1 files in
  their study folders);
- the extended-probe summaries (`extended-probes-*.json`);
- `latency-ab.json`.

It also reads the git-ignored benchmark runs in `artifacts/runs`, `artifacts/probes` and
`artifacts/azure_decisions` from both studies. Re-create those with each study's own
reproduce commands.
