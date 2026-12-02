# Microsoft-Decision-1.1 vs. Decision-1 (2026-12-01)

Microsoft released **Microsoft-Decision-1.1** in November 2026. It uses the same `systemone` endpoint
and request format as Decision-1, but it is built on a different base model (Gemma 4 26B-A4B
instead of Qwen3.5-9B). Microsoft claims it is more than twice as fast, better calibrated, accepts
images and takes up to 32K input tokens. This folder reruns the benchmarks that matter on
Decision-1.1 and compares the results with Decision-1 on identical splits, prompts, label catalogs
and metrics.

All runs finished on 2026-12-01 with **0 errors**, for a total Decision-1.1 spend of
**$0.41** (about 10.8k requests). Full tables are in [`comparison.md`](comparison.md), with machine-readable
data in [`comparison.csv`](comparison.csv) and [`metrics.json`](metrics.json). These were generated
by `scripts/compare_decision_models.py compare`.

The [three-way comparison](../2026-12-02-decision-models-comparison/README.md) adds Azure OpenAI
Decisions ([its study](../2026-12-01-azure-openai-decisions/README.md)) on the same items, with
one scoring method and one same-session latency A/B.

## Headline

| Benchmark (test) | n | Accuracy D1 → D1.1 | Δacc [95% CI] | macro-F1 | NLL | ECE (raw) | ECE after T (test CV) | AURC |
|---|---|---|---|---|---|---|---|---|
| ACE verbose | 1100 | 0.741 → **0.837** | +0.096 [+0.066, +0.129] | 0.730 → 0.842 | 0.727 → 0.346 | 0.106 → 0.025 | 0.063 → 0.027 | 0.154 → 0.041 |
| ACE short | 1100 | 0.619 → **0.866** | +0.247 [+0.214, +0.284] | 0.527 → 0.872 | 1.154 → 0.309 | 0.222 → 0.026 | 0.037 → 0.026 | 0.242 → 0.034 |
| BANKING77 short | 3080 | 0.870 → **0.839** | −0.031 [−0.040, −0.022] | 0.867 → 0.832 | 0.492 → 0.580 | 0.015 → 0.024 | 0.014* → 0.024 | 0.031 → 0.034 |
| MInDS-14 (unseen) | 210 | 0.971 → 0.981 | +0.010 [+0.000, +0.024] | – | 0.110 → 0.090 | 0.036 → 0.040 | – | – |
| ATIS (unseen) | 238 | 0.929 → 0.924 | −0.004 [−0.034, +0.025] | – | 0.191 → 0.197 | 0.064 → 0.058 | – | – |
| ContractNLI (unseen) | 201 | 0.776 → 0.786 | +0.010 [−0.025, +0.045] | – | 0.666 → 0.672 | 0.104 → 0.070 | – | – |

\* Decision-1 BANKING77: the published value, with T fitted on the calibration split, because the compact reference can't be refit.
Paired bootstrap CIs (2,000 resamples) and exact McNemar tests:

- ACE verbose: p = 1.7e-9
- ACE short: p = 3e-42
- BANKING77: p = 8e-12
- All unseen sets: p ≥ 0.5

| Operations | Decision-1 | Decision-1.1 |
|---|---|---|
| Latency A/B 2026-12-01 (this study: 2 models, ACE short dev, concurrency 1), p50 / p95 | 328 / 756 ms | 123 / 173 ms |
| Latency A/B 2026-12-02 ([three-way](../2026-12-02-decision-models-comparison/README.md): 5 models interleaved per item, concurrency 1), p50 / p95, ACE · BANKING77 | 347 / 465 · 342 / 832 ms | **278 / 318 · 289 / 370 ms** (paired median ratio 0.78 · 0.70) |
| Deployment rate limit (this subscription) | 10 RPM, 10k TPM (client throttle 9 RPM) | **2,250 RPM, 2.25M TPM** (client throttle 600 RPM per job) |
| Price | $0.042 / 1M tokens | $0.042 / 1M tokens |
| Input tokens per request: ACE / BANKING77 | 809–859 / 817 | 803–853 / **1,106** |
| $ per 1k requests: ACE short / BANKING77 | 0.034 / 0.034 | 0.034 / **0.046** |

![accuracy](accuracy.png)

### Findings

1. **ACE improved substantially**: +9.6 points with the verbose catalog and +24.7 with the short
   one. Decision-1.1 no longer depends on criteria descriptions (short 0.866 vs verbose 0.837),
   whereas Decision-1 lost 12 points without them. Selective prediction improves even more
   (AURC 0.15 → 0.04; acc@80% coverage 0.78 → 0.92).
2. **BANKING77 regressed** by 3.1 points (significant, n = 3,080). The two models still agree on 92% of
   answers, so this is a modest, consistent loss rather than a different behaviour.
3. **Unseen benchmarks (MInDS-14, ATIS, ContractNLI) are flat.** None of the differences is
   significant. The large ACE gain does not carry over to datasets we never optimised on.
4. **Calibration is much better out of the box on ACE.** Raw ECE falls from 0.11/0.22 to 0.025.
   T fitted with test-split cross-validation is 1.04 (verbose) and 0.88 (short), versus 1.74 and
   2.70 for Decision-1, so Decision-1.1 needs essentially no temperature scaling. BANKING77
   calibration is slightly worse (ECE 0.015 → 0.024, T ≈ 1 for both).
   ![calibration](calibration.png)
5. **The stronger models score about 11 points lower on ACE test than on the calibration
   split. Trust the sealed test, and don't fit T on ACE calibration.**
   - The ACE calibration split comes from the public `train.json`; test is the official test
     file. Accuracy, verbose / short:

     | Model | Calibration (720) | Test (1,100) | Gap |
     |---|---|---|---|
     | Decision-1.1 | 0.956 / 0.978 | 0.837 / 0.866 | 12 / 11 pts |
     | Azure OpenAI Decisions (GPT-6 Luna, sibling study) | 0.957 / 0.963 | 0.848 / 0.862 | 11 / 10 pts |
     | Decision-1 | 0.792 / 0.629 | 0.741 / 0.619 | 5 / 1 pts |

     BANKING77 has no such gap: test is about 2 points *higher* than calibration for both
     models.
   - The gap is not specific to Decision-1.1. This data can't separate two possible causes:
     - **The train-derived split is easier.** ACE train labels agree 100% with an LLM teacher
       field, so train was apparently filtered for LLM agreement, and strong models saturate on
       it. Prompted GPT-6 Luna already dropped 23 points in the
       [ACE baseline](../2026-10-13-ace-baseline/README.md).
     - **Public ACE train data is in the newer models' training data.**
   - Practical consequences:
     - Trust the sealed-test numbers.
     - T fitted on ACE calibration (0.60 / 0.45) is biased towards sharpening. Applying it
       makes test ECE *worse* (verbose 0.025 → 0.073, short 0.026 → 0.065), so the table
       reports T fitted by 5-fold cross-validation on test instead.
   - The "Calibration split vs test accuracy" table in `comparison.md` has the details.
6. **It is faster and has far more headroom.**
   - Decision-1.1 was faster in both same-session A/Bs, but by how much varies between sessions:
     - 2026-12-01 (this study): 2.7× lower p50 and 4.4× lower p95.
     - 2026-12-02 (the [three-way comparison](../2026-12-02-decision-models-comparison/README.md),
       interleaved per item): 1.3–1.4× faster (paired median ratio 0.78 on ACE, 0.70 on
       BANKING77).
   - The ranking held in every session: Decision-1.1 < Decision-1 < Azure OpenAI Decisions.
     Treat the 2026-12-02 A/B as the current figure.
   - Headroom: each job was capped at 600 RPM on the client and four jobs ran in parallel.
     Decision-1's deployment allows 10 RPM, and its runs use a 9 RPM client throttle. All 8,720
     benchmark requests finished in about 12 minutes, where Decision-1 would need about 16 hours
     at its 9 RPM throttle.
7. **Cost per request rises with many options.**
   - The price per token is unchanged, but Decision-1.1 bills **13.8 tokens per option**
     against 10.0 for Decision-1, because the Gemma tokenizer splits label names differently.
   - On 77-option BANKING77 that means 35% more input tokens and $/1k requests going from
     0.034 to 0.046. With 3 options (ACE) the cost is unchanged.
8. **Mechanics** (all 12 probes with the same default settings as the October Decision-1 run;
   1,286 requests, 0 errors):

   | Probe | Decision-1 | Decision-1.1 |
   |---|---|---|
   | Billed tokens fit tokenizer | Qwen3.5-9B (67% exact) | **Gemma 4 26B-A4B (100% exact)** |
   | Hidden template tokens (billed beyond the state, minus the probe's own 18) | ≈21 (39 − 18) | ≈20 (38 − 18) |
   | Deterministic across repeats | no (max \|ΔP\| 0.043) | **yes** (bit-identical) |
   | Option-order sensitivity (mean TV) | 0.014 ACE / 0.004 BANKING77 | **0.000 / 0.000** |
   | Logit grid (bf16-like quantization) | 0.125 step | none detected |
   | Option limit | 255 accepted, 256 rejected (HTTP 400) | 255 accepted, 256 rejected (now HTTP 422 validation) |
   | Two questions in one request (max \|ΔP\| vs alone) | 0.048 | **0.153** (more cross-question interference) |
   | Duplicate label names (share kept by original, BANKING77) | 0.911 | 0.786 |
   | Confidence formula / choice = argmax | Jev formula / 99.8% | Jev formula / 100% |
   | Output tokens per answer | 1 (2 for multi-question) | 1 (2 for multi-question) |
   | Long option descriptions (~1.6K tokens each, n = 16): accuracy with the intent at the start / end | 0.94 / 0.94 | 0.94 / **0.375** |

   Ask questions separately rather than combined, because combining them shifts probabilities
   by up to 0.15.

   Long option descriptions are billed and read in full, but Decision-1.1 loses deciding text
   that is both more than ~1,000 tokens after its option's id and the last text in the option.
   - On 48 items that condition scores 0.50 (the probe's 16 items: 0.375), vs 0.96 for
     Decision-1. Up to ~880 tokens it scores 0.94–0.96.
   - The same text at the same distance, followed by more of the option's own text, scores
     0.94–0.98. Restating the option id next to it scores 0.92.
   - The cliff matches Gemma 4's 1,024-token sliding attention window. It is not truncation.
   - Keep deciding text in the first ~900 tokens of a description, or end long descriptions
     with a short closing line. This repo's catalogs use at most 21 tokens per description.
   - Root cause: [long-options-root-cause.md](../2026-12-02-decision-models-comparison/long-options-root-cause.md).

   The hidden-template row uses the same method for both models. The `tokens` probe varies
   only the state. For each state it subtracts the best tokenizer's count of the state from the
   billed input tokens, and takes the most common result: 39 for Decision-1 (Qwen3.5) and 38
   for Decision-1.1 (Gemma 4, constant on all 18 states). That count still includes the probe's
   own question and options ("Is the text in English?", yes / no with descriptions), which are
   18 tokens in both tokenizers. Subtracting them leaves ≈21 for Decision-1, which matches
   [`docs/summary.md`](../../summary.md), and ≈20 for Decision-1.1. The hidden template is
   about the same size.

### Caveats

- **Decision-1 is not rerun except for the latency A/B.** Its numbers come from the committed
  references on the same example IDs. The split IDs were checked: 720 / 1100 / 2000 / 3080
  overlap 100%.
- **BANKING77 Decision-1 calibration figures are partly published values.** Its Brier score,
  T and ECE-after-T come from the published leaderboard, because the 77-label reference
  stores only P(gold) and P(pred).
- **The unseen-set T is fitted in-sample**, so treat it as a diagnostic only.
- **Probe sample sizes are small** (16 items per source). The `paraphrase` probe used 50 items
  for Decision-1 and 16 here, so it is not compared.
- **Benchmark-run latencies are not comparable across models.** They were measured while
  four jobs ran in parallel. Use the A/B row for comparisons. Decision-1's 0.12 examples/s
  reflects its 9 RPM client throttle (the deployment allows 10 RPM), not model speed.
- **The pooled ACE P(gold) Spearman in `comparison.md` is near zero (0.04)**, even though top-1
  agreement is 60–71%.
  - It is not a join error: all 1,100 IDs and gold labels match.
  - The pooled ranking mixes items from all gold classes, so class-level offsets dominate it,
    and the two models' offsets point in opposite directions. Decision-1 over-predicts
    Non-Compliant: its mean P(gold) is 0.94 on Non-Compliant items but 0.46 (verbose) and 0.14
    (short) on Not-Applicable items. Decision-1.1 is highest on Not-Applicable (0.98 / 0.93).
  - Within each gold class the Spearman is 0.46–0.69 (mean 0.56 verbose, 0.59 short). See
    "P(gold) by gold class" in `comparison.md`.
  - BANKING77 doesn't have this problem (pooled 0.87, within-class mean 0.79).

![reliability](reliability.png)
![risk-coverage](risk_coverage.png)
![latency](latency.png)

## Setup

| | Decision-1 | Decision-1.1 |
|---|---|---|
| Model config | `configs/models/decision-1.yaml` | `configs/models/decision-1.1.yaml` |
| Experiment | `b1_decision1` | `b1_decision11` (same method and parameters) |
| Probe target | `decision-1` | `decision-1.1` |
| Foundry deployment | `Decision-1` (Microsoft-Decision-1 v1, GlobalStandard, 10 RPM; client throttle 9 RPM) | `Decision-1.1` (Microsoft-Decision-1.1 v1, GlobalStandard, 2,250 RPM; client throttle 600 RPM), same resource, created 2026-11-18 |
| Model reported in responses | `microsoft-decision-1` | `microsoft-decision-1.1` |
| Price (GlobalStandard) | $0.042 / 1M tokens | $0.042 / 1M tokens (retail API, meter "Decision 1.1 Gl 1M Tokens") |

Both models use the existing `azure_foundry_decision` provider and the `systemone` probe client.
No code changes were needed, only new configs.

## What we rerun and why

| # | Benchmark | Requests (D1.1) | Why |
|---|---|---|---|
| 1 | ACE, verbose catalog: calibration 720 + test 1100 | 1,820 | Main product benchmark. Gives accuracy, macro-F1, NLL/ECE, temperature T fitted on calibration, AURC and acc@80. |
| 2 | ACE, short catalog: calibration 720 + test 1100 | 1,820 | Decision-1 relied heavily on criteria descriptions (0.74 → 0.62 accuracy, T 1.65 → 2.75). Does 1.1 still need them? |
| 3 | BANKING77, short: calibration 2000 + test 3080 | 5,080 | 77-way intent classification. Large n, so it gives the tightest confidence intervals and the clearest calibration signal. |
| 4 | Unseen R19 items: MInDS-14, ATIS, ContractNLI | 649 | Benchmarks we never optimised on. Checks whether the ACE and BANKING77 changes carry over to other data. |
| 5 | Mechanics probes: all 12, with the default settings of the October Decision-1 run | 1,286 | Cheap forensics: order sensitivity, determinism, prompt and tokenizer overhead, option limit, how cost scales with the option count, and the logit grid and confidence formula. The plan was 6 probes, but the high rate limit made the full set cheap. |
| 6 | Latency A/B, ACE short dev, both models measured in parallel from the same machine | 2 × 125 | The October Decision-1 latencies came from another network path and aren't comparable. Both models are re-measured in the same session. |

In total that is about 10.8k Decision-1.1 requests (including a 20-request smoke test), costing
**$0.41**. The plan had assumed the 9 requests-per-minute client throttle copied from Decision-1
(whose deployment allows 10), which would take about 20 hours. The deployment allows 2,250 RPM, so `max_rpm` was raised to 600 with concurrency 8 in
`configs/experiments/b1_decision11.yaml` and `configs/probe_targets/decision-1.1.yaml`.

Decision-1 is **not** rerun for items 1–5. It is compared using the committed compact references
(`configs/reference/*__b1_decision1__*`), `docs/results/2026-10-23-unseen/decision1.jsonl`
and `docs/results/2026-10-20-decision1-probes/summary-decision-1.json`, which cover the same
examples. For BANKING77 the 77-label reference stores only P(gold) and P(predicted).
Decision-1's accuracy, macro-F1, NLL, ECE, AURC and acc@80 are recomputed from it, while its
Brier score, T and ECE-after-T come from the published leaderboard
(`docs/results/2026-10-14-c-series-banking77/banking77/leaderboard_product.csv`). If you copy
`artifacts/runs/*/b1_decision1__*` from the main checkout into this worktree, the script uses those
full predictions instead.

### Skipped

- **R14/R18 question-type studies.** Lower value per request. Run them only if the core
  results show a mechanics change worth chasing.
- **C-series and R replication work (frozen-base readouts, LoRA arms, R16 local studies).**
  Those compare Decision-1 with its Qwen3.5 base. Decision-1.1 is built on Gemma 4, so the work
  doesn't carry over and would need GPU jobs.
- **A-series (LLM prompting) and S-series (embedding) rows.** They don't change, and the
  published leaderboard numbers still stand as context.
- **Multimodal inputs (`assets`).** No benchmark in the repo uses images.

## Run it

```powershell
Copy-Item C:\git\llm-decisions\.env .env          # git-ignored; never commit
az login
# 1. verify the deployment name, SKU and rate limit (adjust configs if they differ)
az cognitiveservices account deployment list -g <resource-group> -n <foundry-resource> -o table
uv sync
uv run python scripts/prepare_data.py --dataset ace
uv run python scripts/prepare_data.py --dataset banking77
# 2. smoke test (dev split, 20 requests)
uv run python scripts/run_experiment.py --experiment b1_decision11 --split dev --limit 20
# 3. core benchmarks (resumable; re-run the same command to continue)
uv run python scripts/run_experiment.py --experiment b1_decision11 --catalog verbose short --split calibration test --allow-test
uv run python scripts/run_experiment.py --experiment b1_decision11 --dataset banking77 --catalog short --split calibration test --allow-test
# 4. unseen benchmarks
uv run python scripts/compare_decision_models.py unseen --target decision-1.1 --pause 0.2
# 5. probes (all 12, defaults), then refit tokenizers including Gemma 4
uv run python scripts/run_probes.py --target decision-1.1
uv run --with "transformers>=4.56" python scripts/run_probes.py --target decision-1.1 --analyze-only --tokenizers Qwen/Qwen3.5-9B openai/gpt-oss-20b google/gemma-4-26B-A4B
# 6. latency A/B (same session)
uv run python scripts/run_latency.py --experiment b1_decision1 --catalog short --n 60 --warmup 5 --reps 2 --concurrency 1
uv run python scripts/run_latency.py --experiment b1_decision11 --catalog short --n 60 --warmup 5 --reps 2 --concurrency 1
# 7. compare
uv run python scripts/compare_decision_models.py compare
```

The probe forensics fit tokenizers to the billed token counts. The defaults are Qwen3.5 and
gpt-oss. `uv run --with transformers` adds the Gemma 4 tokenizer without changing
`pyproject.toml` or `uv.lock`. `unseen` writes `unseen-decision-1.1.jsonl` straight into this
folder. `compare` reads the probe artifacts from `artifacts/probes/decision-1.1/` and copies
their summary here as `summary-decision-1.1-probes.json`.
