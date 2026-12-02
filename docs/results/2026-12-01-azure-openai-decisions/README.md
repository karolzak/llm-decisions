# Azure OpenAI Decisions API (GPT-6 Luna): mechanics and benchmarks (2026-12-01)

Azure OpenAI now serves the Decisions API (`POST /openai/v1/decisions`) on `gpt-6-luna`
deployments. Our preflight on 2026-10-12 got HTTP 404, which is why experiment A2 was disabled.
This folder repeats the [Decision-1 investigation](../2026-10-20-decision1-probes/README.md) for
it (experiment **A2az**).

**What we ran.** About 11,300 requests, costing about **$1.01** at list price:

| Part | Requests | Spend | Details |
|---|---|---|---|
| Shared probe suite | 1,286 | $0.077 | The same perturbed requests sent to Decision-1. Tables: [probe-report.md](probe-report.md); raw summary: [summary-azure-openai-decisions.json](summary-azure-openai-decisions.json) |
| Azure-specific mechanics probes | 791 | $0.25 | Limits, undocumented features, caching, token accounting, latency, cross-question replays and score questions. Output: [mechanics.json](mechanics.json); script: `scripts/azure_decisions_probes.py` |
| ACE and BANKING77 benchmarks | 8,720 | $0.63 | Calibration and test splits. Reports: [ace/](ace/report-test.md), [banking77/](banking77/report-test.md) |
| Same-session latency A/B | 510 | $0.045 | Azure Decisions, Decision-1, Decision-1.1, A1 and A1v on identical requests, 2026-12-02. Summary: [latency-ab.json](latency-ab.json); script: `scripts/azure_decisions_latency_ab.py` |

- **Documentation research** (docs, API differences, pricing; all sourced):
  [docs-research.md](docs-research.md).
- **Endpoint.** The resource is in Sweden Central, with deployment `gpt-6-luna` (GlobalStandard,
  500 capacity units) and Entra ID auth.
- **Latency caveat.** Requests went from a laptop over a VPN, so every latency below includes a
  few hundred ms of network overhead.
- **Baselines.** Decision-1 and GPT-6 Luna (A1/A1v) accuracy and cost come from the October
  runs in this repo; Decision-1.1 numbers come from the sibling study
  ([../2026-12-01-decision-1.1/](../2026-12-01-decision-1.1/README.md)). That study found the
  October runs went over a different network path, so their latencies are not comparable with
  ours. All latency comparisons below therefore use a same-session A/B on identical requests
  (finding 11).
- **Three-way comparison.** Decision-1, Decision-1.1 and this API on the same items, with one
  scoring method, the unseen sets and paired tests:
  [../2026-12-02-decision-models-comparison/](../2026-12-02-decision-models-comparison/README.md).

## TL;DR

- **Yes, Azure serves it.** It works on `gpt-6-luna` deployments only, and `model` must be the
  *deployment* name. Every OpenAI-platform feature we tried works, including the ones the
  Azure docs leave out.
- **It works very differently from Decision-1.**

  | | Decision-1 | Azure Decisions |
  |---|---|---|
  | Returned probabilities | Raw softmax of bf16 logits | Rounded to 0.01 (62% exact zeros) |
  | Billed tokens, minimal 2-option request | 40 | 118 |
  | Hidden template (excluding our text) | ≈ 21 tokens | ≈ 99 tokens |
  | Questions in one request | Share one pass | Run separately |
  | Option order | Sorted (no effect) | Matters, with a primacy bias |
  | Noise between identical requests | Low | About 7× Decision-1's |
  | Refusals | Never | Sometimes |
  | Median latency, same-session A/B | ≈ 345 ms | ≈ 650–690 ms |
  | p95 latency, same-session A/B | 465–830 ms | ≈ 7.5 s |
  | Prompt caching | None | Yes, billed and reported |

- **Performance is mixed.**
  - **ACE: on par with Decision-1.1 for the best zero-shot result.**
    - **Accuracy** is 0.862, against 0.866 for Decision-1.1 (paired McNemar p = 0.71), 0.741 for
      Decision-1 and 0.701–0.707 for GPT-6 Luna through the Responses API.
    - **Calibration.** Raw ECE is 0.026, the same as Decision-1.1's.
    - **Against supervised.** Both are numerically above the best supervised embedding baseline
      (0.844); we did not test that gap.
  - **BANKING77: worse than both Decision-1 models.**
    - **Accuracy** is 0.779, against 0.870 for Decision-1, 0.839 for Decision-1.1 and 0.829 for
      GPT-6 Luna generation.
    - **NLL.** Because of the exact zeros, it is 4× Decision-1's.
- **Cost and speed.**
  - **Cost.** It costs about 2–2.5× Decision-1 per request (1.4–2.5× Decision-1.1), but 1.3–2.6×
    less than GPT-6 Luna through the Responses API.
  - **Speed (same-session A/B).** At the median it is 2.8–5.2× faster than the Responses API
    (A1 and A1v), but 1.7–2× slower than Decision-1 and 2.6–3× slower than Decision-1.1, with a
    much heavier tail (about 11% of calls take over 2 s).

![Accuracy vs cost and latency](accuracy_vs_cost_latency.png)

## How it works: findings

1. **Azure serves it, with the OpenAI-platform API.**
   - **Endpoint.** `https://<resource>.openai.azure.com/openai/v1/decisions` returned HTTP 200 for
     choice, score and predicate questions with Entra ID.
   - **`model` is the deployment name.** The model-version name returns 404.
   - **Response.** It carries only `model`, `answers` and `usage`, with no `id`.
   - **Limits.** They are enforced exactly as documented: 2–255 choices, 2–10 levels and 1–400
     questions, each with HTTP 400 one past the limit. Decision-1 also allows 255 choices, but
     at most 255 questions.
   - **Rejected:** duplicate choice values and duplicate question names.
   - **Accepted:** boolean choice values, an empty-string value and unnamed questions.
   - **Undocumented on Azure, but working.** These features are on the OpenAI platform but
     missing from the Azure page:
     - `input_json` and message-array input;
     - developer and system messages (both obeyed);
     - assistant, `function_call` and `custom_tool` history items;
     - images and JSON inside question instructions;
     - `prompt_cache_key`, explicit cache mode with breakpoints, and `safety_identifier`.

2. **The probabilities are post-processed.** They are rounded to two decimals, and the raw
   model scores are hidden.
   - **On a 0.01 grid.** All 12,665 probabilities in 1,839 answers lie on it. Only 101
     distinct values occur, and every answer sums to exactly 1.0.
   - **Many exact zeros.** 62% of all values are exactly 0, and the smallest non-zero value is
     0.01. Any option below about 0.005 is reported as impossible.
   - **No logit grid.** The forensics find no logit grid in 95.6% of answers. Decision-1 is on a
     bf16 grid in 99.9%, which is how we could show it returns an untouched softmax. Here the
     rounding hides whether the model's scores are bf16, logprobs of label tokens, or something
     else.
   - **Many answers at 1.00.** 36% of probe answers, 25% of ACE test answers and 24% of
     BANKING77 test answers have p_max ≥ 0.995. For Decision-1 the test-set shares are 5–10%
     ([confidence_histograms.png](confidence_histograms.png)).
   - **Cost to calibration: the zeros dominate NLL** (finding 12).

   ![Top-option probability histograms](confidence_histograms.png)

3. **`confidence` and `score` are computed from the returned distribution.** All 1,839 answers
   fit these rules within 0.01:
   - **Choice:** `confidence = (p_max − 1/K) / (1 − 1/K)`. The maximum error is 0.005, which is
     rounding. This is the same formula Decision-1 uses.
   - **Score:** `score = Σ idx · p_idx`, exact to floating point.
   - **Score confidence:** `confidence = max(0, 1 − E|X − mode| / E|U − median(U)|)`.
     - X is the returned level distribution and U is uniform over the K levels.
     - It is a distance-aware version of the choice rule: with 0/1 distance it reduces to the
       choice formula.
     - The mean error per level count (2–10 levels, 288 answers) is ≤ 0.0025.
     - The choice formula alone misses by 0.18 on average at 10 levels.

4. **It sometimes refuses, and not deterministically.** Decision-1 never does.
   - **Format.** A refused question comes back as `{"type": "refusal"}`. It is billed a flat 17
     input tokens and 0 output tokens, whatever the request size. A 255-option request that
     bills 1,643 tokens when answered bills 17 when refused.
   - **The same request is sometimes refused and sometimes answered.** Sent 10 times each,
     identical lists of meaningless `option_NNN` choices were refused:
     - 8 times at 16 options;
     - 5 times at 77 options;
     - 6 times at 255 options.
   - **Refused calls take as long as answered ones** (median 538–638 ms vs 602–644 ms). The
     refusal therefore comes out of the full inference rather than a fast pre-filter.
   - **Shared probes: 37 of 1,316 answers.**
     - 30 are "which option is listed last?" questions about the request itself.
     - 7 are BANKING77 empty-state variants (empty text, "N/A", "no information").
   - **Benchmarks: 3 of 5,080 BANKING77 items and 0 of 3,640 ACE items.** The refused texts:
     - "WHAT IS THE REASON FOR THAT"
     - "what is my card PIN"
     - "Is a copy of the police report necessary…"
   - **Scoring.** We count refusals as errors with a uniform distribution.
   - **What it suggests.** The model can decline when the question does not make sense to it,
     which a pure option-scoring head could not do.

5. **Option order matters, with a primacy bias.** We see no sign of the byte-wise option
   sorting that makes Decision-1 order-invariant (R18).

   | Probe (16 dev items per dataset) | Azure ACE | Azure BANKING77 | Decision-1 ACE | Decision-1 BANKING77 |
   |---|---|---|---|---|
   | Reordered options: choice flip rate | 0.050 | 0.016 | 0 | 0 |
   | Reordered options: mean TV distance | 0.094 | 0.024 | 0.014 | 0.0035 |
   | Same option first vs last: mean log-probability lift | −0.62 | **+1.56** (×4.8) | −0.005 | +0.02 |
   | Two identical options, neutral names: first copy's share | **0.905** | 0.674 | 0.45 | 0.42 |
   | Duplicate named `-2` placed first: original's share | 0.55 | 0.67 | 0.84 | 0.85 |

   - **Position competes with the name.** When the plainly named original comes second, it
     keeps only 55–67% of the pair's mass. Decision-1 keeps 84–85%.
   - **The same lean shows in the benchmark.** 60% of wrong BANKING77 answers pick an option
     listed *before* the gold one, against 50% for Decision-1 and 57% for GPT-6 Luna
     generation.
   - **Option names that look like answer letters do no harm.** On BANKING77, answers agree
     with the neutral-name variant on every item in all three letter-name variants.

6. **It reads names, descriptions and the question, but descriptions do not help.**
   - **The question changes the answer.** A "which option does *not* match" question picks a
     different option 91% of the time.
   - **Paraphrasing the question flips** 4.2% (BANKING77) and 6.2% (ACE) of answers. Decision-1
     flips 0.7% and 6.7%.
   - **Long descriptions are read in full.** The identifying text was placed at the start or the
     end of long option descriptions, in requests of up to 6.8K tokens. Accuracy stayed at
     0.875–1.0 in every variant, with no sign of truncation.
   - **Descriptions do not help.** Adding one-sentence label descriptions to ACE lowers
     accuracy from 0.862 to 0.848. For Decision-1 the same descriptions are worth +12 points
     (0.619 → 0.741). GPT-6 Luna already knows what the ACE labels mean.

7. **Identical requests get noticeably different probabilities, about 7× Decision-1's noise.**

   | | Azure ACE | Azure BANKING77 | Decision-1 ACE | Decision-1 BANKING77 |
   |---|---|---|---|---|
   | Pairwise TV, 5 repeats of 6 items | 0.042 | 0.045 | 0.006 | 0.007 |
   | Max \|Δp\| across repeats | 0.20 | 0.32 | 0.026 | 0.043 |

   - **No choice flipped** in 60 repeated requests.
   - **An uncertain item swings widely.** One BANKING77 item's top probability across five
     identical calls was 0.74, 0.42, 0.46, 0.61 and 0.46.
   - **Only some answers repeat exactly.** Just 2 of 12 items returned bit-identical answers
     all five times, and those were the ones pinned at ≥ 0.99.

   ![Robustness vs Decision-1](robustness_vs_decision1.png)

8. **Tokens and billing: no output tokens, and a hidden template about 5× Decision-1's.**
   - **Output tokens.** `output_tokens` is always 0, so only input is billed.
   - **Billed totals.** A one-word state with a 2-option question bills 118 tokens; Decision-1
     bills 40. Both totals include 18 tokens of our own question and option text. About 1 token
     per English word, the same as Decision-1.
   - **Hidden template, like-for-like.**
     - **Tokenizer.** The billed counts match OpenAI's `o200k_base` tokenizer exactly: billed
       minus state tokens is 117 on all 18 states.
     - **Estimate.** Subtracting our 18 tokens leaves **≈ 99 hidden tokens**, against Decision-1's
       ≈ 21 (39 − 18, by the same method with the Qwen3.5 tokenizer).
     - **Output:** [hidden-template.json](hidden-template.json); script:
       `scripts/azure_decisions_hidden_template.py`.
   - **Per option.** About 7 tokens per option (Decision-1: 10), and about 13 with a
     description.
   - **Score levels.** 6 tokens per level.
   - **Question name.** It is not billed, so the model does not see it.
   - **Crossover with Decision-1.** Fewer options make Azure cost more tokens; more options make
     it cost fewer. The crossover is at about 26 options. At 77 options it bills 659 tokens
     against 817.
   - **Each extra question bills almost a whole request again.** That is +133 tokens for a
     choice question and +149 for a predicate.
     - Asking the same question twice costs +195 (Decision-1: +116).
     - Adding a yes/no question costs +25 on Decision-1. That question is the standard
       `multi_question` probe's "The scenario involves a payment, fee, price or other monetary
       amount." The [three-way comparison](../2026-12-02-decision-models-comparison/README.md)'s
       extended probe uses shorter "Does the message mention topic i?" questions; with those,
       each extra question bills ≈21 on Decision-1 and Decision-1.1.
     - The state is billed once: 704 tokens, 73% of a one-question request.

   ![Billed tokens vs options](token_overhead.png)

9. **Prompt caching works as the OpenAI docs describe.** Decision-1 has nothing equivalent.
   - **When it applies.** An `input` of ≥ 1,024 tokens is written to the cache implicitly. The
     write is reported as `cache_write_tokens` and priced at 1.25× ($0.125/M). Later
     identical inputs are read at $0.01/M.
   - **Breakpoint.** It sits at the end of `input`. Questions are never cached, so many questions
     about one long state can be spread across requests cheaply.
   - **String and message-array inputs with the same text share a cache entry.** The string is
     turned into the same user message internally.
   - **No partial-prefix hits.** A changed suffix means a new write.
   - **`prompt_cache_key` partitions the cache.**
   - **Explicit mode without a breakpoint caches nothing.**
   - **In the benchmark:**
     - The verbose ACE run reused the entries the short run had written for the same scenarios.
     - Its logged cost fell to $0.067 per 1,000 requests, against $0.093 for the short run.

10. **Questions in one request are answered separately, not in one shared pass.**
    - **Duplicate questions differ.** The same question asked twice in one request gets
      different answers, up to 0.28 apart. Decision-1 returns bit-identical copies.
    - **Combining questions mostly adds noise.**
      - Asked alone vs together with another, the second question's answer moved by up to 0.82.
      - A 4× replay shows the mean shift is 0.02–0.03, against a 0.05–0.10 spread within each
        variant. Only 1 of 16 items moved by more than 0.2.
    - **Latency.** Two questions take 1.75× as long as one (Decision-1: 1.11×).

11. **Latency: about 0.65 s at the median, about twice Decision-1, with a long tail.**

    | Request size (mechanics probes, Azure only) | Median latency |
    |---|---|
    | 2–255 options | 550–611 ms (flat; refused calls included, which take as long) |
    | 221 → 65K uncached input tokens | 516–1,033 ms (nearly flat) |
    | 1 / 10 / 50 / 100 / 200 / 400 questions | 521 / 795 / 1,095 / 2,326 / 1,984 / 2,283 ms |

    - **Same-session A/B.** On 2026-12-02 (13:46–14:06 UTC) we sent identical dev-split
      requests (short catalog) to all five systems. Each example went to every system back to
      back, in shuffled order, at concurrency 1, after 3 warmups. There were 510 calls, no
      errors and no refusals. Ratios are paired medians of per-example latency over A2az, with
      95% bootstrap CIs. Full data: [latency-ab.json](latency-ab.json).

      | System | ACE p50 / p95 ms (n = 60) | vs A2az | BANKING77 p50 / p95 ms (n = 36) | vs A2az |
      |---|---|---|---|---|
      | B1 Decision-1.1 | 278 / 318 | 0.39× [0.34, 0.42] | 289 / 370 | 0.33× [0.25, 0.51] |
      | B1 Decision-1 | 347 / 465 | 0.50× [0.46, 0.61] | 342 / 832 | 0.58× [0.38, 0.65] |
      | **A2az Azure Decisions** | **686 / 7,527** | – | **653 / 7,594** | – |
      | A1 GPT-6 Luna, generate | 3,261 / 8,506 | 4.3× [3.4, 5.2] | 1,904 / 4,754 | 2.8× [2.0, 3.3] |
      | A1v GPT-6 Luna, verbalized | 3,842 / 13,359 | 5.2× [3.7, 7.4] | 2,458 / 10,893 | 3.3× [2.7, 3.9] |

    - **Against the Decision-1 models.** Azure Decisions is 1.7–2× slower than Decision-1 and
      2.6–3× slower than Decision-1.1 at the median. Its tail is far heavier: 11–12% of its calls
      took over 2 s (up to 13.4 s). Both Decision-1 models stayed under 1 s at p95, with a
      single 15.8 s Decision-1 outlier on BANKING77.
    - **Against the Responses API.** It is 2.8–5.2× faster at the median (A1 and A1v), not the
      "about 10×" OpenAI claims.
    - **Session-to-session variance.** Absolute latencies move between sessions. Here
      Decision-1.1 was 1.3–1.4× faster than Decision-1 (paired ratio 0.78 on ACE, 0.70 on
      BANKING77). The Decision-1.1 study's A/B on 2026-12-01 measured 2.7× (Decision-1 328 /
      756 ms, Decision-1.1 123 / 173 ms). There was no drift within our session, so read the
      ranking, not the exact ratios.
    - **What is measured.** `latency_ms` covers the final HTTP call only. Client-side rate-limit
      waits (Decision-1 allows about 9 RPM) and retries are excluded.
    - **Benchmark runs (Azure only, concurrency 8).** The ACE and BANKING77 test runs had p50 /
      p95 of 602 / 2,741 ms and 604 / 4,165 ms. The October Decision-1 and A1 benchmark latencies
      used a different network path, so we no longer compare against them.

    ![Latency scaling](latency_scaling.png)

## Performance: benchmarks

**What we ran.** We ran the two product benchmarks behind every Part 1 comparison, on their
calibration (for temperature fitting) and sealed test splits:

- **ACE (3 options),** with short and verbose catalogs: 3,640 requests. We ran both catalogs
  because descriptions were the big lever for Decision-1.
- **BANKING77 (77 options),** short catalog only: 5,080 requests. It has no verbose catalog.

The R-series unseen benchmarks were skipped here. They measure trained-replica transfer rather
than a product's quality, and the two benchmarks above already separate the models clearly. The
[three-way comparison](../2026-12-02-decision-models-comparison/README.md) later ran them on the
same 649 items (MInDS-14 0.957, ATIS 0.903, ContractNLI 0.761, with 3 refusals). Those scores are
1.4–2.6 points below both Decision models, but no difference is significant after Holm correction.

**Test sets** (product leaderboards, `--no-intersect`):

| ACE (n = 1,100) | acc | macro-F1 | NLL | ECE | AURC | NLL after T | ECE after T | benchmark p50 ms | $/1k req |
|---|---|---|---|---|---|---|---|---|---|
| B1 Decision-1.1, short (sibling study) | 0.866 | 0.872 | 0.309 | 0.026 | 0.034 | – | – | – | 0.034 |
| A2az Azure Decisions, short | 0.862 | 0.865 | 0.332 | 0.026 | 0.037 | 0.365 | 0.059 | 602 | 0.086 |
| A2az Azure Decisions, verbose | 0.848 | 0.850 | 0.367 | 0.054 | 0.040 | 0.382 | 0.064 | 675 | 0.092 |
| S1 embeddings + logreg per field (supervised, best baseline) | 0.844 | 0.850 | 0.360 | 0.046 | 0.038 | 0.356 | 0.036 | 191 | 0.094 |
| B1 Decision-1.1, verbose (sibling study) | 0.837 | 0.842 | 0.346 | 0.025 | 0.041 | – | – | – | – |
| S1 embeddings + logreg (supervised) | 0.800 | 0.800 | 0.465 | 0.036 | 0.067 | 0.468 | 0.043 | 199 | 0.094 |
| B1 Decision-1, verbose | 0.741 | 0.730 | 0.727 | 0.106 | 0.154 | 0.644 | 0.065 | 636 | 0.036 |
| A1v GPT-6 Luna, verbalized, short | 0.707 | 0.718 | 0.889 | 0.189 | 0.137 | 0.886 | 0.188 | 2,241 | 0.226 |
| A1 GPT-6 Luna, generate, short | 0.701 | 0.710 | 8.19 | 0.296 | 0.297 | 1.064 | 0.231 | 2,072 | 0.196 |
| B1 Decision-1, short | 0.619 | 0.527 | 1.154 | 0.222 | 0.242 | 0.836 | 0.039 | 777 | 0.034 |

| BANKING77 (n = 3,080) | acc | macro-F1 | NLL | ECE | AURC | NLL after T | ECE after T | benchmark p50 ms | $/1k req |
|---|---|---|---|---|---|---|---|---|---|
| S1 embeddings + logreg per field (supervised, best baseline) | 0.944 | 0.944 | 0.212 | 0.012 | 0.009 | 0.212 | 0.013 | 117 | 0.002 |
| S1 embeddings + logreg (supervised) | 0.943 | 0.943 | 0.214 | 0.015 | 0.008 | 0.214 | 0.014 | 117 | 0.002 |
| **B1 Decision-1, short** | **0.870** | **0.867** | **0.492** | **0.015** | **0.031** | 0.492 | 0.014 | 744 | 0.034 |
| B1 Decision-1.1, short (sibling study) | 0.839 | 0.832 | 0.580 | 0.024 | 0.034 | – | – | – | 0.046 |
| A1v GPT-6 Luna, verbalized | 0.829 | 0.823 | 1.149 | 0.078 | 0.061 | 1.112 | 0.024 | 1,113 | 0.139 |
| A1 GPT-6 Luna, generate | 0.829 | 0.823 | 4.73 | 0.171 | 0.171 | 1.201 | 0.025 | 1,510 | 0.083 |
| A2az Azure Decisions, short | 0.779 | 0.773 | 2.082 | 0.088 | 0.072 | 1.063 | 0.075 | 604 | 0.066 |

**Notes on the tables:**

- **A2az cost** is list price (input tokens × $0.10/M, no cache discount). The other rows are
  logged costs.
- **"After T"** means after temperature scaling fitted on the calibration split.
- **Decision-1.1 rows** are copied from the
  [Decision-1.1 study](../2026-12-01-decision-1.1/README.md) (branch
  `karolzak/decision-1-1-benchmarks`, same test items). Its after-T values use T
  cross-validated on test, so they are left out here.
- **Benchmark p50** comes from each benchmark run, at concurrency 8 and on different days. The
  Decision-1 and GPT-6 Luna runs date from October and used a different network path. These
  values are not comparable across rows; finding 11 has a same-session A/B.
- **Per-class tables, reliability and risk-coverage plots:**
  [ace/report-test.md](ace/report-test.md) and [banking77/report-test.md](banking77/report-test.md).

12. **ACE: on par with Decision-1.1 for the best zero-shot result, and well calibrated out of
    the box.**
    - **Head-to-head with Decision-1.1.** Its predictions come from the sibling study (branch
      `karolzak/decision-1-1-benchmarks`), on the same 1,100 test items. The paired McNemar
      test finds no difference on matching catalogs:

      | Pair (ACE test, n = 1,100) | Accuracy | Δ [95% CI] | Discordant (A2az-only / D1.1-only) | McNemar p |
      |---|---|---|---|---|
      | Short vs short | 0.862 vs 0.866 | −0.5 pt [−2.3, +1.4] | 54 / 59 | 0.71 |
      | Verbose vs verbose | 0.848 vs 0.837 | +1.1 pt [−1.0, +3.3] | 80 / 68 | 0.37 |

      - **Agreement.** The two predict the same label on 89% (short) and 86% (verbose) of
        items. All four catalog pairings: [vs-decision-1.1.json](vs-decision-1.1.json).
      - **Against supervised.** Both are numerically above the best supervised baseline
        (0.844); we did not test that gap.
    - **Not-Applicable from GPT-6 Luna, Non-Compliant from Decision-1.** The Decisions API gets
      Not-Applicable right as GPT-6 Luna does, and Non-Compliant nearly as well as
      Decision-1. Each of the others fails on one of the two:

      | Per-class accuracy (ACE test) | Compliant | Non-Compliant | Not-Applicable |
      |---|---|---|---|
      | A2az Azure Decisions, short | 0.708 | 0.925 | **0.966** |
      | B1 Decision-1, short / verbose | 0.684 / 0.679 | **0.975** / **0.978** | 0.097 / 0.519 |
      | A1 GPT-6 Luna, generate, short | 0.637 | 0.565 | 0.947 |

    - **It beats its own base model's generation by 16 points.** The probability readout
      without reasoning avoids GPT-6 Luna's Non-Compliant misses.
    - **Agreement with Decision-1** is only 0.61.
    - **It is calibrated out of the box.** Raw ECE is 0.026 and accuracy at 80% coverage is
      0.921.
      - The gold option never got probability 0.
      - All 272 answers at p_max ≥ 0.995 (25%) were correct.
    - **Temperature scaling hurts.** The fitted T < 1 sharpens, and test NLL rises from 0.332 to
      0.365.
      - **Why.** The test set is harder than calibration, as noted in the
        [ACE baseline](../2026-10-13-ace-baseline/README.md). Calibration-split accuracy is
        0.963 / 0.957 (short / verbose), against 0.862 / 0.848 on test.
      - **Decision-1.1 shares this ~11-point gap:** 0.978 / 0.956 against 0.866 / 0.837. Its
        calibration-fitted T also sharpened and made test ECE worse. Decision-1's own gap is
        only 1–5 points.
      - **Two possible causes, which this data cannot separate:**
        - the train-derived calibration split looks filtered for LLM agreement;
        - public ACE train data may be in the newer models' training data.
      - **So for both newer models,** a T fitted on the ACE calibration split misleads. The
        Decision-1.1 study fits T by cross-validation on test instead.

13. **BANKING77: below both Decision-1 models and below GPT-6 Luna's own generation.**
    - **Accuracy** is 0.779, against 0.870 for Decision-1, 0.839 for Decision-1.1 and 0.829 for
      A1. Decision-1 is still the best zero-shot model here.
    - **It shares GPT-6 Luna's label confusions:** agreement is 0.88 with A1 and 0.855 with
      Decision-1.
    - **Head-to-head with Decision-1.** A2az is wrong where Decision-1 is right on 327 items;
      the reverse happens on 49.
    - **Nine classes are ≥ 0.2 worse than Decision-1,** and none are ≥ 0.2 better:

      | Worst classes | A2az | B1 | A1 |
      |---|---|---|---|
      | get_physical_card | 0.00 | 0.70 | 0.00 |
      | order_physical_card | 0.07 | 0.47 | 0.20 |
      | card_arrival | 0.38 | 0.82 | – |
      | supported_cards_and_currencies | 0.42 | 0.90 | – |

      The top confusion is get_physical_card → change_pin (39 items), which GPT-6 Luna
      generation shares.
    - **Accuracy dips at the third quartile of gold positions** (0.82 / 0.81 / 0.68 / 0.80).
      A1 shows the same dip, so it is likely a property of those labels, not of position.
    - **The exact zeros wreck the NLL.**
      - 171 test answers (5.6%) give the gold option p = 0. With probabilities clipped at
        1e-12, they produce 74% of the NLL.
      - Without them, NLL is 0.548.
      - Temperature scaling cannot fix a zero: it gives 1.06, with T = 1.84.
      - Mixing with a uniform distribution, `(1 − ε)·p + ε/K` with ε = 0.05 fitted on
        calibration, gives 1.00.
      - Both remain twice Decision-1's raw 0.49.
    - **Its top confidence is still useful for abstention.**
      - Answers at p_max ≥ 0.995 (23.5%) are 98.8% correct, and accuracy at 80% coverage is
        0.865.
      - However, 25% of wrong answers have p_max ≥ 0.9.

14. **Cost.**
    - **Price.** We assume Azure bills Decisions on the gpt-6-luna input meter ($0.10/M) with
      output free, as on OpenAI. Azure has no separate Decisions meter, and we did not see an
      invoice ([docs-research.md](docs-research.md#pricing)).
    - **Against Decision-1.** The rate is 2.4× Decision-1's ($0.042/M). Per request this
      becomes:
      - 1.9× on BANKING77, where Azure needs fewer tokens at 77 options;
      - 2.5× on ACE, where at 3 options its larger hidden template (≈ 99 vs ≈ 21 tokens)
        weighs more.
    - **Against Decision-1.1,** per request it is 1.4× on BANKING77 ($0.066 vs $0.046 per 1k)
      and 2.5× on ACE ($0.086 vs $0.034 per 1k), using the sibling study's logged costs.
    - **Against the Responses API,** it is 1.3–2.6× cheaper than GPT-6 Luna (A1 / A1v). There,
      reasoning tokens dominate.
    - **Caching** can cut repeated long states by up to 90%. Decision-1 has no such discount.

## What this says about how it works

Confidence levels follow the Decision-1 write-up: **strong** (follows directly from the data),
**likely** (best explanation), **speculation** (plausible, untested).

```text
input (string or messages) --> user message --+-- hidden template (~99 tokens; 118 billed with a minimal 2-option question)
     cacheable prefix, billed once                |
                                                  +--> question 1 + its options (own template) --> scores --+
                                                  +--> question 2 + its options (own template) --> scores --+--> round to 0.01,
                                                         (separate, non-deterministic inferences)            |    renormalise --> confidence, score
                                                                                                             +--> or refusal (flat 17 tokens)
```

- **Rendering (strong):**
  - A string `input` becomes the same user message as the message-array form, since the two
    share a cache entry.
  - Billing uses the `o200k_base` tokenizer. The hidden template is ≈ 99 tokens, against
    Decision-1's ≈ 21.
  - Each option is rendered in about 7 tokens.
  - The question `name` is not shown to the model.
- **One inference per question, continuing a shared prefix (likely).** Four things point
  to it:
  - each question bills nearly a full template again (+133 to +149 tokens);
  - question content is never cached, while the state prefix is;
  - two copies of one question get different answers;
  - latency grows with the number of questions from about 10 upwards.

  Decision-1, by contrast, bills +25 tokens for the standard probe's second question (≈21 for
  the shorter questions in the
  [three-way comparison](../2026-12-02-decision-models-comparison/README.md)'s extended probe)
  and answers duplicates identically.
- **Post-processing (strong):**
  - Probabilities are rounded to 0.01 so that they still sum to exactly 1, for example with
    largest-remainder rounding.
  - `confidence` and `score` are then derived from them (finding 3).
  - Nothing finer than 0.01 reaches the caller.
- **The readout itself (open).** Rounding hides the scores, so a bf16 grid cannot be checked.
  - **Pointing to label-token probabilities:**
    - the primacy bias between identical options;
    - option-count scaling of about 7 tokens per option;
    - refusals on questions that do not make sense.
  - **Against a raw softmax head:** a head that scores options directly would not refuse.
  - **Refusals come from the same inference (likely).** The same request is refused only some
    of the time, and refused calls take as long as answered ones. The flat 17-token bill then
    looks like an accounting rule for refusals rather than a cheaper code path.
- **Judgement is GPT-6 Luna's (likely).**
  - **BANKING77:** it keeps GPT-6 Luna's label semantics, including its worst classes. It agrees
    with A1 on 88% of items and has the same 0.00 on get_physical_card.
  - **ACE:** reading probabilities without reasoning is clearly better than generating with
    reasoning (0.862 vs 0.701).
  - **Decision-1 differs in kind:** it was post-trained on many-way routing (+12 points on
    BANKING77 over its base). The Azure Decisions API shows no sign of comparable routing
    training.
- **Non-determinism (strong, cause unknown).** Repeats differ about 7× more than Decision-1's.
  Batching effects in GPT-6 Luna's serving stack would explain it (speculation).

## Practical guidance

- **Use it for reasoning-style decisions with few options,** such as compliance and policy
  checks. On ACE it matched Decision-1.1 (0.862 vs 0.866, p = 0.71) with equally good raw
  calibration. Decision-1.1 is, however, 2.5× cheaper per request there and 2.6–3× faster at
  the median, so Azure Decisions mainly wins where staying inside Azure OpenAI matters.
- **Prefer the Decision-1 models for many-way intent routing.** On BANKING77:
  - Decision-1 is the most accurate (0.870, at $0.034 per 1k requests);
  - Decision-1.1 comes next (0.839, at $0.046 per 1k);
  - Azure Decisions trails (0.779, at $0.066 per 1k).

  Both Decision-1 models are also better calibrated (ECE 0.015 / 0.024 vs 0.088). In the
  same-session A/B they were 1.7–3× faster at the median, with a much tighter tail.
- **Do not take its zeros literally.** For log-loss or downstream expected-value maths, smooth
  them, e.g. `(1 − ε)·p + ε/K` with ε of a few percent.
- **Treat probabilities as ±0.05 noisy,** and average repeats if you need finer resolution.
- **Shuffle or fix option order deliberately.** Expect primacy effects when options are close.
- **Several questions about one long state:**
  - Send them in one request to pay for the state once.
  - Or rely on caching: inputs of ≥ 1,024 tokens are read at 10% price on later requests.
  - Each extra question still costs about 130–150 tokens.
- **Handle `{"type": "refusal"}` answers,** which happen rarely on real data.

## Open questions

- What exactly triggers refusals? They are random for meaningless option lists, and absent
  on ACE.
- Where does the rounding happen? Would the OpenAI platform return the same 0.01 grid? We have
  no OpenAI key to compare.
- Invoice-level pricing on Azure: does Decisions usage appear on the gpt-6-luna input meter?
- Does the 400-question limit or the latency profile change with Data Zone or other regions?

## Reproduce

```powershell
uv run python scripts/run_preflight.py --skip-gpu                                   # includes the A2 Azure /decisions check
uv run python scripts/run_probes.py --target azure-openai-decisions                 # shared probe suite (~1,300 requests)
uv run python scripts/probe_report.py --target azure-openai-decisions decision-1
uv run python scripts/azure_decisions_probes.py                                     # mechanics probes -> mechanics.json
uv run python scripts/azure_decisions_probes.py --probe latency --reps 10           # latency only (~$0.2: 65K-token inputs)
uv run python scripts/run_experiment.py --experiment a2az_azure_openai_decisions --dataset ace --split calibration test --allow-test
uv run python scripts/run_experiment.py --experiment a2az_azure_openai_decisions --dataset banking77 --split calibration test --allow-test
uv run python scripts/build_report.py --dataset ace --split test --no-intersect
uv run python scripts/build_report.py --dataset banking77 --split test --no-intersect
uv run python scripts/azure_decisions_charts.py
uv run --with tiktoken python scripts/azure_decisions_hidden_template.py           # -> hidden-template.json (no API calls)
uv run python scripts/azure_decisions_vs_decision11.py --other-runs <Decision-1.1 worktree>/artifacts/runs/ace   # -> vs-decision-1.1.json
uv run python scripts/azure_decisions_latency_ab.py                                 # same-session A/B (~$0.05) -> latency-ab.json
uv run python scripts/azure_decisions_latency_ab.py --summarize-only                # rebuild the summary from artifacts/latency/latency_ab.jsonl
```

The latency A/B and the Decision-1.1 comparison need the `b1_decision11` experiment, the
`decision-1.1` model config and the Decision-1.1 predictions. The configs are committed in this
branch (from the Decision-1.1 study); the predictions come from running that study.
Raw per-call A/B data is written to `artifacts/latency/` (git-ignored).

The probe target and experiment use the endpoint `<Azure OpenAI base URL>decisions`. The
base URL comes from the Foundry resource in `.env` (`Settings.azure_openai_decisions_url`). See
[docs/setup.md](../../setup.md).
