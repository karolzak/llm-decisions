# Microsoft-Decision-1.1 vs. Decision-1 (2026-12-01)

Microsoft released **Microsoft-Decision-1.1** in November 2026. It uses the same `systemone` endpoint
and request format as Decision-1, but it is built on a different base model (Gemma 4 26B-A4B
instead of Qwen3.5-9B). Microsoft claims it is more than twice as fast, better calibrated, accepts
images and takes up to 32K input tokens. This folder reruns the benchmarks that matter on
Decision-1.1 and compares the results with Decision-1 on identical splits, prompts, label catalogs
and metrics.

> Status: **plan and tooling only. The Decision-1.1 runs have not been executed yet.**
> When they finish, `scripts/compare_decision_models.py compare` writes the numbers to
> `comparison.md`, `comparison.csv` and `metrics.json` in this folder, and draws the charts
> (`accuracy.png`, `calibration.png`, `reliability.png`, `risk_coverage.png`, `latency.png`).

## Setup

| | Decision-1 | Decision-1.1 |
|---|---|---|
| Model config | `configs/models/decision-1.yaml` | `configs/models/decision-1.1.yaml` |
| Experiment | `b1_decision1` | `b1_decision11` (same method and parameters) |
| Probe target | `decision-1` | `decision-1.1` |
| Foundry deployment | `Decision-1` | `Decision-1.1` (assumed name, verify before running) |
| Price (GlobalStandard) | $0.042 / 1M tokens | $0.042 / 1M tokens (retail API, meter "Decision 1.1 Gl 1M Tokens") |

Both models use the existing `azure_foundry_decision` provider and the `systemone` probe client.
No code changes were needed, only new configs.

## What we rerun and why

| # | Benchmark | Requests (D1.1) | Why |
|---|---|---|---|
| 1 | ACE, verbose catalog: calibration 720 + test 1100 | 1,820 | Main product benchmark. Gives accuracy, macro-F1, NLL/ECE, temperature T fitted on calibration, AURC and acc@80. |
| 2 | ACE, short catalog: calibration 720 + test 1100 | 1,820 | Decision-1 relied heavily on criteria descriptions (0.74 → 0.62 accuracy, T 1.65 → 2.75). Does 1.1 still need them? |
| 3 | BANKING77, short: calibration 2000 + test 3080 | 5,080 | 77-way intent classification. Large n, so it gives the tightest confidence intervals and the clearest calibration signal. |
| 4 | Unseen R19 items: MInDS-14, ATIS, ContractNLI | 649 | Benchmarks we never optimised on. Checks generalization and whether ACE/BANKING77 gains transfer or might come from contamination. |
| 5 | Mechanics probes: `order`, `determinism`, `tokens`, `multi_question`, `cardinality`, `duplicate_names` (16 items) | 610 | Cheap forensics: order sensitivity, determinism, prompt and tokenizer overhead, option limit, how cost scales with the option count, and the logit grid and confidence formula. |
| 6 | Latency A/B, ACE short dev, both models one after the other | about 2 × 130 | The October Decision-1 latencies came from another network path and aren't comparable. Both models are re-measured in the same session. |

That totals about 10.2k Decision-1.1 requests, around **$0.35 at $0.042/1M tokens**. Time is the
real constraint: at the default 9 requests per minute it takes about 19 hours. If the
Decision-1.1 deployment allows a higher RPM, raise `max_rpm` in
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

- **`paraphrase` (500 requests), `letter_names`, `duplicate`, `long_options`, `question`,
  `empty_state` probes, and R14/R18 question-type studies.** Lower value per request. Run them
  only if the core results show a mechanics change worth chasing.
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
uv run python scripts/compare_decision_models.py unseen --target decision-1.1
# 5. probes
uv run python scripts/run_probes.py --target decision-1.1 --probe order determinism tokens multi_question cardinality duplicate_names --items 16
# 6. latency A/B (same session, one after the other)
uv run python scripts/run_latency.py --experiment b1_decision1 --catalog short --n 60 --warmup 5 --reps 2 --concurrency 1
uv run python scripts/run_latency.py --experiment b1_decision11 --catalog short --n 60 --warmup 5 --reps 2 --concurrency 1
# 7. compare
uv run python scripts/compare_decision_models.py compare
```

The probe forensics fit tokenizers to the billed token counts. The defaults are Qwen3.5 and
gpt-oss. To test the Gemma 4 tokenizer as well, add `--tokenizers <hf-id>` to the `run_probes.py`
command.
