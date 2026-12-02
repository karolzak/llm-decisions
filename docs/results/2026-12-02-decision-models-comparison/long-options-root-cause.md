# Decision-1.1's long-option drop: root cause

**Bottom line.** The drop is not truncation. Decision-1.1 bills and reads the whole description. It loses the deciding text only when two conditions hold at once:

1. The text sits more than about 1,000 tokens after its option's id. The cliff is between 880 tokens (0.94) and 1,100 tokens (0.69), which brackets the 1,024-token sliding attention window of Gemma 4, the model Decision-1.1 is built on.
2. It is also the last text in the option, directly before the next option starts.

Breaking either condition restores accuracy:

- 55 more tokens of the same option after the deciding text: 0.94;
- the same deciding text at 1,100 tokens but followed by more of its own option: 0.98;
- the option id repeated next to it: 0.92.

The real catalogs in this repo have at most 21 tokens per option description, about 50 times below the threshold.

**Confidence.**

- **High** on the trigger and on ruling out truncation and repetition. Each key contrast rests on 48 paired items (McNemar p ≤ 0.004).
- **Moderate** on the sliding window as the mechanism. The cliff matches the window, but a hosted model can't be inspected, and a threshold learned in post-training would look the same from outside.

![Long-option diagnosis](long-options-diagnosis.png)

## The 16-item number

On 48 items, `end_150` scores 0.50 (95% CI 0.36–0.64), not 0.375. The probe's 16 items are the first 16 of the 48 and reproduce exactly: Decision-1.1 is deterministic (max |ΔP| = 0 across the 48 repeated requests). Those 16 were simply harder than average.

## Setup

- **Items:** 48 BANKING77 dev items, with the same 4-option subsets, opaque `opt_xxxx` ids, instructions and filler sentence (11 Gemma tokens) as the `long_options` probe.
- **Design:** each variant changes one factor.
- **Requests:**
  - Decision-1.1: 1,008 at ≤ 60 RPM (its deployment allows 2,250);
  - Decision-1: 96 at 9 RPM.
- **Cost:** $0.30 in total (7.06M billed tokens at $0.042 per 1M).

The script is `scripts/long_options_diagnosis.py`. Numbers are in [long-options-diagnosis.json](long-options-diagnosis.json), and catalog lengths are in [long-options-catalog-lengths.json](long-options-catalog-lengths.json).

| Hypothesis | Test (Decision-1.1, 48 items each) | Result | Verdict |
|---|---|---|---|
| Total-input truncation | Model card: 32,767-token context. Same total length, intent placed early vs late. | `start_150` 0.96 at 6.7K tokens. `k8_075` (8 options, 825 tokens before the intent, 6.8K total) 0.94, vs `k8_start_075` 0.96. | Rejected |
| Per-option truncation (512 / 1,024) | Is late text read at all? Late text that isn't last. Billing. | `end_150` 0.50 vs no intent anywhere (`none_150`) 0.27; McNemar p = 0.003, 12 items right only with the intent. `mid_100_150` (intent at 1,100 tokens, then 550 more) 0.98. `end_150_tail_005` (intent at 1,650, then 55 more) 0.94. Start and end bill the same 6,708 tokens, 11.0 per filler sentence per option. The response has no truncation flag. | Rejected |
| Id–content binding over distance (Gemma 4 sliding window) | End sweep 40–150 filler sentences. Id repeated next to the intent. | 0.96 / 0.96 / 0.94 at 440 / 660 / 880 tokens. 0.69 / 0.63 / 0.50 at 1,100 / 1,375 / 1,650. `idrep_150` 0.92 (p < 0.001 vs `end_150`). | **Supported, but distance alone isn't enough.** `end_100` 0.69 vs `mid_100_150` 0.98 at the same distance (paired p = 0.0001). |
| Intent is the last text before the next option | Add own-option text after a far intent. | `end_150` 0.50 → `end_150_tail_005` 0.94 and `end_150_tail_050` 0.94 (p < 0.001). Varied filler: 0.19 → 0.77. | **Supported**, as the second condition |
| Repetition artefact | Non-repetitive neutral filler of the same length (±1%). | `varied_150` 0.19, worse than repeated filler and no better than no intent (`varied_none_150` 0.27, p = 0.52). | Rejected as the cause. The filler type changes how it fails (below). |
| Total vs per-option length | 2 or 8 options at 150 sentences each. | `k2_150` 0.85 (chance 0.50). `k8_150` 0.35 (chance 0.13). `k8_075` 0.94 at 6.8K total, about the same as `end_150` (6.7K). | Per-option distance, not total length |

## What the errors look like

The model is confident and wrong, not uniformly unsure. On `end_150`, mean top probability is 0.70 and normalised entropy 0.56, against 0.92 with no intent at all. The failure takes two forms:

- **Repeated filler: the late intent is partly lost.** Wrong answers fall back toward option 1, the model's no-information prior. Option 1 gets 38% of picks on `end_150` and 42% on `none_150`, vs 23% when the intent is read. Accuracy by gold position (1st to 4th option) is 0.80 / 0.47 / 0.36 / 0.44.
- **Varied filler: the late intent is attached to the next option.** Mean probability on the option that follows the gold one is 0.41, against 0.24 with no intent. The gold option gets only 0.17.

**Decision-1 control.** Decision-1 reads the same late intent: `end_150` 0.96 vs `none_150` 0.31. Decision-1 isn't deterministic, though: on the probe's 16 items, top-1 agreement with the original run is 0.875.

## Interpretation

Gemma 4 26B-A4B uses 1,024-token sliding-window attention in 5 of every 6 layers, with global attention in the rest. Past 1,024 tokens, text in a long description can't attend to its own option id in the local layers.

The results fit a model that then places such text using its local surroundings:

- When more of its own option follows, it is placed correctly.
- When the next thing it sees is another option's header, it is lost (repeated filler) or credited to that option (varied filler).

**Open questions.**

- **Architectural window or learned threshold?** Our tests can't separate the architectural window from a similar threshold learned in post-training on short descriptions. The match to 1,024 favours the window.
- **Different failure forms.** Why repeated and varied filler fail differently.
- **Real policy text.** Whether the same threshold holds for real long policy text rather than synthetic filler.

## Real-world relevance

Option description lengths in this repo's catalogs, measured with the Gemma 4 tokenizer:

| Catalog | Options with descriptions | Max tokens | Median |
|---|---|---|---|
| ACE verbose | 3 | 21 | 20 |
| ContractNLI (unseen set) | 3 | 12 | 10 |
| ACE short, BANKING77, MInDS-14, ATIS | 0 (names only) | – | – |

None of this repo's benchmarks comes near the threshold. The risk is a catalog where each option carries a long policy or document (more than ~900 tokens, roughly 650 English words) and the deciding criterion is its last sentence.

**Mitigations for Decision-1.1.** Each of these restored 0.92–0.98 here:

- keep option descriptions under ~900 tokens;
- put the deciding criteria first;
- end each long description with a short closing line, or restate the option id or name;
- use option names that carry the meaning. `named_150` scored 0.96, but there the name alone is enough.

Decision-1 is not affected. Azure OpenAI Decisions scored 0.875 on the probe's 16 items and was not retested.

## Reproduce

The live runs write raw records to the git-ignored `artifacts/probes/<target>/long_options_diag.jsonl` (42 MB for Decision-1.1, because each record stores its full request). Every number above is in the committed [long-options-diagnosis.json](long-options-diagnosis.json). Runs resume, skipping cases that already have records.

```powershell
uv run python scripts/long_options_diagnosis.py --target decision-1.1 --rpm 60
uv run python scripts/long_options_diagnosis.py --target decision-1 --rpm 9 --variants end_150 none_150
uv run --with "transformers>=4.56" python scripts/long_options_diagnosis.py --catalogs
uv run python scripts/long_options_diagnosis.py --analyze-only
```
