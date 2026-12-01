# Azure OpenAI Decisions API: docs research

Desk research, 2026-12-01, done before the live tests. Every claim links to its source.
Rows marked **live-test** were checked against our resource afterwards. See [README.md](README.md).

## Support status

| Question | Answer | Source |
|---|---|---|
| Does Azure serve it? | **Yes.** `POST https://<resource>.openai.azure.com/openai/v1/decisions`. On 2026-10-12 our preflight got HTTP 404. | [Azure Learn: Use the Azure OpenAI Decisions API][az] (ms.date 2026-11-06) |
| Models | **`gpt-6-luna` only.** `model` takes the Azure *deployment name*. | [az] |
| Regions | Rolling out to regions that have gpt-6-luna. **East US 2 is excluded.** | [az] |
| Auth | `api-key` header or Microsoft Entra ID (bearer token, scope `https://cognitiveservices.azure.com/.default`). | [az] |
| SDKs | Python `openai>=3.26.0` (`client.decisions.create`), JS `openai>=7.30.0`, .NET `OpenAI 2.15.0` (`DecisionsClient`, experimental, `#pragma warning disable OPENAI001`). | [az] |
| OpenAI platform status | GA (the beta ended 2026-10-22). | [oai-guide], [agentapilist] |

## Request and response shape

Both sides share the same API: one request, 1–400 `questions`, one answer per question, in
question order.

| Question type | Request | Answer |
|---|---|---|
| `predicate` | `instructions` | `probability` that the condition is true |
| `choice` | `choices[{value, description?}]`: 2–255 unique values (string or boolean, typed distinctly) | `choice`, `probabilities[{value, probability}]`, `confidence` |
| `score` | `levels[{label, description?}]`: 2–10 ordered levels | `score` (probability-weighted mean of level indices), `probabilities[{value: idx, label, probability}]`, `confidence` |
| any | — | refusal: `{type: "refusal", name}` (`name` is null if the question had none) |

Sources: [oai-ref], [oai-guide], [az].

The illustrative `confidence` values fit the Decision-1 formula `(p_max − 1/K)/(1 − 1/K)`:

- Choice example: (0.95 − 0.25)/0.75 = 0.933, shown as 0.93.
- Score example: (0.7 − 1/3)/(2/3) = 0.55, shown as 0.55.

**live-test:** does this formula hold on real outputs?

**Result:** it holds for every choice answer (within the 0.01 rounding), and for 2-level score
questions. Score questions with 3–10 levels use a distance-aware version of the same idea:
`confidence = max(0, 1 − E|X − mode| / E|U − median(U)|)`, where X is the returned level
distribution and U is uniform over the levels. All 1,839 answers in our probes fit within 0.01
(see [README.md](README.md), finding 3).

## Differences between Azure and the OpenAI platform (as documented)

| Feature | OpenAI platform | Azure (Learn page) | Status |
|---|---|---|---|
| Endpoint | `https://api.openai.com/v1/decisions` | `https://<resource>.openai.azure.com/openai/v1/decisions` | documented |
| `model` | model name `gpt-6-luna` | deployment name | documented |
| `input` as string / user messages with `input_text` and `input_image` | yes | yes | documented |
| `input_json` content parts (≤256 KiB, ≤10,000 values, ≤32 levels deep) | yes | not mentioned | **live-test: works** |
| Conversation history (assistant, function_call / function_call_output, custom tool items) | yes | not mentioned | **live-test: works** |
| Developer / system messages | yes | not mentioned | **live-test: works** (both obeyed) |
| Prompt caching (implicit breakpoint at end of `input`, `prompt_cache_key`, `prompt_cache_options.mode=explicit`, `prompt_cache_breakpoint`) | yes; prefix ≥1,024 tokens; question content never cached; TTL 30 min (12 h option) | not mentioned | **live-test: works** as documented |
| Images in question `instructions` | yes | not mentioned | **live-test: works** |
| `safety_identifier` | yes | not mentioned | **live-test: accepted** |
| "About 10x faster than the Responses API" | claimed | no speed claim | measured here |
| Usage API `GET /v1/organization/usage/decisions` | yes | no (use Azure Monitor / Cost Management) | documented |
| ZDR, HIPAA, data residency | yes | Azure data-handling terms apply | documented |
| Voice / GPT-Live integration | yes ([guide][oai-guide]) | not mentioned | out of scope |

### Limits (OpenAI reference; Azure states the 400-question limit)

| Limit | Value |
|---|---|
| Questions per request | 1–400 (200 during the beta) |
| Choices per choice question | 2–255, unique |
| Levels per score question | 2–10 |
| `input` string | ≤ 10 MiB |
| Cacheable prefix | ≥ 1,024 tokens; up to 4 cache breakpoints written per request |

**live-test:** 255/256 choices, 400/401 questions and 10/11 levels on Azure.

**Result:** all enforced exactly as documented, each with an HTTP 400 just past the limit.
Duplicate choice values and duplicate question names are rejected too.

## Pricing

| Item (USD per 1M tokens) | OpenAI Decisions | Azure gpt-6-luna meters (East US) | Decision-1 (Foundry) |
|---|---|---|---|
| Uncached input | **$0.10** | **$0.10** Global Std (`6-luna ShortCo Inp Std Gl`), $0.11 Data Zone | $0.042 Global, $0.046–0.05 Data Zone |
| Cached input | $0.01 | $0.01 Global | — |
| Cache write | $0.125 (30 min) / $0.25 (12 h) | $0.125 Global, $0.1375 Data Zone | — |
| Output | **not charged** | gpt-6-luna output meter is $0.50; whether Decisions output is billed is **not documented** | input-only |
| Long context (>272K) | $0.20 input, $0.02 cached | long-context meters exist | — |
| Regional processing | +10% | Data Zone ≈ +10% | — |

Sources: [oai-guide] (Pricing and availability), [oai-pricing], [az-prices] (queried 2026-12-01),
[az-pricing-page], and `configs/models/decision-1.yaml` for Decision-1.

- **Azure has no separate Decisions meter.** On 2026-12-01 a retail-API filter on `Dec` in
  meter or SKU names for `Azure OpenAI GPT6` returned 0 items.
- **Assumption.** We assume Azure bills Decisions on the gpt-6-luna Global Standard
  *input* meters, with output not billed, as on OpenAI. `configs/models/gpt-6-luna-decisions.yaml`
  encodes this assumption.
- **live-test:** check whether `usage.output_tokens` is 0 and whether the hidden prompt overhead
  shows up in `input_tokens`.
  - **Result:** `output_tokens` is always 0. About 117 hidden tokens show up in `input_tokens`,
    and cache reads and writes are reported (`cached_tokens`, `cache_write_tokens`).
  - We could not see the actual Azure invoice lines for these calls, so the rates remain an
    assumption.
- **The main cost difference from Decision-1 is the input price.** The Decisions API costs
  about **2.4x** Decision-1 per input token ($0.10 vs $0.042), before any difference in hidden
  prompt overhead.

## Open questions for the live tests

1. Does our resource (region and deployment) serve the endpoint? Do choice, score and predicate
   all work with Entra ID?
2. How are the probabilities produced? Look for a bf16 grid, a softmax over option tokens, or
   something else. Does the confidence formula hold?
3. Is it sensitive to option order, label names or descriptions? Does it sort options like
   Decision-1?
4. Token accounting: how much hidden overhead per request and per question? Are output tokens
   reported or billed? Are the 1,024-token prefix cache reads and writes reported?
5. Limits: 255/256 choices, 400/401 questions, 10/11 levels.
6. Determinism across repeated identical calls.
7. Latency vs K and vs the number of questions, compared with Decision-1 (about 450–480 ms,
   flat in K).
8. Do the undocumented OpenAI features work on Azure (`input_json`, developer messages,
   `prompt_cache_key`)?

[az]: https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/decisions
[oai-guide]: https://developers.openai.com/api/docs/guides/decisions
[oai-ref]: https://developers.openai.com/api/reference/resources/decisions/methods/create
[oai-pricing]: https://developers.openai.com/api/docs/pricing
[az-prices]: https://prices.azure.com/api/retail/prices?$filter=productName%20eq%20'Azure%20OpenAI%20GPT6'%20and%20armRegionName%20eq%20'eastus'%20and%20contains(meterName,'6-luna')
[az-pricing-page]: https://azure.microsoft.com/pricing/details/azure-openai/
[agentapilist]: https://agentapilist.com/apis/openai-decisions/
