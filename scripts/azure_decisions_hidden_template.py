"""Estimate the Azure Decisions hidden template like-for-like with Decision-1's.

Reads the shared `tokens` probe rows (one-word to 32-word states, one fixed 2-option
question), fits a tokenizer by a constant billed-minus-state offset, and subtracts our own
question and option text. Decision-1's figure (~21 tokens) uses the same method with the
Qwen3.5 tokenizer (docs/results/2026-10-20-decision1-probes, finding 6).

Run: uv run --with tiktoken python scripts/azure_decisions_hidden_template.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "artifacts" / "probes" / "azure-openai-decisions" / "tokens.jsonl"
OUT = ROOT / "docs" / "results" / "2026-12-01-azure-openai-decisions" / "hidden-template.json"


def main() -> None:
    rows = [json.loads(line) for line in ROWS.read_text(encoding="utf-8").splitlines() if line]
    rows = [r for r in rows if not r.get("error")]
    result: dict = {"n_requests": len(rows), "tokenizers": {}}
    for name in ("o200k_base", "cl100k_base"):
        enc = tiktoken.get_encoding(name)
        offsets = Counter(r["response"]["input_tokens"] - len(enc.encode(r["request"]["state"]))
                          for r in rows)
        offset, hits = offsets.most_common(1)[0]
        result["tokenizers"][name] = {"offset": offset, "exact_fit_fraction": hits / len(rows),
                                      "offsets": dict(offsets)}
    best = max(result["tokenizers"], key=lambda k: result["tokenizers"][k]["exact_fit_fraction"])
    enc = tiktoken.get_encoding(best)
    q = rows[0]["request"]["questions"][0]
    own = [q["instructions"]]
    own += [t for o in q["options"] for t in (o["value"], o.get("description", ""))]
    own_tokens = sum(len(enc.encode(t)) for t in own)
    offset = result["tokenizers"][best]["offset"]
    result.update(best_tokenizer=best, non_state_tokens=offset, own_question_tokens=own_tokens,
                  hidden_template_tokens=offset - own_tokens,
                  decision1_reference={"non_state_tokens": 39, "own_question_tokens": 18,
                                       "hidden_template_tokens": 21})
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "tokenizers"}, indent=2))
    print({k: (v["offset"], v["exact_fit_fraction"]) for k, v in result["tokenizers"].items()})


if __name__ == "__main__":
    main()
