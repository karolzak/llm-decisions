"""Paired comparison of A2az (Azure Decisions) and Decision-1.1 on the ACE test set.

Decision-1.1 predictions come from the sibling study (branch karolzak/decision-1-1-benchmarks),
run on the same 1,100 test items. Pass that worktree's `artifacts/runs/ace` directory.

Run:
  uv run python scripts/azure_decisions_vs_decision11.py --other-runs <worktree>/artifacts/runs/ace
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "2026-12-01-azure-openai-decisions" / "vs-decision-1.1.json"


def load(path: Path) -> dict[str, tuple[str, str]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["example_id"]: (r["predicted"], r["gold"]) for r in rows}


def paired(a: dict, b: dict, reps: int = 2000, seed: int = 0) -> dict:
    ids = sorted(set(a) & set(b))
    x = np.array([a[i][0] == a[i][1] for i in ids], dtype=float)
    y = np.array([b[i][0] == b[i][1] for i in ids], dtype=float)
    only_a = int(((x == 1) & (y == 0)).sum())
    only_b = int(((x == 0) & (y == 1)).sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(reps, len(ids)))
    diffs = (x[idx] - y[idx]).mean(axis=1)
    return {
        "n": len(ids), "acc_a2az": x.mean(), "acc_decision11": y.mean(),
        "diff": x.mean() - y.mean(),
        "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "a2az_only_correct": only_a, "decision11_only_correct": only_b,
        "mcnemar_p": float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)
        if only_a + only_b else 1.0,
        "label_agreement": float(np.mean([a[i][0] == b[i][0] for i in ids])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--other-runs", type=Path, required=True,
                        help="ACE runs dir containing b1_decision11__{short,verbose}")
    parser.add_argument("--runs", type=Path, default=ROOT / "artifacts" / "runs" / "ace")
    args = parser.parse_args()
    result = {}
    for a_cat in ("short", "verbose"):
        a = load(args.runs / f"a2az_azure_openai_decisions__{a_cat}" / "test" / "predictions.jsonl")
        for b_cat in ("short", "verbose"):
            b = load(args.other_runs / f"b1_decision11__{b_cat}" / "test" / "predictions.jsonl")
            result[f"a2az_{a_cat}_vs_decision11_{b_cat}"] = paired(a, b)
    OUT.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    for k, v in result.items():
        print(f"{k}: {v['acc_a2az']:.4f} vs {v['acc_decision11']:.4f}  diff {v['diff']:+.4f} "
              f"[{v['diff_ci95'][0]:+.4f}, {v['diff_ci95'][1]:+.4f}]  "
              f"{v['a2az_only_correct']}/{v['decision11_only_correct']}  p={v['mcnemar_p']:.3g}")


if __name__ == "__main__":
    main()
