"""Same-session latency A/B: Azure OpenAI Decisions (A2az) vs Decision-1, Decision-1.1, GPT-6 Luna.

Every example is sent to every experiment back to back (one request in flight at a time, the
experiment order shuffled per example), so all models see the same requests over the same
network path at the same moment. `latency_ms` covers the HTTP call only; client rate-limiter
waits (Decision-1: 9 RPM) are excluded.

Usage:
    uv run python scripts/azure_decisions_latency_ab.py
    uv run python scripts/azure_decisions_latency_ab.py --datasets ace:60 banking77:36 --warmup 3
    uv run python scripts/azure_decisions_latency_ab.py --summarize-only   # no API calls

`b1_decision11` (Decision-1.1) is defined on the Decision-1.1 study branch
(docs/results/2026-12-01-decision-1.1/); drop it with --experiments if it is not configured.

Output: artifacts/latency/latency_ab.jsonl (one row per call), artifacts/latency/latency-ab.json
and docs/results/2026-12-01-azure-openai-decisions/latency-ab.json (the same summary).
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import random
from pathlib import Path

import numpy as np

from edb.datasets.store import load_split, sample_examples
from edb.providers.registry import build_method
from edb.runners.predict import resolve_runs
from edb.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]
OUT_DOC = ROOT / "docs" / "results" / "2026-12-01-azure-openai-decisions" / "latency-ab.json"
DEFAULT_EXPERIMENTS = [
    "a2az_azure_openai_decisions",
    "b1_decision1",
    "b1_decision11",
    "a1_gpt6_luna",
    "a1v_gpt6_luna_verbalized",
]
REFERENCE = "a2az_azure_openai_decisions"


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None}
    arr = np.asarray(values)
    return {
        "n": len(values),
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
        "mean_ms": round(float(arr.mean()), 1),
        "min_ms": round(float(arr.min()), 1),
        "max_ms": round(float(arr.max()), 1),
    }


def _paired(ref: dict[str, float], other: dict[str, float], seed: int) -> dict[str, float | None]:
    """Median per-example ratio other/ref, with a 95% bootstrap interval."""
    ids = sorted(set(ref) & set(other))
    if not ids:
        return {"n_pairs": 0, "median_ratio": None, "ci_low": None, "ci_high": None}
    ratios = np.asarray([other[i] / ref[i] for i in ids])
    rng = np.random.default_rng(seed)
    boots = [float(np.median(rng.choice(ratios, len(ratios)))) for _ in range(2000)]
    return {
        "n_pairs": len(ids),
        "median_ratio": round(float(np.median(ratios)), 3),
        "ci_low": round(float(np.percentile(boots, 2.5)), 3),
        "ci_high": round(float(np.percentile(boots, 97.5)), 3),
    }


def summarize_dataset(rows: list[dict], experiments: list[str], split: str, seed: int) -> dict:
    """Summary for one dataset from its per-call rows (warmup calls excluded)."""
    measure = [r for r in rows if r["phase"] == "measure"]
    lat: dict[str, dict[str, float]] = {e: {} for e in experiments}
    for r in measure:
        if r["latency_ms"] is not None:
            lat[r["experiment"]][r["example_id"]] = r["latency_ms"]
    stamps = sorted(r["created_at"] for r in rows if r.get("created_at"))
    return {
        "split": split,
        "n": len({r["example_id"] for r in measure}),
        "warmup": len({r["example_id"] for r in rows if r["phase"] == "warmup"}),
        "concurrency": 1,
        "started_at": stamps[0] if stamps else None,
        "finished_at": stamps[-1] if stamps else None,
        "by_experiment": {
            exp: {**_stats(list(lat[exp].values())),
                  "refusals": sum(r["refusal"] for r in measure if r["experiment"] == exp),
                  "errors": sum(r["error"] is not None and not r["refusal"]
                                for r in measure if r["experiment"] == exp),
                  f"ratio_vs_{REFERENCE}": _paired(lat[REFERENCE], lat[exp], seed)
                  if REFERENCE in lat and exp != REFERENCE else None}
            for exp in experiments
        },
        # median per-example latency ratio `a / b` for every pair of experiments
        "pairwise": {f"{a}_over_{b}": _paired(lat[b], lat[a], seed)
                     for b, a in itertools.combinations(experiments, 2)},
    }


async def run_dataset(dataset: str, n: int, warmup: int, split: str, experiments: list[str],
                      seed: int, sink) -> list[dict]:
    pool = load_split(dataset, split)
    subset = sample_examples(pool, n, seed=seed)
    chosen = {e.id for e in subset}
    warm = sample_examples([e for e in pool if e.id not in chosen], warmup, seed=seed)

    methods = {}
    for exp in experiments:
        (spec,) = resolve_runs(exp, dataset, ["short"])
        method = build_method(spec.experiment.method.type, spec.context(1))
        await method.setup()
        methods[exp] = method
    rng = random.Random(seed)
    rows: list[dict] = []
    try:
        for phase, examples in (("warmup", warm), ("measure", subset)):
            for i, example in enumerate(examples):
                order = experiments[:]
                rng.shuffle(order)
                for slot, exp in enumerate(order):
                    pred = await methods[exp].predict(example)
                    row = {
                        "dataset": dataset, "split": split, "phase": phase, "experiment": exp,
                        "example_id": example.id, "slot": slot,
                        "latency_ms": pred.latency_ms, "attempts": pred.attempts,
                        "refusal": pred.error == "refusal", "error": pred.error,
                        "input_tokens": pred.usage.input_tokens if pred.usage else None,
                        "cost_usd": pred.cost_usd, "created_at": pred.created_at,
                    }
                    rows.append(row)
                    sink.write(json.dumps(row) + "\n")
                sink.flush()
                if phase == "measure" and (i + 1) % 10 == 0:
                    print(f"[{dataset}] {i + 1}/{len(examples)}", flush=True)
    finally:
        for method in methods.values():
            await method.aclose()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--datasets", nargs="+", default=["ace:60", "banking77:36"],
                        help="dataset:n pairs")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--summarize-only", action="store_true",
                        help="rebuild the summary from artifacts/latency/latency_ab.jsonl")
    args = parser.parse_args()

    out = get_settings().artifacts_dir / "latency"
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "latency_ab.jsonl"
    rows: dict[str, list[dict]] = {}
    if args.summarize_only:
        for line in raw.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows.setdefault(row["dataset"], []).append(row)
    else:
        with raw.open("w", encoding="utf-8") as sink:
            for item in args.datasets:
                name, n = item.split(":")
                rows[name] = asyncio.run(run_dataset(name, int(n), args.warmup, args.split,
                                                     args.experiments, args.seed, sink))
    summary = {"experiments": args.experiments, "reference": REFERENCE,
               "note": "same session, interleaved per example, concurrency 1, short labels; "
                       "latency_ms is the HTTP call only (client rate-limit waits excluded)",
               "datasets": {name: summarize_dataset(r, args.experiments, args.split, args.seed)
                            for name, r in rows.items()}}
    text = json.dumps(summary, indent=2) + "\n"
    OUT_DOC.write_text(text, encoding="utf-8")
    (out / "latency-ab.json").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
