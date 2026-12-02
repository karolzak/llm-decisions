"""Decision-1 vs Decision-1.1 vs Azure OpenAI Decisions (A2az, GPT-6 Luna), like-for-like.

    compare  (default) read the benchmark runs, unseen-set answers, probe summaries, extended
             probes and the same-session latency A/B, then write comparison.md, comparison.csv,
             metrics.json and charts to docs/results/2026-12-02-decision-models-comparison/
    unseen   query one decision probe target on the 649 R19 unseen items (resumable), e.g.
             python scripts/compare_models.py unseen --target azure-openai-decisions

Every model is scored with one method: 15-bin ECE on max-probability confidence, NLL (raw, and
smoothed with (1 - eps) p + eps / K), Brier, temperature fitted on the calibration split and
5-fold CV temperature on test. Paired tests (bootstrap CIs, exact McNemar) run on identical
example sets, Holm-corrected across all model pairs and datasets. GPT-6 Luna generate (A1, A1v)
and the embedding classifier (S1) are reference rows outside the test family.

Inputs: artifacts/runs (benchmarks), docs/results/2026-10-23-unseen/decision1.jsonl and the
unseen-*.jsonl files (unseen sets), the probe summaries of the three model studies,
artifacts/probes/<target>/multi_question.jsonl, artifacts/azure_decisions (A2az extended probes),
extended-probes-<target>.json (scripts/decision_extended_probes.py) and
docs/results/2026-12-01-azure-openai-decisions/latency-ab.json.

Usage:
    uv run python scripts/compare_models.py
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from edb.calibration.metrics import evaluate, predictions  # noqa: E402
from edb.calibration.temperature import apply_temperature, fit_temperature  # noqa: E402
from edb.datasets.store import dataset_labels  # noqa: E402
from edb.reporting.collect import operational, stored_choices, to_arrays  # noqa: E402
from edb.settings import get_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_decision_models as cdm  # noqa: E402
import decision_extended_probes as ext  # noqa: E402
import r19_unseen_eval as r19  # noqa: E402

RESULTS = ROOT / "docs" / "results"
OUT = RESULTS / "2026-12-02-decision-models-comparison"
D1_DOCS = RESULTS / "2026-10-20-decision1-probes"
D11_DOCS = RESULTS / "2026-12-01-decision-1.1"
AZ_DOCS = RESULTS / "2026-12-01-azure-openai-decisions"
BENCHMARKS = [("ace", "short"), ("ace", "verbose"), ("banking77", "short")]
UNSEEN = {"minds14": "MInDS-14", "atis": "ATIS", "contractnli": "ContractNLI"}
EPS_SMOOTH = 0.01  # A2az probabilities sit on a 0.01 grid with exact zeros
GRID_STEP = 0.01
OWN_QUESTION_TOKENS = 18  # the tokens probe's own 2-option question (same for every tokenizer)
N_BOOT = 2000


@dataclass(frozen=True)
class Model:
    short: str
    name: str
    exp: str
    pricing: str | None
    target: str | None = None  # probe target (configs/probe_targets)
    color: str = "#57606a"
    unseen: Path | None = None
    probe_summaries: tuple[Path, ...] = ()
    hidden_template_file: Path | None = None


MODELS = [
    Model("D1", "Decision-1", "b1_decision1", "decision-1", "decision-1", "#8c959f",
          r19.DECISION1, (D1_DOCS / "summary-decision-1.json",)),
    Model("D1.1", "Decision-1.1", "b1_decision11", "decision-1.1", "decision-1.1", "#0969da",
          D11_DOCS / "unseen-decision-1.1.jsonl", (D11_DOCS / "summary-decision-1.1-probes.json",)),
    Model("A2az", "Azure OpenAI Decisions (GPT-6 Luna)", "a2az_azure_openai_decisions",
          "gpt-6-luna-decisions", "azure-openai-decisions", "#bf3989",
          OUT / "unseen-azure-openai-decisions.jsonl",
          (AZ_DOCS / "summary-azure-openai-decisions.json",
           ROOT / "artifacts" / "probes" / "azure-openai-decisions" / "summary.json"),
          AZ_DOCS / "hidden-template.json"),
]
REFERENCES = [
    Model("A1", "GPT-6 Luna, generate", "a1_gpt6_luna", "gpt-6-luna", color="#1a7f37"),
    Model("A1v", "GPT-6 Luna, verbalized", "a1v_gpt6_luna_verbalized", "gpt-6-luna",
          color="#9a6700"),
    # State-embedding variant: the only S1 run with local predictions. The ACE-only per-field
    # variant (s1_emb_logreg_fields, published 0.844) was not rerun.
    Model("S1", "Embeddings (state) + logistic regression", "s1_emb_logreg", None,
          color="#6e7781"),
]
BY_SHORT = {m.short: m for m in MODELS + REFERENCES}
BY_EXP = {m.exp: m for m in MODELS + REFERENCES}
PAIRS = [("D1", "D1.1"), ("D1", "A2az"), ("D1.1", "A2az")]


# ---------------------------------------------------------------------- statistics
def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (family-wise error), in the input order."""
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: pvals[j])):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def bootstrap_ci(ok: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> list[float]:
    idx = np.random.default_rng(seed).integers(0, len(ok), size=(n_boot, len(ok)))
    means = ok[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def verify_ids(sets: dict[str, set[str]]) -> dict[str, Any]:
    """Example-id sets per model: are they identical, and what does each miss?"""
    union = set().union(*sets.values()) if sets else set()
    common = set.intersection(*sets.values()) if sets else set()
    return {"n": {k: len(v) for k, v in sets.items()}, "common": len(common),
            "identical": all(v == union for v in sets.values()),
            "missing": {k: len(union - v) for k, v in sets.items()}}


def smooth(P: np.ndarray, eps: float = EPS_SMOOTH) -> np.ndarray:
    return (1 - eps) * P + eps / P.shape[1]


def item_nll(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0))


def grid_stats(P: np.ndarray, y: np.ndarray, valid: np.ndarray,
               step: float = GRID_STEP) -> dict[str, Any]:
    """How coarse the returned probabilities are (valid rows only)."""
    V, g = P[valid], y[valid]
    if not len(V):
        return {"share_on_grid": None, "share_exact_zero": None, "gold_prob_zero": 0}
    on_grid = np.abs(V / step - np.round(V / step)) < 1e-6
    return {"share_on_grid": float(on_grid.mean()), "share_exact_zero": float((V == 0).mean()),
            "gold_prob_zero": int((V[np.arange(len(V)), g] == 0).sum())}


def list_price_per_1k(in_mean: float | None, out_mean: float | None, pricing: Any
                      ) -> float | None:
    """USD per 1,000 requests at list price from mean billed tokens per request."""
    if pricing is None or in_mean is None:
        return None
    usd = in_mean * pricing.input + (out_mean or 0.0) * pricing.output
    return usd / pricing.per_tokens * 1000


def score_model(P: np.ndarray, y: np.ndarray, valid: np.ndarray,
                choices: np.ndarray | None = None,
                cal: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
                full: bool = True) -> dict[str, Any]:
    """Unified metrics for one model on one test set. Refusals / errors are uniform rows with
    valid=False and count as wrong. `cal` = (P, y, valid, choices) of the calibration split."""
    raw = evaluate(P, y, valid, preferred=choices)
    ok = predictions(P, valid, choices) == y
    nll_s = item_nll(smooth(P), y)
    out: dict[str, Any] = {
        "n": len(y), "raw": raw, "nll_smoothed": float(nll_s.mean()),
        "accuracy_ci95": bootstrap_ci(ok), "grid": grid_stats(P, y, valid),
        "full_distributions": full,
        "test_cv": cdm.cv_temperature(P, y, valid, choices) if full else None,
        "T": None, "calibrated": None, "calibration_n": 0, "calibration_accuracy": None,
        "_ok": ok, "_nll": nll_s,
    }
    if cal is not None:
        Pc, yc, vc, cc = cal
        out["calibration_n"] = len(yc)
        out["calibration_accuracy"] = float((predictions(Pc, vc, cc) == yc).mean())
        if full and vc.sum() >= 30:
            t = fit_temperature(Pc[vc], yc[vc])
            out["T"] = t
            out["calibrated"] = evaluate(apply_temperature(P, t), y, valid, preferred=choices)
    return out


def paired_family(blocks: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """All model pairs on every dataset, d = b - a, with Holm across the whole family."""
    rows = []
    for ds, sides in blocks.items():
        for a, b in PAIRS:
            if a in sides and b in sides:
                st = cdm.paired_stats(sides[a]["_ok"], sides[b]["_ok"], sides[a]["_nll"],
                                      sides[b]["_nll"])
                rows.append({"dataset": ds, "a": a, "b": b, **st})
    for r, p in zip(rows, holm([r["mcnemar_p"] for r in rows]), strict=True):
        r["holm_p"] = p
    return rows


# ---------------------------------------------------------------------- loading
def pricing_for(name: str | None) -> Any:
    if not name:
        return None
    from edb.config import load_model_config

    try:
        return load_model_config(name).pricing
    except FileNotFoundError:
        return None


def load_preds(dataset: str, exp: str, catalog: str) -> dict[str, Any]:
    test, run, src = cdm.load_side(dataset, exp, catalog, "test")
    cal, cal_run, _ = cdm.load_side(dataset, exp, catalog, "calibration")
    if run and cal_run and \
            run.manifest.get("config_hash") != cal_run.manifest.get("config_hash"):
        cal, cal_run = {}, None
    return {"test": test, "cal": cal, "run": run, "cal_run": cal_run, "source": src}


def bench_label(dataset: str, catalog: str) -> str:
    return f"{'ACE' if dataset == 'ace' else 'BANKING77'} {catalog}"


def compare_benchmark(dataset: str, catalog: str) -> dict[str, Any] | None:
    labels = dataset_labels(dataset)
    loaded = {m.short: load_preds(dataset, m.exp, catalog) for m in MODELS + REFERENCES}
    loaded = {k: v for k, v in loaded.items() if v["test"]}
    if not any(m.short in loaded for m in MODELS):
        return None
    check = verify_ids({k: set(v["test"]) for k, v in loaded.items()})
    ids = sorted(set.intersection(*(set(v["test"]) for v in loaded.values())))
    sides = {}
    for k, v in loaded.items():
        preds = [v["test"][i] for i in ids]
        P, y, valid = to_arrays(preds, labels)
        main = k in {m.short for m in MODELS}
        cal, full = None, main and cdm.full_distributions(preds, labels)
        if main and v["cal"]:
            cp = list(v["cal"].values())
            Pc, yc, vc = to_arrays(cp, labels)
            cal = (Pc, yc, vc, stored_choices(cp, labels))
            full = full and cdm.full_distributions(cp, labels)
        s = score_model(P, y, valid, stored_choices(preds, labels), cal, full)
        m = BY_SHORT[k]
        ops = operational(preds, v["run"]) if v["run"] else {}
        ops["spend_total_usd"] = sum(r.spend_total for r in (v["run"], v["cal_run"]) if r)
        ops["list_usd_per_1k"] = list_price_per_1k(ops.get("input_tokens_mean"),
                                                   ops.get("output_tokens_mean"),
                                                   pricing_for(m.pricing))
        ops["models_seen"] = sorted({str(p.extras.get("model")) for p in preds
                                     if p.extras.get("model")})
        s.update(ops=ops, source=v["source"], role="model" if main else "reference")
        sides[k] = s
    return {"dataset": dataset, "catalog": catalog, "label": bench_label(dataset, catalog),
            "labels": len(labels), "n": len(ids), "ids": check, "sides": sides}


def unseen_matrix(answers: dict[str, dict[str, float] | None], items: list[dict[str, Any]]
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P (n x K) in the items' option order, without renormalising. A missing answer, a refusal
    or empty probabilities gives a uniform row with valid=False (scored wrong)."""
    values = [o["value"] for o in items[0]["options"]]
    K = len(values)
    P = np.full((len(items), K), 1.0 / K)
    y = np.zeros(len(items), dtype=int)
    valid = np.zeros(len(items), dtype=bool)
    for n, item in enumerate(items):
        if [o["value"] for o in item["options"]] != values:
            raise ValueError(f"{item['id']}: option list differs within the dataset")
        y[n] = values.index(item["gold"])
        probs = answers.get(item["id"])
        if probs:
            P[n] = [probs.get(v, 0.0) for v in values]
            valid[n] = True
    return P, y, valid


def unseen_ops(records: list[dict[str, Any]], pricing: Any) -> dict[str, Any]:
    tin = [r["input_tokens"] for r in records if r.get("input_tokens") is not None]
    tout = [r["output_tokens"] for r in records if r.get("output_tokens") is not None]
    lat = [r["latency_ms"] for r in records if r.get("latency_ms") is not None]
    in_mean = float(np.mean(tin)) if tin else None
    out_mean = float(np.mean(tout)) if tout else None
    return {"requests": len(records), "input_tokens_mean": in_mean,
            "output_tokens_mean": out_mean, "input_tokens_total": int(sum(tin)),
            "latency_p50_ms": float(np.percentile(lat, 50)) if lat else None,
            "refusals": sum(r.get("error") == "refusal" for r in records),
            "list_usd_per_1k": list_price_per_1k(in_mean, out_mean, pricing),
            "models_seen": sorted({r["model"] for r in records if r.get("model")})}


def compare_unseen() -> dict[str, dict[str, Any]]:
    items = r19.read_jsonl(r19.ITEMS)
    recs = {m.short: {r["id"]: r for r in r19.read_jsonl(m.unseen)}
            for m in MODELS if m.unseen}
    recs = {k: v for k, v in recs.items() if v}
    out = {}
    for ds, label in UNSEEN.items():
        its = [i for i in items if i["dataset"] == ds]
        sets = {k: {i["id"] for i in its} & set(v) for k, v in recs.items()}
        sets = {k: v for k, v in sets.items() if v}
        if not sets:
            continue
        common = set.intersection(*sets.values())
        its_c = [i for i in its if i["id"] in common]
        check = verify_ids(sets) | {"items": len(its)}
        sides = {}
        for k in sets:
            P, y, valid = unseen_matrix({i: r.get("probabilities") for i, r in recs[k].items()},
                                        its_c)
            s = score_model(P, y, valid)
            s.update(ops=unseen_ops([recs[k][i["id"]] for i in its_c],
                                    pricing_for(BY_SHORT[k].pricing)),
                     source=str(BY_SHORT[k].unseen.relative_to(ROOT).as_posix()), role="model")
            sides[k] = s
        out[ds] = {"dataset": ds, "catalog": "unseen", "label": f"{label} (unseen)",
                   "labels": len(its[0]["options"]), "n": len(its_c), "ids": check,
                   "sides": sides}
    return out


# ---------------------------------------------------------------------- mechanics
def load_json(*paths: Path) -> dict[str, Any] | None:
    for p in paths:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def hidden_template(summary: dict[str, Any] | None, override: dict[str, Any] | None
                    ) -> dict[str, Any] | None:
    """Billed tokens beyond the state and the probe's own question: the modal billed-minus-state
    offset under the best-fitting tokenizer, minus OWN_QUESTION_TOKENS (18 under the Qwen,
    Gemma and o200k tokenizers alike). The Azure study's hidden-template.json applies the same
    method with tiktoken, which the edb probe runner does not load."""
    if override:
        best = override["best_tokenizer"]
        return {"tokens": override["hidden_template_tokens"],
                "billed_beyond_state": override["non_state_tokens"], "tokenizer": best,
                "exact_fit": override["tokenizers"][best]["exact_fit_fraction"]}
    tok = cdm._get(summary, "probes.tokens.result") or {}
    best = tok.get("best_tokenizer")
    fit = (tok.get("tokenizer_fits") or {}).get(best) or {}
    if fit.get("hidden_prompt_tokens") is None:
        return None
    return {"tokens": fit["hidden_prompt_tokens"] - OWN_QUESTION_TOKENS,
            "billed_beyond_state": fit["hidden_prompt_tokens"], "tokenizer": best,
            "exact_fit": fit.get("exact_fit_fraction")}


def multiq_billing(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Standard multi_question probe (same 16 items for every model): extra billed tokens when
    a second question shares the request. About the second question's own text means the
    state and template are billed once; about q2's whole bill means billed per question."""
    by: dict[str, dict[str, int]] = defaultdict(dict)
    for r in records:
        tok = (r.get("response") or {}).get("input_tokens")
        if not r.get("error") and tok is not None:
            by[r["item_id"]][r["variant"]] = tok
    full = [d for d in by.values() if {"q1", "q2", "q1q2", "q1q1"} <= set(d)]
    if not full:
        return None
    return {"items": len(full),
            "q1_tokens_median": statistics.median(d["q1"] for d in full),
            "extra_tokens_q2_median": statistics.median(d["q1q2"] - d["q1"] for d in full),
            "extra_tokens_q1_copy_median": statistics.median(d["q1q1"] - d["q1"] for d in full),
            "extra_share_of_q2_alone_median": statistics.median(
                (d["q1q2"] - d["q1"]) / d["q2"] for d in full)}


def a2az_refusals_by_options(az_dir: Path) -> dict[int, dict[str, int]]:
    """A2az refusals with option_NNN choices, from its tokens, limits and latency probes. The
    latency records drop answers; a refusal bills exactly 17 input tokens (all 5 refusals that
    kept their answer did), so it is identified by that."""
    out: dict[int, dict[str, int]] = defaultdict(lambda: {"calls": 0, "refusals": 0})
    for name in ("tokens", "limits", "latency"):
        for r in r19.read_jsonl(az_dir / f"{name}.jsonl"):
            case = r.get("case", "")
            if r.get("status") != 200 or not case.startswith("choices_") or \
                    not case.removeprefix("choices_").isdigit():
                continue
            k = int(case.removeprefix("choices_"))
            if "answers" in r and r["answers"] is not None:
                refused = any(a.get("type") == "refusal" for a in r["answers"])
            else:
                refused = (r.get("usage") or {}).get("input_tokens") == 17
            out[k]["calls"] += 1
            out[k]["refusals"] += int(refused)
    return dict(sorted(out.items()))


def a2az_extended(mech: dict[str, Any] | None, az_dir: Path) -> dict[str, Any] | None:
    """The Azure study's mechanics.json mapped onto decision_extended_probes' summary shape."""
    if not mech:
        return None
    rows = mech.get("latency", {}).get("rows", [])
    scores = (mech.get("scores") or {}).get("mean_abs_err_by_levels") or {}
    pooled: dict[str, list[float]] = defaultdict(list)
    for d in scores.values():
        for k, v in d.items():
            if k != "n":
                pooled[k].append(v)
    return {"target": "azure-openai-decisions", "limits": mech.get("limits"),
            "latency": {"rows": rows},
            "refusals_by_options": a2az_refusals_by_options(az_dir),
            "scores": {"best_formula": min(pooled, key=lambda k: np.mean(pooled[k]))
                       if pooled else None,
                       "n_answers": (mech.get("scores") or {}).get("n_answers"),
                       "statuses": ["200"]}}


def common_slope(series: str, key: str, ext_by: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Endpoint slope per model over the x values every model measured (like-for-like)."""
    rows = {k: [r for r in (e.get("latency") or {}).get("rows", []) if r["series"] == series]
            for k, e in ext_by.items()}
    rows = {k: v for k, v in rows.items() if v}
    if not rows:
        return {}
    xs = set.intersection(*({r["x"] for r in v if r.get(key) is not None}
                            for v in rows.values()))
    return {k: ext.slope([r for r in v if r["x"] in xs], key) for k, v in rows.items()} | \
        {"_x": sorted(xs)}


def latency_ratio(e: dict[str, Any], series: str, lo: Any, hi: Any) -> float | None:
    med = {r["x"]: r.get("median_ms") for r in (e.get("latency") or {}).get("rows", [])
           if r["series"] == series}
    if not med.get(lo) or med.get(hi) is None:
        return None
    return round(med[hi] / med[lo], 2)


def extended_rows(ext_by: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    cols = list(ext_by)
    rows = []

    def row(label: str, values: dict[str, Any]) -> None:
        rows.append({"probe": label, **{k: values.get(k) for k in cols}})

    ks = sorted({int(k) for e in ext_by.values() for k in (e.get("refusals_by_options") or {})})
    for k in ks:
        vals = {}
        for m, e in ext_by.items():
            c = (e.get("refusals_by_options") or {}).get(k) or \
                (e.get("refusals_by_options") or {}).get(str(k))
            if c:
                calls = c.get("calls", c.get("ok"))
                vals[m] = f"{c['refusals']}/{calls}"
        row(f"refusals, {k} options named option_NNN (refused/calls)", vals)
    for series, key, unit in (("questions", "input_tokens", "billed tokens per extra question"),
                              ("choices", "input_tokens", "billed tokens per extra option")):
        sl = common_slope(series, key, ext_by)
        if sl:
            row(f"{unit} (x = {', '.join(map(str, sl['_x']))})",
                {k: round(v, 2) if v is not None else None for k, v in sl.items() if k != "_x"})
    # Latency as a ratio to each model's own smallest request: the probe runs were separate
    # sessions, so absolute milliseconds are not comparable (the latency A/B is).
    for series in ("choices", "questions", "input_paras"):
        xs = common_slope(series, "median_ms", ext_by).get("_x") or []
        if len(xs) >= 2:
            lo, hi = xs[0], xs[-1]
            row(f"latency ratio, {series} {hi} vs {lo} (median, own probe session)",
                {k: latency_ratio(e, series, lo, hi) for k, e in ext_by.items()})
    row("score questions: HTTP statuses", {k: ", ".join((e.get("scores") or {}).get(
        "statuses", [])) or None for k, e in ext_by.items()})
    row("score confidence: best-fitting formula", {k: (e.get("scores") or {}).get("best_formula")
                                                   for k, e in ext_by.items()})
    return rows


LIMIT_ALIASES = {"choices_empty_string": "choices_empty_value", "input_empty": "state_empty"}
# Absolute milliseconds from probe runs in different sessions; only the latency A/B compares.
CROSS_SESSION_LATENCY = {"forensics: probe latency p50 ms", "cardinality: latency ms per option"}
# Long-options probe (16 BANKING77 items, 4 options, ~1.6K tokens of filler per description):
# the intent name is at the start or after the filler at the end of each description.
EXTRA_PROBE_KEYS = [
    ("long options: accuracy, intent at start of ~1.6K-token descriptions (n = 16)",
     "probes.long_options.result.per_variant.start_150.accuracy"),
    ("long options: accuracy, intent at end of ~1.6K-token descriptions (n = 16)",
     "probes.long_options.result.per_variant.end_150.accuracy"),
]


def limits_rows(ext_by: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    table: dict[str, dict[str, str]] = {}
    for m, e in ext_by.items():
        for r in e.get("limits") or []:
            case = LIMIT_ALIASES.get(r["case"], r["case"])
            table.setdefault(case, {})[m] = r["result"][:90]
    return [{"case": c, **{m: v.get(m) for m in ext_by}} for c, v in table.items()]


def compare_mechanics() -> dict[str, Any]:
    summaries = {m.short: load_json(*m.probe_summaries) for m in MODELS}
    hidden = {m.short: hidden_template(summaries[m.short], load_json(m.hidden_template_file)
                                       if m.hidden_template_file else None) for m in MODELS}
    probes = [{"probe": label, **{k: cdm._get(s, path) if s else None
                                  for k, s in summaries.items()}}
              for label, path in cdm.PROBE_KEYS + EXTRA_PROBE_KEYS
              if label not in CROSS_SESSION_LATENCY]
    probes.insert(8, {"probe": "tokens: hidden template tokens (billed beyond state and own "
                               "question; best-fitting tokenizer)",
                      **{k: f"{h['tokens']} ({h['tokenizer']}, {h['exact_fit']:.0%} of states "
                            f"fit exactly)" if h else None
                         for k, h in hidden.items()}})
    art = get_settings().artifacts_dir
    multiq = {m.short: multiq_billing(r19.read_jsonl(
        art / "probes" / m.target / "multi_question.jsonl")) for m in MODELS}
    ext_by = {m.short: e for m in MODELS
              if (e := load_json(OUT / f"extended-probes-{m.target}.json"))}
    az = a2az_extended(load_json(AZ_DOCS / "mechanics.json"), art / "azure_decisions")
    if az:
        ext_by["A2az"] = az
    ext_by = {m.short: ext_by[m.short] for m in MODELS if m.short in ext_by}
    return {"summaries_found": {k: v is not None for k, v in summaries.items()},
            "hidden_template": hidden, "probes": probes, "multiq_billing": multiq,
            "extended": ext_by, "extended_rows": extended_rows(ext_by) if ext_by else [],
            "limits_rows": limits_rows(ext_by) if ext_by else []}


# ---------------------------------------------------------------------- latency A/B
def latency_ab_rows(ab: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not ab:
        return []
    rows = []
    for ds, d in ab.get("datasets", {}).items():
        for exp, s in d.get("by_experiment", {}).items():
            r = s.get(f"ratio_vs_{ab.get('reference')}") or {}
            rows.append({"dataset": ds, "model": BY_EXP[exp].short if exp in BY_EXP else exp,
                         "n": s.get("n"), "p50 ms": s.get("p50_ms"), "p95 ms": s.get("p95_ms"),
                         "mean ms": s.get("mean_ms"), "refusals": s.get("refusals"),
                         "errors": s.get("errors"),
                         "median ratio vs A2az": r.get("median_ratio"),
                         "ratio 95% CI": f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]"
                         if r.get("ci_low") is not None else None})
    return rows


def latency_pair_rows(ab: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Paired per-item latency ratios (b / a) for the three model pairs, from the same A/B.
    The A/B stores each pair in one direction; the inverse ratio inverts the median and CI."""
    rows = []
    for ds, d in (ab or {}).get("datasets", {}).items():
        pw = d.get("pairwise", {})
        for a, b in PAIRS:
            ea, eb = BY_SHORT[a].exp, BY_SHORT[b].exp
            if (r := pw.get(f"{eb}_over_{ea}")):
                med, lo, hi = r["median_ratio"], r["ci_low"], r["ci_high"]
            elif (r := pw.get(f"{ea}_over_{eb}")):
                med, lo, hi = 1 / r["median_ratio"], 1 / r["ci_high"], 1 / r["ci_low"]
            else:
                continue
            rows.append({"dataset": ds, "pair (b / a)": f"{b} / {a}", "n pairs": r["n_pairs"],
                         "median ratio b / a": round(med, 3), "95% CI": f"[{lo:.2f}, {hi:.2f}]",
                         "b faster by (×)": round(1 / med, 2)})
    return rows


# ---------------------------------------------------------------------- tables
_f = cdm._f


def _table(rows: list[dict[str, Any]]) -> str:
    """cdm._table with '|' escaped inside cells (probe error strings can contain it)."""
    return cdm._table([{k: v.replace("|", "/") if isinstance(v, str) else v
                        for k, v in r.items()} for r in rows])


def _ci(s: dict[str, Any]) -> str:
    lo, hi = s["accuracy_ci95"]
    return f"{s['raw']['accuracy']:.3f} [{lo:.3f}, {hi:.3f}]"


def accuracy_rows(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cols = [m.short for m in MODELS + REFERENCES
            if any(m.short in b["sides"] for b in blocks)]
    return [{"dataset": b["label"], "n": b["n"],
             **{c: _ci(b["sides"][c]) if c in b["sides"] else None for c in cols}}
            for b in blocks]


def paired_rows(family: list[dict[str, Any]], labels: dict[str, str]) -> list[dict[str, Any]]:
    return [{"dataset": labels[r["dataset"]], "pair (b - a)": f"{r['b']} - {r['a']}",
             "n": r["n"],
             "Δacc [95% CI]": f"{r['d_acc']:+.3f} [{r['d_acc_ci95'][0]:+.3f}, "
                              f"{r['d_acc_ci95'][1]:+.3f}]",
             "only a right": r["only_old_correct"], "only b right": r["only_new_correct"],
             "McNemar p": f"{r['mcnemar_p']:.2g}", "Holm p": f"{r['holm_p']:.2g}",
             "significant (Holm, 0.05)": "yes" if r["holm_p"] < 0.05 else "no",
             "Δ smoothed NLL [95% CI]": f"{r['d_nll']:+.3f} [{r['d_nll_ci95'][0]:+.3f}, "
                                        f"{r['d_nll_ci95'][1]:+.3f}]"}
            for r in family]


def _model_sides(blocks: list[dict[str, Any]], role: str = "model"):
    for b in blocks:
        for m in MODELS + REFERENCES:
            s = b["sides"].get(m.short)
            if s and s["role"] == role:
                yield b, m, s


def calibration_rows(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for b, m, s in _model_sides(blocks):
        cal, cv, raw = s["calibrated"] or {}, s["test_cv"] or {}, s["raw"]
        gap = s["calibration_accuracy"] - raw["accuracy"] \
            if s["calibration_accuracy"] is not None else None
        rows.append({"dataset": b["label"], "model": m.short, "ECE": raw["ece"],
                     "NLL raw": raw["nll"], "NLL smoothed": s["nll_smoothed"],
                     "Brier": raw["brier"], "T (cal split)": s["T"],
                     "ECE after T (cal)": cal.get("ece"), "T (test CV)": cv.get("T_median"),
                     "ECE after T (test CV)": cv.get("ece"),
                     "cal acc": s["calibration_accuracy"], "test acc": raw["accuracy"],
                     "cal - test": gap})
    return rows


def grid_rows(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"dataset": b["label"], "model": m.short,
             "share of probabilities on 0.01 grid": s["grid"]["share_on_grid"],
             "share exactly 0": s["grid"]["share_exact_zero"],
             "items with P(gold) = 0": s["grid"]["gold_prob_zero"],
             "refusals / errors": s["raw"]["errors"]}
            for b, m, s in _model_sides(blocks)]


def selective_rows(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"dataset": b["label"], "model": m.short, "accuracy": s["raw"]["accuracy"],
             "acc@90": s["raw"]["acc@90"], "acc@80": s["raw"]["acc@80"],
             "AURC": s["raw"]["aurc"], "mean confidence": s["raw"]["mean_confidence"]}
            for b, m, s in _model_sides(blocks)]


def cost_rows(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for role in ("model", "reference"):
        for b, m, s in _model_sides(blocks, role):
            o = s["ops"]
            if o.get("input_tokens_mean") is None and o.get("cost_per_1k_usd") is None:
                continue
            rows.append({"dataset": b["label"], "model": m.short,
                         "input tokens / request": o.get("input_tokens_mean"),
                         "output tokens / request": o.get("output_tokens_mean"),
                         "list $ / 1k requests": _usd(o.get("list_usd_per_1k")),
                         "logged $ / 1k requests": _usd(o.get("cost_per_1k_usd"))})
    return rows


def _usd(v: float | None) -> str | None:
    return None if v is None else f"{v:.4f}"


TOKEN_PROBES = {"tokens: billed tokens for 'hello'": "billed tokens for 'hello'",
                "cardinality: tokens per option": "marginal billed tokens per option",
                "cardinality: tokens at k=0": "billed tokens at 0 options"}


def token_rows(mech: dict[str, Any]) -> list[dict[str, Any]]:
    """Token mechanics from the standard probes (identical requests for every model)."""
    cols = [m.short for m in MODELS]
    rows = [{"metric": "hidden template tokens (same method for all)",
             **{k: (mech["hidden_template"].get(k) or {}).get("tokens") for k in cols}}]
    rows += [{"metric": TOKEN_PROBES[r["probe"]], **{k: r.get(k) for k in cols}}
             for r in mech["probes"] if r["probe"] in TOKEN_PROBES]
    mq = mech["multiq_billing"]
    rows.append({"metric": "extra billed tokens for a 2nd question (median)",
                 **{k: (mq.get(k) or {}).get("extra_tokens_q2_median") for k in cols}})
    return rows


def pricing_rows() -> list[dict[str, Any]]:
    rows = []
    for m in MODELS + REFERENCES:
        p = pricing_for(m.pricing)
        if m.pricing is None:
            continue
        rows.append({"model": m.short, "pricing config": m.pricing,
                     "input $/1M": p.input if p else None,
                     "output $/1M": p.output if p else None,
                     "source": (p.source or "").replace("\n", " ").replace("|", "/")
                     if p else "config missing"})
    return rows


def csv_rows(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for role in ("model", "reference"):
        for b, m, s in _model_sides(blocks, role):
            raw, cal, cv, o = s["raw"], s["calibrated"] or {}, s["test_cv"] or {}, s["ops"]
            rows.append({
                "dataset": b["label"], "model": m.short, "model_name": m.name, "role": role,
                "n": s["n"], "errors": raw["errors"], "accuracy": raw["accuracy"],
                "accuracy_ci_low": s["accuracy_ci95"][0],
                "accuracy_ci_high": s["accuracy_ci95"][1], "macro_f1": raw["macro_f1"],
                "ece": raw["ece"], "nll": raw["nll"], "nll_smoothed": s["nll_smoothed"],
                "brier": raw["brier"], "T_cal": s["T"], "ece_after_T_cal": cal.get("ece"),
                "T_test_cv": cv.get("T_median"), "ece_after_T_test_cv": cv.get("ece"),
                "calibration_accuracy": s["calibration_accuracy"],
                "acc_at_90": raw["acc@90"], "acc_at_80": raw["acc@80"], "aurc": raw["aurc"],
                "share_on_0.01_grid": s["grid"]["share_on_grid"],
                "share_exact_zero": s["grid"]["share_exact_zero"],
                "input_tokens_mean": o.get("input_tokens_mean"),
                "output_tokens_mean": o.get("output_tokens_mean"),
                "list_usd_per_1k": o.get("list_usd_per_1k"),
                "logged_usd_per_1k": o.get("cost_per_1k_usd"),
            })
    return rows


# ---------------------------------------------------------------------- charts
def _save(fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_accuracy(blocks: list[dict[str, Any]], path: Path) -> None:
    x = np.arange(len(blocks))
    w = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(1.7 * len(blocks) + 2, 4.2))
    for j, m in enumerate(MODELS):
        acc = [b["sides"][m.short]["raw"]["accuracy"] if m.short in b["sides"] else np.nan
               for b in blocks]
        ci = np.array([b["sides"][m.short]["accuracy_ci95"] if m.short in b["sides"]
                       else [np.nan, np.nan] for b in blocks])
        err = np.abs(ci.T - np.array(acc))
        ax.bar(x - 0.4 + w * (j + 0.5), acc, w, yerr=err, capsize=2, color=m.color,
               label=m.short)
    for r, marker in zip(REFERENCES, ("x", "+", "_"), strict=True):
        acc = [b["sides"][r.short]["raw"]["accuracy"] if r.short in b["sides"] else np.nan
               for b in blocks]
        if not np.all(np.isnan(acc)):
            ax.scatter(x + 0.45, acc, marker=marker, color=r.color, s=50, zorder=3,
                       label=f"{r.short} (reference)")
    ax.set_xticks(x, [b["label"] for b in blocks], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("test accuracy (95% bootstrap CI)")
    ax.set_title("Accuracy on identical test items")
    ax.legend(fontsize=7, loc="upper center", ncol=6, frameon=False)
    _save(fig, path)


def plot_reliability(blocks: list[dict[str, Any]], path: Path) -> None:
    cols = 3
    rows = -(-len(blocks) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.4 * rows), squeeze=False)
    for ax, b in zip(axes.flat, blocks, strict=False):
        for m in MODELS:
            if m.short not in b["sides"]:
                continue
            res = b["sides"][m.short]["raw"]
            bins = [v for v in res["reliability"] if v["count"] >= 5]
            ax.plot([v["confidence"] for v in bins], [v["accuracy"] for v in bins], "o-",
                    ms=3, color=m.color, label=f"{m.short} ECE={res['ece']:.3f}")
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
        ax.set_title(b["label"], fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("confidence", fontsize=8)
        ax.legend(fontsize=7, loc="upper left")
    for ax in axes.flat[len(blocks):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy")
    fig.suptitle("Reliability (raw probabilities, 15 bins, bins with >= 5 items)", fontsize=10)
    _save(fig, path)


def plot_risk_coverage(blocks: list[dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, len(blocks), figsize=(3.6 * len(blocks), 3.5), squeeze=False)
    for ax, b in zip(axes[0], blocks, strict=True):
        for m in MODELS:
            if m.short not in b["sides"]:
                continue
            res = b["sides"][m.short]["raw"]
            pts = res["risk_coverage"]
            ax.plot([p["coverage"] for p in pts], [p["risk"] for p in pts], color=m.color,
                    label=f"{m.short} AURC={res['aurc']:.3f}")
        for c in (0.8, 0.9):
            ax.axvline(c, color="grey", lw=0.5, ls=":")
        ax.set_title(b["label"], fontsize=9)
        ax.set_xlabel("coverage")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=7, loc="upper left")
    axes[0][0].set_ylabel("risk (error rate among answered)")
    _save(fig, path)


def plot_tradeoffs(blocks: list[dict[str, Any]], ab: dict[str, Any] | None, path: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    markers = {"ACE short": "o", "ACE verbose": "s", "BANKING77 short": "^"}
    for b in blocks:
        if b["label"] not in markers:
            continue
        for m in MODELS + REFERENCES[:2]:
            s = b["sides"].get(m.short)
            if not s or s["ops"].get("list_usd_per_1k") is None:
                continue
            a1.scatter(s["ops"]["list_usd_per_1k"], s["raw"]["accuracy"], color=m.color,
                       marker=markers[b["label"]], s=45)
            a1.annotate(m.short, (s["ops"]["list_usd_per_1k"], s["raw"]["accuracy"]),
                        fontsize=6, xytext=(3, 3), textcoords="offset points")
    a1.set_xscale("log")
    a1.set_xlabel("list price, $ per 1k requests (log)")
    a1.set_ylabel("test accuracy")
    a1.set_title("Accuracy vs cost (o ACE short, s ACE verbose, ^ BANKING77)", fontsize=9)
    acc = {(b["dataset"], m.short): b["sides"][m.short]["raw"]["accuracy"]
           for b in blocks if b["catalog"] == "short" for m in MODELS + REFERENCES
           if m.short in b["sides"]}
    plotted = False
    for ds, d in (ab or {}).get("datasets", {}).items():
        for exp, st in d.get("by_experiment", {}).items():
            m = BY_EXP.get(exp)
            if not m or (ds, m.short) not in acc or st.get("p50_ms") is None:
                continue
            a2.scatter(st["p50_ms"], acc[(ds, m.short)], color=m.color,
                       marker="o" if ds == "ace" else "^", s=45)
            a2.annotate(m.short, (st["p50_ms"], acc[(ds, m.short)]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
            plotted = True
    if not plotted:
        a2.text(0.5, 0.5, "same-session latency A/B not available", ha="center",
                transform=a2.transAxes)
    a2.set_xlabel("p50 latency, ms (same-session A/B, concurrency 1)")
    a2.set_ylabel("test accuracy (short catalog)")
    a2.set_title("Accuracy vs latency (o ACE short, ^ BANKING77)", fontsize=9)
    _save(fig, path)


# ---------------------------------------------------------------------- report
JSON_DROP = {"risk_coverage"}  # full curves are plotted; AURC and acc@coverage stay in JSON


def _strip(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items()
                if not str(k).startswith("_") and k not in JSON_DROP}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def spend_new_runs(unseen: dict[str, Any], mech: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    a2az = next(m for m in MODELS if m.short == "A2az")
    recs = r19.read_jsonl(a2az.unseen)
    p = pricing_for(a2az.pricing)
    if recs and p:
        out["A2az unseen sets"] = {"requests": len(recs), "usd": sum(
            (r.get("input_tokens") or 0) * p.input + (r.get("output_tokens") or 0) * p.output
            for r in recs) / p.per_tokens}
    for k, e in mech["extended"].items():
        if e.get("requests") is not None:
            out[f"{k} extended probes"] = {"requests": e["requests"], "usd": e.get("spend_usd")}
    out["total_usd"] = sum(v["usd"] or 0 for v in out.values())
    return out


def write_report(blocks: list[dict[str, Any]], family: list[dict[str, Any]],
                 mech: dict[str, Any], ab: dict[str, Any] | None, spend: dict[str, Any]) -> str:
    labels = {b["dataset"] if b["catalog"] == "unseen" else f"{b['dataset']}:{b['catalog']}":
              b["label"] for b in blocks}
    md = ["# Decision-1 vs Decision-1.1 vs Azure OpenAI Decisions: comparison tables", "",
          "Generated by `uv run python scripts/compare_models.py`; see README.md for the "
          "write-up. Models: " + "; ".join(f"**{m.short}** = {m.name} (`{m.exp}`)"
                                           for m in MODELS)
          + ". Reference rows (not in the test family): "
          + "; ".join(f"{r.short} = {r.name}" for r in REFERENCES) + ".", "",
          "## Test sets", "", _table([{
              "dataset": b["label"], "options": b["labels"], "n (common)": b["n"],
              "ids identical across models": "yes" if b["ids"]["identical"] else "no",
              **{f"n {m.short}": b["ids"]["n"].get(m.short) for m in MODELS + REFERENCES}}
              for b in blocks]), "",
          "## Accuracy (95% bootstrap CI)", "", _table(accuracy_rows(blocks)), "",
          "Refusals and errors count as wrong ("
          + ", ".join(f"{m.short} {b['label']}: {s['raw']['errors']}"
                      for role in ("model", "reference") for b, m, s in _model_sides(blocks, role)
                      if s["raw"]["errors"]) + ").", "",
          f"## Paired tests ({len(family)} comparisons, Holm-corrected)", "",
          _table(paired_rows(family, labels)), "",
          "Δ = b − a on identical items (positive Δacc: b is more accurate). Exact McNemar "
          "on the discordant items; Holm controls the family-wise error across all rows. "
          f"Δ smoothed NLL uses ε = {EPS_SMOOTH} for every model, so A2az's exact zeros do not "
          "dominate (negative: b assigns more probability to the gold label).", "",
          "## Calibration (one method for every model)", "", _table(calibration_rows(blocks)),
          "", "ECE: 15 equal-width bins on max-probability confidence. NLL raw clips P(gold) "
          f"at 1e-12; NLL smoothed uses (1 − ε) p + ε / K with ε = {EPS_SMOOTH}. T (cal split): "
          "temperature fitted on each model's calibration split (train-derived) and applied to "
          "test. T (test CV): median T over 5 folds fitted on the test split itself, ECE on the "
          "held-out folds; this removes the calibration → test shift. T > 1: overconfident. "
          "Unseen sets have no calibration split. cal − test: accuracy on the calibration "
          "split minus test accuracy.", "",
          "### Probability resolution", "", _table(grid_rows(blocks)), "",
          "A2az returns probabilities on a 0.01 grid with many exact zeros, so its raw NLL is "
          "dominated by the items whose gold label got exactly 0 (each costs −log 1e-12 ≈ 27.6); "
          "compare NLL smoothed instead.", "",
          "## Selective prediction", "", _table(selective_rows(blocks)), "",
          "acc@90 / acc@80: accuracy on the 90% / 80% most confident items (ties shared pro "
          "rata). AURC: area under the risk-coverage curve (lower is better).", "",
          "## Cost and tokens", "", _table(cost_rows(blocks)), "",
          "List price: mean billed tokens per request × the uncached input and output prices "
          "below. Logged: the cost the run recorded per request (A1/A1v include reasoning "
          "tokens; A2az includes prompt caching: the short ACE run wrote ≥ 1,024-token inputs "
          "to the cache at 1.25× and the verbose run read them at 10%).", "",
          _table(pricing_rows()), "",
          "**The A2az price is an assumption, unverified on Azure billing**: Azure lists no "
          "separate Decisions meter, so the gpt-6-luna input meter is assumed and output tokens "
          "are assumed free (OpenAI's Decisions pricing rule).", "",
          "### Token mechanics (standard probes, identical requests)", "",
          _table(token_rows(mech)), "",
          "Hidden template: the constant billed-minus-state offset under the best-fitting "
          f"tokenizer minus the probe's own {OWN_QUESTION_TOKENS}-token question; the same "
          "method for every model.", ""]
    if ab:
        md += ["## Latency (same-session A/B only)", "", _table(latency_ab_rows(ab)), "",
               "### Paired latency ratios", "", _table(latency_pair_rows(ab)), "",
               "Median of per-item ratios with a bootstrap 95% CI (from the A/B summary); "
               "below 1: b is faster.", "",
               f"Source: {AZ_DOCS.relative_to(ROOT).as_posix()}/latency-ab.json: "
               + str(ab.get("note", "")).rstrip(". ") + ". Every example is sent to every "
               "model back to back (one request in flight). Do not compare with the October "
               "latency numbers.", ""]
    else:
        md += ["## Latency", "", "_same-session latency A/B not available yet_", ""]
    md += ["## Mechanics: standard probes", "", _table(mech["probes"]), "",
           "Hidden template: the constant billed-minus-state offset under the best-fitting "
           f"tokenizer minus the probe's own {OWN_QUESTION_TOKENS}-token question; the same "
           "method for every model.", "",
           "### Multi-question billing (standard multi_question probe, same 16 items)", "",
           _table([{"model": k, **(v or {})} for k, v in mech["multiq_billing"].items()
                   if v]), "",
           "extra tokens q2: billed tokens of q1+q2 minus q1 alone. A value near the second "
           "question's own text means the state and template are billed once per request; "
           "extra share of q2 alone near 1 would mean everything is billed per question.", ""]
    if mech["extended_rows"]:
        md += ["## Mechanics: extended probes", "", _table(mech["extended_rows"]), "",
               "Decision models: scripts/decision_extended_probes.py (option_NNN choices, "
               "yes/no questions, fresh ~45-token paragraphs). A2az: the Azure study's "
               "mechanics.json (same request shapes; its questions are predicates, its refusal "
               "counts pool the tokens, limits and latency probes). Slopes are endpoint slopes "
               "over the x values every model measured. D1 and D1.1 bill the option and question "
               "series identically (same token counts at every x, different model ids).", "",
               "### Limits", "", _table(mech["limits_rows"]), ""]
        if not (mech["extended"].get("D1") or {}).get("limits"):
            md += ["Decision-1 limits (docs/results/2026-10-20-decision1-probes, finding 5; not "
                   "re-probed): 2–255 options and 2–10 score levels (HTTP 400 outside), at most "
                   "255 questions (HTTP 422 at 256).", ""]
    md += ["## Spend of the runs added by this comparison", "", _table(
        [{"run": k, "requests": v["requests"], "USD": v["usd"]}
         for k, v in spend.items() if k != "total_usd"]
        + [{"run": "total", "requests": None, "USD": spend["total_usd"]}]), ""]
    return "\n".join(md)


def run_compare() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    benches = [b for ds, cat in BENCHMARKS if (b := compare_benchmark(ds, cat))]
    unseen = compare_unseen()
    blocks = benches + list(unseen.values())
    if not blocks:
        print("no runs found")
        return 1
    family = paired_family({b["dataset"] if b["catalog"] == "unseen"
                            else f"{b['dataset']}:{b['catalog']}": b["sides"] for b in blocks})
    mech = compare_mechanics()
    ab = load_json(AZ_DOCS / "latency-ab.json")
    spend = spend_new_runs(unseen, mech)

    (OUT / "comparison.md").write_text(write_report(blocks, family, mech, ab, spend),
                                       encoding="utf-8")
    rows = csv_rows(blocks)
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    metrics = {"models": {m.short: {"name": m.name, "experiment": m.exp} for m in MODELS},
               "references": {m.short: {"name": m.name, "experiment": m.exp}
                              for m in REFERENCES},
               "eps_smooth": EPS_SMOOTH, "datasets": blocks, "paired": family,
               "mechanics": mech, "latency_ab": ab, "spend_new_runs": spend}
    (OUT / "metrics.json").write_text(json.dumps(cdm._jsonable(_strip(metrics)), indent=1)
                                      + "\n", encoding="utf-8")
    plot_accuracy(blocks, OUT / "accuracy.png")
    plot_reliability(blocks, OUT / "reliability.png")
    plot_risk_coverage(benches, OUT / "risk_coverage.png")
    plot_tradeoffs(benches, ab, OUT / "accuracy_vs_cost_latency.png")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(blocks)} datasets, {len(family)} paired tests)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("compare")
    u = sub.add_parser("unseen")
    u.add_argument("--target", required=True, help="configs/probe_targets/<name>")
    u.add_argument("--pause", type=float, default=0.3, help="seconds between requests")
    args = parser.parse_args()
    if args.cmd == "unseen":
        asyncio.run(cdm.query_unseen(args.target, args.pause, out_dir=OUT))
        return 0
    return run_compare()


if __name__ == "__main__":
    raise SystemExit(main())
