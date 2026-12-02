"""Microsoft-Decision-1.1 vs. Decision-1: rerun the key benchmarks and compare.

    unseen   query a decision model once per R19 unseen item (MInDS-14, ATIS, ContractNLI)
             -> docs/results/2026-12-01-decision-1.1/unseen-<target>.jsonl (resumable)
    compare  Decision-1.1 runs (artifacts) vs. Decision-1 (artifacts if present, otherwise
             the committed compact references in configs/reference/ and published leaderboard
             values) -> comparison.md, comparison.csv, metrics.json and charts in the folder

Decision-1.1 runs come from `scripts/run_experiment.py --experiment b1_decision11`, probes from
`scripts/run_probes.py --target decision-1.1` and the latency A/B from `scripts/run_latency.py`
(see docs/results/2026-12-01-decision-1.1/README.md for the full plan).

Usage:
    python scripts/compare_decision_models.py unseen --target decision-1.1
    python scripts/compare_decision_models.py compare
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest, spearmanr  # noqa: E402

from edb.calibration.metrics import evaluate  # noqa: E402
from edb.calibration.temperature import apply_temperature, fit_temperature  # noqa: E402
from edb.datasets.store import dataset_labels  # noqa: E402
from edb.reporting.collect import (  # noqa: E402
    load_run_split,
    operational,
    stored_choices,
    to_arrays,
)
from edb.reporting.compare import compare as agreement_stats  # noqa: E402
from edb.reporting.compare import load_reference  # noqa: E402
from edb.schemas import Prediction  # noqa: E402
from edb.settings import get_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import r19_unseen_eval as r19  # noqa: E402

OUT = ROOT / "docs" / "results" / "2026-12-01-decision-1.1"
REFERENCE = ROOT / "configs" / "reference"
PUBLISHED = ROOT / "docs" / "results" / "2026-10-14-c-series-banking77"
D1_PROBES = ROOT / "docs" / "results" / "2026-10-20-decision1-probes" / "summary-decision-1.json"
OLD, NEW = "b1_decision1", "b1_decision11"
NAMES = {OLD: "Decision-1", NEW: "Decision-1.1"}
BENCHMARKS = [("ace", "verbose"), ("ace", "short"), ("banking77", "short")]
LATENCY_CATALOG = ("ace", "short")
UNSEEN_LABELS = {"minds14": "MInDS-14", "atis": "ATIS", "contractnli": "ContractNLI"}
N_BOOT = 2000


# ---------------------------------------------------------------------- unseen
def unseen_path(target: str, out_dir: Path = OUT) -> Path:
    return out_dir / f"unseen-{target}.jsonl"


def unseen_record(item_id: str, r: Any) -> dict[str, Any]:
    a = r.answers["decision"]
    rec = {"id": item_id, "probabilities": a.probabilities, "input_tokens": r.input_tokens,
           "output_tokens": r.output_tokens, "latency_ms": round(r.latency_ms, 1),
           "model": r.model}
    if a.type != "choice" or not a.probabilities:  # e.g. an Azure OpenAI Decisions refusal
        rec.update(type=a.type, error=a.type if a.type == "refusal" else "no probabilities")
    return rec


async def query_unseen(target: str, pause_s: float, out_dir: Path = OUT) -> None:
    """Same requests as r19_unseen_eval.query_decision1, for any decision probe target."""
    import httpx
    from azure.core.exceptions import ClientAuthenticationError

    from edb.probing.api import DecisionRequest
    from edb.probing.clients import load_probe_target, make_client
    from edb.providers.retry import HTTPError

    out = unseen_path(target, out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in r19.read_jsonl(out)}
    todo = [i for i in r19.read_jsonl(r19.ITEMS) if i["id"] not in done]
    client = make_client(load_probe_target(target))
    try:
        with out.open("a", encoding="utf-8") as f:
            for n, item in enumerate(todo, 1):
                for attempt in range(10):
                    try:
                        r = await client.decide(DecisionRequest(item["state"],
                                                                [r19.question(item)]))
                        break
                    except HTTPError as exc:
                        if exc.status != 429 or attempt == 9:
                            raise
                        await asyncio.sleep(20 * (attempt + 1))
                    except (httpx.TransportError, ClientAuthenticationError):
                        if attempt == 9:
                            raise
                        await asyncio.sleep(10 * (attempt + 1))
                f.write(json.dumps(unseen_record(item["id"], r)) + "\n")
                f.flush()
                if n % 25 == 0:
                    print(f"[{target}] {n}/{len(todo)}", flush=True)
                await asyncio.sleep(pause_s)
    finally:
        await client.aclose()


# ---------------------------------------------------------------------- statistics
def paired_stats(old_ok: np.ndarray, new_ok: np.ndarray, old_nll: np.ndarray,
                 new_nll: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """Accuracy / NLL difference (new - old) with paired-bootstrap 95% CIs and exact McNemar."""
    n = len(old_ok)
    b = int((old_ok & ~new_ok).sum())  # only old right
    c = int((~old_ok & new_ok).sum())  # only new right
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    d_acc = new_ok[idx].mean(axis=1) - old_ok[idx].mean(axis=1)
    d_nll = new_nll[idx].mean(axis=1) - old_nll[idx].mean(axis=1)
    return {
        "n": n,
        "d_acc": float(new_ok.mean() - old_ok.mean()),
        "d_acc_ci95": [float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))],
        "d_nll": float(new_nll.mean() - old_nll.mean()),
        "d_nll_ci95": [float(np.percentile(d_nll, 2.5)), float(np.percentile(d_nll, 97.5))],
        "only_old_correct": b,
        "only_new_correct": c,
        "mcnemar_p": float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0,
    }


def example_nll(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0))


# ---------------------------------------------------------------------- loading
def published_row(dataset: str, run_id: str) -> dict[str, Any] | None:
    path = PUBLISHED / dataset / "leaderboard_product.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run"] == run_id:
                return {k: (float(v) if v not in ("", None) and k not in
                            ("run", "method", "model", "supervision", "labels") else v)
                        for k, v in row.items()}
    return None


def load_side(dataset: str, experiment: str, catalog: str, split: str
              ) -> tuple[dict[str, Prediction], Any, str]:
    run_id = f"{experiment}__{catalog}"
    run = load_run_split(dataset, run_id, split)
    if run is not None and run.predictions:
        return run.predictions, run, "artifacts"
    ref = REFERENCE / f"{dataset}__{run_id}__{split}.jsonl.gz"
    if ref.exists():
        return load_reference(ref, run_id), None, "reference"
    return {}, None, "missing"


def full_distributions(preds: list[Prediction], labels: list[str]) -> bool:
    return all(len(p.probabilities or {}) == len(labels) for p in preds if p.ok)


def cv_temperature(P: np.ndarray, y: np.ndarray, valid: np.ndarray, choices: np.ndarray,
                   folds: int = 5, seed: int = 0) -> dict[str, Any]:
    """Temperature fitted by k-fold cross-validation on the test split itself: each fold is
    scaled with T fitted on the other folds, so no calibration/test distribution shift."""
    parts = np.array_split(np.random.default_rng(seed).permutation(len(y)), folds)
    Q, ts = P.copy(), []
    for k, held in enumerate(parts):
        fit = np.concatenate([p for j, p in enumerate(parts) if j != k])
        fit = fit[valid[fit]]
        t = fit_temperature(P[fit], y[fit])
        ts.append(t)
        Q[held] = apply_temperature(P[held], t)
    res = evaluate(Q, y, valid, preferred=choices)
    return {"T_median": float(np.median(ts)), "ece": res["ece"], "nll": res["nll"]}


def score_side(test: list[Prediction], cal: list[Prediction], labels: list[str]
               ) -> dict[str, Any]:
    P, y, valid = to_arrays(test, labels)
    choices = stored_choices(test, labels)
    full = full_distributions(test, labels)
    raw = evaluate(P, y, valid, preferred=choices)
    out: dict[str, Any] = {"full_distributions": full, "raw": raw, "T": None,
                           "calibrated": None, "calibration_n": 0,
                           "test_cv": cv_temperature(P, y, valid, choices) if full else None,
                           "ok": np.array([c == g for c, g in zip(
                               np.where(valid, choices, -1), y, strict=True)]),
                           "nll_items": example_nll(P, y)}
    if not full:
        raw["brier"] = None  # compact reference: only P(gold) and P(predicted) are stored
    cal_ok = [p for p in cal if p.ok and p.probabilities]
    if cal_ok:
        out["calibration_accuracy"] = float(np.mean([p.predicted == p.gold for p in cal_ok]))
    if full and len(cal_ok) >= 30 and full_distributions(cal_ok, labels):
        Pc, yc, _ = to_arrays(cal_ok, labels)
        t = fit_temperature(Pc, yc)
        out.update(T=t, calibration_n=len(cal_ok),
                   calibrated=evaluate(apply_temperature(P, t), y, valid, preferred=choices))
    return out


def p_gold_by_class(old: dict[str, Prediction], new: dict[str, Prediction],
                    labels: list[str]) -> list[dict[str, Any]]:
    """P(gold) agreement within each gold class. The pooled Spearman also ranks items across
    classes, so class-level offsets (a model that over-predicts one class gives all of that
    class's items a high P(gold)) can swamp item-level agreement."""
    ids = [i for i in sorted(set(old) & set(new))
           if old[i].ok and old[i].probabilities and new[i].ok and new[i].probabilities]
    rows = []
    for lab in labels:
        pairs = np.array([(old[i].probabilities.get(lab, 0.0), new[i].probabilities.get(lab, 0.0))
                          for i in ids if old[i].gold == lab])
        if len(pairs) < 3:
            continue
        po, pn = pairs[:, 0], pairs[:, 1]
        rows.append({"gold": lab, "n": len(pairs), "mean_p_gold_old": float(po.mean()),
                     "mean_p_gold_new": float(pn.mean()),
                     "spearman": float(spearmanr(po, pn)[0]) if po.std() and pn.std()
                     else float("nan")})
    return rows


def compare_benchmark(dataset: str, catalog: str) -> dict[str, Any] | None:
    labels = dataset_labels(dataset)
    new_test, new_run, _ = load_side(dataset, NEW, catalog, "test")
    if not new_test:
        return None
    new_cal, new_cal_run, _ = load_side(dataset, NEW, catalog, "calibration")
    if new_run and new_cal_run and \
            new_run.manifest.get("config_hash") != new_cal_run.manifest.get("config_hash"):
        new_cal = {}
    old_test, old_run, old_src = load_side(dataset, OLD, catalog, "test")
    old_cal, _, _ = load_side(dataset, OLD, catalog, "calibration")
    ids = sorted(set(old_test) & set(new_test))
    if not ids:
        return None
    sides = {}
    for key, test, cal in ((OLD, old_test, old_cal), (NEW, new_test, new_cal)):
        sides[key] = score_side([test[i] for i in ids], list(cal.values()), labels)
    pub = published_row(dataset, f"{OLD}__{catalog}")
    if sides[OLD]["T"] is None and pub:  # compact 77-label reference: use published values
        sides[OLD]["T"] = pub["T"]
        sides[OLD]["calibrated_published"] = {"ece": pub["ece_cal"], "nll": pub["nll_cal"]}
        sides[OLD]["raw"]["brier"] = pub["brier"]
    ops = {NEW: operational([new_test[i] for i in ids], new_run) if new_run else {}}
    ops[NEW]["spend_total_usd"] = sum(r.spend_total for r in (new_run, new_cal_run) if r)
    ops[NEW]["models_seen"] = sorted({str(p.extras.get("model")) for p in new_test.values()
                                      if p.extras.get("model")})
    if old_run:
        ops[OLD] = operational([old_test[i] for i in ids], old_run)
    elif pub:
        ops[OLD] = {"latency_p50_ms": pub["p50_ms"], "latency_p95_ms": pub["p95_ms"],
                    "input_tokens_mean": pub["in_tok"], "output_tokens_mean": pub["out_tok"],
                    "cost_per_1k_usd": pub["usd_per_1k"], "source": "published (Oct 2026)"}
    paired = paired_stats(sides[OLD]["ok"], sides[NEW]["ok"], sides[OLD]["nll_items"],
                          sides[NEW]["nll_items"])
    agree = agreement_stats({i: old_test[i] for i in ids}, {i: new_test[i] for i in ids}, labels)
    by_class = p_gold_by_class({i: old_test[i] for i in ids}, {i: new_test[i] for i in ids},
                               labels)
    agree["p_gold_spearman_within_class_mean"] = float(np.nanmean(
        [r["spearman"] for r in by_class])) if by_class else None
    if len(labels) <= 10:
        agree["p_gold_by_class"] = by_class
    for s in sides.values():
        s.pop("ok")
        s.pop("nll_items")
    return {"dataset": dataset, "catalog": catalog, "n": len(ids), "labels": len(labels),
            "decision1_source": old_src, "sides": sides, "ops": ops, "paired": paired,
            "agreement": agree}


def compare_unseen() -> dict[str, Any] | None:
    new = {r["id"]: r for r in r19.read_jsonl(unseen_path("decision-1.1"))}
    if not new:
        return None
    old = {r["id"]: r["probabilities"] for r in r19.read_jsonl(r19.DECISION1)}
    items = [i for i in r19.read_jsonl(r19.ITEMS) if i["id"] in new and i["id"] in old]
    new_p = {k: v["probabilities"] for k, v in new.items()}
    out: dict[str, Any] = {"decision1": r19.metrics(old, items),
                           "decision11": r19.metrics(new_p, items),
                           "agreement": r19.agreement(old, new_p, items), "paired": {}}
    for ds in sorted({i["dataset"] for i in items}):
        its = [i for i in items if i["dataset"] == ds]
        sides = []
        for ans in (old, new_p):
            ok, nll = [], []
            for i in its:
                values = [o["value"] for o in i["options"]]
                p = np.array([max(ans[i["id"]].get(v, 0.0), 1e-12) for v in values])
                p = p / p.sum()
                g = values.index(i["gold"])
                ok.append(p.argmax() == g)
                nll.append(-math.log(p[g]))
            sides.append((np.array(ok), np.array(nll)))
        out["paired"][ds] = paired_stats(sides[0][0], sides[1][0], sides[0][1], sides[1][1])
    rows = list(new.values())
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    tok = [r["input_tokens"] for r in rows if r.get("input_tokens") is not None]
    out["ops"] = {"requests": len(rows), "input_tokens_total": int(sum(tok)),
                  "latency_p50_ms": float(np.percentile(lat, 50)) if lat else None,
                  "latency_p95_ms": float(np.percentile(lat, 95)) if lat else None,
                  "models_seen": sorted({r["model"] for r in rows if r.get("model")})}
    return out


def latency_ab() -> dict[str, Any]:
    ds, cat = LATENCY_CATALOG
    out = {}
    for exp in (OLD, NEW):
        path = get_settings().artifacts_dir / "latency" / ds / f"{exp}__{cat}" / "summary.json"
        if path.exists():
            out[exp] = json.loads(path.read_text(encoding="utf-8"))
    return out


PROBE_KEYS = [  # (label, path in summary.json)
    ("order: flip rate vs original (ACE)", "probes.order.result.ace.flip_rate_vs_original"),
    ("order: mean TV vs original (ACE)", "probes.order.result.ace.mean_tv_vs_original"),
    ("order: mean TV vs original (BANKING77)",
     "probes.order.result.banking77.mean_tv_vs_original"),
    ("determinism: identical across repeats (BANKING77)",
     "probes.determinism.result.banking77.identical_all_repeats"),
    ("determinism: max abs dP (BANKING77)", "probes.determinism.result.banking77.max_abs_dp"),
    ("determinism: choice flips (BANKING77)", "probes.determinism.result.banking77.choice_flips"),
    ("tokens: best-fitting tokenizer", "probes.tokens.result.best_tokenizer"),
    ("tokens: billed tokens for 'hello'", "probes.tokens.result.billed_input_tokens.hello"),
    ("cardinality: tokens per option", "probes.cardinality.result.tokens_per_option"),
    ("cardinality: tokens at k=0", "probes.cardinality.result.tokens_at_k0"),
    ("cardinality: accuracy at k=77", "probes.cardinality.result.per_k.77.accuracy"),
    ("cardinality: 256 options", "probes.cardinality.result.limits.k256"),
    ("cardinality: latency ms per option", "probes.cardinality.result.latency_ms_per_option"),
    ("multi-question: max abs dP q1 alone vs combined",
     "probes.multi_question.result.max_abs_dp_q1_alone_vs_combined"),
    ("multi-question: latency ratio combined / q1",
     "probes.multi_question.result.latency_ratio_combined_vs_q1"),
    ("duplicate names: original share vs suffix copy (BANKING77)",
     "probes.duplicate_names.result.banking77.original_share_suffix_copy"),
    ("forensics: main logit grid step", "forensics.logit_grid_main_step"),
    ("forensics: confidence = Jev formula", "forensics.confidence_is_jev_formula"),
    ("forensics: choice is argmax", "forensics.choice_is_argmax"),
    ("forensics: output tokens per answer", "forensics.output_tokens"),
    ("forensics: probe latency p50 ms", "forensics.latency_p50_ms"),
]


def _get(d: Any, path: str) -> Any:
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def compare_probes() -> list[dict[str, Any]] | None:
    new_path = get_settings().artifacts_dir / "probes" / "decision-1.1" / "summary.json"
    if not new_path.exists():
        return None
    new = json.loads(new_path.read_text(encoding="utf-8"))
    old = json.loads(D1_PROBES.read_text(encoding="utf-8"))
    (OUT / "summary-decision-1.1-probes.json").write_text(json.dumps(new, indent=1) + "\n",
                                                           encoding="utf-8")
    rows = [{"probe": label, "Decision-1": _get(old, path), "Decision-1.1": _get(new, path)}
            for label, path in PROBE_KEYS]

    def overhead(s: dict[str, Any]) -> Any:
        tok = _get(s, "probes.tokens.result") or {}
        return tok.get("tokenizer_fits", {}).get(tok.get("best_tokenizer"), {}) \
            .get("hidden_prompt_tokens")

    rows.insert(8, {"probe": "tokens: billed tokens beyond the state (best tokenizer; includes "
                             "18 tokens of the probe's own question and options)",
                    "Decision-1": overhead(old), "Decision-1.1": overhead(new)})
    return rows


def probe_spend() -> float:
    from edb.config import load_model_config

    pricing = load_model_config("decision-1.1").pricing
    total = 0
    for path in (get_settings().artifacts_dir / "probes" / "decision-1.1").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            resp = json.loads(line).get("response") or {}
            total += (resp.get("input_tokens") or 0) * pricing.input + \
                (resp.get("output_tokens") or 0) * pricing.output
    return total / 1e6


# ---------------------------------------------------------------------- output
def _f(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.{nd}f}"
    return str(v)


def _table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_no data_"
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(_f(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def _pair(a: Any, b: Any, nd: int = 3) -> str:
    return f"{_f(a, nd)} → {_f(b, nd)}"


def bench_name(b: dict[str, Any]) -> str:
    return f"{'ACE' if b['dataset'] == 'ace' else 'BANKING77'} {b['catalog']}"


def headline_rows(benches: list[dict[str, Any]], unseen: dict[str, Any] | None
                  ) -> list[dict[str, Any]]:
    rows = []
    for b in benches:
        o, n, p = b["sides"][OLD], b["sides"][NEW], b["paired"]
        o_cal = o["calibrated"] or o.get("calibrated_published") or {}
        n_cal = n["calibrated"] or {}
        rows.append({
            "benchmark": bench_name(b), "n": b["n"],
            "accuracy": _pair(o["raw"]["accuracy"], n["raw"]["accuracy"]),
            "Δacc [95% CI]": f"{p['d_acc']:+.3f} [{p['d_acc_ci95'][0]:+.3f}, "
                             f"{p['d_acc_ci95'][1]:+.3f}]",
            "McNemar p": f"{p['mcnemar_p']:.2g}",
            "macro-F1": _pair(o["raw"]["macro_f1"], n["raw"]["macro_f1"]),
            "NLL": _pair(o["raw"]["nll"], n["raw"]["nll"]),
            "ECE": _pair(o["raw"]["ece"], n["raw"]["ece"]),
            "T": _pair(o["T"], n["T"], 2),
            "ECE after T": _pair(o_cal.get("ece"), n_cal.get("ece")),
            "T (test CV)": _pair((o["test_cv"] or {}).get("T_median"),
                                 (n["test_cv"] or {}).get("T_median"), 2),
            "ECE after T (test CV)": _pair((o["test_cv"] or {}).get("ece"),
                                           (n["test_cv"] or {}).get("ece")),
            "AURC": _pair(o["raw"]["aurc"], n["raw"]["aurc"]),
            "acc@80": _pair(o["raw"]["acc@80"], n["raw"]["acc@80"]),
        })
    if unseen:
        for ds, label in UNSEEN_LABELS.items():
            o, n, p = unseen["decision1"].get(ds), unseen["decision11"].get(ds), \
                unseen["paired"].get(ds)
            if not (o and n):
                continue
            rows.append({
                "benchmark": f"{label} (unseen)", "n": n["n"],
                "accuracy": _pair(o["accuracy"], n["accuracy"]),
                "Δacc [95% CI]": f"{p['d_acc']:+.3f} [{p['d_acc_ci95'][0]:+.3f}, "
                                 f"{p['d_acc_ci95'][1]:+.3f}]",
                "McNemar p": f"{p['mcnemar_p']:.2g}", "macro-F1": "-",
                "NLL": _pair(o["nll"], n["nll"]), "ECE": _pair(o["ece"], n["ece"]),
                "T": _pair(o["T_in_sample"], n["T_in_sample"], 2) + " (in-sample)",
                "ECE after T": "-", "T (test CV)": "-", "ECE after T (test CV)": "-",
                "AURC": "-", "acc@80": "-",
            })
    return rows


def plot_accuracy(benches: list[dict[str, Any]], unseen: dict[str, Any] | None,
                  path: Path) -> None:
    names, old, new, err = [], [], [], []
    for b in benches:
        names.append(bench_name(b))
        old.append(b["sides"][OLD]["raw"]["accuracy"])
        new.append(b["sides"][NEW]["raw"]["accuracy"])
        err.append(b["paired"]["d_acc_ci95"])
    for ds, label in UNSEEN_LABELS.items():
        if unseen and ds in unseen["decision11"] and ds in unseen["decision1"]:
            names.append(label)
            old.append(unseen["decision1"][ds]["accuracy"])
            new.append(unseen["decision11"][ds]["accuracy"])
            err.append(unseen["paired"][ds]["d_acc_ci95"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(1.4 * len(names) + 2, 4))
    ax.bar(x - 0.2, old, 0.4, label="Decision-1", color="#8c959f")
    ax.bar(x + 0.2, new, 0.4, label="Decision-1.1", color="#0969da")
    for i, (o, n) in enumerate(zip(old, new, strict=True)):
        ax.text(i + 0.2, n + 0.01, f"{n - o:+.3f}", ha="center", fontsize=7)
    ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("accuracy (test)")
    ax.set_title("Accuracy: Decision-1 vs Decision-1.1 (labels: Δ)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_calibration(benches: list[dict[str, Any]], path: Path) -> None:
    names = [bench_name(b) for b in benches]
    x = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for off, key, color in ((-0.3, OLD, "#8c959f"), (0.1, NEW, "#0969da")):
        s = [b["sides"][key] for b in benches]
        raw = [v["raw"]["ece"] for v in s]
        cal = [(v["test_cv"] or v.get("calibrated_published") or {}).get("ece", np.nan)
               for v in s]
        a1.bar(x + off, raw, 0.2, color=color, label=f"{NAMES[key]} raw")
        a1.bar(x + off + 0.2, cal, 0.2, color=color, alpha=0.45, hatch="//",
               label=f"{NAMES[key]} after T")
        a2.bar(x + off, [v["T"] or np.nan for v in s], 0.2, color=color,
               label=f"{NAMES[key]} T (calibration split)")
        a2.bar(x + off + 0.2, [(v["test_cv"] or {}).get("T_median", np.nan) for v in s], 0.2,
               color=color, alpha=0.45, hatch="//", label=f"{NAMES[key]} T (test 5-fold CV)")
    a1.set_xticks(x + 0.0, names, fontsize=8)
    a1.set_ylabel("ECE (15 bins)")
    a1.set_title("ECE on test; after T = test 5-fold CV\n(Decision-1 BANKING77: published value)",
                 fontsize=10)
    a1.legend(fontsize=7)
    a2.axhline(1.0, color="grey", lw=0.8)
    a2.set_xticks(x, names, fontsize=8)
    a2.set_ylabel("temperature T")
    a2.set_title("T > 1: overconfident, T < 1: underconfident", fontsize=10)
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_reliability(benches: list[dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, len(benches), figsize=(3.4 * len(benches), 3.6), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        for key, color in ((OLD, "#8c959f"), (NEW, "#0969da")):
            res = b["sides"][key]["raw"]
            bins = [x for x in res["reliability"] if x["count"] >= 5]
            ax.plot([x["confidence"] for x in bins], [x["accuracy"] for x in bins], "o-",
                    ms=3, color=color, label=f"{NAMES[key]} ECE={res['ece']:.3f}")
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
        ax.set_title(bench_name(b), fontsize=9)
        ax.set_xlabel("confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7, loc="upper left")
    axes[0][0].set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_risk_coverage(benches: list[dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, len(benches), figsize=(3.4 * len(benches), 3.4), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        for key, color in ((OLD, "#8c959f"), (NEW, "#0969da")):
            res = b["sides"][key]["raw"]
            pts = res["risk_coverage"]
            ax.plot([p["coverage"] for p in pts], [p["risk"] for p in pts], color=color,
                    label=f"{NAMES[key]} AURC={res['aurc']:.3f}")
        ax.set_title(bench_name(b), fontsize=9)
        ax.set_xlabel("coverage")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=7, loc="upper left")
    axes[0][0].set_ylabel("risk (error rate)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_latency(lat: dict[str, Any], path: Path) -> None:
    concs = sorted({c for s in lat.values() for c in s["by_concurrency"]}, key=int)
    x = np.arange(len(concs))
    fig, ax = plt.subplots(figsize=(2.2 * len(concs) + 3, 3.8))
    for off, key, color in ((-0.2, OLD, "#8c959f"), (0.2, NEW, "#0969da")):
        if key not in lat:
            continue
        by = lat[key]["by_concurrency"]
        p50 = [by.get(c, {}).get("p50_ms") or np.nan for c in concs]
        p95 = [by.get(c, {}).get("p95_ms") or np.nan for c in concs]
        ax.bar(x + off, p95, 0.4, color=color, alpha=0.35)
        ax.bar(x + off, p50, 0.4, color=color, label=f"{NAMES[key]} p50 (light: p95)")
    ax.set_xticks(x, [f"concurrency {c}" for c in concs])
    ax.set_ylabel("request latency (ms)")
    ax.set_title("Latency A/B, same client and session (ACE short, dev)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def run_compare() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    benches = [b for ds, cat in BENCHMARKS if (b := compare_benchmark(ds, cat))]
    unseen = compare_unseen()
    lat = latency_ab()
    probes = compare_probes()
    if not (benches or unseen or lat or probes):
        print("no Decision-1.1 results found (run the commands in the folder README first)")
        return 1

    spend = {"benchmarks": sum(b["ops"][NEW]["spend_total_usd"] for b in benches)}
    if unseen:
        spend["unseen"] = unseen["ops"]["input_tokens_total"] * 0.042 / 1e6
    if lat:
        spend["latency_ab_both_models"] = sum(
            (c.get("usd_per_1k") or 0) * c["calls"] / 1000
            for s in lat.values() for c in s["by_concurrency"].values())
    if probes:
        spend["probes"] = probe_spend()
    spend["total"] = sum(spend.values())

    md = ["# Decision-1.1 vs Decision-1: results", "",
          "Generated by `scripts/compare_decision_models.py compare`. Arrows read "
          "Decision-1 → Decision-1.1; paired statistics use the examples both models answered.",
          ""]
    if benches or unseen:
        md += ["## Accuracy and calibration", "", _table(headline_rows(benches, unseen)), "",
               "T and ECE after T: temperature fitted on each model's own calibration split "
               "and applied to test (lower ECE is better; T > 1 means overconfident). "
               "T (test CV): 5-fold cross-validated temperature fitted on the test split itself "
               "(median T over folds; ECE of the held-out folds), which removes any "
               "calibration/test distribution shift. "
               "Unseen-benchmark T is fitted in-sample (diagnostic only).", ""]
    if benches:
        md += ["### Calibration split vs test accuracy", "", _table([{
            "benchmark": bench_name(b), "model": NAMES[k],
            "calibration acc": b["sides"][k].get("calibration_accuracy"),
            "test acc": b["sides"][k]["raw"]["accuracy"],
            "gap": (b["sides"][k].get("calibration_accuracy") or np.nan)
            - b["sides"][k]["raw"]["accuracy"]}
            for b in benches for k in (OLD, NEW)]), "",
            "Calibration splits are derived from each dataset's public train file; test is the "
            "official test file. ACE train labels agree 100% with an LLM teacher field, so its "
            "train-derived splits are easier than its test set (see "
            "docs/results/2026-10-13-ace-baseline).", ""]
    for b in benches:
        if b["decision1_source"] == "reference" and not b["sides"][OLD]["full_distributions"]:
            md.append(f"- {bench_name(b)}: Decision-1 Brier, T and ECE after T are the published "
                      "values (the committed 77-label reference stores only P(gold) and "
                      "P(predicted)).")
    if benches:
        md += ["", "## Agreement between the models", "", _table([{
            "benchmark": bench_name(b), "n": b["agreement"]["n"],
            "top-1 agreement": b["agreement"]["top1_agreement"],
            "kappa": b["agreement"]["kappa"],
            "only D1 correct": b["agreement"]["only_reference_correct"],
            "only D1.1 correct": b["agreement"]["only_run_correct"],
            "both wrong": b["agreement"]["both_wrong"],
            "same answer when both wrong": b["agreement"]["same_answer_when_both_wrong"],
            "P(gold) Spearman": b["agreement"]["p_gold_spearman"],
            "P(gold) Spearman within gold class (mean)":
                b["agreement"]["p_gold_spearman_within_class_mean"]} for b in benches]), "",
            "The pooled P(gold) Spearman ranks items across gold classes as well as within them. "
            "When the two models favour different classes, those class-level offsets dominate "
            "the ranking, so the within-class column is the better measure of whether they rank "
            "the same items as easy or hard.", ""]
        by_class = [{"benchmark": bench_name(b), "gold": r["gold"], "n": r["n"],
                     "mean P(gold) D1": r["mean_p_gold_old"],
                     "mean P(gold) D1.1": r["mean_p_gold_new"], "Spearman": r["spearman"]}
                    for b in benches for r in b["agreement"].get("p_gold_by_class", [])]
        if by_class:
            md += ["### P(gold) by gold class", "", _table(by_class), ""]
        md += ["## Operations (benchmark runs)", "", _table([{
            "benchmark": bench_name(b), "model": NAMES[k],
            "p50 ms": b["ops"].get(k, {}).get("latency_p50_ms"),
            "p95 ms": b["ops"].get(k, {}).get("latency_p95_ms"),
            "input tokens": b["ops"].get(k, {}).get("input_tokens_mean"),
            "output tokens": b["ops"].get(k, {}).get("output_tokens_mean"),
            "$/1k requests": b["ops"].get(k, {}).get("cost_per_1k_usd"),
            "source": b["ops"].get(k, {}).get("source", "this run")}
            for b in benches for k in (OLD, NEW)]), "",
            "Decision-1 operational numbers come from October 2026 runs on a different network "
            "path; use the latency A/B below for a like-for-like comparison.", ""]
    if lat:
        md += ["## Latency A/B (same machine, same session)", "", _table([{
            "model": NAMES[k], "concurrency": c, "calls": v["calls"], "errors": v["errors"],
            "retried": v["retried"], "p50 ms": v["p50_ms"], "p95 ms": v["p95_ms"],
            "examples/s": v["examples_per_s"], "started": s["started_at"]}
            for k, s in lat.items() for c, v in s["by_concurrency"].items()]), ""]
    if probes:
        md += ["## Mechanics probes (default probe settings, as in the Decision-1 run)", "",
               _table(probes), ""]
    md += ["## Spend (Decision-1.1 unless noted)", "",
           _table([{"item": k, "USD": round(v, 4)} for k, v in spend.items()]), ""]
    (OUT / "comparison.md").write_text("\n".join(md), encoding="utf-8")

    rows = headline_rows(benches, unseen)
    if rows:
        with (OUT / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    slim = [{**b, "sides": {k: {**s, "raw": {m: v for m, v in s["raw"].items()
                                             if m not in ("reliability", "risk_coverage")},
                                "calibrated": {m: v for m, v in (s["calibrated"] or {}).items()
                                               if m not in ("reliability", "risk_coverage")}
                                or None}
                            for k, s in b["sides"].items()}} for b in benches]
    (OUT / "metrics.json").write_text(json.dumps(_jsonable({
        "benchmarks": slim, "unseen": unseen, "latency_ab": lat, "probes": probes,
        "spend_usd": spend}), indent=1) + "\n", encoding="utf-8")

    if benches or unseen:
        plot_accuracy(benches, unseen, OUT / "accuracy.png")
    if benches:
        plot_calibration(benches, OUT / "calibration.png")
        plot_reliability(benches, OUT / "reliability.png")
        plot_risk_coverage(benches, OUT / "risk_coverage.png")
    if lat:
        plot_latency(lat, OUT / "latency.png")
    print(f"wrote {OUT / 'comparison.md'} (total Decision-1.1 spend ${spend['total']:.4f})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    un = sub.add_parser("unseen", help="query the R19 unseen items")
    un.add_argument("--target", default="decision-1.1", help="configs/probe_targets/<name>")
    un.add_argument("--pause", type=float, default=6.5, help="seconds between requests")
    sub.add_parser("compare")
    args = parser.parse_args()
    if args.cmd == "unseen":
        asyncio.run(query_unseen(args.target, args.pause))
        rows = {r["id"]: r["probabilities"] for r in r19.read_jsonl(unseen_path(args.target))}
        print(json.dumps(r19.metrics(rows, r19.read_jsonl(r19.ITEMS)), indent=1))
        return 0
    return run_compare()


if __name__ == "__main__":
    raise SystemExit(main())
