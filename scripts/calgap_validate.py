"""Validate the calibration-gap toolkit (`edb.calgap`) on the repo's saved Decision-1 outputs.

For each dataset it runs the same `diagnose` a team would run on its own labels (calibration
split only), then checks what the held-out estimates promised against an untouched test split:

1. gap + recommended fix per dataset (one full report each);
2. transfer: every method fitted on the calibration split, scored on the test split;
3. thresholds: the automate-or-escalate cut point chosen on calibration, applied to test;
4. label budget: how many labels you need to detect the gap and fix it.

    .venv/Scripts/python scripts/calgap_validate.py [--reps 50] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

from edb.calgap import calibrators as C  # noqa: E402
from edb.calgap.cli import write_diagnosis  # noqa: E402
from edb.calgap.data import Predictions, load_predictions  # noqa: E402
from edb.calgap.diagnose import (  # noqa: E402
    DiagnoseConfig,
    Diagnosis,
    diagnose,
    ece,
    ece_null,
    item_loss,
    metrics,
    policy,
)
from edb.calibration.metrics import CONF_DECIMALS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF = "configs/reference"
UNSEEN = "docs/results/2026-10-23-unseen"
DEFAULT_OUT = "docs/results/2026-12-01-calibration-gap"
BUDGET_N = (25, 50, 100, 200, 400)


@dataclass
class Case:
    key: str
    title: str
    cal: str
    test: str | None = None
    gold: str | None = None
    where: list[str] = field(default_factory=list)
    # previously published numbers: accuracy / raw ECE / fitted T, and where they were measured
    known: dict[str, Any] = field(default_factory=dict)


def _ref(name: str, split: str) -> str:
    return f"{REF}/{name}__{split}.jsonl.gz"


REPLICATION = "docs/results/2026-10-21-replication/README.md (test split, T fitted on cal)"
UNSEEN_SRC = f"{UNSEEN}/README.md (T fitted on the same items)"
CASES = [
    Case("ace_short", "ACE, short labels", _ref("ace__b1_decision1__short", "calibration"),
         _ref("ace__b1_decision1__short", "test"),
         known={"accuracy": 0.619, "ece": 0.222, "T": 2.75, "source": REPLICATION}),
    Case("ace_verbose", "ACE, labels with descriptions",
         _ref("ace__b1_decision1__verbose", "calibration"),
         _ref("ace__b1_decision1__verbose", "test"),
         known={"accuracy": 0.741, "ece": 0.106, "T": 1.65, "source": REPLICATION}),
    Case("banking77", "BANKING77", _ref("banking77__b1_decision1__short", "calibration"),
         _ref("banking77__b1_decision1__short", "test"),
         known={"accuracy": 0.870, "ece": 0.015, "T": 1.02, "source": REPLICATION}),
    Case("minds14", "MInDS-14 (unseen intents)", f"{UNSEEN}/decision1.jsonl",
         gold=f"{UNSEEN}/items.jsonl", where=["dataset=minds14"],
         known={"accuracy": 0.971, "ece": 0.036, "T": 0.71, "source": UNSEEN_SRC}),
    Case("atis", "ATIS (unseen intents)", f"{UNSEEN}/decision1.jsonl",
         gold=f"{UNSEEN}/items.jsonl", where=["dataset=atis"],
         known={"accuracy": 0.929, "ece": 0.064, "T": 0.74, "source": UNSEEN_SRC}),
    Case("contractnli", "ContractNLI (unseen task)", f"{UNSEEN}/decision1.jsonl",
         gold=f"{UNSEEN}/items.jsonl", where=["dataset=contractnli"],
         known={"accuracy": 0.776, "ece": 0.104, "T": 1.60, "source": UNSEEN_SRC}),
]


def loss_key(d: Predictions) -> str:
    return "nll" if d.full else "logloss_top"


# ------------------------------------------------------------------------------ 1. gap
def gap_row(case: Case, diag: Diagnosis) -> dict[str, Any]:
    s = diag.summary
    rec = s["recommended"]
    key = s["selection_metric"]
    raw, fix = s["raw"], s["methods"][rec]["metrics"]
    bias = s.get("decision_bias") or {}
    return {
        "dataset": case.key, "n": s["n"], "K": s["K"], "mode": s["mode"],
        "accuracy": raw["accuracy"], "ece": raw["ece"], "ece_lo": s["raw_ci"]["ece"][0],
        "ece_hi": s["raw_ci"]["ece"][1], "ece_null_p95": s["ece_null"]["p95"],
        "T": s["temperature"]["T"], "T_lo": s["temperature"]["ci"][0],
        "T_hi": s["temperature"]["ci"][1], "direction": s["verdict"]["direction"],
        "size": s["verdict"]["size"], "within_noise": s["verdict"]["ece_within_noise"],
        "recommended": rec, "loss_metric": key, "loss_raw": raw.get(key),
        "loss_fixed_oof": fix.get(key), "ece_fixed_oof": fix["ece"],
        "best_eligible": s["best_eligible"],
        "ece_best_eligible_oof": s["methods"][s["best_eligible"]]["metrics"]["ece"],
        "bias_method": bias.get("method"), "bias_accuracy_oof": bias.get("accuracy"),
        "bias_gain_lo": (bias.get("accuracy_gain_ci") or [None])[0],
        "known_accuracy": case.known.get("accuracy"), "known_ece": case.known.get("ece"),
        "known_T": case.known.get("T"),
    }


# ------------------------------------------------------------------------- 2. transfer
def transfer(case: Case, diag: Diagnosis, test: Predictions) -> list[dict[str, Any]]:
    s, cal_data = diag.summary, diag.data
    key = loss_key(cal_data)
    bias = (s.get("decision_bias") or {}).get("method")
    rows = []
    for m, r in s["methods"].items():
        fitted = C.make(m).fit(cal_data)
        mt = metrics(fitted.transform(test))
        role = ("recommended" if m == s["recommended"] else
                "decision bias" if m == bias else "")
        rows.append({
            "dataset": case.key, "method": m, "role": role,
            "params": fitted.describe(),
            "cv_accuracy": r["metrics"]["accuracy"], "test_accuracy": mt["accuracy"],
            "cv_ece": r["metrics"]["ece"], "test_ece": mt["ece"],
            "loss_metric": key, "cv_loss": r["metrics"][key], "test_loss": mt[key],
        })
    return rows


def threshold_transfer(case: Case, diag: Diagnosis, test: Predictions) -> list[dict[str, Any]]:
    s = diag.summary
    rec = C.make(s["recommended"]).fit(diag.data)
    test_fixed = rec.transform(test)
    rows = []
    for row in s["thresholds"]["targets"]:
        A = row["target"]
        lit_raw = policy(test.conf, test.correct, A)
        lit_cal = policy(test_fixed.conf, test_fixed.correct, A)
        for rule, r in (("point", row), ("assured", row["assured"])):
            dep, held = r["deploy"], r["held_out"]
            # an unreachable target is a result too: nothing is automated
            emp = policy(test.conf, test.correct, None if dep is None else dep["threshold"])
            rows.append({
                "dataset": case.key, "target": A, "rule": rule,
                "raw_threshold": None if dep is None else dep["threshold"],
                "cv_coverage": held["coverage"], "cv_accuracy": held["accuracy"],
                "test_coverage": emp["coverage"], "test_accuracy": emp["accuracy"],
                "test_accuracy_lb": emp["accuracy_lb"],
                "literal_raw_coverage": lit_raw["coverage"],
                "literal_raw_accuracy": lit_raw["accuracy"],
                "literal_cal_method": s["recommended"],
                "literal_cal_coverage": lit_cal["coverage"],
                "literal_cal_accuracy": lit_cal["accuracy"],
            })
    return rows


# ---------------------------------------------------------------------- 4. label budget
def label_budget(case: Case, cal_data: Predictions, test: Predictions, reps: int,
                 rng: np.random.Generator) -> list[dict[str, Any]]:
    method = "temperature" if cal_data.full else "top_temp"
    raw_test_ece = ece(np.round(test.conf, CONF_DECIMALS), test.correct)
    rows = []
    for n in [*(x for x in BUDGET_N if x < cal_data.n), cal_data.n]:
        for rep in range(1 if n == cal_data.n else reps):
            idx = np.arange(cal_data.n) if n == cal_data.n else rng.choice(
                cal_data.n, n, replace=False)
            sub = cal_data.subset(idx)
            sub_ece = ece(np.round(sub.conf, CONF_DECIMALS), sub.correct)
            null = ece_null(sub, 15, 200, rng)
            cal = C.make(method).fit(sub)
            fitted = cal.transform(test)
            rows.append({
                "dataset": case.key, "method": method, "n": n, "rep": rep,
                "T": cal.params["T"],
                "sample_ece": sub_ece, "detected": bool(sub_ece > null["p95"]),
                "test_ece_raw": raw_test_ece,
                "test_ece": ece(np.round(fitted.conf, CONF_DECIMALS), fitted.correct),
                "test_loss_raw": float(item_loss(test).mean()),
                "test_loss": float(item_loss(fitted).mean()),
            })
    return rows


def budget_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for key in dict.fromkeys((r["dataset"], r["n"]) for r in rows):
        rs = [r for r in rows if (r["dataset"], r["n"]) == key]
        e = np.array([r["test_ece"] for r in rs])
        T = np.array([r["T"] for r in rs])
        out.append({
            "dataset": key[0], "n": key[1], "reps": len(rs),
            "detected": float(np.mean([r["detected"] for r in rs])),
            "T_p10": float(np.percentile(T, 10)), "T_median": float(np.median(T)),
            "T_p90": float(np.percentile(T, 90)),
            "test_ece_raw": rs[0]["test_ece_raw"],
            "test_ece_p10": float(np.percentile(e, 10)),
            "test_ece_median": float(np.median(e)),
            "test_ece_p90": float(np.percentile(e, 90)),
            "worse_than_raw": float(np.mean(e > rs[0]["test_ece_raw"])),
            "test_loss_raw": rs[0]["test_loss_raw"],
            "test_loss_median": float(np.median([r["test_loss"] for r in rs])),
        })
    return out


# ----------------------------------------------------------------------------- plots
def plot_overview(gaps: list[dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(gaps))
    raw = np.array([g["ece"] for g in gaps])
    err = np.array([[g["ece"] - g["ece_lo"] for g in gaps], [g["ece_hi"] - g["ece"] for g in gaps]])
    ax.bar(x - 0.2, raw, 0.4, yerr=err, capsize=3, color="#d62728", label="raw (95% CI)")
    fixed = [g["ece_fixed_oof"] if g["recommended"] != "none" else g["ece_best_eligible_oof"]
             for g in gaps]
    ax.bar(x + 0.2, fixed, 0.4, color="#1f77b4",
           label="after recommended fix (out of fold; best fix if none recommended)")
    ax.scatter(x, [g["ece_null_p95"] for g in gaps], marker="_", s=600, color="k", zorder=3,
               label="noise floor: 95th pct ECE of a perfectly calibrated model")
    short = {"no significant direction": "no clear direction"}
    labels = [f"{g['dataset']}\nn={g['n']}, {short.get(g['direction'], g['direction'])}"
              f"\n→ {g['recommended']}" for g in gaps]
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("ECE (15 bins)")
    ax.set_title("Decision-1 calibration gap per dataset (calibration split only)")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _log_n_axis(ax, n: list[int]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(n, [str(v) for v in n], fontsize=7)
    ax.xaxis.set_minor_locator(NullLocator())


def plot_budget(summary: list[dict[str, Any]], path: Path) -> None:
    keys = list(dict.fromkeys(r["dataset"] for r in summary))
    fig, axes = plt.subplots(2, len(keys), figsize=(4 * len(keys), 6.4), squeeze=False)
    for j, k in enumerate(keys):
        rs = [r for r in summary if r["dataset"] == k]
        n = [r["n"] for r in rs]
        ax = axes[0, j]
        ax.fill_between(n, [r["test_ece_p10"] for r in rs], [r["test_ece_p90"] for r in rs],
                        alpha=0.25, color="#1f77b4", label="after temperature, p10–p90")
        ax.plot(n, [r["test_ece_median"] for r in rs], "o-", color="#1f77b4", label="median")
        ax.axhline(rs[0]["test_ece_raw"], color="#d62728", ls="--", label="raw")
        _log_n_axis(ax, n)
        ax.set_title(f"{k}: test ECE vs labels used to fit", fontsize=9)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        if j == 0:
            ax.set_ylabel("test ECE")
            ax.legend(fontsize=7)
        ax2 = axes[1, j]
        ax2.fill_between(n, [r["T_p10"] for r in rs], [r["T_p90"] for r in rs], alpha=0.25,
                         color="#2ca02c")
        ax2.plot(n, [r["T_median"] for r in rs], "o-", color="#2ca02c")
        for r in rs:
            ax2.annotate(f"{r['detected']:.0%}", (r["n"], r["T_median"]),
                         textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax2.axhline(1.0, color="grey", ls=":")
        _log_n_axis(ax2, n)
        ax2.set_xlabel("labelled items")
        ax2.set_title(f"{k}: fitted T (p10–p90)\n% = subsets where the gap is detected",
                      fontsize=8)
        ax2.grid(alpha=0.3)
        if j == 0:
            ax2.set_ylabel("fitted temperature")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------- output
def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.1%}"


def tables_md(gaps, transfers, thresholds, budget, seconds: float) -> str:
    out = ["# Generated tables", "",
           "Written by `scripts/calgap_validate.py`; see `README.md` for the discussion.", "",
           "## 1. Gap per dataset (calibration split, out-of-fold fixes)", "",
           "| Dataset | n | K | mode | Acc | ECE [95% CI] | noise p95 | T [95% CI] | Verdict "
           "| Recommended | ECE after (OOF) | Loss raw → after (OOF) | Decision bias (OOF acc) "
           "| Published acc / ECE / T |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in gaps:
        bias = (f"{g['bias_method']} ({g['bias_accuracy_oof']:.3f})" if g["bias_method"]
                else "–")
        out.append(
            f"| {g['dataset']} | {g['n']} | {g['K']} | {g['mode']} | {g['accuracy']:.3f} "
            f"| {g['ece']:.3f} [{g['ece_lo']:.3f}, {g['ece_hi']:.3f}] | {g['ece_null_p95']:.3f} "
            f"| {g['T']:.2f} [{g['T_lo']:.2f}, {g['T_hi']:.2f}] "
            f"| {g['direction']}, {g['size']}{' (noise)' if g['within_noise'] else ''} "
            f"| `{g['recommended']}` | {g['ece_fixed_oof']:.3f} "
            f"| {g['loss_metric']} {g['loss_raw']:.3f} → {g['loss_fixed_oof']:.3f} | {bias} "
            f"| {_f(g['known_accuracy'])} / {_f(g['known_ece'])} / {_f(g['known_T'], 2)} |")
    out += ["", "## 2. Transfer: fitted on calibration, scored on test", "",
            "CV = 5-fold out-of-fold estimate on the calibration split; test = fitted on the "
            "whole calibration split, scored on the untouched test split.", "",
            "| Dataset | Method | Role | Fitted | Acc CV → test | ECE CV → test "
            "| Loss CV → test |", "|---|---|---|---|---|---|---|"]
    for r in transfers:
        out.append(
            f"| {r['dataset']} | `{r['method']}` | {r['role']} | {r['params']} "
            f"| {r['cv_accuracy']:.3f} → {r['test_accuracy']:.3f} "
            f"| {r['cv_ece']:.3f} → {r['test_ece']:.3f} "
            f"| {r['loss_metric']} {r['cv_loss']:.3f} → {r['test_loss']:.3f} |")
    out += ["", "## 3. Automate-or-escalate thresholds: calibration → test", "",
            "Empirical cut point picked on the calibration split for the target accuracy "
            "(*point*: observed accuracy ≥ target; *assured*: a one-sided 95% Wilson lower "
            "bound ≥ target, Bonferroni-corrected over at most 20 cut points fixed from the "
            "confidences alone), then applied to test; compared with reading the confidence "
            "literally (accept when p ≥ target) before and after the recommended fix.", "",
            "| Dataset | Target | Rule | Raw cut | Promised (CV): automated / acc | Test: "
            "automated / acc (95% LB) | Literal p ≥ target, raw: automated / acc | "
            "Literal, calibrated |",
            "|---|---|---|---|---|---|---|---|"]
    for r in thresholds:
        cut = "not reachable" if r["raw_threshold"] is None else f"{r['raw_threshold']:.4f}"
        out.append(
            f"| {r['dataset']} | {r['target']:.0%} | {r['rule']} | {cut} "
            f"| {_pct(r['cv_coverage'])} / {_pct(r['cv_accuracy'])} "
            f"| {_pct(r['test_coverage'])} / {_pct(r['test_accuracy'])} "
            f"({_pct(r['test_accuracy_lb'])}) "
            f"| {_pct(r['literal_raw_coverage'])} / {_pct(r['literal_raw_accuracy'])} "
            f"| `{r['literal_cal_method']}`: {_pct(r['literal_cal_coverage'])} / "
            f"{_pct(r['literal_cal_accuracy'])} |")
    out += ["", "## 4. Label budget", "",
            "Random subsets of the calibration split; temperature (top-label temperature for "
            "BANKING77's compact outputs) fitted on the subset, scored on the full test split. "
            "'Detected' = share of subsets whose raw ECE exceeds the noise floor.", "",
            "| Dataset | n | reps | Detected | T p10 / median / p90 | Test ECE raw "
            "| Test ECE after: p10 / median / p90 | Worse than raw |",
            "|---|---|---|---|---|---|---|---|"]
    for r in budget:
        out.append(
            f"| {r['dataset']} | {r['n']} | {r['reps']} | {r['detected']:.0%} "
            f"| {r['T_p10']:.2f} / {r['T_median']:.2f} / {r['T_p90']:.2f} "
            f"| {r['test_ece_raw']:.3f} | {r['test_ece_p10']:.3f} / {r['test_ece_median']:.3f} "
            f"/ {r['test_ece_p90']:.3f} | {r['worse_than_raw']:.0%} |")
    out += ["", f"Run time {seconds / 60:.1f} min.", ""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--reps", type=int, default=50, help="label-budget repeats per size")
    ap.add_argument("--only", default=None, help="comma-separated dataset keys")
    args = ap.parse_args()
    os.chdir(ROOT)  # relative, portable paths in the written reports
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [c for c in CASES if not args.only or c.key in args.only.split(",")]
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    gaps, transfers, thresholds, budget_rows = [], [], [], []
    for case in cases:
        data, info = load_predictions(case.cal, gold_file=case.gold, where=case.where)
        print(f"[{case.key}] {data.n} items, K={data.K}, {data.mode}", flush=True)
        diag = diagnose(data, DiagnoseConfig(), info)
        write_diagnosis(diag, out / case.key, case.title)
        gaps.append(gap_row(case, diag))
        print(f"  verdict: {diag.summary['verdict']['text']}", flush=True)
        if case.test:
            test, _ = load_predictions(case.test)
            transfers += transfer(case, diag, test)
            thresholds += threshold_transfer(case, diag, test)
            budget_rows += label_budget(case, data, test, args.reps, rng)
    budget = budget_summary(budget_rows) if budget_rows else []
    write_csv(gaps, out / "gap.csv")
    if transfers:
        write_csv(transfers, out / "transfer.csv")
        write_csv(thresholds, out / "thresholds.csv")
        write_csv(budget, out / "label_budget.csv")
        plot_budget(budget, out / "label_budget.png")
    plot_overview(gaps, out / "overview.png")
    seconds = time.perf_counter() - t0
    (out / "tables.md").write_text(tables_md(gaps, transfers, thresholds, budget, seconds),
                                   encoding="utf-8")
    (out / "run.json").write_text(json.dumps(
        {"cases": [c.key for c in cases], "reps": args.reps, "seconds": round(seconds, 1)},
        indent=2), encoding="utf-8")
    print(f"done in {seconds / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
