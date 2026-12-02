"""Diagnostic plots (matplotlib, headless)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from edb.calgap.data import Predictions  # noqa: E402
from edb.calibration.metrics import CONF_DECIMALS, SelectiveCurve  # noqa: E402

RAW, FIX = "tab:red", "tab:blue"


def reliability(summary: dict, path: Path, title: str = "") -> Path:
    fix = summary["fix_shown"]
    raw_bins, fix_bins = summary["reliability"]["raw"], summary["reliability"]["calibrated"]
    raw_ece = summary["raw"]["ece"]
    fix_ece = summary["methods"][fix]["metrics"]["ece"]
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.6, 6.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    series = [(raw_bins, f"raw (ECE {raw_ece:.3f})", RAW, "o")]
    if fix != "none":
        series.append((fix_bins, f"{fix}, cross-fitted (ECE {fix_ece:.3f})", FIX, "s"))
    for bins, label, color, marker in series:
        pts = [(b["confidence"], b["accuracy"]) for b in bins if b["count"]]
        ax.plot(*zip(*pts, strict=True), marker=marker, color=color, label=label)
    ax.set_ylabel("accuracy of decisions in bin")
    ax.set_ylim(0, 1.02)
    ax.set_title(title or "Reliability diagram")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    width = raw_bins[0]["hi"] - raw_bins[0]["lo"]
    centres = np.array([(b["lo"] + b["hi"]) / 2 for b in raw_bins])
    axh.bar(centres - width / 4, [b["count"] for b in raw_bins], width / 2, color=RAW,
            alpha=0.7, label="raw")
    if fix != "none":
        axh.bar(centres + width / 4, [b["count"] for b in fix_bins], width / 2, color=FIX,
                alpha=0.7, label=fix)
    axh.set_xlabel("confidence of the decision")
    axh.set_ylabel("items")
    axh.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def coverage(summary: dict, data: Predictions, fixed: Predictions, path: Path,
             title: str = "") -> Path:
    """Accuracy of automated decisions vs share automated, with the picked thresholds."""
    fig, ax = plt.subplots(figsize=(6, 4.4))
    curves = [(data, "raw confidence", RAW)]
    if not np.array_equal(np.argsort(-data.conf, kind="stable"),
                          np.argsort(-fixed.conf, kind="stable")) or \
            not np.array_equal(data.pred, fixed.pred):
        curves.append((fixed, f"{summary['fix_shown']} (cross-fitted)", FIX))
    for d, label, color in curves:
        pts = SelectiveCurve(np.round(d.conf, CONF_DECIMALS), d.correct).curve(201)
        ax.plot([p["coverage"] for p in pts], [1 - p["risk"] for p in pts], color=color,
                label=label)
    for i, row in enumerate(summary["thresholds"]["targets"]):
        A = row["target"]
        ax.axhline(A, color="grey", ls=":", lw=1)
        held, sure = row["held_out"], (row.get("assured") or {}).get("held_out")
        if held["accuracy"] is not None:
            ax.plot(held["coverage"], held["accuracy"], "kD", ms=6)
            text = (f"target {A:.0%}: {held['coverage']:.0%} automated "
                    f"(held-out acc {held['accuracy']:.1%})")
            if sure and sure["accuracy"] is not None:
                ax.plot(sure["coverage"], sure["accuracy"], "D", ms=6, mfc="none", mec="k")
                text += f"; assured {sure['coverage']:.0%} ({sure['accuracy']:.1%})"
            ax.annotate(text, (held["coverage"], held["accuracy"]), textcoords="axes fraction",
                        xytext=(0.30, 0.30 - 0.07 * i), fontsize=7,
                        arrowprops={"arrowstyle": "-", "color": "grey", "lw": 0.6})
    ax.set_xlabel("coverage (share of items automated, most confident first)")
    ax.set_ylabel("accuracy of automated items")
    ax.set_xlim(0, 1.0)
    lo = min(0.5, data.correct.mean() - 0.05)
    ax.set_ylim(lo, 1.01)
    ax.set_title(title or "Automate-or-escalate trade-off")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def per_class(summary: dict, path: Path, top: int = 20, title: str = "") -> Path | None:
    rows = [r for r in summary["per_class"] if r["n_pred"] >= 5][:top]
    if not rows:
        return None
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(rows) + 1.4))
    y = np.arange(len(rows))
    ax.barh(y + 0.2, [r["gap"] for r in rows], 0.4, color=RAW, label="raw")
    if summary["fix_shown"] != "none":
        ax.barh(y - 0.2, [r["gap_cal"] or 0 for r in rows], 0.4, color=FIX,
                label=summary["fix_shown"])
    ax.set_yticks(y, [f"{r['label'][:28]} (n={r['n_pred']})" for r in rows], fontsize=7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("mean confidence - precision (> 0: overconfident when predicting it)")
    ax.set_title(title or "Gap by predicted option")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def methods(summary: dict, path: Path, title: str = "") -> Path:
    rows = summary["methods"]
    names = list(rows)
    metric = summary["selection_metric"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 0.35 * len(names) + 1.6), sharey=True)
    y = np.arange(len(names))[::-1]
    colors = [FIX if n == summary["recommended"] else "tab:gray" for n in names]
    a1.barh(y, [rows[n]["metrics"]["ece"] for n in names], color=colors)
    a1.set_yticks(y, names)
    a1.set_xlabel("ECE (cross-fitted)")
    a2.barh(y, [rows[n]["loss"] for n in names], color=colors)
    a2.set_xlabel(f"{metric} (cross-fitted)")
    lo = min(rows[n]["loss"] for n in names)
    a2.set_xlim(lo * 0.9, max(rows[n]["loss"] for n in names) * 1.02)
    for a in (a1, a2):
        a.grid(alpha=0.3, axis="x")
    fig.suptitle(title or f"Methods (recommended: {summary['recommended']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
