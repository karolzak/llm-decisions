"""Charts for docs/results/2026-12-01-azure-openai-decisions.

Usage:
    uv run python scripts/azure_decisions_charts.py

Reads the leaderboards copied into the results folder, the same-session latency A/B summary
(`latency-ab.json`, from scripts/azure_decisions_latency_ab.py) plus the git-ignored probe and
run artifacts (`artifacts/probes/{azure-openai-decisions,decision-1}`, `artifacts/runs`).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

OUT = Path("docs/results/2026-12-01-azure-openai-decisions")
ART = Path("artifacts")
AZ_INPUT_USD_PER_M = 0.10  # assumed GPT-6 Luna input rate; see docs-research.md
TARGETS = {"azure-openai-decisions": "Azure Decisions", "decision-1": "Decision-1"}
TARGET_COLORS = {"azure-openai-decisions": "#1f77b4", "decision-1": "#d62728"}
RUNS = {
    "a2az_azure_openai_decisions": ("Azure Decisions (A2az)", "#1f77b4"),
    "b1_decision1": ("Decision-1 (B1)", "#d62728"),
    "b1_decision11": ("Decision-1.1 (sibling study)", "#9467bd"),
    "a1_gpt6_luna": ("GPT-6 Luna, generate (A1)", "#ff7f0e"),
    "a1v_gpt6_luna_verbalized": ("GPT-6 Luna, verbalized (A1v)", "#bcbd22"),
    "s1_emb_logreg": ("Embeddings + logreg (S1, supervised)", "#2ca02c"),
}
DATASETS = {"ace": "ACE (3 options)", "banking77": "BANKING77 (77 options)"}
# Decision-1.1 test accuracy and logged $/1k requests, copied from
# docs/results/2026-12-01-decision-1.1 (branch karolzak/decision-1-1-benchmarks; same test items).
D11_REF = {
    "ace": {"short": (0.866, 0.034), "verbose": (0.837, None)},
    "banking77": {"short": (0.839, 0.046)},
}


def _plain_125(x: float, _pos: int) -> str:
    """Label log-axis ticks at 1, 2 and 5 x 10^n in plain notation; leave the rest blank."""
    if x <= 0:
        return ""
    mantissa = x / 10 ** np.floor(np.log10(x))
    return f"{x:g}" if any(abs(mantissa - m) < 1e-6 for m in (1, 2, 5)) else ""


PLAIN_125 = FuncFormatter(_plain_125)


def _summary(target: str) -> dict:
    path = ART / "probes" / target / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))["probes"]


def _records(target: str, probe: str) -> list[dict]:
    path = ART / "probes" / target / f"{probe}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def accuracy_vs_cost_latency() -> None:
    ab = json.loads((OUT / "latency-ab.json").read_text(encoding="utf-8"))["datasets"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for col, (ds, title) in enumerate(DATASETS.items()):
        df = pd.read_csv(OUT / ds / "leaderboard_product.csv")
        points = []
        for r in df.itertuples():
            base, catalog = r.run.split("__")
            if base not in RUNS:
                continue
            # List price without prompt-cache effects: the A2az short and verbose runs share
            # cached ACE contexts, so their logged costs depend on which ran first.
            cost = r.in_tok * AZ_INPUT_USD_PER_M / 1000 if base.startswith("a2az") else r.usd_per_1k
            points.append((base, catalog, r.acc, cost))
        points += [("b1_decision11", cat, acc, cost) for cat, (acc, cost) in D11_REF[ds].items()]
        lat = ab[ds]["by_experiment"]
        for base, catalog, acc, cost in points:
            name, color = RUNS[base]
            marker = "o" if catalog == "short" else "s"
            # The same-session A/B covers short labels only; S1 was not part of it.
            p50 = lat[base]["p50_ms"] if catalog == "short" and base in lat else None
            for row, x in ((0, cost), (1, p50)):
                if x is None:
                    continue
                ax = axes[row][col]
                ax.scatter(x, acc, color=color, marker=marker, s=70, edgecolor="black", lw=0.5)
                ax.annotate(catalog, (x, acc), xytext=(5, -3), textcoords="offset points",
                            fontsize=7, color="dimgrey")
        axes[0][col].set_title(title)
        axes[0][col].set_xlabel("USD per 1,000 requests (log scale)")
        axes[1][col].set_xlabel("median latency, ms (log scale), same-session A/B, "
                                f"n = {ab[ds]['n']}")
        for row in (0, 1):
            axes[row][col].set_xscale("log")
            axes[row][col].xaxis.set_major_formatter(PLAIN_125)
            axes[row][col].xaxis.set_minor_formatter(PLAIN_125)
            axes[row][col].set_ylabel("test accuracy")
            axes[row][col].grid(alpha=0.3, which="both")
        ticks = [250, 500, 1000, 2000, 4000]
        axes[1][col].set_xticks(ticks, [str(t) for t in ticks])
        axes[1][col].xaxis.set_minor_formatter(NullFormatter())
    handles = [Line2D([], [], marker="o", ls="", color=c, markeredgecolor="black", label=n)
               for n, c in RUNS.values()]
    handles += [Line2D([], [], marker="o", ls="", color="white", markeredgecolor="black",
                       label="short labels"),
                Line2D([], [], marker="s", ls="", color="white", markeredgecolor="black",
                       label="verbose labels (with descriptions)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Test accuracy vs. cost and same-session latency\n(A2az cost = list price, "
                 "no cache discount; latency A/B at concurrency 1, S1 not included)")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT / "accuracy_vs_cost_latency.png", dpi=130)
    plt.close(fig)


def _pairwise_tv(target: str) -> dict[str, float]:
    by_item: dict[str, list[dict]] = {}
    for rec in _records(target, "determinism"):
        if rec["error"]:
            continue
        probs = rec["response"]["answers"]["decision"]["probabilities"]
        by_item.setdefault(rec["item_id"], []).append(probs)
    out: dict[str, list[float]] = {}
    for item, reps in by_item.items():
        ds = item.split(":")[0]
        for a, b in itertools.combinations(reps, 2):
            tv = 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))
            out.setdefault(ds, []).append(tv)
    return {ds: float(np.mean(v)) for ds, v in out.items()}


def robustness_vs_decision1() -> None:
    metrics = {
        "Option reordering:\nchoice flip rate": lambda s, t, ds:
            s["order"]["result"][ds]["flip_rate_vs_original"],
        "Option reordering:\nmean TV distance": lambda s, t, ds:
            s["order"]["result"][ds]["mean_tv_vs_original"],
        "Identical repeats:\nmean pairwise TV": lambda s, t, ds: _pairwise_tv(t)[ds],
        "Question paraphrase:\nchoice flip rate": lambda s, t, ds:
            s["paraphrase"]["result"][ds]["paraphrase_flip_rate"],
        "Duplicate option placed first:\nshare kept by original": lambda s, t, ds:
            s["duplicate"]["result"][ds]["original_name_share_dup_before"],
    }
    summaries = {t: _summary(t) for t in TARGETS}
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 3.8))
    width = 0.38
    for ax, (title, fn) in zip(axes, metrics.items(), strict=True):
        for i, target in enumerate(TARGETS):
            vals = [fn(summaries[target], target, ds) for ds in DATASETS]
            xs = np.arange(len(DATASETS)) + (i - 0.5) * width
            bars = ax.bar(xs, vals, width, color=TARGET_COLORS[target], label=TARGETS[target])
            ax.bar_label(bars, fmt="%.3f", fontsize=7)
        ax.set_xticks(np.arange(len(DATASETS)), [d.upper() if d == "ace" else "BANKING77"
                                                 for d in DATASETS])
        ax.set_title(title, fontsize=9)
        ax.margins(y=0.15)
    axes[0].legend(fontsize=8)
    fig.suptitle("Probe robustness (lower is better except the last panel; 16 dev items per "
                 "dataset, 6 for repeats; Decision-1 paraphrase uses 50)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "robustness_vs_decision1.png", dpi=130)
    plt.close(fig)


def token_overhead() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for target, name in TARGETS.items():
        per_k = _summary(target)["cardinality"]["result"]["per_k"]
        ks = sorted(int(k) for k in per_k if per_k[k].get("input_tokens"))
        ax.plot(ks, [per_k[str(k)]["input_tokens"] for k in ks], "o-",
                color=TARGET_COLORS[target], label=name)
    ax.set_xlabel("number of options K (BANKING77 dev items, short names)")
    ax.set_ylabel("billed input tokens (mean)")
    ax.set_title("Billed input tokens vs. number of options")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "token_overhead.png", dpi=130)
    plt.close(fig)


def _pmax(ds: str, run: str) -> np.ndarray:
    path = ART / "runs" / ds / run / "test" / "predictions.jsonl"
    vals = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if not rec["error"] and rec["probabilities"]:
            vals.append(max(rec["probabilities"].values()))
    return np.array(vals)


def confidence_histograms() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.linspace(0, 1, 41)
    for ax, ds in zip(axes, DATASETS, strict=True):
        for run in ("a2az_azure_openai_decisions__short", "b1_decision1__short"):
            name, color = RUNS[run.split("__")[0]]
            ax.hist(_pmax(ds, run), bins=bins, color=color, alpha=0.55, label=name,
                    weights=None)
        ax.set_title(f"{DATASETS[ds]}, test, short labels")
        ax.set_xlabel("top-option probability")
        ax.set_ylabel("answers")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    fig.suptitle("Top-option probability: Azure Decisions piles up at 1.00 (0.01 grid)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "confidence_histograms.png", dpi=130)
    plt.close(fig)


def latency_scaling() -> None:
    rows = json.loads((OUT / "mechanics.json").read_text(encoding="utf-8"))["latency"]["rows"]
    labels = {"choices": "options per question (2-255)",
              "questions": "questions per request (1-400)",
              "input_paras": "input document length (fresh, uncached)"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for series, label in labels.items():
        pts = sorted((r["input_tokens"], r["median_ms"], r["min_ms"]) for r in rows
                     if r["series"] == series)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"{label}: median")
        ax.plot([p[0] for p in pts], [p[2] for p in pts], ":", color=ax.lines[-1].get_color(),
                alpha=0.6)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(PLAIN_125)
    ax.xaxis.set_minor_formatter(PLAIN_125)
    ax.set_xlabel("billed input tokens (log scale)")
    ax.set_ylabel("latency, ms (10 sequential calls; dotted = min)")
    ax.set_title("Azure Decisions latency vs. request size")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "latency_scaling.png", dpi=130)
    plt.close(fig)


def main() -> int:
    accuracy_vs_cost_latency()
    robustness_vs_decision1()
    token_overhead()
    confidence_histograms()
    latency_scaling()
    print("charts written to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
