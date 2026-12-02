"""Measure the calibration gap on labelled data and compare fixes without leakage.

Everything reported about a *fix* is cross-fitted: each item's calibrated confidence comes from
a calibrator that never saw it. Raw-gap metrics get bootstrap confidence intervals and are
compared with the ECE a perfectly calibrated model would show on the same number of items, so
small labelled sets don't over-read noise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from edb.calgap import calibrators as C
from edb.calgap.data import Predictions
from edb.calibration.metrics import (
    CONF_DECIMALS,
    EPS,
    SelectiveCurve,
    brier,
    nll,
    reliability_bins,
)

GAP_SIZES = ((0.02, "small"), (0.05, "moderate"), (0.15, "large"))  # above: "very large"


@dataclass
class DiagnoseConfig:
    methods: list[str] | None = None  # None = every applicable method
    folds: int = 5
    bootstrap: int = 1000
    temp_bootstrap: int = 200
    n_bins: int = 15
    targets: tuple[float, ...] = (0.9, 0.95)
    nominal: tuple[float, ...] = (0.6, 0.7, 0.8, 0.9, 0.95)
    min_accept: int = 10
    max_dirichlet_k: int = C.MAX_DIRICHLET_K
    allow_decision_change: bool = False  # let vector/dirichlet be recommended
    seed: int = 0


@dataclass
class Diagnosis:
    summary: dict[str, Any]
    calibrator: C.Calibrator  # recommended method, fitted on all the labelled data
    data: Predictions
    oof: dict[str, Predictions] = field(default_factory=dict)  # cross-fitted, per method

    @property
    def recommended(self) -> str:
        return self.summary["recommended"]


# ----------------------------------------------------------------------------- metrics
def bin_index(conf: np.ndarray, n_bins: int) -> np.ndarray:
    """Same equal-width binning as `edb.calibration.metrics.reliability_bins`."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)


def ece_from_bins(b: np.ndarray, conf: np.ndarray, correct: np.ndarray, n_bins: int) -> float:
    sc = np.bincount(b, weights=conf, minlength=n_bins)
    sk = np.bincount(b, weights=correct.astype(float), minlength=n_bins)
    return float(np.abs(sk - sc).sum() / len(conf))


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    return ece_from_bins(bin_index(conf, n_bins), conf, correct, n_bins)


def classwise_ece(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    K = P.shape[1]
    return float(np.mean([ece(P[:, k], y == k, n_bins) for k in range(K)]))


def item_loss(d: Predictions) -> np.ndarray:
    """Per-item proper loss used for model selection: NLL in full mode, else top-label."""
    if d.full:
        return -np.log(np.clip(d.P[np.arange(d.n), d.gold], 1e-12, 1.0))
    return C.binary_logloss(d.conf, d.correct)


def metrics(d: Predictions, n_bins: int = 15) -> dict[str, float]:
    conf, correct = np.round(d.conf, CONF_DECIMALS), d.correct
    out = {
        "n": d.n,
        "accuracy": float(correct.mean()),
        "mean_conf": float(conf.mean()),
        "overconfidence": float(conf.mean() - correct.mean()),
        "ece": ece(conf, correct, n_bins),
        "logloss_top": float(C.binary_logloss(conf, correct).mean()),
        "brier_top": float(np.mean((conf - correct) ** 2)),
        "aurc": SelectiveCurve(conf, correct).aurc(),
    }
    if d.full:
        out["nll"] = nll(d.P, d.gold)
        out["brier"] = brier(d.P, d.gold)
        out["cw_ece"] = classwise_ece(d.P, d.gold, n_bins)
    return out


def wilson_lb_array(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> np.ndarray:
    """95% Wilson lower bound of k successes in n trials (elementwise)."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n)


def wilson_lb(k: float, n: float, z: float = 1.96) -> float | None:
    return None if n <= 0 else float(wilson_lb_array(k, n, z))


def _ci(samples: np.ndarray) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


# ---------------------------------------------------------------------------- the gap
def bootstrap_raw(d: Predictions, boot: np.ndarray, n_bins: int) -> dict[str, list[float]]:
    conf, correct = np.round(d.conf, CONF_DECIMALS), d.correct.astype(float)
    b, loss = bin_index(conf, n_bins), item_loss(d)
    acc = correct[boot].mean(axis=1)
    mc = conf[boot].mean(axis=1)
    eces = np.array([ece_from_bins(b[s], conf[s], correct[s], n_bins) for s in boot])
    key = "nll" if d.full else "logloss_top"
    return {"accuracy": _ci(acc), "mean_conf": _ci(mc), "overconfidence": _ci(mc - acc),
            "ece": _ci(eces), key: _ci(loss[boot].mean(axis=1))}


def ece_null(d: Predictions, n_bins: int, reps: int, rng: np.random.Generator) -> dict:
    """ECE a perfectly calibrated model would show on these confidences (finite-n noise)."""
    conf = np.round(d.conf, CONF_DECIMALS)
    b = bin_index(conf, n_bins)
    sims = np.array([ece_from_bins(b, conf, rng.random(d.n) < conf, n_bins)
                     for _ in range(reps)])
    return {"mean": float(sims.mean()), "p95": float(np.percentile(sims, 95))}


def temperature_estimate(d: Predictions, boot: np.ndarray, folds) -> dict[str, Any]:
    """Fitted temperature with a bootstrap CI and per-fold values. T > 1 = overconfident."""
    method = "temperature" if d.full else "top_temp"
    T = C.make(method).fit(d).params["T"]
    Ts = np.array([C.make(method).fit(d.subset(s)).params["T"] for s in boot])
    per_fold = [C.make(method).fit(d.subset(tr)).params["T"] for tr, _ in folds]
    out = {"method": method, "T": T, "ci": _ci(Ts), "folds": per_fold}
    if d.full:
        out["top_label_T"] = C.make("top_temp").fit(d).params["T"]
    return out


# ------------------------------------------------------------------------------- fixes
def cross_fit(d: Predictions, method: str, folds) -> tuple[Predictions, list[dict]]:
    """Out-of-fold calibrated predictions: every item is scored by a map fitted without it."""
    pred, conf = d.pred.copy(), d.conf.copy()
    P = None if d.P is None else d.P.copy()
    params = []
    for tr, te in folds:
        cal = C.make(method).fit(d.subset(tr))
        part = cal.transform(d.subset(te))
        pred[te], conf[te] = part.pred, part.conf
        if P is not None:
            P[te] = part.P
        params.append(cal.params)
    return Predictions(d.labels, pred, conf, d.gold, P, d.ids), params


def compare_methods(d: Predictions, cfg: DiagnoseConfig, folds, boot: np.ndarray
                    ) -> tuple[dict[str, Any], dict[str, Predictions]]:
    names, skipped = C.applicable(d, cfg.methods, cfg.max_dirichlet_k)
    oof = {"none": d}
    for name in names:
        if name != "none":
            oof[name], _ = cross_fit(d, name, folds)
    losses = {m: item_loss(p) for m, p in oof.items()}
    means = {m: float(v.mean()) for m, v in losses.items()}
    best = min(means, key=means.get)
    pool = [m for m in oof if cfg.allow_decision_change or not C.METHODS[m].changes_decision]
    best_pool = min(pool, key=means.get)
    boot_loss = {m: v[boot].mean(axis=1) for m, v in losses.items()}
    rows: dict[str, Any] = {}
    eces: dict[str, np.ndarray] = {}
    for m, p in oof.items():
        conf, correct = np.round(p.conf, CONF_DECIMALS), p.correct.astype(float)
        b = bin_index(conf, cfg.n_bins)
        rows[m] = {"metrics": metrics(p, cfg.n_bins)}
        eces[m] = np.array([ece_from_bins(b[s], conf[s], correct[s], cfg.n_bins) for s in boot])
    for m in oof:
        cls = C.METHODS[m]
        rows[m].update(
            complexity=cls.complexity, monotone=cls.monotone,
            changes_decision=cls.changes_decision, summary=cls.summary,
            loss=means[m], loss_vs_none=means[m] - means["none"],
            loss_vs_none_ci=_ci(boot_loss[m] - boot_loss["none"]),
            loss_vs_best=means[m] - means[best_pool],
            loss_vs_best_ci=_ci(boot_loss[m] - boot_loss[best_pool]),
            ece_vs_none=rows[m]["metrics"]["ece"] - rows["none"]["metrics"]["ece"],
            ece_vs_none_ci=_ci(eces[m] - eces["none"]),
        )
    # simplest eligible method whose loss is not significantly worse than the best eligible one
    order = list(C.METHODS)
    tied = [m for m in pool if rows[m]["loss_vs_best_ci"][0] <= 0]
    recommended = min(tied, key=lambda m: (C.METHODS[m].complexity, order.index(m)))
    return {"selection_metric": "nll" if d.full else "logloss_top", "best": best,
            "best_eligible": best_pool, "recommended": recommended, "methods": rows,
            "skipped": skipped,
            "decision_bias": decision_bias(oof, best, recommended, boot_loss, boot)}, oof


def decision_bias(oof: dict[str, Predictions], best: str, recommended: str,
                  boot_loss: dict[str, np.ndarray], boot: np.ndarray) -> dict[str, Any] | None:
    """Flag when a decision-changing map beats the recommended calibration significantly.

    That means the model's probabilities carry a systematic option bias that your labels can
    correct, e.g. it over-predicts one option. It goes beyond calibration (decisions change),
    so it is reported, not applied, unless `allow_decision_change` is set.
    """
    if best == recommended or not C.METHODS[best].changes_decision:
        return None
    dl = _ci(boot_loss[best] - boot_loss[recommended])
    a_best, a_rec = oof[best].correct.astype(float), oof[recommended].correct.astype(float)
    da = a_best[boot].mean(axis=1) - a_rec[boot].mean(axis=1)
    if dl[1] >= 0:
        return None
    changed = oof[best].pred != oof[recommended].pred
    return {"method": best, "loss_gain_ci": dl,
            "accuracy": float(a_best.mean()), "accuracy_recommended": float(a_rec.mean()),
            "accuracy_gain": float(a_best.mean() - a_rec.mean()), "accuracy_gain_ci": _ci(da),
            "changed_decisions": int(changed.sum())}


# -------------------------------------------------------------------------- thresholds
def pick_threshold(conf: np.ndarray, correct: np.ndarray, target: float,
                   min_accept: int = 10, assured: bool = False) -> dict[str, float] | None:
    """Lowest threshold (largest coverage) whose accepted set has accuracy >= target.

    `assured`: require the 95% Wilson lower bound of that accuracy to be >= target instead of
    the point estimate. Automates less, but holds on new data from the same distribution,
    where the point rule falls short about half the time.

    Tie-aware: items with equal confidence are accepted or rejected together, so only whole
    confidence levels are candidate cut points.
    """
    conf = np.round(np.asarray(conf, dtype=float), CONF_DECIMALS)
    order = np.argsort(-conf, kind="stable")
    c, k = conf[order], np.asarray(correct)[order].astype(float)
    levels, starts = np.unique(-c, return_index=True)
    ends = np.append(starts[1:], len(c))
    cum_k = np.cumsum(k)[ends - 1]
    acc = cum_k / ends
    score = wilson_lb_array(cum_k, ends) if assured else acc
    ok = np.flatnonzero((score >= target - 1e-12) & (ends >= min_accept))
    if not len(ok):
        return None
    g = ok[-1]
    return {"threshold": float(-levels[g]), "accepted": int(ends[g]),
            "coverage": float(ends[g] / len(c)), "accuracy": float(acc[g]),
            "accuracy_lb": float(wilson_lb_array(cum_k[g], ends[g]))}


def policy(conf: np.ndarray, correct: np.ndarray, threshold: float | None) -> dict[str, Any]:
    if threshold is None:
        return {"coverage": 0.0, "accepted": 0, "accuracy": None, "accuracy_lb": None}
    accept = np.round(conf, CONF_DECIMALS) >= np.round(threshold, CONF_DECIMALS)
    k, n = float(correct[accept].sum()), int(accept.sum())
    return {"coverage": float(accept.mean()), "accepted": n,
            "accuracy": k / n if n else None, "accuracy_lb": wilson_lb(k, n)}


def threshold_tables(d: Predictions, fixed: Predictions, fix_name: str, cal: C.Calibrator,
                     cfg: DiagnoseConfig, folds) -> dict[str, Any]:
    """Two ways to set an automate-or-escalate threshold.

    nominal: accept when confidence >= t, read literally. Shows what "p >= 0.9" really buys
        with raw vs (cross-fitted) calibrated confidence.
    targets: pick the cut point empirically so accepted accuracy >= A (point rule) or so its
        95% lower bound >= A (assured rule). Selected on training folds and scored on the
        held-out fold (honest), then re-selected on all data to deploy.
    """
    correct = d.correct
    nominal = [{"t": t, "raw": policy(d.conf, correct, t),
                "calibrated": policy(fixed.conf, fixed.correct, t)} for t in cfg.nominal]

    def rule(A: float, assured: bool) -> dict[str, Any]:
        acc_k = acc_n = 0.0
        fold_thr = []
        for tr, te in folds:
            pick = pick_threshold(d.conf[tr], correct[tr], A, cfg.min_accept, assured)
            fold_thr.append(None if pick is None else pick["threshold"])
            if pick is not None:
                accept = np.round(d.conf[te], CONF_DECIMALS) >= pick["threshold"]
                acc_k += correct[te][accept].sum()
                acc_n += accept.sum()
        deploy = pick_threshold(d.conf, correct, A, cfg.min_accept, assured)
        if deploy is not None and cal.top_label:
            deploy["calibrated_value"] = float(cal.map_conf(deploy["threshold"]))
        return {"fold_thresholds": fold_thr,
                "held_out": {"coverage": acc_n / d.n, "accepted": int(acc_n),
                             "accuracy": acc_k / acc_n if acc_n else None,
                             "accuracy_lb": wilson_lb(acc_k, acc_n)},
                "deploy": deploy}

    targets = []
    for A in cfg.targets:
        row = {"target": A, **rule(A, False), "assured": rule(A, True),
               "nominal_calibrated": policy(fixed.conf, fixed.correct, A)}
        if cal.monotone:
            row["nominal_raw_equivalent"] = cal.inverse(A)
        targets.append(row)
    return {"fix": fix_name, "nominal": nominal, "targets": targets}


def per_class(d: Predictions, fixed: Predictions) -> list[dict[str, Any]]:
    """Gap per predicted option: how sure the model is when it says X vs how often X is right."""
    rows = []
    for k, label in enumerate(d.labels):
        m = d.pred == k
        if not m.any():
            continue
        precision = float(d.correct[m].mean())
        mf = fixed.pred == k
        rows.append({
            "label": label, "n_pred": int(m.sum()), "n_gold": int((d.gold == k).sum()),
            "precision": precision, "mean_conf": float(d.conf[m].mean()),
            "gap": float(d.conf[m].mean() - precision),
            "n_pred_cal": int(mf.sum()),
            "precision_cal": float(fixed.correct[mf].mean()) if mf.any() else None,
            "mean_conf_cal": float(fixed.conf[mf].mean()) if mf.any() else None,
            "gap_cal": float(fixed.conf[mf].mean() - fixed.correct[mf].mean())
            if mf.any() else None,
        })
    return sorted(rows, key=lambda r: -abs(r["gap"]) * r["n_pred"])


# --------------------------------------------------------------------------- top level
def verdict(raw: dict, ci: dict, temp: dict, null: dict, rec: str,
            bias: dict | None = None) -> dict[str, Any]:
    lo, hi = temp["ci"]
    oc_lo, oc_hi = ci["overconfidence"]
    if lo > 1 or oc_lo > 0:
        direction = "overconfident"
    elif hi < 1 or oc_hi < 0:
        direction = "underconfident"
    else:
        direction = "no significant direction"
    e = raw["ece"]
    size = next((name for cut, name in GAP_SIZES if e <= cut), "very large")
    within_noise = e <= null["p95"]
    if rec != "none":
        action = f"recalibrate with `{rec}` (simplest method statistically tied with the best)"
    elif within_noise:
        action = ("no recalibration needed: the gap is within finite-sample noise and no fix "
                  "beats the raw probabilities out of fold")
    else:
        action = ("no fix reliably beats the raw probabilities out of fold at this sample size: "
                  "keep the raw scores, set thresholds empirically, and label more items "
                  "before recalibrating")
    text = (f"{direction}; {size} gap (ECE {e:.3f}"
            + (", within finite-sample noise" if within_noise else "") + f"); {action}")
    if bias:
        text += (f". Decision bias detected: `{bias['method']}` re-learns the decision from "
                 f"your labels and raises accuracy from {bias['accuracy_recommended']:.3f} to "
                 f"{bias['accuracy']:.3f} out of fold")
    return {"direction": direction, "size": size, "ece_within_noise": bool(within_noise),
            "action": action, "decision_bias": bias is not None, "text": text}


def rounding(d: Predictions) -> dict[str, Any] | None:
    """Exact zeros and a coarse grid in full-mode probabilities (an API that rounds them)."""
    if not d.full:
        return None
    P = d.P
    inner = P[(P > 0) & (P < 1)]
    grid = None
    if inner.size >= 50:
        for dec in (1, 2):
            x = inner * 10**dec
            if np.mean(np.abs(x - np.round(x)) < 1e-6) >= 0.99:
                grid = 10.0**-dec
                break
    p_gold = P[np.arange(d.n), d.gold]
    item_nll = -np.log(np.clip(p_gold, EPS, 1.0))
    gold_zero = p_gold == 0
    return {"zero_share": float(np.mean(P == 0)), "grid": grid,
            "gold_zero": int(gold_zero.sum()), "gold_zero_share": float(gold_zero.mean()),
            "gold_zero_nll_share": float(item_nll[gold_zero].sum() / max(item_nll.sum(), EPS))}


def rounding_warning(r: dict[str, Any] | None) -> str | None:
    if not r or not (r["grid"] or r["gold_zero"] or r["zero_share"] >= 0.05):
        return None
    found = []
    if r["grid"]:
        found.append(f"values sit on a {r['grid']:g} grid")
    if r["zero_share"] > 0:
        found.append(f"{r['zero_share']:.0%} are exactly 0")
    if r["gold_zero"]:
        found.append(f"{r['gold_zero']} items ({r['gold_zero_share']:.1%}) give the correct "
                     f"option exactly 0, which is {r['gold_zero_nll_share']:.0%} of the NLL")
        why = ("Those zeros dominate NLL and temperature scaling on log p cannot rescue them, "
               "so the full-mode comparison is unreliable")
    else:
        why = ("Rounding distorts NLL and the fitted temperature (temperature scaling on log p "
               "cannot move exact zeros), so treat the full-mode comparison with care")
    return ("probabilities look rounded: " + "; ".join(found) + f". {why}. Re-run with "
            "`--top-label` (Platt / isotonic on the decision's confidence) for "
            "automate-or-escalate thresholds, or smooth the probabilities (add a small constant "
            "below the rounding step, renormalise, and apply the same smoothing in production) "
            "if you need the full distribution")


def warnings_for(d: Predictions, info: dict | None) -> list[str]:
    out = []
    w = rounding_warning(rounding(d))
    if w:
        out.append(w)
    errors = int((~d.correct).sum())
    if d.n < 200:
        out.append(f"only {d.n} labelled items: intervals are wide; aim for 300+ "
                   "(see the label-budget curve in the docs)")
    if errors < 30:
        out.append(f"only {errors} wrong decisions: the confidence of errors is poorly "
                   "estimated, so thresholds above ~0.9 are unreliable")
    if info:
        for key in ("dropped_no_prediction", "dropped_no_gold", "unmatched_gold"):
            if info.get(key):
                out.append(f"{info[key]} rows skipped ({key.replace('_', ' ')})")
        if info.get("mode") == "top-label" and info.get("partial_rows"):
            out.append("probabilities are partial (top-label mode): full-distribution "
                       "methods and NLL are unavailable")
    return out


def diagnose(d: Predictions, cfg: DiagnoseConfig | None = None,
             info: dict | None = None) -> Diagnosis:
    cfg = cfg or DiagnoseConfig()
    if d.gold is None:
        raise ValueError("diagnose needs gold labels")
    rng = np.random.default_rng(cfg.seed)
    boot = rng.integers(0, d.n, size=(cfg.bootstrap, d.n))
    folds = C.fold_indices(d.correct, cfg.folds, cfg.seed)

    raw = metrics(d, cfg.n_bins)
    ci = bootstrap_raw(d, boot, cfg.n_bins)
    null = ece_null(d, cfg.n_bins, 200, rng)
    temp = temperature_estimate(d, boot[:cfg.temp_bootstrap], folds)
    comparison, oof = compare_methods(d, cfg, folds, boot)
    rec = comparison["recommended"]
    # show the effect of a fix even when none is needed
    fix_name = rec if rec != "none" else min(
        (m for m in oof if m != "none" and (cfg.allow_decision_change
                                            or not C.METHODS[m].changes_decision)),
        key=lambda m: comparison["methods"][m]["loss"], default="none")
    fixed = oof[fix_name]
    calibrator = C.make(rec).fit(d)
    fix_cal = calibrator if fix_name == rec else C.make(fix_name).fit(d)

    summary = {
        "input": info or {}, "mode": d.mode, "n": d.n, "K": d.K,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        "raw": raw, "raw_ci": ci, "ece_null": null, "temperature": temp,
        **comparison,
        "fix_shown": fix_name,
        "calibrator": {"method": rec, "describe": calibrator.describe(),
                       "params": calibrator.to_dict()["params"]},
        "thresholds": threshold_tables(d, fixed, fix_name, fix_cal, cfg, folds),
        "per_class": per_class(d, fixed) if d.K > 2 else [],
        "reliability": {"raw": reliability_bins(np.round(d.conf, CONF_DECIMALS), d.correct,
                                                cfg.n_bins),
                        "calibrated": reliability_bins(np.round(fixed.conf, CONF_DECIMALS),
                                                       fixed.correct, cfg.n_bins)},
        "warnings": warnings_for(d, info),
    }
    summary["verdict"] = verdict(raw, ci, temp, null, rec, comparison["decision_bias"])
    return Diagnosis(summary, calibrator, d, oof)
