"""Markdown report for a `Diagnosis`."""

from __future__ import annotations

from typing import Any


def _f(x: Any, nd: int = 3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _pct(x: Any, nd: int = 1) -> str:
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def _ci(ci: list[float] | None, nd: int = 3, signed: bool = False) -> str:
    if not ci:
        return ""
    fmt = f"{{:+.{nd}f}}" if signed else f"{{:.{nd}f}}"
    return f"[{fmt.format(ci[0])}, {fmt.format(ci[1])}]"


def _policy(p: dict) -> str:
    if not p["accepted"]:
        return "0% automated"
    return (f"{_pct(p['coverage'])} automated, acc {_pct(p['accuracy'])} "
            f"(≥{_pct(p['accuracy_lb'])})")


def render(s: dict[str, Any], title: str, plots: dict[str, str] | None = None,
           calibrator_path: str | None = None) -> str:
    plots = plots or {}
    raw, ci, temp, null = s["raw"], s["raw_ci"], s["temperature"], s["ece_null"]
    full = s["mode"] == "full"
    loss_name = "NLL" if full else "top-label log loss"
    loss_key = "nll" if full else "logloss_top"
    src = s["input"]
    out = [f"# Calibration gap: {title}", ""]
    where = f" (filter: {', '.join(src['where'])})" if src.get("where") else ""
    out += [f"Source: `{src.get('source', '?')}`{where} · **{s['n']}** labelled items · "
            f"**{s['K']}** options · **{s['mode']}** mode", "",
            f"**Verdict: {s['verdict']['text']}.**", ""]
    if s["warnings"]:
        out += ["> [!WARNING]", *[f"> - {w}" for w in s["warnings"]], ""]

    out += ["## 1. The gap (raw probabilities)", "",
            "| Metric | Value | 95% CI (bootstrap) |", "|---|---|---|",
            f"| Accuracy | {_f(raw['accuracy'])} | {_ci(ci['accuracy'])} |",
            f"| Mean confidence of the decision | {_f(raw['mean_conf'])} | "
            f"{_ci(ci['mean_conf'])} |",
            f"| Overconfidence (mean confidence − accuracy) | {raw['overconfidence']:+.3f} | "
            f"{_ci(ci['overconfidence'], signed=True)} |",
            f"| ECE ({s['config']['n_bins']} bins) | {_f(raw['ece'])} | {_ci(ci['ece'])} |",
            f"| ECE of a perfectly calibrated model, same items | {_f(null['mean'])} "
            f"(95th pct {_f(null['p95'])}) | |",
            f"| {loss_name} | {_f(raw[loss_key])} | {_ci(ci[loss_key])} |"]
    if full:
        out += [f"| Brier | {_f(raw['brier'])} | |",
                f"| Classwise ECE | {_f(raw['cw_ece'])} | |"]
    t_name = "Temperature" if temp["method"] == "temperature" else "Top-label temperature"
    folds = ", ".join(f"{t:.2f}" for t in temp["folds"])
    if temp["method"] == "temperature":
        t_note = ("T > 1 means the model is overconfident (probabilities need softening); "
                  "T < 1 underconfident.")
    else:
        t_note = ("On the decision's confidence T > 1 pulls it toward 0.5 and T < 1 pushes it "
                  "away, which lowers or raises it depending on which side of 0.5 it sits, "
                  "so the direction comes from the overconfidence row, not from T.")
    out += [f"| {t_name} T (fitted on all items) | {_f(temp['T'], 2)} | "
            f"{_ci(temp['ci'], 2)} |", "",
            f"{t_note} Per-fold T (each fitted on {s['config']['folds'] - 1}/"
            f"{s['config']['folds']} of the items): {folds}.", ""]

    rows = s["methods"]
    out += [f"## 2. Fixes compared ({s['config']['folds']}-fold cross-fitted)", "",
            "Every number below is out of fold: each item is scored by a map fitted on the "
            "other folds, so it estimates what the fix does on new data from the same "
            "distribution.", "",
            f"| Method | ECE | Δ ECE vs raw [95% CI] | {loss_name} | Δ vs raw [95% CI] | "
            "Accuracy | Notes |", "|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        m = r["metrics"]
        notes = []
        if name == s["recommended"]:
            notes.append("**recommended**")
        if name == s["best"]:
            notes.append("lowest loss")
        if r["changes_decision"]:
            notes.append("can change the decision"
                         + ("" if s["config"].get("allow_decision_change")
                            else "; not eligible by default"))
        label = f"**{name}**" if name == s["recommended"] else name
        if name == "none":
            out.append(f"| {label} (raw) | {_f(m['ece'])} | | {_f(r['loss'], 4)} | | "
                       f"{_f(m['accuracy'])} | {'; '.join(notes)} |")
            continue
        out.append(f"| {label} | {_f(m['ece'])} | {r['ece_vs_none']:+.3f} "
                   f"{_ci(r['ece_vs_none_ci'], signed=True)} | {_f(r['loss'], 4)} | "
                   f"{r['loss_vs_none']:+.4f} {_ci(r['loss_vs_none_ci'], 4, True)} | "
                   f"{_f(m['accuracy'])} | {'; '.join(notes)} |")
    eligible = ("any method" if s["config"].get("allow_decision_change")
                else "methods that keep the model's decision")
    out += ["", f"Selection rule: among {eligible}, the simplest one whose {loss_name} is not "
            f"significantly worse than the best one (paired bootstrap). Recommended: "
            f"`{s['recommended']}`, fitted on all items → {s['calibrator']['describe']}."]
    bias = s.get("decision_bias")
    if bias:
        if bias.get("accuracy_gain_significant"):
            effect = (f"raises accuracy {bias['accuracy_recommended']:.3f} → "
                      f"{bias['accuracy']:.3f} (Δ {_ci(bias['accuracy_gain_ci'], signed=True)})")
        else:
            effect = (f"fits your labels significantly better (lower {loss_name}), while "
                      f"accuracy moves {bias['accuracy_recommended']:.3f} → "
                      f"{bias['accuracy']:.3f}, not a significant change "
                      f"(Δ {_ci(bias['accuracy_gain_ci'], signed=True)})")
        out += ["", "> [!IMPORTANT]",
                f"> **Decision bias detected.** `{bias['method']}` changes "
                f"{bias['changed_decisions']} of {s['n']} decisions and {effect} out of fold. "
                "The model's "
                "probabilities carry a systematic option bias that your labels can correct "
                "(e.g. one option is over-predicted, see §4). That re-learns the decision, which "
                "is more than calibration, so it is not recommended by default. Either re-run "
                "with `--allow-decision-change` to adopt it, or treat it as a signal to improve "
                "the instructions / option descriptions."]
    if s["skipped"]:
        out += ["", "Skipped: " + "; ".join(f"`{k}` ({v})" for k, v in s["skipped"].items())]
    out.append("")

    th = s["thresholds"]
    fix = th["fix"]
    out += ["## 3. Automate-or-escalate thresholds", "",
            "### What a literal confidence cut-off buys", "",
            f"Accept the decision when confidence ≥ t. Calibrated column uses `{fix}`, "
            "cross-fitted. Accuracy in brackets is the 95% Wilson lower bound.", "",
            f"| t | Raw confidence | {fix} |", "|---|---|---|"]
    for row in th["nominal"]:
        out.append(f"| {row['t']:.2f} | {_policy(row['raw'])} | {_policy(row['calibrated'])} |")
    out += ["", "### Threshold for a target accuracy", "",
            "Cut point chosen empirically on raw confidence so the automated items reach the "
            "target. *Point* requires the observed accuracy ≥ target; *assured* requires a "
            "one-sided 95% lower bound ≥ target that holds across the up to 20 cut points it "
            "searches (Bonferroni-corrected Wilson), so the chosen cut point misses the target "
            "on new data at most 5% of the time; the point rule falls short about half the "
            "time. Chosen on training folds and scored on the "
            "held-out fold (honest estimate), then re-chosen on all items for deployment. An "
            "empirically chosen cut point does not need calibration: monotone fixes only "
            "relabel it. Deploy thresholds are on the **raw** confidence scale "
            "(`apply --raw-threshold`); the value in brackets is the same cut on the "
            "recommended calibrator's scale, shown only when that map keeps the accepted set "
            "unchanged.", "",
            "| Target | Rule | Held-out: automated / accuracy (LB) | Deploy: raw threshold | "
            "Deploy: in-sample automated / accuracy | Calibrated cut-off ≥ target, held out |",
            "|---|---|---|---|---|---|"]
    for row in th["targets"]:
        for rule, r in (("point", row), ("assured", row.get("assured"))):
            if r is None:
                continue
            h, dep = r["held_out"], r["deploy"]
            held = (f"{_pct(h['coverage'])} / {_pct(h['accuracy'])} "
                    f"(≥{_pct(h['accuracy_lb'])})" if h["accepted"] else "not reachable")
            dep_t = "not reachable" if dep is None else f"{dep['threshold']:.4f}"
            if dep is not None and dep.get("calibrated_value") is not None:
                dep_t += f" (= {dep['calibrated_value']:.3f} calibrated)"
            dep_in = ("–" if dep is None else
                      f"{_pct(dep['coverage'])} / {_pct(dep['accuracy'])}")
            lit = _policy(row["nominal_calibrated"]) if rule == "point" else ""
            out.append(f"| {_pct(row['target'], 0)} | {rule} | {held} | {dep_t} | {dep_in} | "
                       f"{lit} |")
    out.append("")

    if s["per_class"]:
        out += ["## 4. Gap by predicted option", "",
                "Largest |gap| × count first (top 10; full table in `per_class.csv`).", "",
                f"| Predicted option | n | Precision | Mean confidence | Gap | Gap after {fix} |",
                "|---|---|---|---|---|---|"]
        for r in s["per_class"][:10]:
            gap_cal = "–" if r["gap_cal"] is None else f"{r['gap_cal']:+.3f}"
            out.append(f"| {r['label']} | {r['n_pred']} | {_f(r['precision'])} | "
                       f"{_f(r['mean_conf'])} | {r['gap']:+.3f} | {gap_cal} |")
        out.append("")

    if plots:
        out += ["## 5. Plots", ""]
        out += [f"![{name}]({file})" for name, file in plots.items()]
        out.append("")

    cal = calibrator_path or "calibrator.json"
    out += ["## 6. Next steps", "",
            f"- The recommended calibrator is saved as `{cal}`. Apply it to new predictions "
            "and route on one of two scales:",
            f"  - raw confidence, with a deploy threshold from §3 (what was evaluated there): "
            f"`python -m edb.calgap apply new_predictions.jsonl --calibrator {cal} "
            f"--raw-threshold <raw cut> --out calibrated.jsonl`",
            f"  - calibrated confidence, with a literal cut-off t: "
            f"`python -m edb.calgap apply new_predictions.jsonl --calibrator {cal} "
            f"--threshold <t> --out calibrated.jsonl`",
            "- Re-run `diagnose` on a fresh labelled sample periodically, and whenever the "
            "prompt, option set, model version or input mix changes.",
            "- A calibrator fitted here only transfers to data like this sample. If production "
            "inputs differ, label a sample of them and re-check.", ""]
    return "\n".join(out)
