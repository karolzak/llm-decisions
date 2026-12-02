"""`python -m edb.calgap <command>`: measure and close a decision model's calibration gap.

    collect   get a decision model's probabilities for your labelled dataset
    diagnose  measure the gap, compare fixes out of fold, write a report + calibrator
    fit       fit one calibrator (or the recommended one) and save it as JSON
    apply     calibrate new predictions and mark each automate / escalate
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from edb.calgap import calibrators as C
from edb.calgap.data import Predictions, load_predictions, read_rows

DEFAULT_OUT = Path("artifacts") / "calgap"


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(",") if x.strip())


def _dump(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item()
                               if hasattr(o, "item") else str(o)) + "\n", encoding="utf-8")


def _stem(path: str) -> str:
    name = Path(path).name
    for suffix in (".gz", ".jsonl", ".json", ".csv"):
        name = name.removesuffix(suffix)
    return name


def _labels(args: argparse.Namespace) -> list[str] | None:
    if not getattr(args, "labels_file", None):
        return None
    from edb.calgap.collect import load_options

    return [o.value for o in load_options(args.labels_file)]


def _load(args: argparse.Namespace, require_gold: bool = True,
          labels: list[str] | None = None, extend_labels: bool = False,
          top_label: bool = False) -> tuple[Predictions, dict]:
    data, info = load_predictions(
        args.predictions, gold_file=args.gold_file, where=args.where or (),
        labels=labels or _labels(args), top_label=args.top_label or top_label,
        require_gold=require_gold, id_key=args.id_key, extend_labels=extend_labels)
    print(f"loaded {data.n} items, K={data.K}, {data.mode} mode"
          + (f", accuracy {data.correct.mean():.3f}" if data.labelled else ""), file=sys.stderr)
    return data, info


def _add_input(p: argparse.ArgumentParser) -> None:
    p.add_argument("predictions", help="JSONL/JSON/CSV (optionally .gz) of predictions")
    p.add_argument("--gold-file", help="separate labels file joined on --id-key")
    p.add_argument("--where", action="append", metavar="KEY=VALUE",
                   help="keep only rows with this field value (repeatable)")
    p.add_argument("--labels-file", help="option list / label catalog fixing the label order")
    p.add_argument("--top-label", action="store_true",
                   help="use only the decision's confidence even if full probabilities exist")
    p.add_argument("--id-key", default="id")


def _add_diag(p: argparse.ArgumentParser) -> None:
    p.add_argument("--methods", help=f"comma list from: {', '.join(C.METHODS)} (default: all "
                   "applicable)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--targets", type=_floats, default=(0.9, 0.95),
                   help="target accuracies for automated decisions, e.g. 0.9,0.95")
    p.add_argument("--thresholds", type=_floats, default=(0.6, 0.7, 0.8, 0.9, 0.95),
                   help="literal confidence cut-offs to tabulate")
    p.add_argument("--min-accept", type=int, default=10)
    p.add_argument("--max-dirichlet-k", type=int, default=C.MAX_DIRICHLET_K)
    p.add_argument("--allow-decision-change", action="store_true",
                   help="allow recommending vector/dirichlet, which can change decisions")
    p.add_argument("--seed", type=int, default=0)


def _config(args: argparse.Namespace):
    from edb.calgap.diagnose import DiagnoseConfig

    return DiagnoseConfig(
        methods=args.methods.split(",") if args.methods else None, folds=args.folds,
        bootstrap=args.bootstrap, targets=args.targets, nominal=args.thresholds,
        min_accept=args.min_accept, max_dirichlet_k=args.max_dirichlet_k,
        allow_decision_change=args.allow_decision_change, seed=args.seed)


def write_diagnosis(diag, out: Path, title: str, plots: bool = True) -> Path:
    from edb.calgap import report

    out.mkdir(parents=True, exist_ok=True)
    s = diag.summary
    _dump(s, out / "summary.json")
    _dump(diag.calibrator.to_dict(), out / "calibrator.json")
    if s["per_class"]:
        with (out / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(s["per_class"][0]))
            w.writeheader()
            w.writerows(s["per_class"])
    files: dict[str, str] = {}
    if plots:
        from edb.calgap import plots as P

        fixed = diag.oof[s["fix_shown"]]
        files["Reliability"] = P.reliability(s, out / "reliability.png", title).name
        files["Coverage"] = P.coverage(s, diag.data, fixed, out / "coverage.png", title).name
        files["Methods"] = P.methods(s, out / "methods.png", title).name
        pc = P.per_class(s, out / "per_class.png", title=title)
        if pc:
            files["Per option"] = pc.name
    path = out / "report.md"
    path.write_text(report.render(s, title, files, "calibrator.json"), encoding="utf-8")
    return path


def cmd_diagnose(args: argparse.Namespace) -> int:
    from edb.calgap.diagnose import diagnose

    data, info = _load(args)
    diag = diagnose(data, _config(args), info)
    out = Path(args.out) if args.out else DEFAULT_OUT / _stem(args.predictions)
    path = write_diagnosis(diag, out, args.title or _stem(args.predictions), not args.no_plots)
    print(f"verdict: {diag.summary['verdict']['text']}")
    for w in diag.summary["warnings"]:
        print(f"warning: {w}")
    print(f"report:  {path}")
    print(f"calibrator ({diag.recommended}): {out / 'calibrator.json'}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    from edb.calgap.diagnose import pick_threshold

    data, info = _load(args)
    if args.method == "auto":
        from edb.calgap.diagnose import diagnose

        cal = diagnose(data, _config(args), info).calibrator
    else:
        cal = C.make(args.method).fit(data)
    payload = cal.to_dict()
    if args.target:
        fitted = cal.transform(data)
        pick = pick_threshold(fitted.conf, fitted.correct, args.target, args.min_accept,
                              assured=args.assured)
        # an unreachable target is stored explicitly so `apply` escalates everything
        payload["threshold"] = {
            "target": args.target, **(pick or {"threshold": None}),
            "reachable": pick is not None, "rule": "assured" if args.assured else "point",
            "scale": "calibrated", "in_sample": True}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _dump(payload, out)
    print(f"{cal.describe()} -> {out}")
    if args.target:
        t = payload["threshold"]
        print("threshold: target not reachable; `apply` will escalate every item" if not
              t["reachable"] else
              f"threshold {t['threshold']:.4f} (calibrated): {t['coverage']:.1%} automated at "
              f"{t['accuracy']:.1%} accuracy, in sample")
    return 0


def _routing(args: argparse.Namespace, spec: dict[str, Any]
             ) -> tuple[float | None, str, bool]:
    """(threshold, scale, unreachable) from the flags, else from the saved calibrator."""
    if args.raw_threshold is not None:
        return args.raw_threshold, "raw", False
    if args.threshold is not None:
        return args.threshold, "calibrated", False
    if "threshold" not in spec:
        return None, "calibrated", False
    stored = spec["threshold"] or {}  # null: written by an older version when unreachable
    if stored.get("threshold") is None:
        return None, stored.get("scale", "calibrated"), True
    return float(stored["threshold"]), stored.get("scale", "calibrated"), False


def cmd_apply(args: argparse.Namespace) -> int:
    from edb.calgap.diagnose import accept_mask, metrics, wilson_lb

    spec = json.loads(Path(args.calibrator).read_text(encoding="utf-8"))
    cal = C.from_dict(spec)
    # load the data the way the calibrator was fitted: same option catalogue, same input mode
    data, _ = _load(args, require_gold=False, labels=cal.labels,
                    extend_labels=cal.top_label, top_label=cal.input_mode == "top-label")
    fixed = cal.transform(data)
    threshold, scale, unreachable = _routing(args, spec)
    accept = None
    if unreachable:
        target = (spec.get("threshold") or {}).get("target")
        print(f"warning: the saved threshold{f' for target {target:.0%}' if target else ''} "
              "was not reachable on the fitting data, so every item is escalated; pass "
              "--threshold or --raw-threshold to override", file=sys.stderr)
        accept = np.zeros(data.n, dtype=bool)
    elif threshold is not None:
        accept = accept_mask(data.conf if scale == "raw" else fixed.conf, threshold)
    rows = []
    for i in range(data.n):
        row: dict[str, Any] = {"id": data.ids[i], "pred": data.labels[fixed.pred[i]],
                               "confidence": float(fixed.conf[i]),
                               "raw_confidence": float(data.conf[i])}
        if fixed.pred[i] != data.pred[i]:
            row["raw_pred"] = data.labels[data.pred[i]]
        if fixed.full:
            row["probabilities"] = dict(zip(data.labels, map(float, fixed.P[i]), strict=True))
        if accept is not None:
            row["decision"] = "automate" if accept[i] else "escalate"
        if data.labelled:
            row["gold"] = data.labels[data.gold[i]]
        rows.append(row)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {len(rows)} rows -> {args.out}")
    if accept is not None:
        cut = "not reachable" if unreachable else f"{threshold:.4f} ({scale})"
        print(f"threshold {cut}: {accept.mean():.1%} automated")
    if data.labelled:
        before, after = metrics(data), metrics(fixed)
        print("monitoring check (labelled input):")
        for key in ("accuracy", "mean_conf", "ece", "nll", "logloss_top"):
            if key in before and key in after:
                print(f"  {key:12s} raw {before[key]:.4f} -> calibrated {after[key]:.4f}")
        if accept is not None:
            k, n = float(fixed.correct[accept].sum()), int(accept.sum())
            acc = "–" if not n else f"{k / n:.1%} (95% LB {wilson_lb(k, n):.1%})"
            print(f"  automated accuracy {acc} on {n} items")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    from edb.calgap.collect import run_collect

    instructions = args.instructions
    if args.instructions_file:
        instructions = Path(args.instructions_file).read_text(encoding="utf-8").strip()
    res = run_collect(args.dataset, args.target, args.out, options_file=args.options_file,
                      instructions=instructions, question=args.question, limit=args.limit,
                      concurrency=args.concurrency, retry_errors=args.retry_errors)
    print(json.dumps(res))
    return 0 if not res["errors"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m edb.calgap", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("diagnose", help="measure the gap and compare fixes")
    _add_input(p)
    _add_diag(p)
    p.add_argument("--out", help=f"output directory (default {DEFAULT_OUT}/<input name>)")
    p.add_argument("--title")
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_diagnose)

    p = sub.add_parser("fit", help="fit and save a calibrator")
    _add_input(p)
    _add_diag(p)
    p.add_argument("--method", default="auto", choices=["auto", *C.METHODS])
    p.add_argument("--target", type=float, help="also store a threshold reaching this accuracy")
    p.add_argument("--assured", action="store_true",
                   help="pick the threshold so a 95%% lower bound on accuracy, corrected for "
                   "the cut points searched, is >= target")
    p.add_argument("--out", default="calibrator.json")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("apply", help="calibrate predictions with a saved calibrator")
    _add_input(p)
    p.add_argument("--calibrator", required=True)
    scale = p.add_mutually_exclusive_group()
    scale.add_argument("--threshold", type=float,
                       help="automate when calibrated confidence >= this (default: the one "
                       "stored by `fit --target`)")
    scale.add_argument("--raw-threshold", type=float,
                       help="automate when the model's raw confidence >= this, e.g. a deploy "
                       "threshold from the diagnose report")
    p.add_argument("--out", help="write calibrated JSONL here")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("collect", help="collect a decision model's probabilities")
    p.add_argument("dataset", help="JSONL/CSV with id, state (or text), gold[, options]")
    p.add_argument("--target", default="decision-1",
                   help="probe target name from configs/probe_targets/")
    p.add_argument("--out", required=True)
    p.add_argument("--options-file", help="YAML/JSON option list or label catalog")
    p.add_argument("--instructions", help="question instructions shared by all rows")
    p.add_argument("--instructions-file")
    p.add_argument("--question", default="decision")
    p.add_argument("--limit", type=int)
    p.add_argument("--concurrency", type=int)
    p.add_argument("--retry-errors", action="store_true")
    p.set_defaults(func=cmd_collect)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # e.g. "→" on a cp1252 Windows console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    return args.func(args)


__all__ = ["build_parser", "main", "read_rows", "write_diagnosis"]
