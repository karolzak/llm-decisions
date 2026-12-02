"""Extended mechanics probes for any decision API target (model-agnostic port of the
probes in scripts/azure_decisions_probes.py that do not depend on the Azure API surface).

    limits     option / score-level / question-count limits and edge cases (status per case)
    choices    latency, billed tokens and refusal rate vs number of meaningless options
               (option_000 ... option_NNN, no descriptions)
    questions  latency and billed tokens vs number of yes/no questions in one request
    input      latency and billed tokens vs input length (fresh ~45-token paragraphs per rep,
               so a prompt cache cannot help)
    multiq     billing and latency of one vs two questions over a ~900-token state: is the
               state billed once per request or once per question?
    scores     score answers with 2-10 levels: which formula produces `confidence`

Requests go through edb.probing.clients.make_client(configs/probe_targets/<target>.yaml), one at
a time (latency is measured without queueing), paced below the target's max_rpm, with 429
retries. Records: artifacts/extended_probes/<target>/<probe>.jsonl. Summary:
docs/results/2026-12-02-decision-models-comparison/extended-probes-<target>.json.

Usage:
    python scripts/decision_extended_probes.py --target decision-1.1 --dry-run
    python scripts/decision_extended_probes.py --target decision-1.1
    python scripts/decision_extended_probes.py --target decision-1 --profile small  # <=100 calls
    python scripts/decision_extended_probes.py --target decision-1.1 --analyze-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from edb.probing.api import DecisionRequest, Option, Question
from edb.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "2026-12-02-decision-models-comparison"
PROBES = ["limits", "choices", "questions", "input", "multiq", "scores"]

TICKET = "I was charged twice for my order and nobody answers my emails."
DEPTS = [
    Option("billing", "Payments, invoices, and refunds."),
    Option("technical", "Problems using the product."),
    Option("shipping", "Delivery and tracking."),
    Option("other", "Requests outside these categories."),
]
SCORE_TEXTS = [
    TICKET,
    "The app crashed once yesterday but works fine now.",
    "Our whole production database was deleted and customers cannot log in. Urgent!",
    "Could you tell me how to change my profile picture?",
    "Your service is terrible, I want a full refund and I am contacting my lawyer.",
    "Minor typo on the pricing page: 'recieve'.",
]
PROFILES: dict[str, dict[str, Any]] = {
    # ~150 requests; Decision-1.1 (2,250 RPM deployment) finishes in a few minutes.
    "full": {"reps": 5, "choices": [2, 4, 16, 77, 255], "questions": [1, 10, 50, 100, 200, 255],
             "input": [1, 20, 200], "multiq_reps": 3, "score_levels": [2, 3, 4, 5, 7, 10],
             "limits": True},
    # <=100 requests for Decision-1 (10 RPM deployment, ~10 minutes at 9 RPM). Its limits are
    # already documented (docs/results/2026-10-20-decision1-probes).
    "small": {"reps": 3, "choices": [2, 16, 77, 255], "questions": [1, 10, 100, 255],
              "input": [1, 20, 200], "multiq_reps": 2, "score_levels": [2, 3, 5, 10],
              "limits": False},
}


# ---------------------------------------------------------------------- request builders
def options(k: int) -> list[Option]:
    return [Option(f"option_{i:03d}") for i in range(k)]


def choice_q(name: str = "department", opts: list[Option] | None = None,
             instructions: str = "Which department should handle this message?") -> Question:
    return Question(name, instructions, "choice", list(opts if opts is not None else DEPTS))


def noul_q(name: str, instructions: str = "Is the customer angry?") -> Question:
    return Question(name, instructions, "noul")


def score_q(k: int, name: str = "severity",
            instructions: str = "How severe is this issue?") -> Question:
    return Question(name, instructions, "score", [Option(str(i), f"Level {i}") for i in range(k)])


def long_document(n_paragraphs: int, seed: str = "A") -> str:
    """Deterministic ~45-token paragraphs; the seed changes every paragraph's text."""
    paras = [
        f"Section {seed}{i}. Customers on plan {seed}{i} may request a refund within {10 + i % 20} "
        f"days of purchase when the product is defective, the delivery is more than {i % 7 + 2} "
        f"days late, or the invoice lists a duplicate charge. Refunds go to the original card."
        for i in range(n_paragraphs)
    ]
    return "Refund policy.\n\n" + "\n\n".join(paras)


def limit_cases() -> list[tuple[str, DecisionRequest]]:
    many = [noul_q(f"q{i}", f"Does the message mention the number {i}?") for i in range(256)]
    return [
        ("choices_1", DecisionRequest(TICKET, [choice_q(opts=options(1))])),
        ("choices_2", DecisionRequest(TICKET, [choice_q(opts=options(2))])),
        ("choices_255", DecisionRequest(TICKET, [choice_q(opts=options(255))])),
        ("choices_256", DecisionRequest(TICKET, [choice_q(opts=options(256))])),
        ("choices_empty_value", DecisionRequest(TICKET, [choice_q(
            opts=[Option("", "No department."), *DEPTS[:2]])])),
        ("levels_1", DecisionRequest(TICKET, [score_q(1)])),
        ("levels_2", DecisionRequest(TICKET, [score_q(2)])),
        ("levels_10", DecisionRequest(TICKET, [score_q(10)])),
        ("levels_11", DecisionRequest(TICKET, [score_q(11)])),
        ("questions_0", DecisionRequest(TICKET, [])),
        ("questions_255", DecisionRequest(TICKET, many[:255])),
        ("questions_256", DecisionRequest(TICKET, many)),
        ("state_empty", DecisionRequest("", [choice_q()])),
        ("instructions_empty", DecisionRequest(TICKET, [choice_q(instructions="")])),
    ]


def plan(profile: dict[str, Any], stamp: str) -> dict[str, list[dict[str, Any]]]:
    """Every request of every probe, as {case, series, x, rep, request} jobs."""
    reps = profile["reps"]
    jobs: dict[str, list[dict[str, Any]]] = {p: [] for p in PROBES}
    if profile["limits"]:
        jobs["limits"] = [{"case": c, "request": r} for c, r in limit_cases()]
    for k in profile["choices"]:
        req = DecisionRequest(TICKET, [choice_q(opts=options(k))])
        jobs["choices"] += [{"case": f"choices_{k}", "series": "choices", "x": k, "rep": r,
                             "request": req} for r in range(reps)]
    for n in profile["questions"]:
        req = DecisionRequest(TICKET, [noul_q(f"q{i}", f"Does the message mention topic {i}?")
                                       for i in range(n)])
        jobs["questions"] += [{"case": f"questions_{n}", "series": "questions", "x": n, "rep": r,
                               "request": req} for r in range(reps)]
    for paras in profile["input"]:
        jobs["input"] += [{"case": f"input_paras_{paras}", "series": "input_paras", "x": paras,
                           "rep": r, "request": DecisionRequest(
                               long_document(paras, seed=f"L{stamp}-{r}-"), [noul_q("p")])}
                          for r in range(reps)]
    variants = {
        "choice": [choice_q()],
        "choice+choice": [choice_q(), choice_q("department_copy")],
        "choice+noul": [choice_q(), noul_q("angry")],
    }
    for r in range(profile["multiq_reps"]):
        state = long_document(20, seed=f"M{stamp}-{r}-")  # fresh per rep, shared by variants
        jobs["multiq"] += [{"case": f"multiq_{v}", "series": "multiq", "x": v, "rep": r,
                            "request": DecisionRequest(state, qs)} for v, qs in variants.items()]
    for t, text in enumerate(SCORE_TEXTS):
        jobs["scores"] += [{"case": f"scores_k{k}_t{t}", "series": "scores", "x": k, "rep": 0,
                            "request": DecisionRequest(text, [score_q(k)])}
                           for k in profile["score_levels"]]
    return jobs


# ---------------------------------------------------------------------- calling
def answer_record(a: Any) -> dict[str, Any]:
    return {"type": a.type, "probabilities": a.probabilities, "choice": a.choice,
            "confidence": a.confidence, "score": a.score}


def is_refusal(answer: dict[str, Any]) -> bool:
    return answer.get("type") == "refusal" or (
        answer.get("type") in ("choice", "score") and not answer.get("probabilities"))


async def call(client: Any, request: DecisionRequest, pause_s: float,
               max_attempts: int = 8) -> dict[str, Any]:
    import httpx
    from azure.core.exceptions import ClientAuthenticationError

    from edb.providers.retry import HTTPError

    rec: dict[str, Any] = {}
    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        try:
            r = await client.decide(request)
            rec = {"status": 200, "latency_ms": round(r.latency_ms, 1),
                   "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                   "model": r.model,
                   "answers": {k: answer_record(a) for k, a in r.answers.items()}}
        except HTTPError as exc:
            if exc.status == 429 and attempt < max_attempts:
                await asyncio.sleep(10 * attempt)
                continue
            rec = {"status": exc.status, "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                   "error": str(exc)[:600]}
        except (httpx.TransportError, ClientAuthenticationError) as exc:
            if attempt < max_attempts:
                await asyncio.sleep(10 * attempt)
                continue
            rec = {"status": None, "error": f"{type(exc).__name__}: {exc}"[:600]}
        except ValueError as exc:  # HTTP 200 whose answers the client cannot map
            rec = {"status": "unparsed", "error": str(exc)[:600]}
        rec["attempts"] = attempt
        break
    await asyncio.sleep(pause_s)
    return rec


def compact(probe: str, job: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in job.items() if k != "request"}
    out["n_questions"] = len(job["request"].questions)
    out.update(rec)
    answers = rec.get("answers")
    if answers is not None:
        out["n_answers"] = len(answers)
        out["refusals"] = sum(is_refusal(a) for a in answers.values())
        if probe in ("questions", "limits") and len(answers) > 3:
            out["answers"] = dict(list(answers.items())[:3])
        elif probe == "choices":
            out["answers"] = {k: {**a, "probabilities": None} for k, a in answers.items()}
    return out


def records_dir(target: str) -> Path:
    return get_settings().artifacts_dir / "extended_probes" / target


def read(target: str, probe: str) -> list[dict[str, Any]]:
    path = records_dir(target) / f"{probe}.jsonl"
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


async def run(target: str, probes: list[str], profile: dict[str, Any]) -> None:
    from edb.probing.clients import load_probe_target, make_client

    tgt = load_probe_target(target)
    pause = 60.0 / tgt.max_rpm if tgt.max_rpm else 0.0
    jobs = plan(profile, str(int(time.time())))
    client = make_client(tgt)
    records_dir(target).mkdir(parents=True, exist_ok=True)
    try:
        await call(client, DecisionRequest(TICKET, [noul_q("warmup")]), pause)  # token + TLS
        for probe in probes:
            out = []
            for job in jobs[probe]:
                out.append(compact(probe, job, await call(client, job["request"], pause)))
            (records_dir(target) / f"{probe}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
            ok = sum(r.get("status") == 200 for r in out)
            print(f"[{target}] {probe}: {ok}/{len(out)} HTTP 200", flush=True)
    finally:
        await client.aclose()


# ---------------------------------------------------------------------- analysis
def latency_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Median latency, billed input tokens and refusals per (series, x)."""
    groups: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["series"], r["x"]), []).append(r)
    rows = []
    for (series, x), rs in groups.items():
        ok = [r for r in rs if r.get("status") == 200]
        ms = sorted(r["latency_ms"] for r in ok)
        tok = [r["input_tokens"] for r in ok if r.get("input_tokens") is not None]
        rows.append({"series": series, "x": x, "n": len(rs), "ok": len(ok),
                     "median_ms": round(statistics.median(ms)) if ms else None,
                     "min_ms": round(ms[0]) if ms else None,
                     "max_ms": round(ms[-1]) if ms else None,
                     "input_tokens": round(statistics.median(tok)) if tok else None,
                     "refusals": sum(r.get("refusals", 0) for r in ok)})
    return rows


def slope(rows: list[dict[str, Any]], key: str) -> float | None:
    """(y at largest x - y at smallest x) / (x range) over the rows that have y."""
    pts = sorted((r["x"], r[key]) for r in rows if r.get(key) is not None)
    if len(pts) < 2 or pts[-1][0] == pts[0][0]:
        return None
    return (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])


def multiq_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Second-question cost over a shared ~900-token state. If the service bills the state once
    per question, tokens(2 questions) - tokens(1 question) is about the whole 1-question bill;
    if once per request, it is only the second question's own tokens."""
    by: dict[str, dict[int, dict[str, Any]]] = {}
    for r in records:
        if r.get("status") == 200:
            by.setdefault(r["x"], {})[r["rep"]] = r
    out: dict[str, Any] = {"variants": {
        v: {"n": len(rs), "input_tokens": statistics.median(r["input_tokens"] for r in rs.values()),
            "median_ms": statistics.median(r["latency_ms"] for r in rs.values())}
        for v, rs in by.items()}}
    base = by.get("choice", {})
    for v in ("choice+choice", "choice+noul"):
        reps = sorted(set(base) & set(by.get(v, {})))
        if not reps:
            continue
        extra = [by[v][r]["input_tokens"] - base[r]["input_tokens"] for r in reps]
        ratio = [by[v][r]["latency_ms"] / base[r]["latency_ms"] for r in reps]
        out[v] = {"extra_input_tokens": statistics.median(extra),
                  "extra_tokens_share_of_1q_bill": statistics.median(
                      e / base[r]["input_tokens"] for e, r in zip(extra, reps, strict=True)),
                  "latency_ratio_vs_1q": statistics.median(ratio)}
    return out


def score_candidates(ps: list[float], score: float | None) -> dict[str, float]:
    """Candidate `confidence` formulas for a score answer with level probabilities ps."""
    k = len(ps)
    mode = max(range(k), key=lambda i: ps[i])
    mad_mode = sum(p * abs(i - mode) for i, p in enumerate(ps))
    mad_uniform = sum(abs(i - (k - 1) // 2) for i in range(k)) / k
    ent = -sum(p * math.log(p) for p in ps if p > 0)
    s = score if score is not None else sum(i * p for i, p in enumerate(ps))
    var = sum(p * (i - s) ** 2 for i, p in enumerate(ps))
    half = (k - 1) / 2
    return {
        "pmax_formula": (max(ps) - 1 / k) / (1 - 1 / k),
        "mad_mode_vs_uniform": max(0.0, 1 - mad_mode / mad_uniform),
        "one_minus_norm_entropy": 1 - ent / math.log(k),
        "one_minus_sd_over_max": 1 - math.sqrt(var) / half,
        "max_prob": max(ps),
    }


def scores_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = sorted({str(r.get("status")) for r in records})
    errs: dict[int, dict[str, list[float]]] = {}
    score_err: list[float] = []
    for r in records:
        if r.get("status") != 200:
            continue
        for a in (r.get("answers") or {}).values():
            probs = a.get("probabilities") or {}
            if a.get("type") != "score" or not probs or a.get("confidence") is None:
                continue
            ps = [probs.get(str(i), 0.0) for i in range(len(probs))]
            if a.get("score") is not None:
                score_err.append(abs(a["score"] - sum(i * p for i, p in enumerate(ps))))
            for name, v in score_candidates(ps, a.get("score")).items():
                errs.setdefault(len(ps), {}).setdefault(name, []).append(abs(a["confidence"] - v))
    by_k = {k: {"n": len(next(iter(d.values()))),
                **{n: round(statistics.mean(v), 4) for n, v in d.items()}}
            for k, d in sorted(errs.items())}
    pooled = {n: statistics.mean(v for d in errs.values() for v in d[n])
              for n in next(iter(errs.values()), {})}
    return {"statuses": statuses, "n_answers": sum(d["n"] for d in by_k.values()),
            "mean_abs_err_by_levels": by_k,
            "best_formula": min(pooled, key=pooled.get) if pooled else None,
            "score_is_expected_level_max_abs_err": max(score_err) if score_err else None}


def limits_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        if r.get("status") == 200:
            result = f"HTTP 200, {r.get('n_answers')} answers"
            if r.get("refusals"):
                result += f" ({r['refusals']} refusals)"
        else:
            result = f"HTTP {r.get('status')}: {(r.get('error') or '')[:140]}"
        rows.append({"case": r["case"], "result": result})
    return rows


def spend_usd(records: list[dict[str, Any]], pricing: Any) -> float:
    return sum((r.get("input_tokens") or 0) * pricing.input
               + (r.get("output_tokens") or 0) * pricing.output for r in records) / 1e6


def summarize(target: str) -> dict[str, Any]:
    recs = {p: read(target, p) for p in PROBES}
    lat = [r for p in ("choices", "questions", "input") for r in recs[p]]
    rows = latency_rows(lat)
    out: dict[str, Any] = {"target": target, "generated": time.strftime("%Y-%m-%d %H:%M"),
                           "requests": sum(len(v) for v in recs.values()),
                           "models_seen": sorted({r["model"] for v in recs.values() for r in v
                                                  if r.get("model")})}
    if recs["limits"]:
        out["limits"] = limits_summary(recs["limits"])
    if rows:
        out["latency"] = {"rows": rows}
        for s in ("choices", "questions", "input_paras"):
            sub = [r for r in rows if r["series"] == s]
            out["latency"][f"{s}_ms_slope"] = slope(sub, "median_ms")
            out["latency"][f"{s}_tokens_slope"] = slope(sub, "input_tokens")
        out["refusals_by_options"] = {
            r["x"]: {"ok": r["ok"], "refusals": r["refusals"]}
            for r in rows if r["series"] == "choices"}
    if recs["multiq"]:
        out["multiq"] = multiq_summary(recs["multiq"])
    if recs["scores"]:
        out["scores"] = scores_summary(recs["scores"])
    try:
        from edb.config import load_model_config

        out["spend_usd"] = spend_usd([r for v in recs.values() for r in v],
                                     load_model_config(target).pricing)
    except Exception:  # noqa: BLE001 - no model config / pricing for this target
        out["spend_usd"] = None
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, help="configs/probe_targets/<name>")
    parser.add_argument("--probe", nargs="+", default=PROBES, choices=PROBES)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument("--dry-run", action="store_true", help="print request counts only")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    if args.dry_run:
        jobs = plan(profile, "0")
        counts = {p: len(jobs[p]) for p in args.probe}
        print(json.dumps({**counts, "total (+1 warm-up)": sum(counts.values()) + 1}, indent=1))
        return 0
    if not args.analyze_only:
        asyncio.run(run(args.target, args.probe, profile))
    summary = summarize(args.target)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"extended-probes-{args.target}.json"
    path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({summary['requests']} requests, "
          f"${summary['spend_usd'] or 0:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
