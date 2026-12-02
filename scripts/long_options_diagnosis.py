"""Root-cause experiments for Decision-1.1's long-option drop.

The standard `long_options` probe (src/edb/probing/probes.py) gives Decision-1.1 0.375 on
`end_150`, against 0.94 with the intent at the start. In `end_150` the intent follows about
1,650 tokens of repeated filler in each of 4 option descriptions. Each variant here changes one
factor. All variants use 48 BANKING77 dev items: the probe's 16 plus 32 more, with the same
4-option subsets and opaque `opt_xxxx` ids.

    start_150, end_<n>   intent at the start, or after n filler sentences (n = 40..150)
    none_150             no intent anywhere: what the model does with no information
    idrep_150            end_150, but the late intent repeats the option id
    mid_<m>_150          intent after m of 150 filler sentences; the rest follows it
    varied_150           end_150 with non-repetitive neutral filler of about the same length
    varied_none_150      varied_150 without the intent
    k2_150, k8_150,      end_<n> with 2 or 8 options, to tell total length from
    k8_075, k8_start_075 per-option length (k8_start_075: the intent first, same length)
    named_150            end_150 with the intent names as option values
    end_150_tail_<t>,    end_150 followed by t more filler sentences of the same option, so
    varied_150_tail_050  the intent is no longer the last text before the next option

Records go to artifacts/probes/<target>/long_options_diag.jsonl through the probe runner, and
runs are resumable. The summary and chart go to
docs/results/2026-12-02-decision-models-comparison/long-options-diagnosis.{json,png}.

Usage:
    uv run python scripts/long_options_diagnosis.py --target decision-1.1 --dry-run
    uv run python scripts/long_options_diagnosis.py --target decision-1.1 --rpm 60
    uv run python scripts/long_options_diagnosis.py --target decision-1 --variants end_150 none_150
    uv run --with "transformers>=4.56" python scripts/long_options_diagnosis.py --catalogs
    uv run python scripts/long_options_diagnosis.py --analyze-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edb.probing.api import Option
from edb.probing.items import BaseItem, load_items, subset
from edb.probing.probes import FILLER, ProbeCase, choice_request, hash_str, norm_entropy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "2026-12-02-decision-models-comparison"
PROBE = "long_options_diag"
TARGETS = ("decision-1.1", "decision-1")
GEMMA = "google/gemma-4-26B-A4B"
# Gemma 4 tokens per character of the varied filler, measured with the GEMMA tokenizer on the
# first ~1,650 tokens of the pool, so varied_150 matches FILLER * 150 in length to about 1%.
VARIED_TOKENS_PER_CHAR = 0.187
FILLER_TOKENS = 11  # FILLER in the Gemma 4 tokenizer (Decision-1.1 bills 11.0 per repeat)


@dataclass(frozen=True)
class Variant:
    name: str
    before: int  # filler sentences before the intent
    after: int = 0  # filler sentences after the intent
    k: int = 4
    intent: bool = True
    idrep: bool = False
    varied: bool = False
    named: bool = False


VARIANTS = {v.name: v for v in [
    Variant("start_150", 0, 150),
    *(Variant(f"end_{n:03d}", n) for n in (40, 60, 80, 100, 125, 150)),
    Variant("none_150", 150, intent=False),
    Variant("idrep_150", 150, idrep=True),
    Variant("mid_050_150", 50, 100),
    Variant("mid_100_150", 100, 50),
    Variant("varied_150", 150, varied=True),
    Variant("varied_none_150", 150, intent=False, varied=True),
    Variant("k2_150", 150, k=2),
    Variant("k8_150", 150, k=8),
    Variant("k8_075", 75, k=8),
    Variant("k8_start_075", 0, 75, k=8),
    Variant("named_150", 150, named=True),
    Variant("end_150_tail_005", 150, 5),
    Variant("end_150_tail_050", 150, 50),
    Variant("varied_150_tail_050", 150, 50, varied=True),
]}


# ---------------------------------------------------------------------- varied filler
_SUBJ = ["The archive team", "The facilities office", "A regional coordinator",
         "The editorial board", "The translation desk", "The records group",
         "A visiting reviewer", "The training unit", "The planning committee",
         "The office manager", "The design studio", "A new volunteer"]
_VERB = ["reviewed", "reorganised", "catalogued", "summarised", "revised", "proofread",
         "relabelled", "indexed", "archived", "reformatted"]
_OBJ = ["the meeting minutes", "the shelf labels", "the floor plans", "the style guide",
        "the printer manual", "the visitor log", "the seating chart", "the glossary",
        "the onboarding checklist", "the holiday calendar", "the parking map",
        "the newsletter draft"]
_WHEN = ["on Monday", "last spring", "in early March", "after the summer break",
         "during the review week", "before noon", "on a quiet Friday", "late in October",
         "at the start of the season", "two weeks ago"]
_EXTRA = ["filed a brief summary", "noted two minor corrections",
          "shared the draft with colleagues", "scheduled a follow-up review",
          "left the originals untouched"]
_PLACE = ["the third-floor cabinet", "the shared drive", "the reading room", "the east wing",
          "the main library", "the records room"]
_DUR = ["five years", "one season", "the rest of the year", "three months", "a decade"]
_FREQ = ["every second Tuesday", "once a month", "each morning", "twice a year",
         "at the end of each week"]
_TOPIC = ["room bookings", "printer maintenance", "document naming", "the coffee rota",
          "desk allocation", "the recycling schedule", "window cleaning", "fire drills",
          "the reading list"]
_DESK = ["the front desk", "the office manager", "the team mailbox", "the facilities office"]
_ADJ = ["revised", "earlier", "illustrated", "condensed", "annotated", "original"]
_STYLE = ["plain", "numbered", "two-column", "bulleted"]
_TEMPLATES = [
    "{subj} {verb} {obj} {when}.",
    "{When}, {subj_l} {verb} {obj} and {extra}.",
    "Copies of {obj} are kept in {place} for {dur}.",
    "{subj} meets {freq} to discuss {topic}.",
    "Questions about {topic} go to {desk} first.",
    "The {adj} edition of {obj} replaced the {adj2} one {when}.",
    "{subj} prefers {style} formatting for {obj}.",
    "A short reminder about {topic} was posted {when}.",
]


def neutral_sentences(n: int, seed: str = "long-options") -> list[str]:
    """`n` distinct neutral sentences (office logistics, no banking vocabulary)."""
    rng = random.Random(seed)
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        subj = rng.choice(_SUBJ)
        when = rng.choice(_WHEN)
        adj, adj2 = rng.sample(_ADJ, 2)
        s = rng.choice(_TEMPLATES).format(
            subj=subj, subj_l=subj[0].lower() + subj[1:], verb=rng.choice(_VERB),
            obj=rng.choice(_OBJ), when=when, When=when[0].upper() + when[1:],
            extra=rng.choice(_EXTRA), place=rng.choice(_PLACE), dur=rng.choice(_DUR),
            freq=rng.choice(_FREQ), topic=rng.choice(_TOPIC), desk=rng.choice(_DESK),
            adj=adj, adj2=adj2, style=rng.choice(_STYLE))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


_POOL = neutral_sentences(400)


def varied_filler(start_tokens: int, n_tokens: int) -> str:
    """Neutral, non-repetitive text of about `n_tokens` tokens, taken from the sentence pool
    after skipping about `start_tokens` (so text before and after an intent differ)."""
    out, used = [], 0.0
    for s in _POOL:
        cost = len(s) * VARIED_TOKENS_PER_CHAR
        if used >= start_tokens + n_tokens:
            break
        if used >= start_tokens:
            out.append(s)
        used += cost
    return " ".join(out)


def filler(v: Variant, sentences: int, offset: int = 0) -> str:
    if sentences <= 0:
        return ""
    if v.varied:
        return varied_filler(offset * FILLER_TOKENS, sentences * FILLER_TOKENS)
    return (FILLER * sentences).strip()


def option_id(item: BaseItem, value: str) -> str:
    return f"opt_{hash_str(f'{item.id}:{value}') % 16**4:04x}"


def description(v: Variant, value: str, oid: str) -> str:
    fact = f"Intent of {oid}: {value}." if v.idrep else f"Intent: {value}."
    parts = [filler(v, v.before), fact if v.intent else "", filler(v, v.after, v.before)]
    return " ".join(p for p in parts if p)


def cases(items: list[BaseItem], variants: list[Variant], seed: int = 0) -> list[ProbeCase]:
    out = []
    for item in items:
        for v in variants:
            sub = subset(item, v.k, seed)
            opts = []
            for o in sub.options:
                oid = o.value if v.named else option_id(item, o.value)
                opts.append(Option(oid, description(v, o.value, oid)))
            gold = opts[sub.values.index(item.gold)].value
            out.append(ProbeCase(PROBE, f"{item.id}|{v.name}", item.id, v.name,
                                 choice_request(sub, opts), {"gold": gold, "k": v.k}))
    return out


# ---------------------------------------------------------------------- analysis
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def parsed(r: dict[str, Any]) -> dict[str, Any] | None:
    resp = r.get("response") or {}
    p = ((resp.get("answers") or {}).get("decision") or {}).get("probabilities")
    if not p:
        return None
    order = [o["value"] for q in r["request"]["questions"] for o in q["options"]]
    pred = max(p, key=p.get)
    gold = r["meta"]["gold"]
    return {"item": r["item_id"], "p": p, "order": order, "gold": gold, "pred": pred,
            "correct": pred == gold, "gold_pos": order.index(gold),
            "pred_pos": order.index(pred), "tokens": resp.get("input_tokens")}


def variant_rows(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[r["variant"]].append(r)
    rows = {}
    for name, recs in groups.items():
        ok = [x for x in map(parsed, recs) if x]
        k = recs[0]["meta"]["k"]
        n_ok, correct = len(ok), sum(x["correct"] for x in ok)
        by_gold: dict[int, list[bool]] = defaultdict(list)
        for x in ok:
            by_gold[x["gold_pos"]].append(x["correct"])
        pred_pos = Counter(x["pred_pos"] for x in ok)
        tokens = [x["tokens"] for x in ok if x["tokens"] is not None]
        rows[name] = {
            "n": len(recs), "ok": n_ok, "k": k, "chance": round(1 / k, 3),
            "accuracy": round(correct / n_ok, 3) if n_ok else None,
            "ci95": wilson(correct, n_ok),
            "mean_p_gold": _mean(x["p"][x["gold"]] for x in ok),
            "mean_p_next": _mean(x["p"][x["order"][x["gold_pos"] + 1]] for x in ok
                                 if x["gold_pos"] + 1 < k),
            "mean_p_prev": _mean(x["p"][x["order"][x["gold_pos"] - 1]] for x in ok
                                 if x["gold_pos"] > 0),
            "mean_max_p": _mean(max(x["p"].values()) for x in ok),
            "mean_norm_entropy": _mean(norm_entropy(x["p"]) for x in ok),
            "pred_first_share": round(pred_pos[0] / n_ok, 3) if n_ok else None,
            "pred_last_share": round(pred_pos[k - 1] / n_ok, 3) if n_ok else None,
            "accuracy_by_gold_position": {
                str(i): round(statistics.mean(v), 3) for i, v in sorted(by_gold.items())},
            "input_tokens_median": statistics.median(tokens) if tokens else None,
        }
    return dict(sorted(rows.items()))


def _mean(xs: Any) -> float | None:
    xs = list(xs)
    return round(statistics.mean(xs), 3) if xs else None


def tv(p: dict[str, float], q: dict[str, float]) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def paired(records: list[dict[str, Any]], a: str, b: str) -> dict[str, Any] | None:
    """Item-level agreement between two variants that share option ids and order."""
    by: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        x = parsed(r)
        if x and r["variant"] in (a, b):
            by[r["item_id"]][r["variant"]] = x
    pairs = [(d[a], d[b]) for d in by.values() if a in d and b in d]
    if not pairs:
        return None
    only_a = sum(x["correct"] and not y["correct"] for x, y in pairs)
    only_b = sum(y["correct"] and not x["correct"] for x, y in pairs)
    return {"n": len(pairs),
            "top1_agreement": round(statistics.mean(x["pred"] == y["pred"] for x, y in pairs), 3),
            "mean_tv": round(statistics.mean(tv(x["p"], y["p"]) for x, y in pairs), 3),
            "both_correct": sum(x["correct"] and y["correct"] for x, y in pairs),
            "only_first_correct": only_a, "only_second_correct": only_b,
            "mcnemar_exact_p": mcnemar_exact(only_a, only_b)}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 6)


def replication(new: list[dict[str, Any]], old: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The diagnosis repeats the standard probe's start_150 / end_150 requests on its 16 items."""
    old_by = {(r["item_id"], r["variant"]): parsed(r) for r in old}
    diffs, same = [], []
    for r in new:
        x, y = parsed(r), old_by.get((r["item_id"], r["variant"]))
        if x and y and x["order"] == y["order"]:
            diffs.append(max(abs(x["p"][k] - y["p"][k]) for k in x["p"]))
            same.append(x["pred"] == y["pred"])
    if not diffs:
        return None
    return {"n": len(diffs), "max_abs_dp": round(max(diffs), 6),
            "top1_agreement": round(statistics.mean(same), 3)}


def sweep_n(name: str) -> int | None:
    """Filler sentences before the intent for the plain `end_<n>` sweep variants."""
    m = re.fullmatch(r"end_(\d{3})", name)
    return int(m.group(1)) if m else None


def tokens_per_sentence(rows: dict[str, dict[str, Any]]) -> float | None:
    """Billed tokens per filler sentence per option, from the end_<n> sweep (4 options)."""
    pts = [(sweep_n(name), r["input_tokens_median"]) for name, r in rows.items()
           if sweep_n(name) is not None and r["input_tokens_median"] is not None]
    if len(pts) < 2:
        return None
    xs, ys = zip(*pts, strict=True)
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
    return round(slope / 4, 2)


def read_target(target: str, probe: str = PROBE) -> list[dict[str, Any]]:
    from edb.probing.runner import read_records, records_path

    return list(read_records(records_path(target, probe)).values())


def analyze() -> dict[str, Any]:
    out: dict[str, Any] = {"probe": PROBE, "targets": {}}
    for target in TARGETS:
        recs = read_target(target)
        if not recs:
            continue
        rows = variant_rows(recs)
        out["targets"][target] = {
            "requests": len(recs),
            "errors": sum(r["error"] is not None for r in recs),
            "items": len({r["item_id"] for r in recs}),
            "tokens_per_filler_sentence_per_option": tokens_per_sentence(rows),
            "variants": rows,
            "pairs": {f"{a} vs {b}": paired(recs, a, b) for a, b in [
                ("end_150", "none_150"), ("end_150", "start_150"), ("end_150", "idrep_150"),
                ("end_150", "end_150_tail_050"), ("end_100", "mid_100_150"),
                ("varied_150", "varied_none_150"), ("varied_150", "varied_150_tail_050"),
                ("k8_075", "k8_start_075")]},
            "replication_vs_long_options": replication(recs, read_target(target, "long_options")),
        }
    cat = OUT / "long-options-catalog-lengths.json"
    if cat.exists():
        out["catalogs"] = json.loads(cat.read_text(encoding="utf-8"))
    return out


def chart(summary: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d11 = summary["targets"].get("decision-1.1")
    if not d11:
        return
    rows = d11["variants"]
    tps = d11["tokens_per_filler_sentence_per_option"] or FILLER_TOKENS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8),
                                   gridspec_kw={"width_ratios": [1, 1.5]})
    sweep = sorted((sweep_n(n), r) for n, r in rows.items() if sweep_n(n) is not None)
    xs = [n * tps for n, _ in sweep]
    ys = [r["accuracy"] for _, r in sweep]
    lo = [r["accuracy"] - r["ci95"][0] for _, r in sweep]
    hi = [r["ci95"][1] - r["accuracy"] for _, r in sweep]
    ax1.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3,
                 label="Decision-1.1, intent last in the option")
    tails = [(VARIANTS[n].before * tps - (25 if n == "end_150_tail_050" else 0), rows[n])
             for n in ("mid_050_150", "mid_100_150", "end_150_tail_005", "end_150_tail_050")
             if n in rows]
    if tails:
        ax1.errorbar([x for x, _ in tails], [r["accuracy"] for _, r in tails],
                     yerr=[[r["accuracy"] - r["ci95"][0] for _, r in tails],
                           [r["ci95"][1] - r["accuracy"] for _, r in tails]],
                     marker="^", color="tab:green", capsize=3, linestyle="none",
                     label="Decision-1.1, same option's text follows the intent")
    d1 = summary["targets"].get("decision-1", {}).get("variants", {})
    if "end_150" in d1:
        r = d1["end_150"]
        ax1.errorbar([150 * tps + 25], [r["accuracy"]], yerr=[[r["accuracy"] - r["ci95"][0]],
                     [r["ci95"][1] - r["accuracy"]]], marker="s", color="tab:gray",
                     capsize=3, linestyle="none", label="Decision-1, intent last")
    ax1.axhline(0.25, color="k", lw=0.8, ls=":", label="chance (4 options)")
    ax1.axvline(1024, color="tab:red", lw=0.8, ls="--", label="Gemma 4 local window (1,024)")
    ax1.set_xlabel("filler tokens between the option id and the intent")
    ax1.set_ylabel("accuracy (48 items, 95% CI)")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("The cliff needs a far intent that is also last")
    ax1.legend(fontsize=7.5, loc="lower left")
    order = ["start_150", "end_150", "none_150", "idrep_150", "end_150_tail_005",
             "end_150_tail_050", "mid_050_150", "mid_100_150", "varied_150", "varied_none_150",
             "varied_150_tail_050", "k2_150", "k8_start_075", "k8_075", "k8_150", "named_150"]
    names = [n for n in order if n in rows]
    acc = [rows[n]["accuracy"] for n in names]
    err = [[rows[n]["accuracy"] - rows[n]["ci95"][0] for n in names],
           [rows[n]["ci95"][1] - rows[n]["accuracy"] for n in names]]

    def colour(n: str) -> str:
        v = VARIANTS[n]
        if not v.intent:
            return "tab:gray"
        far_last = v.after == 0 and not v.idrep and not v.named and v.before * tps > 1024
        return "tab:orange" if far_last else "tab:blue"

    ax2.bar(range(len(names)), acc, yerr=err, capsize=3, color=[colour(n) for n in names])
    for i, n in enumerate(names):
        ax2.plot([i - 0.4, i + 0.4], [rows[n]["chance"]] * 2, color="k", lw=1, ls=":")
    ax2.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Decision-1.1 (orange: intent >1,024 tokens from its id and last; "
                  "grey: no intent)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------- catalogs
def catalog_lengths() -> dict[str, Any]:
    """Gemma 4 token lengths of real option descriptions in this repo's catalogs."""
    from transformers import AutoTokenizer

    from edb.config import load_dataset_config, load_label_catalog
    from edb.datasets.store import dataset_labels

    tok = AutoTokenizer.from_pretrained(GEMMA)

    def n(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    out: dict[str, Any] = {"tokenizer": GEMMA, "filler_tokens": n(FILLER.strip()),
                           "varied_tokens_per_char": round(
                               n(" ".join(_POOL)) / len(" ".join(_POOL)), 4)}
    for source in ("ace", "banking77"):
        ds = load_dataset_config(source)
        for role in ds.label_catalogs:
            cat = load_label_catalog(ds, role, dataset_labels(source))
            lens = [n(o.description) for o in cat.labels if o.has_description]
            out[f"{source}/{role}"] = ({"options": len(lens), "max": max(lens),
                                        "median": statistics.median(lens)} if lens
                                       else {"options": 0})
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import r19_unseen_eval as r19

    lens = [n(t) for t in r19.NLI_DESCRIPTIONS.values()]
    out["contractnli/r19"] = {"options": len(lens), "max": max(lens),
                              "median": statistics.median(lens)}
    sent = [description(VARIANTS[v], "card_arrival", "opt_0000") for v in
            ("end_150", "varied_150", "end_040", "mid_050_150")]
    out["probe_description_tokens"] = dict(zip(
        ("end_150", "varied_150", "end_040", "mid_050_150"), map(n, sent), strict=True))
    return out


# ---------------------------------------------------------------------- main
async def run(target_name: str, variants: list[Variant], n_items: int, rpm: float | None,
              concurrency: int | None, dry_run: bool) -> None:
    from edb.probing.clients import load_probe_target, make_client
    from edb.probing.runner import run_cases

    target = load_probe_target(target_name)
    if rpm:
        target = target.model_copy(update={"max_rpm": min(rpm, target.max_rpm or rpm)})
    items = load_items("banking77", n_items, split="dev", seed=0)
    todo = cases(items, variants)
    print(f"[plan] {target.name}: {len(todo)} requests ({len(items)} items x "
          f"{len(variants)} variants) at <= {target.max_rpm:g}/min")
    if dry_run:
        return
    client = make_client(target)
    try:
        print(await run_cases(client, target, PROBE, todo, concurrency=concurrency))
    finally:
        await client.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=TARGETS, default="decision-1.1")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--items", type=int, default=48)
    parser.add_argument("--rpm", type=float, help="client cap below the target's max_rpm")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--catalogs", action="store_true",
                        help="measure real catalog description lengths (needs transformers)")
    args = parser.parse_args()
    if args.catalogs:
        res = catalog_lengths()
        (OUT / "long-options-catalog-lengths.json").write_text(
            json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=1))
        return 0
    if not args.analyze_only:
        asyncio.run(run(args.target, [VARIANTS[v] for v in args.variants], args.items,
                        args.rpm, args.concurrency, args.dry_run))
        if args.dry_run:
            return 0
    summary = analyze()
    (OUT / "long-options-diagnosis.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    chart(summary, OUT / "long-options-diagnosis.png")
    print(f"wrote {OUT / 'long-options-diagnosis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
