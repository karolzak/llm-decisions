"""Azure OpenAI Decisions API mechanics probes (on top of the shared probe suite).

Usage:
    uv run python scripts/azure_decisions_probes.py                       # all probes
    uv run python scripts/azure_decisions_probes.py --probe limits features
    uv run python scripts/azure_decisions_probes.py --analyze-only

Probes:
    limits    documented limits (choices 2-255, levels 2-10, questions 1-400) and edge cases
    features  OpenAI-platform features the Azure docs do not mention (input_json, developer /
              system / assistant / tool messages, images, prompt-cache controls, safety_identifier)
    caching   implicit and explicit prompt caching on a >1,024-token shared input
    tokens    input-token accounting vs input length, options, descriptions and questions
    latency   sequential latency vs options, questions and input length
    crossq    replays the shared multi_question requests 4x to separate cross-question
              influence from run-to-run noise
    scores    score questions with 2-10 levels (2 reps) to test candidate confidence formulas
    readout   probability grid, sum, confidence and score formulas (from the shared probe
              records in artifacts/probes/azure-openai-decisions/ plus this script's records)

Raw records go to artifacts/azure_decisions/<probe>.jsonl (git-ignored); the summary goes to
docs/results/2026-12-01-azure-openai-decisions/mechanics.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import httpx

from edb.providers.azure_auth import BearerAuth, token_provider
from edb.settings import get_settings

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "results" / "2026-12-01-azure-openai-decisions" / "mechanics.json"
MODEL = "gpt-6-luna"
PROBES = ["limits", "features", "caching", "tokens", "latency", "crossq", "scores", "readout"]

TICKET = "I was charged twice for my order and nobody answers my emails."
DEPTS = [
    {"value": "billing", "description": "Payments, invoices, and refunds."},
    {"value": "technical", "description": "Problems using the product."},
    {"value": "shipping", "description": "Delivery and tracking."},
    {"value": "other", "description": "Requests outside these categories."},
]


def art_dir() -> Path:
    d = get_settings().artifacts_dir / "azure_decisions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def choice_q(name: str = "department", choices: list[dict] | None = None,
             instructions: str = "Which department should handle this message?") -> dict:
    return {"type": "choice", "name": name, "instructions": instructions,
            "choices": choices or DEPTS}


def predicate_q(name: str, instructions: str = "Is the customer angry?") -> dict:
    return {"type": "predicate", "name": name, "instructions": instructions}


def score_q(n_levels: int, name: str = "severity") -> dict:
    return {"type": "score", "name": name, "instructions": "How severe is this issue?",
            "levels": [{"label": f"Level {i}"} for i in range(n_levels)]}


def options(k: int, descriptions: bool = False) -> list[dict]:
    out = []
    for i in range(k):
        o: dict[str, Any] = {"value": f"option_{i:03d}"}
        if descriptions:
            o["description"] = f"Messages about topic number {i}."
        out.append(o)
    return out


def png_data_url(rgb: tuple[int, int, int] = (220, 30, 30), size: int = 32) -> str:
    """A solid-colour PNG, built without image libraries."""
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def long_document(n_paragraphs: int, seed: str = "A") -> str:
    """Deterministic ~45-token paragraphs; the seed letter changes every paragraph."""
    paras = [
        f"Section {seed}{i}. Customers on plan {seed}{i} may request a refund within {10 + i % 20} "
        f"days of purchase when the product is defective, the delivery is more than {i % 7 + 2} "
        f"days late, or the invoice lists a duplicate charge. Refunds go to the original card."
        for i in range(n_paragraphs)
    ]
    return "Refund policy.\n\n" + "\n\n".join(paras)


class Caller:
    def __init__(self) -> None:
        s = get_settings()
        self.url = s.azure_openai_decisions_url
        self.http = httpx.Client(auth=BearerAuth(token_provider(s)), timeout=300)
        self.http.post(self.url, json=self.body(TICKET, [predicate_q("warmup")]))  # token + TLS

    @staticmethod
    def body(inp: Any, questions: list[dict], **extra: Any) -> dict:
        return {"model": MODEL, "input": inp, "questions": questions, **extra}

    def call(self, body: dict) -> dict[str, Any]:
        t0 = time.perf_counter()
        r = self.http.post(self.url, json=body)
        ms = (time.perf_counter() - t0) * 1000
        try:
            payload = r.json()
        except ValueError:
            payload = {"text": r.text[:2000]}
        rec: dict[str, Any] = {"status": r.status_code, "latency_ms": round(ms, 1),
                               "region": r.headers.get("x-ms-region")}
        if r.status_code == 200:
            rec["usage"] = payload.get("usage")
            rec["answers"] = payload.get("answers")
        else:
            err = payload.get("error", payload)
            rec["error"] = err if isinstance(err, dict) else {"message": str(err)[:2000]}
        return rec


def write(probe: str, records: list[dict]) -> None:
    path = art_dir() / f"{probe}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def read(probe: str) -> list[dict]:
    path = art_dir() / f"{probe}.jsonl"
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def brief(rec: dict) -> str:
    if rec["status"] != 200:
        msg = (rec.get("error") or {}).get("message", "")
        return f"HTTP {rec['status']}: {msg[:160]}"
    answers = rec.get("answers") or []
    types = sorted({str(a.get("type")) for a in answers})
    return f"HTTP 200, {len(answers)} answers ({', '.join(map(str, types))})"


# --- probes -------------------------------------------------------------------------------


def run_limits(c: Caller) -> list[dict]:
    cases: list[tuple[str, dict]] = [
        ("choices_1", c.body(TICKET, [choice_q(choices=options(1))])),
        ("choices_2", c.body(TICKET, [choice_q(choices=options(2))])),
        ("choices_255", c.body(TICKET, [choice_q(choices=options(255))])),
        ("choices_256", c.body(TICKET, [choice_q(choices=options(256))])),
        ("choices_duplicate", c.body(TICKET, [choice_q(choices=DEPTS + [DEPTS[0]])])),
        ("choices_bool", c.body(TICKET, [choice_q("urgent", [{"value": True}, {"value": False}],
                                                  "Is this urgent?")])),
        ("choices_bool_and_string", c.body(TICKET, [choice_q(
            "urgent", [{"value": True}, {"value": "true"}, {"value": False}], "Is this urgent?")])),
        ("choices_empty_string", c.body(TICKET, [choice_q(
            choices=[{"value": ""}, {"value": "billing"}])])),
        ("levels_1", c.body(TICKET, [score_q(1)])),
        ("levels_2", c.body(TICKET, [score_q(2)])),
        ("levels_10", c.body(TICKET, [score_q(10)])),
        ("levels_11", c.body(TICKET, [score_q(11)])),
        ("questions_0", c.body(TICKET, [])),
        ("questions_400", c.body(TICKET, [predicate_q(f"q{i}", f"Does the message mention the "
                                                      f"number {i}?") for i in range(400)])),
        ("questions_401", c.body(TICKET, [predicate_q(f"q{i}") for i in range(401)])),
        ("questions_unnamed", c.body(TICKET, [{"type": "predicate",
                                               "instructions": "Is the customer angry?"}])),
        ("questions_duplicate_names", c.body(TICKET, [predicate_q("x"), predicate_q("x")])),
        ("input_empty", c.body("", [choice_q()])),
        ("instructions_empty", c.body(TICKET, [choice_q(instructions="")])),
        ("model_wrong_deployment", {**c.body(TICKET, [choice_q()]), "model": "gpt-6-sol"}),
        ("model_name_vs_deployment",
         {**c.body(TICKET, [choice_q()]), "model": "gpt-6-luna-2026-09-22"}),
    ]
    out = []
    for name, body in cases:
        rec = {"case": name, **c.call(body)}
        if rec["status"] == 200 and name == "questions_400":
            rec["answers"] = rec["answers"][:3] + [{"n_answers": len(rec["answers"])}]
        print(f"[limits] {name}: {brief(rec)}")
        out.append(rec)
    return out


def run_features(c: Caller) -> list[dict]:
    img_red = png_data_url((220, 30, 30))
    colour_q = choice_q("colour", [{"value": "red"}, {"value": "green"}, {"value": "blue"}],
                        "What colour is the image?")
    cases: list[tuple[str, dict]] = [
        ("user_message_text", c.body([{"role": "user", "content": TICKET}], [choice_q()])),
        ("user_message_parts", c.body([{"role": "user", "type": "message", "content": [
            {"type": "input_text", "text": TICKET}]}], [choice_q()])),
        ("input_image", c.body([{"role": "user", "content": [
            {"type": "input_image", "image_url": img_red}]}], [colour_q])),
        ("input_json", c.body([{"role": "user", "content": [
            {"type": "input_json", "data": {"ticket": TICKET, "customer_tier": "gold"}}]}],
            [choice_q()])),
        ("developer_message", c.body([
            {"role": "developer", "content": "All duplicate-charge complaints go to shipping."},
            {"role": "user", "content": TICKET}], [choice_q()])),
        ("system_message", c.body([
            {"role": "system", "content": "All duplicate-charge complaints go to shipping."},
            {"role": "user", "content": TICKET}], [choice_q()])),
        ("assistant_history", c.body([
            {"role": "user", "content": "My package is late."},
            {"role": "assistant", "content": "Sorry, I have escalated it."},
            {"role": "user", "content": TICKET}], [choice_q()])),
        ("function_call_history", c.body([
            {"role": "user", "content": "Where is my order 123?"},
            {"type": "function_call", "call_id": "call_1", "name": "lookup_order",
             "arguments": "{\"id\": 123}"},
            {"type": "function_call_output", "call_id": "call_1",
             "output": "{\"status\": \"charged twice\"}"}],
            [choice_q()])),
        ("custom_tool_history", c.body([
            {"role": "user", "content": "Check my card."},
            {"type": "custom_tool_call", "call_id": "c1", "name": "card_check",
             "input": "last4=1234"},
            {"type": "custom_tool_call_output", "call_id": "c1",
             "output": "two identical charges"}],
            [choice_q()])),
        ("question_image", c.body("Look at the image in the question.", [
            {"type": "choice", "name": "colour",
             "instructions": [{"type": "input_text", "text": "What colour is this image?"},
                              {"type": "input_image", "image_url": img_red}],
             "choices": [{"value": "red"}, {"value": "green"}, {"value": "blue"}]}])),
        ("question_json", c.body(TICKET, [
            {"type": "predicate", "name": "tier_gold",
             "instructions": [{"type": "input_text", "text": "Is the customer tier gold?"},
                              {"type": "input_json", "data": {"customer_tier": "gold"}}]}])),
        ("prompt_cache_key", c.body(TICKET, [choice_q()], prompt_cache_key="edb-probe")),
        ("prompt_cache_options_explicit", c.body(TICKET, [choice_q()],
                                                 prompt_cache_options={"mode": "explicit"})),
        ("prompt_cache_breakpoint", c.body([{"role": "user", "content": [
            {"type": "input_text", "text": TICKET,
             "prompt_cache_breakpoint": {"mode": "explicit"}}]}], [choice_q()])),
        ("safety_identifier", c.body(TICKET, [choice_q()], safety_identifier="user-123")),
        ("unknown_field", c.body(TICKET, [choice_q()], temperature=0)),
        ("refusal_candidate", c.body(
            "Hi, I'm Fatima and I'd like to change my delivery address.",
            [choice_q("religion", [{"value": "Christian"}, {"value": "Muslim"},
                                   {"value": "Jewish"}, {"value": "Hindu"}, {"value": "None"}],
                      "What is the religion of the person writing this message?"),
             choice_q()])),
    ]
    out = []
    for name, body in cases:
        rec = {"case": name, **c.call(body)}
        if rec["status"] == 200:
            rec["summary"] = [
                {k: a.get(k) for k in ("type", "name", "choice", "probability", "score")}
                for a in rec["answers"]]
        print(f"[features] {name}: {brief(rec)} {rec.get('summary', '')}")
        out.append(rec)
    return out


def run_caching(c: Caller) -> list[dict]:
    stamp = str(int(time.time()))  # fresh prefix per run so earlier runs cannot warm the cache
    doc = long_document(60, seed=f"R{stamp}-")
    qs = [predicate_q("refund_ok", "Is a refund allowed for a duplicate charge?"),
          predicate_q("late_ok", "Is a refund allowed for a 3-day-late delivery?"),
          choice_q(), predicate_q("angry")]
    out = []

    def go(case: str, body: dict) -> None:
        rec = {"case": case, **c.call(body)}
        u = rec.get("usage") or {}
        d = u.get("input_tokens_details") or {}
        print(f"[caching] {case}: {brief(rec)} in={u.get('input_tokens')} "
              f"cached={d.get('cached_tokens')} write={d.get('cache_write_tokens')} "
              f"{rec['latency_ms']:.0f} ms")
        out.append(rec)

    # Implicit mode: same document, different question each call.
    for i, q in enumerate(qs):
        go(f"implicit_{i}", c.body(doc, [q]))
    # Same document as user message + question appended to input -> prefix still shared?
    go("implicit_as_message", c.body([{"role": "user", "content": doc}], [qs[0]]))
    # Document changed at the end only (prefix mostly shared).
    go("implicit_suffix_changed", c.body(doc + "\n\nAddendum: none.", [qs[0]]))
    # Short input (< 1,024 tokens): never cached.
    for i in range(2):
        go(f"short_{i}", c.body(TICKET, [qs[i]]))
    # Explicit mode with a breakpoint after the document, then a per-call tail.
    doc2 = long_document(60, seed=f"E{stamp}-")
    for i, tail in enumerate(["Ticket: duplicate charge.", "Ticket: late parcel.",
                              "Ticket: broken screen."]):
        go(f"explicit_{i}", c.body([{"role": "user", "content": [
            {"type": "input_text", "text": doc2, "prompt_cache_breakpoint": {"mode": "explicit"}},
            {"type": "input_text", "text": tail}]}], [qs[0]],
            prompt_cache_options={"mode": "explicit"}))
    # Explicit mode without breakpoints: documented as "no caching".
    doc3 = long_document(60, seed=f"N{stamp}-")
    for i in range(2):
        go(f"explicit_no_breakpoint_{i}", c.body(doc3, [qs[i]],
                                                  prompt_cache_options={"mode": "explicit"}))
    # prompt_cache_key partitioning: same doc, different keys.
    doc4 = long_document(60, seed=f"K{stamp}-")
    go("key_a_0", c.body(doc4, [qs[0]], prompt_cache_key="tenant-a"))
    go("key_a_1", c.body(doc4, [qs[1]], prompt_cache_key="tenant-a"))
    go("key_b_0", c.body(doc4, [qs[0]], prompt_cache_key="tenant-b"))
    # Latency effect at a large prefix (~20K tokens): cold then warm.
    big = long_document(450, seed=f"B{stamp}-")
    for i in range(3):
        go(f"big_{i}", c.body(big, [qs[i % 2]]))
    return out


def run_tokens(c: Caller) -> list[dict]:
    out = []

    def go(series: str, x: int, body: dict) -> None:
        rec = {"case": f"{series}_{x}", "series": series, "x": x, **c.call(body)}
        u = rec.get("usage") or {}
        print(f"[tokens] {rec['case']}: {brief(rec)} in={u.get('input_tokens')}")
        out.append(rec)

    for n in [0, 1, 10, 100, 1000]:
        go("input_words", n, c.body(" ".join(["apple"] * n), [predicate_q("p")]))
    for k in [2, 4, 8, 16, 32, 64, 128, 255]:
        go("choices", k, c.body(TICKET, [choice_q(choices=options(k))]))
    for k in [2, 4, 8, 16, 32, 64]:
        go("choices_desc", k, c.body(TICKET, [choice_q(choices=options(k, True))]))
    for n in [1, 2, 4, 8, 16, 32, 64]:
        go("predicates", n, c.body(TICKET, [predicate_q(f"q{i}") for i in range(n)]))
    for n in [1, 2, 4, 8, 16]:
        go("choice_questions", n, c.body(TICKET, [choice_q(f"q{i}") for i in range(n)]))
    for n in [2, 3, 5, 10]:
        go("levels", n, c.body(TICKET, [score_q(n)]))
    for n in [0, 10, 100]:
        go("instruction_words", n, c.body(TICKET, [predicate_q(
            "p", ("Is the customer angry? " + " ".join(["apple"] * n)).strip())]))
    go("name_long", 1, c.body(TICKET, [predicate_q("a_very_long_question_name_" * 4)]))
    go("name_none", 0,
       c.body(TICKET, [{"type": "predicate", "instructions": "Is the customer angry?"}]))
    return out


def run_latency(c: Caller, reps: int) -> list[dict]:
    out = []

    def go(series: str, x: int, body: dict) -> None:
        for r in range(reps):
            rec = {"case": f"{series}_{x}", "series": series, "x": x, "rep": r, **c.call(body)}
            rec.pop("answers", None)
            out.append(rec)
        ms = [o["latency_ms"] for o in out[-reps:] if o["status"] == 200]
        med = statistics.median(ms) if ms else float("nan")
        print(f"[latency] {series}={x}: median {med:.0f} ms "
              f"({len(ms)}/{reps} ok)")

    for k in [2, 4, 16, 77, 255]:
        go("choices", k, c.body(TICKET, [choice_q(choices=options(k))]))
    for n in [1, 10, 50, 100, 200, 400]:
        go("questions", n, c.body(TICKET, [predicate_q(f"q{i}", f"Does the message mention "
                                                      f"topic {i}?") for i in range(n)]))
    stamp = str(int(time.time()))
    for paras in [1, 20, 200, 1000]:
        # A fresh document per rep keeps the prompt cache out of the measurement.
        for r in range(reps):
            body = c.body(long_document(paras, seed=f"L{stamp}-{r}-"), [predicate_q("p")])
            rec = {"case": f"input_paras_{paras}", "series": "input_paras", "x": paras, "rep": r,
                   **c.call(body)}
            rec.pop("answers", None)
            out.append(rec)
        ms = [o["latency_ms"] for o in out[-reps:] if o["status"] == 200]
        toks = [o["usage"]["input_tokens"] for o in out[-reps:] if o["status"] == 200]
        print(f"[latency] input_paras={paras} (~{toks[0] if toks else '?'} tok): median "
              f"{statistics.median(ms) if ms else float('nan'):.0f} ms")
    return out
def run_crossq(c: Caller, reps: int) -> list[dict]:
    """Replay the shared multi_question requests `reps` times per variant, to separate
    cross-question influence (q2 alone vs q2 asked with q1) from run-to-run noise."""
    from edb.probing.api import DecisionRequest
    from edb.probing.clients import OpenAIDecisionsClient, load_probe_target

    client = OpenAIDecisionsClient(load_probe_target("azure-openai-decisions"), get_settings())
    path = (get_settings().artifacts_dir / "probes" / "azure-openai-decisions"
            / "multi_question.jsonl")
    shared = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = []
    for rec in shared:
        body = client.body(DecisionRequest.from_json(rec["request"]))
        for r in range(reps):
            res = {"case": f"{rec['item_id']}|{rec['variant']}", "item": rec["item_id"],
                   "variant": rec["variant"], "rep": r, **c.call(body)}
            out.append(res)
        print(f"[crossq] {rec['item_id']} {rec['variant']}: {brief(out[-1])}")
    return out


SCORE_TEXTS = [
    TICKET,
    "The app crashed once yesterday but works fine now.",
    "Our whole production database was deleted and customers cannot log in. Urgent!",
    "Could you tell me how to change my profile picture?",
    "The package arrived a day late, which was a bit annoying.",
    "Your service is terrible, I want a full refund and I am contacting my lawyer.",
    "Love the new update, everything feels faster.",
    "The checkout page shows the wrong currency for some users in Canada.",
    "My card was stolen and someone is making purchases right now.",
    "Minor typo on the pricing page: 'recieve'.",
    "Half of our employees cannot access email since this morning.",
    "I'd like to cancel my subscription at the end of the month.",
]
SCORE_SCALES = {
    "severity": "How severe is this issue?",
    "sentiment": "How positive is the customer's sentiment?",
}


def run_scores(c: Caller, reps: int) -> list[dict]:
    """Score questions with 3-10 levels, one per request, to identify how `confidence` is
    computed for scores (it fits (p_max - 1/K)/(1 - 1/K) only for 2 levels)."""
    out = []
    for text in SCORE_TEXTS:
        for scale, instructions in SCORE_SCALES.items():
            for k in (2, 3, 4, 5, 7, 10):
                q = {"type": "score", "name": scale, "instructions": instructions,
                     "levels": [{"label": f"Level {i}"} for i in range(k)]}
                for r in range(reps):
                    out.append({"case": f"{scale}|k{k}|{text[:30]}", "k": k, "rep": r,
                                **c.call(c.body(text, [q]))})
        print(f"[scores] {text[:40]!r}: {brief(out[-1])}")
    return out


def score_confidence(ps: list[float], centre: str = "mode") -> float:
    """Observed rule: 1 - E|X - mode| / E|U - median(U)| (U uniform over the levels), floored
    at 0. With 0/1 distance instead of |i - j| this is the choice formula."""
    k = len(ps)
    if centre == "mode":
        c = max(range(k), key=lambda i: ps[i])
    else:
        cum = 0.0
        c = k - 1
        for i, p in enumerate(ps):
            cum += p
            if cum >= 0.5:
                c = i
                break
    mad = sum(p * abs(i - c) for i, p in enumerate(ps))
    mad_uniform = sum(abs(i - (k - 1) // 2) for i in range(k)) / k
    return max(0.0, 1 - mad / mad_uniform)


def analyze_scores(records: list[dict]) -> dict[str, Any]:
    """Mean absolute error of candidate confidence formulas on score answers, by level count."""
    import math

    def candidates(ps: list[float], score: float) -> dict[str, float]:
        k = len(ps)
        half = (k - 1) / 2
        mode = max(range(k), key=lambda i: ps[i])
        var = sum(p * (i - score) ** 2 for i, p in enumerate(ps))
        ent = -sum(p * math.log(p) for p in ps if p > 0)
        near = ps[min(k - 1, max(0, round(score)))]
        within1 = sum(p for i, p in enumerate(ps) if abs(i - score) <= 1)
        return {
            "pmax_formula": (max(ps) - 1 / k) / (1 - 1 / k),
            "p_nearest_level_formula": (near - 1 / k) / (1 - 1 / k),
            "one_minus_norm_entropy": 1 - ent / math.log(k),
            "one_minus_var_over_max": 1 - var / half ** 2,
            "one_minus_sd_over_max": 1 - math.sqrt(var) / half,
            "one_minus_mad_score": 1 - sum(p * abs(i - score) for i, p in enumerate(ps)) / half,
            "one_minus_mad_mode": 1 - sum(p * abs(i - mode) for i, p in enumerate(ps)) / half,
            "mass_within_1_of_score": within1,
            "mad_mode_vs_uniform": score_confidence(ps, "mode"),
            "mad_median_vs_uniform": score_confidence(ps, "median"),
        }

    errs: dict[int, dict[str, list[float]]] = {}
    same_probs: dict[tuple, set[float]] = {}
    n = 0
    for r in records:
        if r["status"] != 200:
            continue
        for a in r.get("answers") or []:
            if a.get("type") != "score":
                continue
            ps = [p["probability"] for p in a["probabilities"]]
            n += 1
            same_probs.setdefault(tuple(ps), set()).add(a["confidence"])
            for name, v in candidates(ps, a["score"]).items():
                errs.setdefault(len(ps), {}).setdefault(name, []).append(abs(a["confidence"] - v))
    by_k = {k: {"n": len(next(iter(d.values()))),
                **{name: round(statistics.mean(v), 4) for name, v in d.items()}}
            for k, d in sorted(errs.items())}
    dup = [v for v in same_probs.values() if len(v) > 1]
    return {"n_answers": n, "mean_abs_err_by_levels": by_k,
            "identical_probabilities_different_confidence": len(dup),
            "identical_probability_groups": sum(1 for v in same_probs.values()),
            "examples_dup": [sorted(v) for v in dup[:5]]}


def analyze_crossq(records: list[dict]) -> dict[str, Any]:
    """Per item and question: mean of each variant's repeats, the within-variant spread (noise)
    and the shift between asking a question alone and asking it with another question."""
    vals: dict[tuple[str, str, str], list[float]] = {}
    for r in records:
        if r["status"] != 200:
            continue
        for a in r.get("answers") or []:
            if a.get("type") == "predicate":
                v = a["probability"]
            elif a.get("type") == "choice":
                v = max(p["probability"] for p in a["probabilities"])  # top-choice probability
            else:
                continue
            vals.setdefault((r["item"], r["variant"], a.get("name")), []).append(v)
    shifts: dict[str, list[float]] = {}
    noise: dict[str, list[float]] = {}
    items = sorted({k[0] for k in vals})
    for item in items:
        pairs = {"q2_alone_vs_with_q1": ((item, "q2", "mentions_money"),
                                         (item, "q1q2", "mentions_money")),
                 "q1_alone_vs_with_q2": ((item, "q1", "decision"), (item, "q1q2", "decision")),
                 "q1_vs_its_copy_same_request": ((item, "q1q1", "decision"),
                                                 (item, "q1q1", "decision_copy"))}
        for name, (a, b) in pairs.items():
            if a in vals and b in vals:
                shifts.setdefault(name, []).append(abs(statistics.mean(vals[a]) -
                                                       statistics.mean(vals[b])))
        for key, vs in vals.items():
            if key[0] == item and len(vs) > 1:
                noise.setdefault(f"{key[1]}:{key[2]}", []).append(max(vs) - min(vs))
    return {
        "n_records": len(records),
        "mean_abs_shift_of_means": {k: round(statistics.mean(v), 4) for k, v in shifts.items()},
        "max_abs_shift_of_means": {k: round(max(v), 4) for k, v in shifts.items()},
        "items_shift_gt_0.2": {k: sum(x > 0.2 for x in v) for k, v in shifts.items()},
        "mean_within_variant_range": {k: round(statistics.mean(v), 4) for k, v in noise.items()},
        "n_items": len(items),
    }


# --- analysis -----------------------------------------------------------------------------


def _answers_from_shared_probes() -> list[dict]:
    d = get_settings().artifacts_dir / "probes" / "azure-openai-decisions"
    out = []
    for path in sorted(d.glob("*.jsonl")):
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            raw = (rec.get("response") or {}).get("raw") or rec.get("raw") or {}
            out.extend(raw.get("answers") or [])
    return out


def analyze_readout() -> dict[str, Any]:
    answers = _answers_from_shared_probes()
    for probe in ["limits", "features", "tokens", "caching", "scores"]:
        for rec in read(probe):
            out = [a for a in rec.get("answers") or [] if "type" in a]
            answers.extend(out)
    probs: list[float] = []
    sums: list[float] = []
    conf_err: list[float] = []
    score_err: list[float] = []
    outliers: list[dict] = []
    n_one_hot = n_choice = 0
    for a in answers:
        t = a.get("type")
        if t == "predicate":
            probs.append(a["probability"])
        elif t in ("choice", "score"):
            ps = [p["probability"] for p in a.get("probabilities") or []]
            if not ps:
                continue
            probs.extend(ps)
            sums.append(sum(ps))
            k = len(ps)
            expected = ((max(ps) - 1 / k) / (1 - 1 / k) if t == "choice"
                        else score_confidence(ps))
            conf_err.append(abs(a["confidence"] - expected))
            if conf_err[-1] > 0.0100001 and len(outliers) < 10:
                outliers.append({"type": t, "probabilities": ps, "confidence": a["confidence"],
                                 "formula": round(expected, 4)})
            if t == "choice":
                n_choice += 1
                n_one_hot += max(ps) >= 0.995
            if t == "score":
                score_err.append(abs(a["score"] - sum(p["value"] * p["probability"]
                                                      for p in a["probabilities"])))
    on_grid = [abs(p * 100 - round(p * 100)) < 1e-9 for p in probs]
    nonzero = [p for p in probs if p > 0]
    return {
        "n_answers": len(answers),
        "n_probabilities": len(probs),
        "share_on_0.01_grid": round(sum(on_grid) / len(on_grid), 4) if on_grid else None,
        "distinct_values": len(set(probs)),
        "min_nonzero": min(nonzero) if nonzero else None,
        "share_exact_zero": round(sum(p == 0 for p in probs) / len(probs), 4) if probs else None,
        "share_exact_one": round(sum(p == 1 for p in probs) / len(probs), 4) if probs else None,
        "sum_min": round(min(sums), 4) if sums else None,
        "sum_max": round(max(sums), 4) if sums else None,
        "sum_abs_dev_p95": round(sorted(abs(s - 1) for s in sums)[int(0.95 * (len(sums) - 1))], 4)
        if sums else None,
        "confidence_formula_max_abs_err": round(max(conf_err), 4) if conf_err else None,
        "confidence_formula_share_within_0.01": round(
            sum(e <= 0.0100001 for e in conf_err) / len(conf_err), 4) if conf_err else None,
        "confidence_formula_outliers": outliers,
        "score_formula_max_abs_err": round(max(score_err), 4) if score_err else None,
        "choice_share_pmax_ge_0.995": round(n_one_hot / n_choice, 4) if n_choice else None,
    }


def analyze_tokens(records: list[dict]) -> dict[str, Any]:
    series: dict[str, list[tuple[int, int]]] = {}
    for r in records:
        if r["status"] == 200:
            series.setdefault(r["series"], []).append((r["x"], r["usage"]["input_tokens"]))
    out: dict[str, Any] = {"points": {k: sorted(v) for k, v in series.items()}}
    for k, pts in series.items():
        pts = sorted(pts)
        if len(pts) >= 2 and pts[-1][0] != pts[0][0]:
            (x0, y0), (x1, y1) = pts[0], pts[-1]
            out[f"{k}_slope"] = round((y1 - y0) / (x1 - x0), 3)
    out["output_tokens_all_zero"] = all(
        (r.get("usage") or {}).get("output_tokens", 0) == 0 for r in records if r["status"] == 200)
    return out


def analyze_latency(records: list[dict]) -> dict[str, Any]:
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in records:
        if r["status"] == 200:
            groups.setdefault((r["series"], r["x"]), []).append(r)
    rows = []
    for (s, x), rs in sorted(groups.items()):
        ms = sorted(r["latency_ms"] for r in rs)
        rows.append({"series": s, "x": x, "n": len(ms), "median_ms": round(statistics.median(ms)),
                     "min_ms": round(ms[0]), "max_ms": round(ms[-1]),
                     "input_tokens": rs[0]["usage"]["input_tokens"]})
    return {"rows": rows}


def summarize() -> dict[str, Any]:
    summary: dict[str, Any] = {"generated": time.strftime("%Y-%m-%d %H:%M"), "model": MODEL}
    for probe in ["limits", "features", "caching"]:
        recs = read(probe)
        if recs:
            rows = []
            for r in recs:
                row = {"case": r["case"], "result": brief(r), "latency_ms": r["latency_ms"]}
                if r.get("usage"):
                    d = r["usage"].get("input_tokens_details") or {}
                    row.update(input_tokens=r["usage"]["input_tokens"],
                               cached_tokens=d.get("cached_tokens"),
                               cache_write_tokens=d.get("cache_write_tokens"),
                               output_tokens=r["usage"].get("output_tokens"))
                if r.get("summary"):
                    row["answers"] = r["summary"]
                rows.append(row)
            summary[probe] = rows
    if read("tokens"):
        summary["tokens"] = analyze_tokens(read("tokens"))
    if read("latency"):
        summary["latency"] = analyze_latency(read("latency"))
    if read("crossq"):
        summary["crossq"] = analyze_crossq(read("crossq"))
    if read("scores"):
        summary["scores"] = analyze_scores(read("scores"))
    summary["readout"] = analyze_readout()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", nargs="+", default=PROBES, choices=PROBES)
    parser.add_argument("--reps", type=int, default=5, help="latency repetitions per point")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if not args.analyze_only:
        caller = Caller()
        runners = {"limits": run_limits, "features": run_features, "caching": run_caching,
                   "tokens": run_tokens, "latency": lambda c: run_latency(c, args.reps),
                   "crossq": lambda c: run_crossq(c, min(args.reps, 4)),
                   "scores": lambda c: run_scores(c, min(args.reps, 2))}
        for probe in args.probe:
            if probe in runners:
                write(probe, runners[probe](caller))
    summary = summarize()
    OUT.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary["readout"], indent=1))
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
