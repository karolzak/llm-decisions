"""Collect a decision model's probabilities for a labelled dataset (resumable).

Input rows (JSONL/CSV): `id`, `state` (or `text`/`input`), `gold`, and optionally per-row
`options` (list of values or {value, description}) and `instructions`. Options and
instructions shared by all rows can be passed once instead. Any other fields (e.g. a segment
column) are copied to the output so `diagnose --where segment=...` can slice by them.

Output rows: `id`, `gold`, `pred`, `probabilities`, `latency_ms`, `target`, `error`.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import yaml

from edb.calgap.data import read_rows
from edb.probing.api import DecisionClient, DecisionRequest, Option, Question
from edb.providers.base import RateLimiter
from edb.providers.retry import backoff_delay, classify

STATE_KEYS = ("state", "text", "input")
RESERVED = {"id", "gold", "options", "instructions", *STATE_KEYS}


def load_options(path: str | Path) -> list[Option]:
    """Options from a YAML/JSON list of values, a list of {value, description}, or a
    label catalog (`labels: [{id, value, description}]`)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("labels") or data.get("options")
    return [_option(o) for o in data]


def _option(o: Any) -> Option:
    if isinstance(o, str):
        return Option(o)
    return Option(str(o.get("value") or o["id"]), o.get("description"))


def build_request(row: dict[str, Any], options: list[Option] | None, instructions: str | None,
                  question: str = "decision") -> DecisionRequest:
    state = next((row[k] for k in STATE_KEYS if row.get(k) is not None), None)
    if state is None:
        raise ValueError(f"row {row.get('id')!r} has no state/text/input")
    opts = [_option(o) for o in row["options"]] if row.get("options") else options
    if not opts:
        raise ValueError(f"row {row.get('id')!r}: no options (pass --options-file)")
    text = row.get("instructions") or instructions
    if not text:
        raise ValueError(f"row {row.get('id')!r}: no instructions (pass --instructions)")
    return DecisionRequest(state=state, questions=[
        Question(name=question, instructions=text, type="choice", options=opts)])


def _done(path: Path, retry_errors: bool) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # truncated last line after a crash
        out[str(rec["id"])] = rec
    return {k: v for k, v in out.items() if not (retry_errors and v.get("error"))}


async def collect(rows: list[dict[str, Any]], client: DecisionClient, out: str | Path, *,
                  options: list[Option] | None = None, instructions: str | None = None,
                  question: str = "decision", concurrency: int = 4,
                  max_rpm: float | None = None, max_retries: int = 8,
                  timeout_s: float = 120.0, retry_errors: bool = False,
                  target: str = "") -> dict[str, Any]:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done(out, retry_errors)
    todo = [r for r in rows if str(r["id"]) not in done]
    requests = {str(r["id"]): build_request(r, options, instructions, question) for r in todo}
    limiter = RateLimiter(max_rpm) if max_rpm else None
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()

    async def one(row: dict[str, Any], sink) -> None:
        rid = str(row["id"])
        async with sem:
            attempt, error, response = 0, None, None
            while True:
                attempt += 1
                if limiter:
                    await limiter.acquire()
                try:
                    response = await asyncio.wait_for(client.decide(requests[rid]), timeout_s)
                    break
                except Exception as exc:  # noqa: BLE001 - classified below
                    retryable, suggested = classify(exc)
                    if not retryable or attempt > max_retries:
                        error = f"{type(exc).__name__}: {exc}"
                        break
                    await asyncio.sleep(backoff_delay(attempt, suggested))
        rec = {"id": rid, "gold": row.get("gold"),
               **{k: v for k, v in row.items() if k not in RESERVED}}
        answer = response.answers.get(question) if response else None
        if answer is not None and answer.probabilities:
            probs = answer.probabilities
            pred = answer.choice if answer.choice in probs else max(probs, key=probs.get)
            rec.update(pred=pred, probabilities=probs, latency_ms=response.latency_ms)
        else:
            error = error or f"no probabilities in answer ({answer.type if answer else 'none'})"
        rec.update(target=target, error=error, attempts=attempt)
        sink.write(json.dumps(rec) + "\n")
        sink.flush()

    if todo:
        with out.open("a", encoding="utf-8") as sink:
            await asyncio.gather(*(one(r, sink) for r in todo))
    final = _done(out, False)
    # rewrite once, latest record per id, so retried items are not double-counted
    out.write_text("".join(json.dumps(r) + "\n" for r in final.values()), encoding="utf-8")
    wanted = [final[str(r["id"])] for r in rows if str(r["id"]) in final]
    return {"rows": len(rows), "submitted": len(todo),
            "errors": sum(bool(r.get("error")) for r in wanted),
            "wall_s": round(time.perf_counter() - t0, 1), "out": str(out)}


def run_collect(dataset: str | Path, target: str, out: str | Path, *,
                options_file: str | Path | None = None, instructions: str | None = None,
                question: str = "decision", limit: int | None = None,
                concurrency: int | None = None, retry_errors: bool = False) -> dict[str, Any]:
    """Collect predictions from a configured probe target (`configs/probe_targets/<t>.yaml`)."""
    from edb.probing.clients import load_probe_target, make_client

    rows = read_rows(dataset)[:limit] if limit else read_rows(dataset)
    for i, r in enumerate(rows):
        r.setdefault("id", f"row-{i}")
    options = load_options(options_file) if options_file else None
    spec = load_probe_target(target)

    async def main() -> dict[str, Any]:
        client = make_client(spec)
        try:
            return await collect(
                rows, client, out, options=options, instructions=instructions,
                question=question, concurrency=concurrency or spec.concurrency,
                max_rpm=spec.max_rpm, max_retries=spec.max_retries, timeout_s=spec.timeout_s,
                retry_errors=retry_errors, target=spec.name)
        finally:
            await client.aclose()

    return asyncio.run(main())
