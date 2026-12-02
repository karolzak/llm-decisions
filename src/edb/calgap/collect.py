"""Collect a decision model's probabilities for a labelled dataset (resumable).

Input rows (JSONL/CSV): `id`, `state` (or `text`/`input`), `gold`, and optionally per-row
`options` (list of values or {value, description}) and `instructions`. Options and
instructions shared by all rows can be passed once instead. Any other fields (e.g. a segment
column) are copied to the output so `diagnose --where segment=...` can slice by them.

Output rows: `id`, `gold`, `pred`, `probabilities`, `latency_ms`, `probe_target`, `error`,
`attempts`, `fingerprint`. The fingerprint hashes the target, question and full request, so a
resumed run recollects rows whose target, prompt, options or input changed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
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


def _row_options(row: dict[str, Any]) -> list[Option] | None:
    raw = row.get("options")
    if not raw:
        return None
    if isinstance(raw, str):  # a CSV cell holds the list as JSON text
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = None
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"row {row.get('id')!r}: options must be a non-empty list "
                         "(a JSON-encoded list in CSV)")
    return [_option(o) for o in raw]


def build_request(row: dict[str, Any], options: list[Option] | None, instructions: str | None,
                  question: str = "decision") -> DecisionRequest:
    state = next((row[k] for k in STATE_KEYS if row.get(k) is not None), None)
    if state is None:
        raise ValueError(f"row {row.get('id')!r} has no state/text/input")
    opts = _row_options(row) or options
    if not opts:
        raise ValueError(f"row {row.get('id')!r}: no options (pass --options-file)")
    text = row.get("instructions") or instructions
    if not text:
        raise ValueError(f"row {row.get('id')!r}: no instructions (pass --instructions)")
    return DecisionRequest(state=state, questions=[
        Question(name=question, instructions=text, type="choice", options=opts)])


def fingerprint(target: str, question: str, request: DecisionRequest) -> str:
    blob = json.dumps({"target": target, "question": question, "request": request.to_json()},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _done(path: Path) -> dict[str, dict[str, Any]]:
    """Latest record per id in the journal."""
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # truncated line after a crash
        out[str(rec["id"])] = rec
    return out


def _end_with_newline(path: Path) -> None:
    """Terminate a fragment left by a crash so the next record starts on its own line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
    if last != b"\n":
        with path.open("ab") as f:
            f.write(b"\n")


async def collect(rows: list[dict[str, Any]], client: DecisionClient, out: str | Path, *,
                  options: list[Option] | None = None, instructions: str | None = None,
                  question: str = "decision", concurrency: int = 4,
                  max_rpm: float | None = None, max_retries: int = 8,
                  timeout_s: float = 120.0, retry_errors: bool = False,
                  target: str = "") -> dict[str, Any]:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    requests = {str(r["id"]): build_request(r, options, instructions, question) for r in rows}
    prints = {rid: fingerprint(target, question, req) for rid, req in requests.items()}
    done = _done(out)

    def stale(rid: str) -> bool:
        rec = done.get(rid)
        return (rec is None or rec.get("fingerprint") != prints[rid]
                or (retry_errors and bool(rec.get("error"))))

    todo = [r for r in rows if stale(str(r["id"]))]
    changed = sum(1 for r in todo if str(r["id"]) in done
                  and done[str(r["id"])].get("fingerprint") != prints[str(r["id"])])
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
        rec.update(probe_target=target, error=error, attempts=attempt, fingerprint=prints[rid])
        sink.write(json.dumps(rec) + "\n")
        sink.flush()

    if todo:
        _end_with_newline(out)
        with out.open("a", encoding="utf-8") as sink:
            await asyncio.gather(*(one(r, sink) for r in todo))
    final = _done(out)
    # rewrite once, latest record per id, so retried items are not double-counted; via a
    # temporary file so an interruption never truncates the only copy
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in final.values()), encoding="utf-8")
    os.replace(tmp, out)
    wanted = [final[str(r["id"])] for r in rows if str(r["id"]) in final]
    return {"rows": len(rows), "submitted": len(todo), "changed": changed,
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
