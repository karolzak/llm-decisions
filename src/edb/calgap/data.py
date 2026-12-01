"""Model-agnostic prediction records: load, validate and hold them as arrays.

A record is one labelled decision. The only required fields are the gold label and either

- a probability per option (`probabilities` / `p`): the full distribution, or a partial one
  that at least contains the predicted option; or
- the predicted option (`pred`) plus the probability the model gave it (`confidence`).

When every record carries a full distribution the data is in **full** mode and every
calibrator applies. Otherwise it is in **top-label** mode: only the confidence of the predicted
option is known, which is still enough to measure the gap and to fix the confidence used for
automate-or-escalate thresholds.

Careful: `confidence` must be a probability. Decision-1's API also returns a `confidence`
field that is the normalised `(p_max - 1/K) / (1 - 1/K)`, not a probability; pass its
`probabilities` instead.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROB_KEYS = ("probabilities", "p", "probs")
PRED_KEYS = ("pred", "predicted", "prediction", "choice")
GOLD_KEYS = ("gold", "label", "y_true", "target")
CONF_KEYS = ("confidence", "conf", "p_pred")
SUM_TOL = 1e-3  # a row whose probabilities sum to 1 within this is a full distribution


@dataclass
class Predictions:
    """Decisions as arrays. `P` is None for top-label-only data; `gold` is None if unlabelled."""

    labels: list[str]
    pred: np.ndarray  # (n,) index into labels
    conf: np.ndarray  # (n,) probability assigned to `pred`
    gold: np.ndarray | None = None  # (n,) index into labels
    P: np.ndarray | None = None  # (n, K) rows sum to 1
    ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pred = np.asarray(self.pred, dtype=int)
        self.conf = np.asarray(self.conf, dtype=float)
        n = len(self.pred)
        if len(self.conf) != n:
            raise ValueError("pred and conf differ in length")
        if self.gold is not None:
            self.gold = np.asarray(self.gold, dtype=int)
            if len(self.gold) != n:
                raise ValueError("gold and pred differ in length")
        if self.P is not None and self.P.shape != (n, len(self.labels)):
            raise ValueError(f"P has shape {self.P.shape}, expected {(n, len(self.labels))}")
        if not self.ids:
            self.ids = [f"row-{i}" for i in range(n)]

    @classmethod
    def from_probs(cls, P: np.ndarray, gold: np.ndarray | None = None,
                   labels: Sequence[str] | None = None,
                   ids: Sequence[str] | None = None) -> Predictions:
        P = np.asarray(P, dtype=float)
        P = P / P.sum(axis=1, keepdims=True)
        labels = list(labels) if labels is not None else [str(k) for k in range(P.shape[1])]
        pred = P.argmax(axis=1)
        return cls(labels, pred, P[np.arange(len(P)), pred], gold, P, list(ids or []))

    @property
    def n(self) -> int:
        return len(self.pred)

    @property
    def K(self) -> int:
        return len(self.labels)

    @property
    def full(self) -> bool:
        return self.P is not None

    @property
    def mode(self) -> str:
        return "full" if self.full else "top-label"

    @property
    def labelled(self) -> bool:
        return self.gold is not None

    @property
    def correct(self) -> np.ndarray:
        if self.gold is None:
            raise ValueError("no gold labels")
        return self.pred == self.gold

    def subset(self, idx: np.ndarray) -> Predictions:
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return Predictions(
            self.labels, self.pred[idx], self.conf[idx],
            None if self.gold is None else self.gold[idx],
            None if self.P is None else self.P[idx],
            [self.ids[i] for i in idx],
        )

    def with_probs(self, P: np.ndarray) -> Predictions:
        """New distributions; the decision becomes their argmax (current decision wins ties)."""
        rows = np.arange(len(P))
        pred = np.where(P[rows, self.pred] >= P.max(axis=1), self.pred, P.argmax(axis=1))
        return Predictions(self.labels, pred, P[rows, pred], self.gold, P, self.ids)

    def with_conf(self, conf: np.ndarray) -> Predictions:
        """New confidence for the (unchanged) decision. Full rows keep the relative odds of the
        other options and are rescaled to sum to 1."""
        conf = np.asarray(conf, dtype=float)
        P = None if self.P is None else rescale_top(self.P, self.pred, conf)
        return Predictions(self.labels, self.pred, conf, self.gold, P, self.ids)

    def top_label(self) -> Predictions:
        return Predictions(self.labels, self.pred, self.conf, self.gold, None, self.ids)


def rescale_top(P: np.ndarray, pred: np.ndarray, conf: np.ndarray) -> np.ndarray:
    rows = np.arange(len(P))
    rest = 1.0 - P[rows, pred]
    out = P * np.where(rest > 1e-12, (1.0 - conf) / np.maximum(rest, 1e-12), 0.0)[:, None]
    one_hot = rest <= 1e-12
    if one_hot.any() and P.shape[1] > 1:
        out[one_hot] = ((1.0 - conf[one_hot]) / (P.shape[1] - 1))[:, None]
    out[rows, pred] = conf
    return out


# ------------------------------------------------------------------------------ reading
def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Rows from .jsonl / .json / .csv, optionally gzipped (.jsonl.gz, .csv.gz)."""
    path = Path(path)
    kind = path.suffixes[-2] if path.suffix == ".gz" and len(path.suffixes) > 1 else path.suffix
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    text = raw.decode("utf-8-sig")
    if kind == ".csv":
        return [_csv_row(r) for r in csv.DictReader(io.StringIO(text))]
    if kind == ".json":
        data = json.loads(text)
        return data if isinstance(data, list) else data["rows"]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _csv_row(row: dict[str, str]) -> dict[str, Any]:
    """CSV: one `p:<label>` column per option, or `pred` + `confidence` columns."""
    out: dict[str, Any] = {}
    probs = {}
    for key, value in row.items():
        if key is None or value is None or value == "":
            continue
        if key.startswith("p:"):
            probs[key[2:]] = float(value)
        elif key in CONF_KEYS:
            out[key] = float(value)
        else:
            out[key] = value
    if probs:
        out["probabilities"] = probs
    return out


def _first(row: dict[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if row.get(k) is not None:
            return row[k]
    return None


def merge_gold(rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]],
               id_key: str = "id") -> tuple[list[dict[str, Any]], int]:
    """Join predictions with a separate labels file on `id_key`; the labels file's gold wins."""
    by_id = {str(r[id_key]): r for r in gold_rows if r.get(id_key) is not None}
    merged, unmatched = [], 0
    for r in rows:
        g = by_id.get(str(r.get(id_key)))
        if g is None:
            unmatched += 1
            continue
        merged.append({**g, **{k: v for k, v in r.items() if k not in GOLD_KEYS}})
    return merged, unmatched


def filter_rows(rows: list[dict[str, Any]], where: Sequence[str]) -> list[dict[str, Any]]:
    for cond in where:
        key, sep, value = cond.partition("=")
        if not sep:
            raise ValueError(f"--where expects key=value, got {cond!r}")
        rows = [r for r in rows if str(r.get(key)) == value]
    return rows


def parse_rows(rows: list[dict[str, Any]], labels: Sequence[str] | None = None,
               top_label: bool = False, require_gold: bool = True,
               id_key: str = "id") -> tuple[Predictions, dict[str, Any]]:
    """Turn records into `Predictions` (see module docstring for the accepted fields)."""
    info: dict[str, Any] = {"rows": len(rows), "dropped_no_prediction": 0, "dropped_no_gold": 0}
    parsed = []
    for i, r in enumerate(rows):
        probs = _first(r, PROB_KEYS)
        if isinstance(probs, list):
            if labels is None:
                raise ValueError("list-valued probabilities need an explicit label order")
            probs = dict(zip(labels, probs, strict=True))
        probs = {str(k): float(v) for k, v in probs.items()} if probs else None
        pred = _first(r, PRED_KEYS)
        conf = _first(r, CONF_KEYS)
        gold = _first(r, GOLD_KEYS)
        if not probs and (pred is None or conf is None):
            info["dropped_no_prediction"] += 1
            continue
        if gold is None and require_gold:
            info["dropped_no_gold"] += 1
            continue
        parsed.append((str(r.get(id_key, f"row-{i}")), probs,
                       None if pred is None else str(pred),
                       None if conf is None else float(conf),
                       None if gold is None else str(gold)))
    if not parsed:
        raise ValueError("no usable rows (need a gold label and probabilities or "
                         "pred + confidence)")

    if labels is None:
        seen = set()
        for _, probs, pred, _, gold in parsed:
            seen.update(probs or ())
            seen.update(x for x in (pred, gold) if x is not None)
        labels = sorted(seen)
    labels = list(labels)
    index = {v: k for k, v in enumerate(labels)}
    for _, probs, pred, _, gold in parsed:
        unknown = {x for x in [*(probs or ()), pred, gold] if x is not None} - index.keys()
        if unknown:
            raise ValueError(f"labels not in the label set: {sorted(unknown)[:5]}")

    full = not top_label and all(
        probs is not None and (index.keys() <= probs.keys()
                               or abs(sum(probs.values()) - 1) <= SUM_TOL)
        for _, probs, *_ in parsed)
    n, K = len(parsed), len(labels)
    P = np.zeros((n, K)) if full else None
    pred_idx, conf_arr = np.zeros(n, dtype=int), np.zeros(n)
    gold_idx = np.full(n, -1)
    for i, (rid, probs, pred, conf, gold) in enumerate(parsed):
        if probs:
            top = max(probs, key=probs.__getitem__)
            if pred in probs and probs[pred] >= probs[top]:
                top = pred  # keep the stored decision on exact ties
            if full:
                row = np.array([probs.get(v, 0.0) for v in labels])
                P[i] = row / row.sum() if row.sum() > 0 else 1.0 / K
                conf = float(P[i, index[top]])
            else:
                top = pred if pred is not None else top
                conf = probs.get(top, conf)
            pred = top
        if conf is None:
            raise ValueError(f"row {rid!r}: no probability for the predicted option {pred!r}")
        pred_idx[i], conf_arr[i] = index[pred], float(np.clip(conf, 0.0, 1.0))
        gold_idx[i] = index[gold] if gold is not None else -1
    has_gold = bool((gold_idx >= 0).all())
    info.update(n=n, K=K, mode="full" if full else "top-label",
                partial_rows=sum(1 for _, p, *_ in parsed
                                 if p is None or not index.keys() <= p.keys()))
    data = Predictions(labels, pred_idx, conf_arr, gold_idx if has_gold else None, P,
                       [p[0] for p in parsed])
    return data, info


def load_predictions(path: str | Path, gold_file: str | Path | None = None,
                     where: Sequence[str] = (), labels: Sequence[str] | None = None,
                     top_label: bool = False, require_gold: bool = True,
                     id_key: str = "id") -> tuple[Predictions, dict[str, Any]]:
    rows = read_rows(path)
    unmatched = 0
    if gold_file:
        rows, unmatched = merge_gold(rows, read_rows(gold_file), id_key)
    rows = filter_rows(rows, where)
    data, info = parse_rows(rows, labels, top_label, require_gold, id_key)
    info.update(source=str(path), gold_file=str(gold_file) if gold_file else None,
                where=list(where), unmatched_gold=unmatched)
    return data, info
