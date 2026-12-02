"""Model-agnostic prediction records: load, validate and hold them as arrays.

A record is one labelled decision. The only required fields are the gold label and either

- a probability per option (`probabilities` / `p`): the full distribution, or a partial one
  that at least contains the predicted option; or
- the predicted option (`pred`) plus the probability the model gave it (`confidence`).

When every record carries a probability for every option (and, unless the option list was
given explicitly, they sum to 1) the data is in **full** mode and every calibrator applies.
Otherwise it is in **top-label** mode: only the confidence of the predicted option is known,
which is still enough to measure the gap and to fix the confidence used for
automate-or-escalate thresholds. A stored `pred` that is one of the options is kept as the
decision even when another option has a higher probability.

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
PROB_TOL = 1e-6  # probabilities up to 1 + this are accepted (float noise)
GRIDS = (0.1, 0.01)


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

    def with_probs(self, P: np.ndarray, keep_decision: bool = False) -> Predictions:
        """New distributions. The decision becomes their argmax (current decision wins ties),
        or stays as it is with `keep_decision`."""
        rows = np.arange(len(P))
        if keep_decision:
            pred = self.pred
        else:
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


def detect_grid(values: np.ndarray, min_values: int = 50, share: float = 0.99) -> float | None:
    """Coarsest of 0.1 / 0.01 that nearly all strictly interior probabilities sit on (an API
    that rounds its output), or None."""
    v = np.asarray(values, dtype=float).ravel()
    inner = v[(v > 0) & (v < 1)]
    if inner.size < min_values:
        return None
    for step in GRIDS:
        x = inner / step
        if np.mean(np.abs(x - np.round(x)) < 1e-6) >= share:
            return step
    return None


def _check_prob(rid: str, name: str, v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"row {rid!r}: {name} = {v!r} is not a number") from None
    if not np.isfinite(x) or x < 0 or x > 1 + PROB_TOL:
        raise ValueError(f"row {rid!r}: {name} = {v!r} is not a probability in [0, 1]")
    return min(x, 1.0)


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
               id_key: str = "id", extend_labels: bool = False
               ) -> tuple[Predictions, dict[str, Any]]:
    """Turn records into `Predictions` (see module docstring for the accepted fields).

    `labels` is the full option catalogue; options outside it are an error unless
    `extend_labels` appends them. Rows are a full distribution only when they carry every
    option and, unless `labels` was given, sum to 1 (anything else is top-label data, never
    renormalised into a distribution it does not describe).
    """
    info: dict[str, Any] = {"rows": len(rows), "dropped_no_prediction": 0, "dropped_no_gold": 0}
    parsed = []
    for i, r in enumerate(rows):
        rid = str(r.get(id_key, f"row-{i}"))
        probs = _first(r, PROB_KEYS)
        if isinstance(probs, list):
            if labels is None:
                raise ValueError("list-valued probabilities need an explicit label order")
            probs = dict(zip(labels, probs, strict=True))
        if probs:
            probs = {str(k): _check_prob(rid, f"probability of {k!r}", v)
                     for k, v in probs.items()}
            if sum(probs.values()) <= 0:
                raise ValueError(f"row {rid!r}: probabilities sum to 0")
        else:
            probs = None
        pred = _first(r, PRED_KEYS)
        conf = _first(r, CONF_KEYS)
        gold = _first(r, GOLD_KEYS)
        if not probs and (pred is None or conf is None):
            info["dropped_no_prediction"] += 1
            continue
        if gold is None and require_gold:
            info["dropped_no_gold"] += 1
            continue
        parsed.append((rid, probs, None if pred is None else str(pred),
                       None if conf is None else _check_prob(rid, "confidence", conf),
                       None if gold is None else str(gold)))
    if not parsed:
        raise ValueError("no usable rows (need a gold label and probabilities or "
                         "pred + confidence)")

    seen: set[str] = set()
    for _, probs, pred, _, gold in parsed:
        seen.update(probs or ())
        seen.update(x for x in (pred, gold) if x is not None)
    explicit = labels is not None
    labels = sorted(seen) if labels is None else list(labels)
    unknown = sorted(seen - set(labels))
    if unknown:
        if not extend_labels:
            raise ValueError(f"labels not in the label set: {unknown[:5]}")
        labels += unknown
        explicit = False
        info["labels_added"] = unknown
    index = {v: k for k, v in enumerate(labels)}

    def complete(probs: dict[str, float] | None) -> bool:
        return probs is not None and index.keys() <= probs.keys()

    full = not top_label and all(
        complete(probs) and (explicit or abs(sum(probs.values()) - 1) <= SUM_TOL)
        for _, probs, *_ in parsed)
    raw = [v for _, probs, _, conf, _ in parsed
           for v in (probs.values() if probs else (conf,))]
    n, K = len(parsed), len(labels)
    P = np.zeros((n, K)) if full else None
    pred_idx, conf_arr = np.zeros(n, dtype=int), np.zeros(n)
    gold_idx = np.full(n, -1)
    for i, (rid, probs, pred, conf, gold) in enumerate(parsed):
        if probs:
            # a stored decision is kept even when another option scores higher
            top = pred if pred is not None else max(probs, key=probs.__getitem__)
            if full:
                row = np.array([probs[v] for v in labels])
                P[i] = row / row.sum()
                conf = float(P[i, index[top]])
            else:
                conf = probs.get(top, conf)
            pred = top
        if conf is None:
            raise ValueError(f"row {rid!r}: no probability for the predicted option {pred!r}")
        pred_idx[i], conf_arr[i] = index[pred], conf
        gold_idx[i] = index[gold] if gold is not None else -1
    has_gold = bool((gold_idx >= 0).all())
    info.update(n=n, K=K, mode="full" if full else "top-label",
                partial_rows=sum(1 for _, p, *_ in parsed if not complete(p)),
                prob_grid=detect_grid(np.asarray(raw, dtype=float)))
    data = Predictions(labels, pred_idx, conf_arr, gold_idx if has_gold else None, P,
                       [p[0] for p in parsed])
    return data, info


def load_predictions(path: str | Path, gold_file: str | Path | None = None,
                     where: Sequence[str] = (), labels: Sequence[str] | None = None,
                     top_label: bool = False, require_gold: bool = True,
                     id_key: str = "id", extend_labels: bool = False
                     ) -> tuple[Predictions, dict[str, Any]]:
    rows = read_rows(path)
    unmatched = 0
    if gold_file:
        rows, unmatched = merge_gold(rows, read_rows(gold_file), id_key)
    rows = filter_rows(rows, where)
    data, info = parse_rows(rows, labels, top_label, require_gold, id_key, extend_labels)
    info.update(source=str(path), gold_file=str(gold_file) if gold_file else None,
                where=list(where), unmatched_gold=unmatched)
    return data, info
