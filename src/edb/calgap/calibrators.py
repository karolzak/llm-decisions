"""Recalibration maps, simplest first. Every map is fitted on labelled `Predictions` and is
JSON-serialisable so it can be fitted once and applied in production.

Two families:

- **top-label** maps (`top_temp`, `platt`, `histogram`, `isotonic`) only rewrite the
  confidence of the decision. They work with any data, including top-label-only exports, and
  never change the decision. The monotone ones have an inverse, so a threshold on the
  calibrated scale can be translated back to the raw scale.
- **full** maps (`temperature`, `vector`, `dirichlet`) rewrite the whole distribution and need
  every option's probability. `temperature` keeps the decision; `vector` and `dirichlet` may
  change it, i.e. they re-learn the decision from your labels. That is more than calibration,
  so `diagnose` only recommends them when asked to (`allow_decision_change`).
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, log_softmax, softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold, StratifiedKFold

from edb.calgap.data import Predictions
from edb.calibration.temperature import apply_temperature, fit_temperature, to_logits

FORMAT = "edb.calgap/1"
CONF_CLIP = (1e-6, 1.0 - 1e-6)
OUT_CLIP = (1e-3, 1.0 - 1e-3)  # step-function maps never claim certainty
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
MIN_N_FOR_LAMBDA_CV = 100
DEFAULT_LAMBDA = 1e-2
MAX_DIRICHLET_K = 20


def clogit(conf: np.ndarray | float) -> np.ndarray:
    c = np.clip(conf, *CONF_CLIP)
    return np.log(c) - np.log1p(-c)


def binary_logloss(conf: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """Per-item log loss of `conf` as a prediction of `correct`."""
    c = np.clip(conf, *CONF_CLIP)
    return -np.where(correct, np.log(c), np.log1p(-c))


def fold_indices(strata: np.ndarray, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """K folds, stratified on `strata` when every stratum has at least k members."""
    strata = np.asarray(strata)
    k = max(2, min(k, len(strata)))
    _, counts = np.unique(strata, return_counts=True)
    if len(counts) > 1 and counts.min() >= k:
        return list(StratifiedKFold(k, shuffle=True, random_state=seed)
                    .split(np.zeros(len(strata)), strata))
    return list(KFold(k, shuffle=True, random_state=seed).split(strata))


class Calibrator:
    name: ClassVar[str] = ""
    summary: ClassVar[str] = ""
    requires_full: ClassVar[bool] = False
    top_label: ClassVar[bool] = True  # rewrites only the confidence of the decision
    complexity: ClassVar[int] = 0  # rough number of degrees of freedom, used to break ties
    monotone: ClassVar[bool] = False  # top-label maps that preserve the confidence ranking
    strictly_monotone: ClassVar[bool] = False  # ... and never merge distinct confidences
    changes_decision: ClassVar[bool] = False  # may pick a different option than the model

    def __init__(self, **params: Any):
        self.params: dict[str, Any] = dict(params)
        self.labels: list[str] | None = None
        self.n_fit = 0
        self.input_mode: str | None = None  # "full" or "top-label": how the fit data loaded

    def fit(self, data: Predictions) -> Calibrator:
        if data.gold is None:
            raise ValueError("fitting a calibrator needs gold labels")
        if self.requires_full and not data.full:
            raise ValueError(f"{self.name} needs every option's probability (full mode)")
        self._fit(data)
        self.labels, self.n_fit, self.input_mode = list(data.labels), data.n, data.mode
        return self

    def transform(self, data: Predictions) -> Predictions:
        if self.top_label:
            return data.with_conf(np.clip(self._map(data.conf), 0.0, 1.0))
        if not data.full:
            raise ValueError(f"{self.name} needs every option's probability (full mode)")
        if self.labels is not None and list(data.labels) != self.labels:
            raise ValueError(f"{self.name} was fitted on labels {self.labels[:5]}..., "
                             f"got {list(data.labels)[:5]}...")
        return data.with_probs(self._map_probs(data.P), keep_decision=not self.changes_decision)

    def map_conf(self, conf: np.ndarray | float) -> np.ndarray:
        if not self.top_label:
            raise ValueError(f"{self.name} maps full distributions, not single confidences")
        return np.clip(self._map(np.asarray(conf, dtype=float)), 0.0, 1.0)

    def inverse(self, t: float) -> float | None:
        """Smallest raw confidence whose calibrated value is >= t (None if never reached)."""
        raise NotImplementedError(f"{self.name} is not monotone")

    def _bounded_inverse(self, t: float, raw: float) -> float | None:
        """`raw` inverts the unclipped map; respect the range the clipped map can reach."""
        if float(self.map_conf(1.0)) < t:
            return None
        if float(self.map_conf(0.0)) >= t:
            return 0.0
        return float(np.clip(raw, 0.0, 1.0))

    def describe(self) -> str:
        return self.summary

    def to_dict(self) -> dict[str, Any]:
        return {"format": FORMAT, "method": self.name, "params": _jsonable(self.params),
                "labels": self.labels, "n_fit": self.n_fit,
                "mode": "full" if self.requires_full else "top-label",
                "input_mode": self.input_mode}

    def _fit(self, data: Predictions) -> None:
        raise NotImplementedError

    def _map(self, conf: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _map_probs(self, P: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


# ------------------------------------------------------------------------- top-label maps
class Identity(Calibrator):
    name, summary, complexity, monotone = "none", "no recalibration (baseline)", 0, True
    strictly_monotone = True

    def _fit(self, data: Predictions) -> None:
        pass

    def transform(self, data: Predictions) -> Predictions:
        return data

    def _map(self, conf: np.ndarray) -> np.ndarray:
        return conf

    def inverse(self, t: float) -> float | None:
        return self._bounded_inverse(t, float(t))


class TopTemperature(Calibrator):
    name, complexity, monotone, strictly_monotone = "top_temp", 1, True, True
    summary = "temperature on the decision's confidence: sigmoid(logit(c) / T)"

    def _fit(self, data: Predictions) -> None:
        z, y = clogit(data.conf), data.correct

        def loss(log_t: float) -> float:
            return float(binary_logloss(expit(z / np.exp(log_t)), y).mean())

        res = minimize_scalar(loss, bounds=(np.log(1e-2), np.log(1e2)), method="bounded")
        self.params = {"T": float(np.exp(res.x))}

    def _map(self, conf: np.ndarray) -> np.ndarray:
        return expit(clogit(conf) / self.params["T"])

    def inverse(self, t: float) -> float | None:
        return self._bounded_inverse(t, float(expit(clogit(t) * self.params["T"])))

    def describe(self) -> str:
        T = self.params["T"]
        if T > 1.05:
            hint = " (>1: pulls confidence toward 0.5)"
        elif T < 0.95:
            hint = " (<1: pushes confidence away from 0.5)"
        else:
            hint = " (~1: already calibrated)"
        return f"top-label temperature T={T:.3f}{hint}"


class Platt(Calibrator):
    name, complexity, monotone, strictly_monotone = "platt", 2, True, True
    summary = "logistic map of the decision's confidence: sigmoid(a * logit(c) + b)"
    REG = 1e-3

    def _fit(self, data: Predictions) -> None:
        z, y = clogit(data.conf), data.correct.astype(float)

        def f(theta: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = theta
            s = a * z + b
            loss = np.mean(np.logaddexp(0.0, s) - y * s) + self.REG * ((a - 1) ** 2 + b ** 2)
            g = expit(s) - y
            grad = np.array([np.mean(g * z) + 2 * self.REG * (a - 1),
                             np.mean(g) + 2 * self.REG * b])
            return float(loss), grad

        res = minimize(f, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B",
                       bounds=[(1e-3, 1e2), (None, None)])
        self.params = {"a": float(res.x[0]), "b": float(res.x[1])}

    def _map(self, conf: np.ndarray) -> np.ndarray:
        return expit(self.params["a"] * clogit(conf) + self.params["b"])

    def inverse(self, t: float) -> float | None:
        a, b = self.params["a"], self.params["b"]
        return self._bounded_inverse(t, float(expit((clogit(t) - b) / a)))

    def describe(self) -> str:
        return f"Platt a={self.params['a']:.3f}, b={self.params['b']:+.3f}"


class Histogram(Calibrator):
    name, complexity = "histogram", 4
    summary = "equal-mass histogram binning of the decision's confidence (shrunk to bin mean)"
    PSEUDO = 2.0

    def _fit(self, data: Predictions) -> None:
        conf, y = data.conf, data.correct.astype(float)
        n_bins = int(self.params.get("n_bins") or np.clip(len(conf) // 50, 5, 15))
        edges = np.unique(np.quantile(conf, np.linspace(0, 1, n_bins + 1))[1:-1])
        idx = np.searchsorted(edges, conf, side="right")
        values = []
        for b in range(len(edges) + 1):
            m = idx == b
            if m.any():
                values.append((y[m].sum() + self.PSEUDO * conf[m].mean())
                              / (m.sum() + self.PSEUDO))
            else:
                lo = edges[b - 1] if b > 0 else 0.0
                hi = edges[b] if b < len(edges) else 1.0
                values.append((lo + hi) / 2)
        self.params = {"n_bins": n_bins, "edges": edges.tolist(),
                       "values": np.clip(values, *OUT_CLIP).tolist()}

    def _map(self, conf: np.ndarray) -> np.ndarray:
        edges, values = np.asarray(self.params["edges"]), np.asarray(self.params["values"])
        return values[np.searchsorted(edges, conf, side="right")]

    def describe(self) -> str:
        return f"histogram binning, {len(self.params['values'])} equal-mass bins"


class Isotonic(Calibrator):
    name, complexity, monotone = "isotonic", 4, True
    summary = "isotonic regression of correctness on the decision's confidence"

    def _fit(self, data: Predictions) -> None:
        ir = IsotonicRegression(y_min=OUT_CLIP[0], y_max=OUT_CLIP[1], out_of_bounds="clip")
        ir.fit(data.conf, data.correct.astype(float))
        self.params = {"x": ir.X_thresholds_.tolist(), "y": ir.y_thresholds_.tolist()}

    def _map(self, conf: np.ndarray) -> np.ndarray:
        return np.interp(conf, self.params["x"], self.params["y"])

    def inverse(self, t: float) -> float | None:
        x, y = np.asarray(self.params["x"]), np.asarray(self.params["y"])
        if y[0] >= t:
            return 0.0
        if y[-1] < t:
            return None
        j = int(np.argmax(y >= t))
        if y[j] == y[j - 1]:
            return float(x[j])
        return float(x[j - 1] + (t - y[j - 1]) * (x[j] - x[j - 1]) / (y[j] - y[j - 1]))

    def describe(self) -> str:
        return f"isotonic regression, {len(self.params['x'])} knots"


# ------------------------------------------------------------------------------ full maps
class Temperature(Calibrator):
    name, complexity, requires_full, top_label = "temperature", 1, True, False
    summary = "temperature scaling of the whole distribution: softmax(log p / T)"

    def _fit(self, data: Predictions) -> None:
        self.params = {"T": fit_temperature(data.P, data.gold)}

    def _map_probs(self, P: np.ndarray) -> np.ndarray:
        return apply_temperature(P, self.params["T"])

    def describe(self) -> str:
        return f"temperature T={self.params['T']:.3f}" + _t_hint(self.params["T"])


def _t_hint(T: float) -> str:
    if T > 1.05:
        return " (>1: softens an overconfident model)"
    if T < 0.95:
        return " (<1: sharpens an underconfident model)"
    return " (~1: already calibrated)"


def _fit_linear(z: np.ndarray, y: np.ndarray, lam: float, full_matrix: bool) -> np.ndarray:
    """Multinomial logistic map on log-probabilities, regularised toward the identity.

    Vector scaling: s = z * w + b. Dirichlet (full_matrix): s = z @ W.T + b with ODIR
    regularisation (off-diagonal weights and biases only).
    """
    n, K = z.shape
    Y = np.eye(K)[y]
    rows = np.arange(n)
    off = ~np.eye(K, dtype=bool)
    n_off = max(K * (K - 1), 1)

    def f(theta: np.ndarray) -> tuple[float, np.ndarray]:
        if full_matrix:
            W, b = theta[:K * K].reshape(K, K), theta[K * K:]
            s = z @ W.T + b
        else:
            w, b = theta[:K], theta[K:]
            s = z * w + b
        ls = log_softmax(s, axis=1)
        G = (np.exp(ls) - Y) / n
        loss = -ls[rows, y].mean() + lam * np.sum(b ** 2) / K
        gb = G.sum(axis=0) + 2 * lam * b / K
        if full_matrix:
            loss += lam * np.sum(W[off] ** 2) / n_off
            gW = G.T @ z
            gW[off] += 2 * lam * W[off] / n_off
            return float(loss), np.concatenate([gW.ravel(), gb])
        loss += lam * np.sum((w - 1) ** 2) / K
        gw = (G * z).sum(axis=0) + 2 * lam * (w - 1) / K
        return float(loss), np.concatenate([gw, gb])

    x0 = np.concatenate([np.eye(K).ravel() if full_matrix else np.ones(K), np.zeros(K)])
    return minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500}).x


def _apply_linear(z: np.ndarray, theta: np.ndarray, full_matrix: bool) -> np.ndarray:
    K = z.shape[1]
    if full_matrix:
        s = z @ theta[:K * K].reshape(K, K).T + theta[K * K:]
    else:
        s = z * theta[:K] + theta[K:]
    return softmax(s, axis=1)


def _choose_lambda(z: np.ndarray, y: np.ndarray, full_matrix: bool, seed: int = 0) -> float:
    """Pick the regulariser by 3-fold inner cross-validation on NLL."""
    if len(y) < MIN_N_FOR_LAMBDA_CV:
        return DEFAULT_LAMBDA
    folds = fold_indices(y, 3, seed)
    rows = np.arange(len(y))
    best, best_loss = DEFAULT_LAMBDA, np.inf
    for lam in LAMBDAS:
        Q = np.zeros_like(z)
        for tr, te in folds:
            Q[te] = _apply_linear(z[te], _fit_linear(z[tr], y[tr], lam, full_matrix),
                                  full_matrix)
        loss = -np.log(np.clip(Q[rows, y], 1e-12, 1.0)).mean()
        if loss < best_loss:
            best, best_loss = lam, loss
    return best


class VectorScaling(Calibrator):
    name, complexity, requires_full, top_label = "vector", 3, True, False
    changes_decision = True
    summary = "vector scaling: per-option weight and bias on log-probabilities"
    FULL_MATRIX = False

    def _fit(self, data: Predictions) -> None:
        z = to_logits(data.P)
        lam = self.params.get("lam") or _choose_lambda(z, data.gold, self.FULL_MATRIX)
        theta = _fit_linear(z, data.gold, lam, self.FULL_MATRIX)
        self.params = {"lam": lam, "theta": theta.tolist()}

    def _map_probs(self, P: np.ndarray) -> np.ndarray:
        return _apply_linear(to_logits(P), np.asarray(self.params["theta"]), self.FULL_MATRIX)

    def describe(self) -> str:
        return f"{self.name} scaling (L2 lambda={self.params['lam']:g})"


class Dirichlet(VectorScaling):
    name, complexity = "dirichlet", 5
    summary = "Dirichlet calibration: full linear map on log-probabilities (ODIR-regularised)"
    FULL_MATRIX = True


METHODS: dict[str, type[Calibrator]] = {c.name: c for c in (
    Identity, Temperature, TopTemperature, Platt, VectorScaling, Histogram, Isotonic, Dirichlet)}


def make(name: str, **params: Any) -> Calibrator:
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; choose from {', '.join(METHODS)}")
    return METHODS[name](**params)


def from_dict(d: dict[str, Any]) -> Calibrator:
    cal = make(d["method"])
    cal.params = dict(d.get("params") or {})
    cal.labels = d.get("labels")
    cal.n_fit = int(d.get("n_fit") or 0)
    cal.input_mode = d.get("input_mode")
    return cal


def applicable(data: Predictions, methods: list[str] | None = None,
               max_dirichlet_k: int = MAX_DIRICHLET_K) -> tuple[list[str], dict[str, str]]:
    """Methods that can run on `data`, plus the reason each other requested method was skipped."""
    names = list(methods or METHODS)
    keep, skipped = [], {}
    for name in names:
        cls = METHODS[name] if name in METHODS else make(name)
        if cls.requires_full and not data.full:
            skipped[name] = "needs every option's probability (data is top-label only)"
        elif name == "dirichlet" and data.K > max_dirichlet_k:
            skipped[name] = f"K={data.K} > {max_dirichlet_k} (K^2 parameters)"
        else:
            keep.append(name)
    if "none" not in keep:
        keep.insert(0, "none")
    return keep, skipped
