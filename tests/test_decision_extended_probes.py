"""scripts/decision_extended_probes.py: request plan and analysis helpers (no API calls)."""

import importlib.util
import sys

import pytest

from edb.settings import REPO_ROOT


@pytest.fixture(scope="module")
def ext():
    name = "decision_extended_probes"
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_is_refusal(ext):
    assert ext.is_refusal({"type": "refusal"})
    assert ext.is_refusal({"type": "choice", "probabilities": {}})
    assert not ext.is_refusal({"type": "choice", "probabilities": {"a": 1.0}})


def test_latency_rows_ignore_failed_calls(ext):
    recs = [{"series": "choices", "x": 2, "status": 200, "latency_ms": 100, "input_tokens": 50,
             "refusals": 0},
            {"series": "choices", "x": 2, "status": 200, "latency_ms": 300, "input_tokens": 50,
             "refusals": 1},
            {"series": "choices", "x": 2, "status": 429, "latency_ms": 5}]
    (row,) = ext.latency_rows(recs)
    assert (row["n"], row["ok"], row["median_ms"], row["refusals"]) == (3, 2, 200, 1)
    assert ext.slope([{"x": 1, "y": 10}, {"x": 5, "y": 30}, {"x": 3}], "y") == 5
    assert ext.slope([{"x": 1, "y": 10}], "y") is None


def test_multiq_summary_pairs_reps(ext):
    def rec(v, rep, tok, ms):
        return {"x": v, "rep": rep, "status": 200, "input_tokens": tok, "latency_ms": ms}

    recs = [rec("choice", 0, 1000, 100), rec("choice+choice", 0, 1050, 110),
            rec("choice", 1, 1000, 100), rec("choice+choice", 1, 1050, 130)]
    s = ext.multiq_summary(recs)
    assert s["choice+choice"]["extra_input_tokens"] == 50
    assert s["choice+choice"]["extra_tokens_share_of_1q_bill"] == pytest.approx(0.05)
    assert s["choice+choice"]["latency_ratio_vs_1q"] == pytest.approx(1.2)
    assert "choice+noul" not in s


def test_scores_summary_identifies_pmax_formula(ext):
    recs = []
    for ps in ([0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.4, 0.35, 0.25, 0.0]):
        k = len(ps)
        recs.append({"status": 200, "answers": {"s": {
            "type": "score", "probabilities": {str(i): p for i, p in enumerate(ps)},
            "score": sum(i * p for i, p in enumerate(ps)),
            "confidence": (max(ps) - 1 / k) / (1 - 1 / k)}}})
    s = ext.scores_summary(recs)
    assert s["best_formula"] == "pmax_formula"
    assert s["n_answers"] == 3 and s["score_is_expected_level_max_abs_err"] == pytest.approx(0)


def test_plan_sizes_fit_the_rate_limit_budget(ext):
    def total(profile):
        return sum(len(v) for v in ext.plan(profile, "t").values())

    assert total(ext.PROFILES["full"]) == 129
    assert total(ext.PROFILES["small"]) + 1 <= 100  # + warm-up; Decision-1 runs at 9 RPM
