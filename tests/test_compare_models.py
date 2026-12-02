"""scripts/compare_models.py: three-way statistics, unseen scoring and mechanics helpers."""

import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from edb.settings import REPO_ROOT


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cm():
    return _load("compare_models")


def test_holm_adjusts_step_down_and_keeps_order(cm):
    adj = cm.holm([0.04, 0.01, 0.03])
    # sorted 0.01 (x3), 0.03 (x2), 0.04 (x1), monotone and capped at 1
    assert adj == pytest.approx([0.06, 0.03, 0.06])
    assert cm.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_verify_ids_reports_missing(cm):
    same = cm.verify_ids({"a": {"1", "2"}, "b": {"1", "2"}})
    assert same["identical"] and same["common"] == 2
    diff = cm.verify_ids({"a": {"1", "2"}, "b": {"1"}})
    assert not diff["identical"] and diff["missing"] == {"a": 0, "b": 1}


def test_smoothing_bounds_nll_of_exact_zeros(cm):
    P = np.array([[1.0, 0.0], [0.5, 0.5]])
    y = np.array([1, 0])
    raw = cm.item_nll(P, y)
    assert raw[0] == pytest.approx(-np.log(1e-12))
    s = cm.item_nll(cm.smooth(P, eps=0.01), y)
    assert s[0] == pytest.approx(-np.log(0.005))
    assert s[1] == pytest.approx(-np.log(0.5))


def test_grid_stats_counts_grid_zeros_and_gold_zero(cm):
    P = np.array([[0.99, 0.01, 0.0], [0.333, 0.333, 0.334], [0.0, 1.0, 0.0]])
    y = np.array([0, 0, 0])
    g = cm.grid_stats(P, y, np.array([True, True, False]))
    assert g["share_on_grid"] == pytest.approx(3 / 6)
    assert g["share_exact_zero"] == pytest.approx(1 / 6)
    assert g["gold_prob_zero"] == 0  # the invalid row is excluded
    assert cm.grid_stats(P, y, np.zeros(3, bool))["share_on_grid"] is None


def test_list_price_per_1k(cm):
    p = SimpleNamespace(input=0.10, output=0.40, per_tokens=1_000_000)
    assert cm.list_price_per_1k(1000, 0, p) == pytest.approx(0.1)
    assert cm.list_price_per_1k(1000, 1000, p) == pytest.approx(0.5)
    assert cm.list_price_per_1k(None, 0, p) is None
    assert cm.list_price_per_1k(1000, 0, None) is None


def test_unseen_matrix_scores_refusals_wrong_without_renormalising(cm):
    items = [{"id": "i1", "gold": "b", "options": [{"value": "a"}, {"value": "b"}]},
             {"id": "i2", "gold": "a", "options": [{"value": "a"}, {"value": "b"}]},
             {"id": "i3", "gold": "a", "options": [{"value": "a"}, {"value": "b"}]}]
    P, y, valid = cm.unseen_matrix({"i1": {"a": 0.2, "b": 0.7}, "i2": None}, items)
    assert P[0].tolist() == pytest.approx([0.2, 0.7])  # not renormalised to 1
    assert valid.tolist() == [True, False, False]
    assert P[1].tolist() == pytest.approx([0.5, 0.5]) and y.tolist() == [1, 0, 0]
    bad = items + [{"id": "i4", "gold": "a", "options": [{"value": "b"}, {"value": "a"}]}]
    with pytest.raises(ValueError, match="option list differs"):
        cm.unseen_matrix({}, bad)


def test_paired_family_runs_every_pair_with_holm(cm):
    rng = np.random.default_rng(0)

    def side(acc):
        ok = rng.random(200) < acc
        return {"_ok": ok, "_nll": np.where(ok, 0.1, 2.0)}

    fam = cm.paired_family({"ds1": {"D1": side(0.6), "D1.1": side(0.9), "A2az": side(0.9)},
                            "ds2": {"D1": side(0.8), "D1.1": side(0.8)}})
    assert [(r["dataset"], r["a"], r["b"]) for r in fam] == [
        ("ds1", "D1", "D1.1"), ("ds1", "D1", "A2az"), ("ds1", "D1.1", "A2az"),
        ("ds2", "D1", "D1.1")]
    assert all(r["holm_p"] >= r["mcnemar_p"] for r in fam)
    assert fam[0]["holm_p"] < 0.05 and fam[0]["d_acc"] > 0


def test_hidden_template_same_method_for_summary_and_override(cm):
    summary = {"probes": {"tokens": {"result": {
        "best_tokenizer": "gemma",
        "tokenizer_fits": {"gemma": {"hidden_prompt_tokens": 38, "exact_fit_fraction": 1.0}}}}}}
    h = cm.hidden_template(summary, None)
    assert h == {"tokens": 20, "billed_beyond_state": 38, "tokenizer": "gemma",
                 "exact_fit": 1.0}
    override = {"hidden_template_tokens": 99, "non_state_tokens": 117,
                "best_tokenizer": "o200k_base",
                "tokenizers": {"o200k_base": {"exact_fit_fraction": 1.0}}}
    assert cm.hidden_template(None, override)["tokens"] == 117 - cm.OWN_QUESTION_TOKENS
    assert cm.hidden_template({"probes": {}}, None) is None


def test_multiq_billing_extra_tokens(cm):
    def rec(item, variant, tok):
        return {"item_id": item, "variant": variant, "response": {"input_tokens": tok}}

    recs = [rec("x", "q1", 100), rec("x", "q2", 90), rec("x", "q1q2", 120),
            rec("x", "q1q1", 115), rec("y", "q1", 100)]  # y is incomplete
    m = cm.multiq_billing(recs)
    assert m["items"] == 1 and m["extra_tokens_q2_median"] == 20
    assert cm.multiq_billing([rec("y", "q1", 1)]) is None


def test_latency_ratio_and_common_slope(cm):
    rows = [{"series": "choices", "x": 2, "median_ms": 100, "input_tokens": 60},
            {"series": "choices", "x": 255, "median_ms": 250, "input_tokens": 3096},
            {"series": "choices", "x": 999, "median_ms": 900, "input_tokens": 9999}]
    a = {"latency": {"rows": rows}}
    b = {"latency": {"rows": rows[:2]}}
    assert cm.latency_ratio(a, "choices", 2, 255) == 2.5
    assert cm.latency_ratio(a, "choices", 3, 255) is None
    sl = cm.common_slope("choices", "input_tokens", {"a": a, "b": b})
    assert sl["_x"] == [2, 255]  # x = 999 is not measured by both
    assert sl["a"] == pytest.approx(12.0) and sl["b"] == pytest.approx(12.0)


def test_latency_pair_rows_inverts_reverse_pairs(cm):
    d1, d11, az = (cm.BY_SHORT[k].exp for k in ("D1", "D1.1", "A2az"))
    ab = {"datasets": {"ace": {"pairwise": {
        f"{d11}_over_{d1}": {"n_pairs": 60, "median_ratio": 0.8, "ci_low": 0.7, "ci_high": 0.9},
        f"{d1}_over_{az}": {"n_pairs": 60, "median_ratio": 0.5, "ci_low": 0.4, "ci_high": 0.625},
    }}}}
    rows = {r["pair (b / a)"]: r for r in cm.latency_pair_rows(ab)}
    assert rows["D1.1 / D1"]["median ratio b / a"] == 0.8
    inv = rows["A2az / D1"]
    assert inv["median ratio b / a"] == 2.0 and inv["95% CI"] == "[1.60, 2.50]"
    assert "A2az / D1.1" not in rows
