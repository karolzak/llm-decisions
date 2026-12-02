"""Calibration-gap toolkit (`edb.calgap`): loading, calibrators, diagnosis, collector, CLI."""

import asyncio
import json

import numpy as np
import pytest

from edb.calgap import calibrators as C
from edb.calgap.cli import main as cli_main
from edb.calgap.collect import build_request as collect_request
from edb.calgap.collect import collect
from edb.calgap.data import Predictions, load_predictions, parse_rows
from edb.calgap.diagnose import (
    DiagnoseConfig,
    diagnose,
    ece,
    pick_threshold,
    rounding,
    warnings_for,
)
from edb.calibration import metrics as ref_metrics
from edb.probing.api import Answer, DecisionClient, DecisionResponse

FAST = {"bootstrap": 200, "temp_bootstrap": 30}


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def synth(n=2000, K=3, T=1.0, bias=None, seed=0) -> Predictions:
    """Gold drawn from softmax(z); the model reports softmax(T * z + bias)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.5, size=(n, K))
    true = softmax(z)
    gold = np.minimum((rng.random(n)[:, None] > true.cumsum(axis=1)).sum(axis=1), K - 1)
    logits = T * z + (0 if bias is None else np.asarray(bias))
    return Predictions.from_probs(softmax(logits), gold, labels=[f"c{k}" for k in range(K)])


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# ------------------------------------------------------------------------------ data
def test_partial_probabilities_load_in_top_label_mode():
    rows = [
        {"id": "a", "probabilities": {"x": 0.7, "y": 0.2}, "gold": "x"},
        {"id": "b", "pred": "z", "confidence": 0.55, "gold": "y"},
    ]
    data, info = parse_rows(rows, labels=["x", "y", "z", "w"])
    assert data.mode == "top-label" and info["partial_rows"] == 2
    assert [data.labels[k] for k in data.pred] == ["x", "z"]
    assert np.allclose(data.conf, [0.7, 0.55])
    assert data.correct.tolist() == [True, False]


def test_gold_file_join_and_where_filter(tmp_path):
    write_jsonl(tmp_path / "pred.jsonl", [
        {"id": i, "probabilities": {"a": p, "b": 1 - p}} for i, p in enumerate([0.9, 0.2, 0.6])])
    write_jsonl(tmp_path / "items.jsonl", [
        {"id": 0, "gold": "a", "dataset": "one"},
        {"id": 1, "gold": "a", "dataset": "two"},
        {"id": 2, "gold": "b", "dataset": "one"},
        {"id": 9, "gold": "b", "dataset": "one"},
    ])
    data, info = load_predictions(tmp_path / "pred.jsonl", gold_file=tmp_path / "items.jsonl",
                                  where=["dataset=one"])
    assert data.ids == ["0", "2"] and data.mode == "full"
    assert data.correct.tolist() == [True, False]


def test_incomplete_rows_stay_top_label_and_bad_probabilities_raise():
    for probs in ({"a": 0.8}, {"a": 0.9995}):  # the gold option is missing from the row
        data, _ = parse_rows([{"id": 1, "probabilities": probs, "gold": "b"}])
        assert data.mode == "top-label" and np.isclose(data.conf[0], probs["a"])
    for bad in ({"a": -0.1, "b": 1.1}, {"a": float("nan"), "b": 0.5}, {"a": 0.0, "b": 0.0},
                {"a": "high", "b": 0.1}):
        with pytest.raises(ValueError, match="row '1'"):
            parse_rows([{"id": 1, "probabilities": bad, "gold": "a"}])
    with pytest.raises(ValueError, match="not in the label set"):
        parse_rows([{"id": 1, "probabilities": {"a": 0.6, "c": 0.4}, "gold": "a"}],
                   labels=["a", "b"])


def test_stored_decision_is_kept_even_when_not_the_argmax():
    rows = [{"id": 1, "probabilities": {"a": 0.6, "b": 0.4}, "pred": "b", "gold": "b"}]
    data, _ = parse_rows(rows)
    assert data.mode == "full" and data.labels[data.pred[0]] == "b"
    assert np.isclose(data.conf[0], 0.4) and data.correct.tolist() == [True]


def test_raw_rounding_grid_is_detected_before_normalisation():
    rows = [{"id": i, "probabilities": {"a": 0.33, "b": 0.33, "c": 0.33}, "gold": "a"}
            for i in range(20)]
    data, info = parse_rows(rows, labels=["a", "b", "c"])  # explicit catalogue: normalised
    assert data.mode == "full" and np.isclose(data.conf[0], 1 / 3)
    assert info["prob_grid"] == 0.01
    assert any("0.01 grid" in w for w in warnings_for(data, info))


def test_with_conf_keeps_decision_and_relative_odds():
    d = Predictions.from_probs(np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]]))
    out = d.with_conf(np.array([0.4, 0.9]))
    assert np.allclose(out.P.sum(axis=1), 1.0)
    assert out.pred.tolist() == d.pred.tolist()
    assert np.isclose(out.P[0, 1] / out.P[0, 2], 3.0)


def test_fast_ece_matches_reference_metric():
    d = synth(T=2.0)
    assert np.isclose(ece(d.conf, d.correct), ref_metrics.ece(d.conf, d.correct))


# ----------------------------------------------------------------------- calibrators
def test_temperature_recovers_known_overconfidence():
    d = synth(n=4000, T=2.0)
    assert 1.8 < C.make("temperature").fit(d).params["T"] < 2.2
    # top_temp rescales the binary top-label logit: a different T, same direction and effect
    top = C.make("top_temp").fit(d)
    assert top.params["T"] > 1.5
    assert ece(top.transform(d).conf, d.correct) < 0.03 < ece(d.conf, d.correct)


def test_calibrators_round_trip_through_json():
    d = synth(T=2.0)
    for name in C.METHODS:
        cal = C.make(name).fit(d)
        back = C.from_dict(json.loads(json.dumps(cal.to_dict())))
        a, b = cal.transform(d), back.transform(d)
        assert np.allclose(a.conf, b.conf), name
        assert a.pred.tolist() == b.pred.tolist(), name
        if not C.METHODS[name].changes_decision:
            assert a.pred.tolist() == d.pred.tolist(), name


def test_monotone_inverse_gives_smallest_raw_cut():
    d = synth(T=2.0)
    for name in ("top_temp", "platt", "isotonic"):
        cal = C.make(name).fit(d)
        for t in (0.6, 0.8, 0.9):
            raw = cal.inverse(t)
            if raw is None:
                continue
            assert cal.map_conf(raw) >= t - 1e-6, (name, t)
            assert cal.map_conf(max(raw - 1e-3, 0.0)) < t + 1e-6, (name, t)


def test_pick_threshold_never_splits_tied_confidences():
    conf = np.array([0.95, 0.9, 0.9, 0.9, 0.8])
    correct = np.array([1, 1, 1, 0, 1])
    # accepting 0.95 + two of the 0.9s would hit 100%, but all three 0.9s go together
    pick = pick_threshold(conf, correct, target=0.9, min_accept=1)
    assert pick["threshold"] == 0.95 and pick["accepted"] == 1


def test_pick_threshold_assured_corrects_for_the_search():
    conf = np.linspace(1.0, 0.0, 20000, endpoint=False)
    correct = np.random.default_rng(0).random(20000) < conf
    point = pick_threshold(conf, correct, target=0.9)
    sure = pick_threshold(conf, correct, target=0.9, assured=True)
    assert point["accuracy"] >= 0.9 and point["accuracy_lb"] < 0.9
    assert sure["candidates"] <= 20 and sure["z"] > 1.96
    # stricter than a pointwise 95% bound, so stricter than the old rule too
    assert sure["accuracy_lb"] >= 0.9 and sure["threshold"] > point["threshold"]


def test_bounded_inverse_never_returns_an_unreachable_cut():
    flat = C.make("top_temp", T=10.0)  # map_conf(1) stays well below 0.9
    assert flat.map_conf(1.0) < 0.9 and flat.inverse(0.9) is None
    platt = C.make("platt", a=0.1, b=0.0)  # squeezed into about [0.2, 0.8]
    assert platt.inverse(0.9) is None and platt.inverse(0.1) == 0.0


# ------------------------------------------------------------------------- diagnose
def test_diagnose_flags_overconfidence_and_recommends_temperature():
    diag = diagnose(synth(n=1500, T=2.0), DiagnoseConfig(methods=["temperature", "platt"], **FAST))
    s = diag.summary
    assert s["verdict"]["direction"] == "overconfident"
    assert s["recommended"] == "temperature"
    assert 1.6 < s["temperature"]["T"] < 2.4
    assert s["methods"]["temperature"]["metrics"]["ece"] < s["raw"]["ece"] / 2


def test_diagnose_leaves_calibrated_model_alone():
    diag = diagnose(synth(n=1500, T=1.0, seed=3),
                    DiagnoseConfig(methods=["temperature", "platt"], **FAST))
    assert diag.summary["recommended"] == "none"
    assert diag.summary["verdict"]["ece_within_noise"]


def test_decision_bias_is_reported_not_applied_unless_allowed():
    d = synth(n=1500, T=1.0, bias=[np.log(4.0), 0.0, 0.0], seed=1)  # over-predicts c0
    cfg = DiagnoseConfig(methods=["temperature", "vector"], **FAST)
    s = diagnose(d, cfg).summary
    assert s["recommended"] in ("none", "temperature")
    assert s["decision_bias"]["method"] == "vector"
    assert s["decision_bias"]["accuracy_gain_ci"][0] > 0
    allowed = diagnose(d, DiagnoseConfig(methods=["temperature", "vector"],
                                         allow_decision_change=True, **FAST)).summary
    assert allowed["recommended"] == "vector" and allowed["decision_bias"] is None


def test_rounded_api_probabilities_are_flagged():
    d = synth(n=600, K=10, T=3.0, seed=2)
    assert not [w for w in warnings_for(d, None) if "rounded" in w]
    assert rounding(d)["grid"] is None and rounding(d)["gold_zero"] == 0
    P = np.round(d.P, 2)  # what an API that reports 0.01 steps returns
    P[np.arange(d.n), P.argmax(axis=1)] += 1 - P.sum(axis=1)
    rounded = Predictions.from_probs(P, d.gold, labels=d.labels)
    r = rounding(rounded)
    assert r["grid"] == 0.01 and r["zero_share"] > 0.3 and r["gold_zero"] > 0
    (w,) = [w for w in warnings_for(rounded, None) if w.startswith("probabilities look rounded")]
    assert "0.01 grid" in w and f"{r['gold_zero']} items" in w and "--top-label" in w
    assert rounding(rounded.top_label()) is None


# ------------------------------------------------------------------------ collector
class FakeClient(DecisionClient):
    def __init__(self, fail_once: set[str]):
        self.fail_once, self.calls = set(fail_once), []

    async def decide(self, request):
        self.calls.append(request.state)
        if request.state in self.fail_once:
            self.fail_once.discard(request.state)
            raise ValueError("bad request")
        p = 0.8 if request.state.endswith("yes") else 0.3
        answer = Answer("decision", "choice", probabilities={"yes": p, "no": 1 - p},
                        choice="yes" if p > 0.5 else "no")
        return DecisionResponse(answers={"decision": answer}, latency_ms=1.0)


def test_collector_resumes_retries_errors_and_dedupes(tmp_path):
    rows = [{"id": f"r{i}", "text": f"item {i} {'yes' if i % 2 else 'no'}",
             "gold": "yes" if i % 3 else "no", "segment": "s"} for i in range(6)]
    out = tmp_path / "pred.jsonl"
    client = FakeClient(fail_once={"item 2 no"})
    kw = {"options": None, "instructions": "Pick one."}
    for r in rows:
        r["options"] = ["yes", "no"]

    first = asyncio.run(collect(rows, client, out, **kw))
    assert first["errors"] == 1 and len(client.calls) == 6
    asyncio.run(collect(rows, client, out, **kw))  # resume: nothing to do
    assert len(client.calls) == 6
    second = asyncio.run(collect(rows, client, out, retry_errors=True, **kw))
    assert second["submitted"] == 1 and second["errors"] == 0

    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert sorted(r["id"] for r in lines) == [f"r{i}" for i in range(6)]
    assert all(r["segment"] == "s" for r in lines)
    data, _ = load_predictions(out)
    assert data.n == 6 and data.mode == "full"


def test_collector_recollects_changed_requests_and_survives_a_torn_tail(tmp_path):
    rows = [{"id": f"r{i}", "text": f"item {i} yes", "options": '["yes", "no"]'}
            for i in range(3)]  # options as a CSV cell holds them: JSON text
    out = tmp_path / "pred.jsonl"
    client = FakeClient(fail_once=set())
    asyncio.run(collect(rows, client, out, instructions="Pick one.", target="model-a"))
    with out.open("a", encoding="utf-8") as f:
        f.write('{"id": "r0", "pred"')  # a crash mid-write
    again = asyncio.run(collect(rows, client, out, instructions="Pick one.", target="model-b"))
    assert again["submitted"] == again["changed"] == 3 and len(client.calls) == 6
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3 and {r["probe_target"] for r in lines} == {"model-b"}
    # the probed deployment is metadata, never mistaken for a gold label
    data, _ = load_predictions(out, require_gold=False)
    assert data.n == 3 and not data.labelled
    with pytest.raises(ValueError, match="non-empty list"):
        collect_request({"id": "x", "text": "t", "options": "yes,no"}, None, "Pick one.")


# ------------------------------------------------------------------------------- CLI
def test_cli_fit_then_apply(tmp_path, capsys):
    d = synth(n=800, T=2.0)
    rows = [{"id": i, "probabilities": dict(zip(d.labels, map(float, d.P[i]), strict=True)),
             "gold": d.labels[d.gold[i]]} for i in range(d.n)]
    write_jsonl(tmp_path / "labelled.jsonl", rows)
    cal_path, out = tmp_path / "cal.json", tmp_path / "applied.jsonl"
    assert cli_main(["fit", str(tmp_path / "labelled.jsonl"), "--method", "temperature",
                     "--target", "0.9", "--out", str(cal_path)]) == 0
    spec = json.loads(cal_path.read_text(encoding="utf-8"))
    assert spec["method"] == "temperature" and spec["params"]["T"] > 1.5
    assert spec["threshold"]["threshold"] is not None

    unlabelled = [{k: v for k, v in r.items() if k != "gold"} for r in rows]
    write_jsonl(tmp_path / "new.jsonl", unlabelled)
    assert cli_main(["apply", str(tmp_path / "new.jsonl"), "--calibrator", str(cal_path),
                     "--out", str(out)]) == 0
    applied = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(applied) == d.n
    assert all(r["decision"] in ("automate", "escalate") for r in applied)
    assert all(abs(sum(r["probabilities"].values()) - 1) < 1e-9 for r in applied)
    assert np.mean([r["confidence"] for r in applied]) < np.mean(d.conf)


def test_cli_apply_escalates_everything_when_the_target_was_unreachable(tmp_path, capsys):
    d = synth(n=400, K=5, T=0.5, seed=4)
    rows = [{"id": i, "probabilities": dict(zip(d.labels, map(float, d.P[i]), strict=True)),
             "gold": d.labels[d.gold[i]]} for i in range(d.n)]
    write_jsonl(tmp_path / "labelled.jsonl", rows)
    cal_path, out = tmp_path / "cal.json", tmp_path / "applied.jsonl"
    # even 400/400 correct cannot give a 99.9% lower bound, so the target is out of reach
    assert cli_main(["fit", str(tmp_path / "labelled.jsonl"), "--method", "temperature",
                     "--target", "0.999", "--assured", "--out", str(cal_path)]) == 0
    spec = json.loads(cal_path.read_text(encoding="utf-8"))
    assert spec["threshold"]["reachable"] is False and spec["threshold"]["threshold"] is None
    assert cli_main(["apply", str(tmp_path / "labelled.jsonl"), "--calibrator", str(cal_path),
                     "--out", str(out)]) == 0
    assert "every item is escalated" in capsys.readouterr().err
    applied = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert {r["decision"] for r in applied} == {"escalate"}
    # an explicit raw-scale cut overrides it and routes on the model's own confidence
    assert cli_main(["apply", str(tmp_path / "labelled.jsonl"), "--calibrator", str(cal_path),
                     "--raw-threshold", "0.5", "--out", str(out)]) == 0
    applied = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert all((r["decision"] == "automate") == (round(r["raw_confidence"], 4) >= 0.5)
               for r in applied)


def test_cli_apply_restores_top_label_mode_and_unseen_labels(tmp_path):
    d = synth(n=600, K=4, T=2.0, seed=5)
    rows = [{"id": i, "probabilities": dict(zip(d.labels, map(float, d.P[i]), strict=True)),
             "gold": d.labels[d.gold[i]]} for i in range(d.n)]
    write_jsonl(tmp_path / "labelled.jsonl", rows)
    cal_path = tmp_path / "cal.json"
    assert cli_main(["fit", str(tmp_path / "labelled.jsonl"), "--top-label",
                     "--method", "top_temp", "--out", str(cal_path)]) == 0
    cal = C.from_dict(json.loads(cal_path.read_text(encoding="utf-8")))
    assert cal.input_mode == "top-label"
    new = [{"id": "n1", "probabilities": {"c0": 0.7, "c1": 0.1, "c2": 0.1, "c3": 0.05,
                                          "c9": 0.05}}]
    write_jsonl(tmp_path / "new.jsonl", new)
    out = tmp_path / "applied.jsonl"
    assert cli_main(["apply", str(tmp_path / "new.jsonl"), "--calibrator", str(cal_path),
                     "--out", str(out)]) == 0
    (row,) = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert row["pred"] == "c0" and "probabilities" not in row
    assert np.isclose(row["confidence"], cal.map_conf(0.7))
