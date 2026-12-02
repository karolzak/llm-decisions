"""scripts/long_options_diagnosis.py: request construction and analysis helpers (no API calls)."""

import importlib.util
import re
import sys

import pytest

from edb.probing.api import Option
from edb.probing.items import BaseItem
from edb.probing.probes import FILLER, LongOptionsProbe
from edb.settings import REPO_ROOT


@pytest.fixture(scope="module")
def lod():
    name = "long_options_diagnosis"
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ITEM = BaseItem(id="banking77:train-1", source="banking77", state="Customer message:\nhi",
                instructions="Which intent?", gold="intent_3",
                options=tuple(Option(f"intent_{i}") for i in range(10)))


def opts(case):
    return case.request.questions[0].options


def test_start_and_end_reproduce_the_standard_probe(lod):
    probe = {c.variant: c for c in LongOptionsProbe().cases({"banking77": [ITEM]})}
    ours = {c.variant: c for c in lod.cases([ITEM], [lod.VARIANTS[v] for v in
                                                    ("start_150", "end_150", "end_040")])}
    for v, case in ours.items():
        assert opts(case) == opts(probe[v])
        assert case.meta["gold"] == probe[v].meta["gold"]
        assert case.request.to_json() == probe[v].request.to_json()


def test_variants_change_one_factor(lod):
    v = lod.VARIANTS
    assert lod.description(v["idrep_150"], "x", "opt_00ab").endswith("Intent of opt_00ab: x.")
    assert "Intent" not in lod.description(v["none_150"], "x", "opt_00ab")
    before, after = lod.description(v["mid_050_150"], "x", "o").split("Intent: x.")
    assert before.count(FILLER.strip()) == 50 and after.count(FILLER.strip()) == 100
    named = lod.cases([ITEM], [v["named_150"]])[0]
    assert named.meta["gold"] == "intent_3" and len(opts(named)) == 4
    k8 = {c.variant: c for c in lod.cases([ITEM], [v["k8_075"], v["k8_start_075"]])}
    assert [o.value for o in opts(k8["k8_075"])] == [o.value for o in opts(k8["k8_start_075"])]
    assert len(opts(k8["k8_075"])) == 8


def test_varied_filler_is_neutral_non_repetitive_and_length_matched(lod):
    text = lod.description(lod.VARIANTS["varied_150"], "x", "o")
    sentences = re.findall(r"[^.]+\.", text.removesuffix("Intent: x."))
    assert len(sentences) == len(set(sentences)) > 50
    assert len(text) * lod.VARIED_TOKENS_PER_CHAR == pytest.approx(150 * 11, rel=0.03)
    banking = re.compile(r"\b(card|transfer|account|payment|fee|cash|refund|charge|pin)\b", re.I)
    assert not banking.search(" ".join(lod._POOL))
    before, after = lod.description(lod.Variant("m", 50, 100, varied=True), "x", "o").split(
        "Intent: x.")
    assert not set(re.findall(r"[^.]+\.", before)) & set(re.findall(r"[^.]+\.", after))


def record(variant, item, p, gold, tokens=100):
    return {"variant": variant, "item_id": item, "meta": {"gold": gold, "k": len(p)},
            "error": None, "request": {"questions": [{"options": [{"value": k} for k in p]}]},
            "response": {"answers": {"decision": {"probabilities": p}}, "input_tokens": tokens}}


def test_analysis_helpers(lod):
    assert lod.wilson(24, 48) == (0.364, 0.636)
    recs = [record("end_150", "a", {"x": 0.9, "y": 0.1}, "x", 300),
            record("end_150", "b", {"x": 0.6, "y": 0.4}, "y", 300),
            record("none_150", "a", {"x": 0.5, "y": 0.5}, "x"),
            record("none_150", "b", {"x": 0.7, "y": 0.3}, "y")]
    row = lod.variant_rows(recs)["end_150"]
    assert row["accuracy"] == 0.5 and row["pred_first_share"] == 1.0
    assert row["accuracy_by_gold_position"] == {"0": 1.0, "1": 0.0}
    pair = lod.paired(recs, "end_150", "none_150")
    assert pair["top1_agreement"] == 1.0 and pair["mean_tv"] == pytest.approx(0.25)
    assert lod.mcnemar_exact(12, 1) == pytest.approx(0.003418, abs=1e-6)
    assert lod.mcnemar_exact(0, 0) == 1.0
    sweep = {"end_040": {"input_tokens_median": 4 * 40 * 11 + 110},
             "end_100": {"input_tokens_median": 4 * 100 * 11 + 110}}
    assert lod.tokens_per_sentence(sweep) == 11.0
